"""Random arm poses: the arms are a moving payload the walk has to carry.

ArmPoseCommand (command term, NOT a policy output):
  - every `resampling_time_range` seconds (5 s = 250 policy steps at 50 Hz) each env
    draws a new random pose straight in joint space: 12 angles (r_h1..6, l_h1..6), no
    IK. A full IK solve per resample stalled play for ~0.5 s every 5 s;
  - the arm joint targets then move to the new pose along a minimum-jerk profile
    lasting `move_time_range` s (a share `fast_move_prob` of moves take `fast_move_time`,
    so the policy also sees sudden centre-of-mass shifts). The arm PD actuators track it;
  - at an episode reset the arms start already AT a fresh random pose (joint state
    written directly), so episodes start with different centres of mass too;
  - the neck is held at 0.

Pose per arm:
  q = nominal_q + scale * (uniform in the soft joint limits - nominal_q),
where nominal_q is the relaxed pose (one IK solve of `nominal_hand_pos` at startup) and
the soft limits are the joint ranges shrunk by `limit_factor` about their middle. `scale`
grows linearly from `scale_start` to 1 over `scale_ramp_steps` env steps (workspace
curriculum). Collisions are off in this model, so poses are never checked against the
body.

`command` = current arm joint target [B, 12] (r_h1..6, l_h1..6), critic observation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .arm_ik import ArmChain

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def min_jerk(s: torch.Tensor) -> torch.Tensor:
  s = s.clamp(0.0, 1.0)
  return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


class ArmTargetSampler:
  """Arm chains + the random joint-space pose distribution, shared by ArmPoseCommand and
  mjcf/vis_ub.py (so the visualiser shows exactly what training samples).

  `prefix` is the entity prefix of the names in `model` ("robot/" in the env, "" for the
  raw MJCF)."""

  def __init__(self, model, cfg: ArmPoseCommandCfg, device="cpu", prefix: str = ""):
    self.cfg, self.device = cfg, device
    self.sides = tuple(cfg.arm_joints.keys())
    self.chains: dict[str, ArmChain] = {
      s: ArmChain.from_model(
        model, prefix + cfg.torso_body, tuple(prefix + j for j in cfg.arm_joints[s]),
        prefix + cfg.hand_sites[s], device, limit_factor=cfg.limit_factor,
      )
      for s in self.sides
    }
    # Torso frame (IMU site axes) -> Torso_2 body frame.
    w, x, y, z = model.site_quat[model.site(prefix + cfg.torso_frame_site).id].tolist()
    self.R_bt = torch.tensor(
      [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
      ],
      dtype=torch.float32, device=device,
    )
    # Nominal pose per arm: IK (position only) of the nominal hand target from zero. Once,
    # at startup; resamples never run IK.
    self.nominal_q: dict[str, torch.Tensor] = {}
    for s in self.sides:
      ch = self.chains[s]
      p_t = torch.tensor(cfg.nominal_hand_pos[s], dtype=torch.float32, device=device)
      q0, err, _ = ch.solve(self.to_body(p_t[None]), None, torch.zeros(1, ch.dof, device=device), iterations=100)
      assert err.item() < 0.01, f"nominal {s} hand target unreachable ({err.item():.3f} m)"
      self.nominal_q[s] = q0[0]

  def to_body(self, v_t: torch.Tensor) -> torch.Tensor:
    return v_t @ self.R_bt.T

  def to_torso(self, v_b: torch.Tensor) -> torch.Tensor:
    return v_b @ self.R_bt

  def sample(self, s: str, n: int, scale: float) -> torch.Tensor:
    """Random pose for arm s: joint angles [n, dof], uniform in the soft limits, pulled
    toward the nominal pose by (1 - scale)."""
    ch, nom = self.chains[s], self.nominal_q[s]
    u = ch.q_lower + (ch.q_upper - ch.q_lower) * torch.rand(n, ch.dof, device=self.device)
    return (nom + scale * (u - nom)).clamp(ch.q_lower, ch.q_upper)

  def hand_pos(self, s: str, q: torch.Tensor) -> torch.Tensor:
    """Hand position [n, 3] in the Torso_2 body frame for arm angles q (forward kinematics)."""
    return self.chains[s].forward(q)[0]


class ArmPoseCommand(CommandTerm):
  cfg: ArmPoseCommandCfg

  def __init__(self, cfg: ArmPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    dev = self.device
    self.sampler = ArmTargetSampler(env.sim.mj_model, cfg, dev, prefix=f"{cfg.entity_name}/")
    self.sides = self.sampler.sides
    self.chains = self.sampler.chains
    self.joint_ids = {
      s: torch.tensor(self.robot.find_joints(cfg.arm_joints[s], preserve_order=True)[0], device=dev)
      for s in self.sides
    }
    self.all_arm_ids = torch.cat([self.joint_ids[s] for s in self.sides])
    self.neck_ids = torch.tensor(self.robot.find_joints(cfg.neck_joints, preserve_order=True)[0], device=dev)

    n, na = self.num_envs, len(self.all_arm_ids)
    self.q_start = torch.zeros(n, na, device=dev)
    self.q_goal = torch.zeros(n, na, device=dev)
    self.q_cmd = torch.zeros(n, na, device=dev)
    self.move_t = torch.zeros(n, device=dev)
    self.move_T = torch.ones(n, device=dev)
    self.metrics["arm_tracking_error"] = torch.zeros(n, device=dev)
    self.metrics["arm_workspace_scale"] = torch.zeros(n, device=dev)
    self._steps = torch.zeros(n, device=dev)
    self._resetting = False

  # ---------------------------------------------------------------- CommandTerm
  @property
  def command(self) -> torch.Tensor:
    return self.q_cmd

  @property
  def workspace_scale(self) -> float:
    c = self.cfg
    if c.scale_ramp_steps <= 0:
      return 1.0
    frac = min(1.0, self._env.common_step_counter / c.scale_ramp_steps)
    return c.scale_start + (1.0 - c.scale_start) * frac

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    self._resetting = True
    try:
      extras = super().reset(env_ids)
    finally:
      self._resetting = False
    self._steps[env_ids] = 0.0
    return extras

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    c, n = self.cfg, len(env_ids)
    scale = self.workspace_scale
    goal = torch.cat([self.sampler.sample(s, n, scale) for s in self.sides], dim=1)
    self.metrics["arm_workspace_scale"][env_ids] = scale

    if self._resetting:
      # Start the episode at the pose: no move, joint state written directly.
      self.q_start[env_ids] = goal
      self.q_goal[env_ids] = goal
      self.q_cmd[env_ids] = goal
      self.move_t[env_ids] = 1.0
      self.move_T[env_ids] = 1.0
      self.robot.write_joint_state_to_sim(
        goal, torch.zeros_like(goal), joint_ids=self.all_arm_ids, env_ids=env_ids
      )
      self._apply_targets(env_ids)
      return

    self.q_start[env_ids] = self.q_cmd[env_ids]
    self.q_goal[env_ids] = goal
    self.move_t[env_ids] = 0.0
    T = torch.empty(n, device=self.device).uniform_(*c.move_time_range)
    fast = torch.rand(n, device=self.device) < c.fast_move_prob
    self.move_T[env_ids] = torch.where(fast, torch.full_like(T, c.fast_move_time), T)

  def _update_command(self) -> None:
    self.move_t += self._env.step_dt
    a = min_jerk(self.move_t / self.move_T).unsqueeze(1)
    self.q_cmd = self.q_start + (self.q_goal - self.q_start) * a
    self._apply_targets(slice(None))

  def _apply_targets(self, env_ids) -> None:
    q = self.q_cmd[env_ids]
    rows = env_ids[:, None] if isinstance(env_ids, torch.Tensor) else env_ids  # broadcast with joint ids
    self.robot.set_joint_position_target(q, joint_ids=self.all_arm_ids, env_ids=rows)
    neck = torch.zeros(q.shape[0], len(self.neck_ids), device=self.device)
    self.robot.set_joint_position_target(neck, joint_ids=self.neck_ids, env_ids=rows)

  def _update_metrics(self) -> None:
    err = (self.robot.data.joint_pos[:, self.all_arm_ids] - self.q_cmd).abs().mean(dim=1)
    self._steps += 1.0
    m = self.metrics["arm_tracking_error"]
    m += (err - m) / self._steps  # running mean over the episode


@dataclass(kw_only=True)
class ArmPoseCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (5.0, 5.0)  # 250 policy steps at 50 Hz
  arm_joints: dict[str, tuple[str, ...]]
  hand_sites: dict[str, str]
  neck_joints: tuple[str, ...]
  torso_body: str = "Torso_2"
  torso_frame_site: str = "torso_imu"
  limit_factor: float = 0.9  # = soft_joint_pos_limit_factor
  # Nominal (relaxed) hand position, torso frame (m): forward of the chest, elbows bent.
  # Solved to the nominal joint pose once at startup; poses are sampled around it.
  nominal_hand_pos: dict[str, tuple[float, float, float]] = field(
    default_factory=lambda: {"r": (0.40, -0.30, 0.0), "l": (0.40, 0.30, 0.0)}
  )
  scale_start: float = 0.25
  scale_ramp_steps: int = 0  # env steps; 0 = full workspace from the start
  move_time_range: tuple[float, float] = (4.0, 15.0)
  fast_move_prob: float = 0.1
  fast_move_time: float = 2.0

  def build(self, env: ManagerBasedRlEnv) -> ArmPoseCommand:
    return ArmPoseCommand(self, env)
