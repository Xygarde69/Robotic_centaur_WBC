"""Manual arm control for play: type hand destinations, IK moves the arms there.

Takes over the upper-body tasks' `arm_pose` command (mdp.ArmPoseCommand): its random
joint-space poses are switched off and each arm instead holds the IK solution of a hand
position you type into the terminal. A new target is solved once (position-only damped
least squares, mdp.arm_ik.ArmChain, seeded from the current pose) and the arm joint
targets move to it along the same minimum-jerk profile training uses. Episode resets
start the arms at the current targets.

Positions are in the TORSO frame (torso_imu axes: x forward, y left, z up), metres,
relative to the Torso_2 body origin. The nominal hands are r (0.40, -0.30, 0.00) and
l (0.40, 0.30, 0.00).

Terminal commands (one per line):
  r X Y Z          right hand to (X, Y, Z)
  l X Y Z          left hand to (X, Y, Z)
  b X Y Z          both hands: right to (X, -Y, Z) and left to (X, Y, Z) (mirrored)
  r+ DX DY DZ      move the right hand target by (DX, DY, DZ); also l+, b+ (mirrored)
  home             both hands back to the nominal pose
  t SECONDS        duration of the following moves (default 1.0 s)
  where            print targets and the actual hand positions
  help             this list

In the viewer: a sphere marks each target (red = right, blue = left), a small sphere the
actual hand.
"""

from __future__ import annotations

import queue
import sys
import threading

import torch

from mjlab.utils.lab_api.math import quat_apply

from centaur_rl.tasks.Multi_Policy.mdp.arm_ik import ArmChain

ARM_COMMAND = "arm_pose"
_COLORS = {"r": (0.9, 0.2, 0.2, 0.6), "l": (0.2, 0.4, 0.9, 0.6)}
_HELP = __doc__[__doc__.index("Terminal commands"):__doc__.index("In the viewer")].rstrip()


class ManualArmIK:
  def __init__(self, env, move_time: float = 1.0):
    self.env = env
    self.term = env.command_manager.get_term(ARM_COMMAND)
    t = self.term
    self.sampler, self.sides, self.dev = t.sampler, t.sides, t.device
    self.move_time = move_time
    self.nominal = {
      s: torch.tensor(t.cfg.nominal_hand_pos[s], dtype=torch.float32, device=self.dev)
      for s in self.sides
    }
    self.targets = {s: v.clone() for s, v in self.nominal.items()}
    self.slices, i = {}, 0
    for s in self.sides:
      dof = self.sampler.chains[s].dof
      self.slices[s] = slice(i, i + dof)
      i += dof
    self.torso_id = t.robot.find_bodies(t.cfg.torso_body)[0][0]
    # CPU copies of the chains for solving: one target is a batch of 1, and ~50 DLS
    # iterations of tiny GPU kernels stalled play for ~0.2 s per arm.
    model, pre = env.sim.mj_model, f"{t.cfg.entity_name}/"
    self.cpu_chains = {
      s: ArmChain.from_model(
        model, pre + t.cfg.torso_body, tuple(pre + j for j in t.cfg.arm_joints[s]),
        pre + t.cfg.hand_sites[s], "cpu", limit_factor=t.cfg.limit_factor,
      )
      for s in self.sides
    }
    self.R_bt_cpu = self.sampler.R_bt.cpu()

    # Take over the command term: no random resamples, resets start at our goal.
    t.cfg.resampling_time_range = (1e9, 1e9)
    self.goal_q = torch.cat([self.sampler.nominal_q[s] for s in self.sides])
    t._resample_command = self._resample_command
    orig_update = t._update_command

    def update_command():
      self._drain()
      orig_update()

    t._update_command = update_command
    t._debug_vis_impl = self._debug_vis
    t.cfg.debug_vis = True

    self._cmds: queue.Queue[str] = queue.Queue()
    self._move_to_goal()  # from the random pose of the first reset to the nominal one
    threading.Thread(target=self._read_stdin, daemon=True).start()
    print("[INFO]: Manual arm IK active. Type hand targets in this terminal (torso frame, m):")
    print(_HELP)

  # ------------------------------------------------------------- command term hooks
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    t = self.term
    if not t._resetting:
      return  # never resample mid-episode
    goal = self.goal_q.expand(len(env_ids), -1)
    t.q_start[env_ids] = goal
    t.q_goal[env_ids] = goal
    t.q_cmd[env_ids] = goal
    t.move_t[env_ids] = 1.0
    t.move_T[env_ids] = 1.0
    t.robot.write_joint_state_to_sim(goal, torch.zeros_like(goal), joint_ids=t.all_arm_ids, env_ids=env_ids)
    t._apply_targets(env_ids)

  def _move_to_goal(self) -> None:
    t = self.term
    t.q_start = t.q_cmd.clone()
    t.q_goal[:] = self.goal_q
    t.move_t[:] = 0.0
    t.move_T[:] = self.move_time

  # ------------------------------------------------------------- input (main thread)
  def _read_stdin(self) -> None:
    for line in sys.stdin:
      if line.strip():
        self._cmds.put(line.strip())

  def _drain(self) -> None:
    while True:
      try:
        line = self._cmds.get_nowait()
      except queue.Empty:
        return
      try:
        self._handle(line)
      except Exception as e:  # bad input must never kill play
        print(f"[arm-ik] {e}  (type 'help')")

  def _handle(self, line: str) -> None:
    cmd, *args = line.split()
    cmd = cmd.lower()
    if cmd == "help":
      print(_HELP)
      return
    if cmd == "where":
      self._print_where()
      return
    if cmd == "home":
      self._set({s: self.nominal[s].clone() for s in self.sides})
      return
    if cmd == "t":
      self.move_time = max(float(args[0]), 0.05)
      print(f"[arm-ik] move time {self.move_time:.2f} s")
      return
    rel = cmd.endswith("+")
    side = cmd.rstrip("+")
    if side not in ("r", "l", "b") or len(args) != 3:
      raise ValueError(f"unknown command {line!r}")
    v = torch.tensor([float(a) for a in args], dtype=torch.float32, device=self.dev)
    if side == "b":
      per_side = {"r": v * torch.tensor([1.0, -1.0, 1.0], device=self.dev), "l": v}
    else:
      per_side = {side: v}
    new = {s: (self.targets[s] + d if rel else d) for s, d in per_side.items()}
    self._set(new)

  def _set(self, new: dict[str, torch.Tensor]) -> None:
    t = self.term
    for s, p_t in new.items():
      ch, sl = self.cpu_chains[s], self.slices[s]
      seed = t.q_cmd[:1, sl].cpu()
      p_b = p_t.cpu()[None] @ self.R_bt_cpu.T  # torso frame -> Torso_2 body frame
      q, err, _ = ch.solve(p_b, None, seed, iterations=40)
      self.targets[s] = p_t
      self.goal_q[sl] = q[0].to(self.dev)
      reached = (ch.forward(q)[0] @ self.R_bt_cpu)[0]
      msg = f"[arm-ik] {s}: target ({_fmt(p_t)})"
      if err.item() > 0.01:
        msg += f"  UNREACHABLE by {100 * err.item():.1f} cm, going to closest ({_fmt(reached)})"
      print(msg)
    self._move_to_goal()

  def _print_where(self) -> None:
    t = self.term
    q = t.robot.data.joint_pos[0, t.all_arm_ids]  # env 0
    for s in self.sides:
      ch, sl = self.sampler.chains[s], self.slices[s]
      actual = self.sampler.to_torso(ch.forward(q[None, sl])[0])[0]
      print(f"[arm-ik] {s}: target ({_fmt(self.targets[s])})  hand ({_fmt(actual)})")

  # ------------------------------------------------------------- viewer markers
  def _debug_vis(self, visualizer) -> None:
    t = self.term
    data = t.robot.data
    pos_w = data.body_link_pos_w[:, self.torso_id]
    quat_w = data.body_link_quat_w[:, self.torso_id]
    q = data.joint_pos[:, t.all_arm_ids]
    for e in visualizer.get_env_indices(self.env.num_envs):
      for s in self.sides:
        ch, sl = self.sampler.chains[s], self.slices[s]
        tgt_b = self.sampler.to_body(self.targets[s][None])[0]
        hand_b = ch.forward(q[e : e + 1, sl])[0][0]
        for p_b, r, a in ((tgt_b, 0.04, 1.0), (hand_b, 0.02, 0.9)):
          p_w = pos_w[e] + quat_apply(quat_w[e], p_b)
          c = _COLORS[s]
          visualizer.add_sphere(p_w.cpu().numpy(), r, (c[0], c[1], c[2], c[3] * a))


def _fmt(v: torch.Tensor) -> str:
  return ", ".join(f"{x:+.3f}" for x in v.tolist())


def attach(env) -> ManualArmIK:
  return ManualArmIK(env.unwrapped if hasattr(env, "unwrapped") else env)
