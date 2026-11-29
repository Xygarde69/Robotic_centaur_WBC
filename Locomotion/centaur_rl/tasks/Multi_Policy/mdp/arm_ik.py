"""Batched inverse kinematics for the Centaur's two 6-DoF arms (torch, any device).

ArmChain reads one serial chain (root body -> ... -> end-effector site) from a compiled
MjModel once, then does forward kinematics, geometric Jacobians and damped-least-squares
IK on [B, 6] joint batches without touching the simulation. Everything is expressed in
the ROOT BODY's frame (the arms' parent link, Torso_2), so a target is "where the hand
should be relative to the torso" and the solution does not depend on how the base or
waist are moving.

Collisions are ignored on purpose (the upper body collides with nothing in the training
model, not even itself), so IK never checks the arm against the body.

    chain = ArmChain.from_model(model, "Torso_2", ARM_JOINTS["r"], "r_hand", device)
    q, pos_err, rot_err = chain.solve(target_pos, target_rot, q_seed)
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_from_matrix


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
  return m.reshape(3, 3)


def _mv(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """[B, 3, 3] x ([3] or [B, 3]) -> [B, 3]."""
  return (R @ v.expand(R.shape[0], 3).unsqueeze(-1)).squeeze(-1)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  """Rodrigues. axis [..., 3] (unit), angle [...] -> [..., 3, 3]."""
  x, y, z = axis.unbind(-1)
  c, s = torch.cos(angle), torch.sin(angle)
  C = 1.0 - c
  return torch.stack(
    [
      torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
      torch.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
      torch.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1),
    ],
    -2,
  )


def rotation_error(R: torch.Tensor, R_des: torch.Tensor) -> torch.Tensor:
  """Rotation vector (axis * angle, angle in [0, pi]) taking R to R_des, in the common
  frame. [..., 3]. Via the quaternion, so it stays well defined near pi."""
  shape = R.shape[:-2]
  E = (R_des @ R.transpose(-1, -2)).reshape(-1, 3, 3)
  quat = quat_from_matrix(E)
  quat = torch.where(quat[:, :1] < 0, -quat, quat)  # shortest way round
  return axis_angle_from_quat(quat).reshape(*shape, 3)


@dataclass
class ArmChain:
  """Kinematic constants of one arm, in its root body's frame."""

  body_pos: torch.Tensor  # [n, 3] each chain body's position in its parent body
  body_rot: torch.Tensor  # [n, 3, 3] each chain body's orientation in its parent
  joint_axis: torch.Tensor  # [n, 3] hinge axis in its body's frame
  joint_anchor: torch.Tensor  # [n, 3] hinge anchor in its body's frame
  ee_pos: torch.Tensor  # [3] end-effector site in the last body's frame
  ee_rot: torch.Tensor  # [3, 3]
  q_lower: torch.Tensor  # [n] (soft) joint limits used to clamp solutions
  q_upper: torch.Tensor  # [n]
  joint_names: tuple[str, ...]

  @property
  def dof(self) -> int:
    return self.body_pos.shape[0]

  @classmethod
  def from_model(
    cls,
    model: mujoco.MjModel,
    root_body: str,
    joint_names: tuple[str, ...],
    ee_site: str,
    device: torch.device | str = "cpu",
    limit_factor: float = 0.9,
  ) -> ArmChain:
    """Chain root_body -> body of joint_names[0] -> ... -> ee_site. One hinge per body,
    the bodies must be a direct parent/child line (checked)."""
    root_id = model.body(root_body).id
    bodies = []
    for name in joint_names:
      j = model.joint(name)
      assert j.type[0] == mujoco.mjtJoint.mjJNT_HINGE, name
      bodies.append(int(j.bodyid[0]))
    parents = [root_id, *bodies[:-1]]
    for b, p in zip(bodies, parents):
      assert model.body_parentid[b] == p, f"{model.body(b).name} is not a child of {model.body(p).name}"
    site = model.site(ee_site)
    assert int(site.bodyid[0]) == bodies[-1], f"{ee_site} must sit on {model.body(bodies[-1]).name}"

    pos = np.array([model.body_pos[b] for b in bodies])
    rot = np.array([_quat_to_mat_np(model.body_quat[b]) for b in bodies])
    axis = np.array([model.jnt_axis[model.joint(n).id] for n in joint_names])
    anchor = np.array([model.jnt_pos[model.joint(n).id] for n in joint_names])
    rng = np.array([model.jnt_range[model.joint(n).id] for n in joint_names])
    mid, half = rng.mean(1), 0.5 * (rng[:, 1] - rng[:, 0]) * limit_factor

    def t(x):
      return torch.tensor(np.asarray(x), dtype=torch.float32, device=device)

    return cls(
      body_pos=t(pos), body_rot=t(rot), joint_axis=t(axis), joint_anchor=t(anchor),
      ee_pos=t(site.pos), ee_rot=t(_quat_to_mat_np(site.quat)),
      q_lower=t(mid - half), q_upper=t(mid + half), joint_names=tuple(joint_names),
    )

  # ---------------------------------------------------------------- kinematics
  def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """q [B, n] -> (ee pos [B, 3], ee rot [B, 3, 3], joint anchors [B, n, 3],
    joint axes [B, n, 3]), all in the root body frame."""
    B, n = q.shape
    R = torch.eye(3, device=q.device).expand(B, 3, 3)
    p = torch.zeros(B, 3, device=q.device)
    anchors, axes = [], []
    for i in range(n):
      p = p + _mv(R, self.body_pos[i])
      R = R @ self.body_rot[i]
      anchor = p + _mv(R, self.joint_anchor[i])
      anchors.append(anchor)
      axes.append(_mv(R, self.joint_axis[i]))
      # Rotation about the hinge through its anchor: R' = R Rot(axis_body, q), and the
      # anchor stays put: p' = anchor - R' anchor_body.
      R = R @ axis_angle_to_mat(self.joint_axis[i].expand(B, 3), q[:, i])
      p = anchor - _mv(R, self.joint_anchor[i])
    ee_p = p + _mv(R, self.ee_pos)
    ee_R = R @ self.ee_rot
    return ee_p, ee_R, torch.stack(anchors, 1), torch.stack(axes, 1)

  def jacobian(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Geometric Jacobian [B, 6, n] (rows: linear, angular) plus ee pos and rot."""
    ee_p, ee_R, anchors, axes = self.forward(q)
    Jp = torch.cross(axes, ee_p.unsqueeze(1) - anchors, dim=-1)  # [B, n, 3]
    J = torch.cat([Jp, axes], dim=-1).transpose(1, 2)
    return J, ee_p, ee_R

  # ---------------------------------------------------------------- IK
  @torch.no_grad()
  def solve(
    self,
    target_pos: torch.Tensor,
    target_rot: torch.Tensor | None,
    q_seed: torch.Tensor,
    iterations: int = 30,
    damping: float = 0.05,
    rot_weight: float = 0.1,
    max_step: float = 0.25,
    polish_iterations: int = 10,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Damped least squares from q_seed. target_rot None = position only.

    Two phases: `iterations` of weighted 6-D DLS (rot_weight m per rad: low, so the
    position dominates), then `polish_iterations` of position-only DLS that put the hand
    on its target. A random orientation is often not reachable at a random position; this
    reaches the position (exact for > 95% of the full training workspace) and keeps the
    orientation as close as the arm allows. Heavier rot_weight, or a task-priority
    (null-space) orientation step, missed the position by 7-16 cm median there.
    Each step is scaled so its largest joint change is at most max_step rad, q is clamped
    to the (soft) joint limits, and the best iterate (position first, orientation as
    tie-break) is returned, never one worse than the seed.
    Returns (q [B, n], position error [B] m, orientation error [B] rad)."""
    q = q_seed.clone()
    eye = torch.eye(6, device=q.device)
    use_rot = target_rot is not None
    w_pos = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], device=q.device)
    w_full = torch.tensor([1.0, 1.0, 1.0] + [rot_weight] * 3, device=q.device) if use_rot else w_pos
    total = iterations + polish_iterations
    best_q, best_cost = q.clone(), torch.full((q.shape[0],), float("inf"), device=q.device)
    for it in range(total + 1):
      J, p, R = self.jacobian(q)
      e_rot = rotation_error(R, target_rot) if use_rot else torch.zeros_like(p)
      e = torch.cat([target_pos - p, e_rot], -1)
      # 1 rad of orientation error weighs like 2 cm of position error.
      cost = e[:, :3].square().sum(-1) + (0.02 * e_rot).square().sum(-1)
      better = cost < best_cost
      best_q[better], best_cost[better] = q[better], cost[better]
      if it == total:
        break
      w = w_full if it < iterations else w_pos
      Jw, ew = J * w[:, None], e * w
      A = Jw @ Jw.transpose(1, 2) + (damping**2) * eye
      dq = (Jw.transpose(1, 2) @ torch.linalg.solve(A, ew.unsqueeze(-1))).squeeze(-1)
      scale = (max_step / dq.abs().amax(dim=1).clamp(min=1e-9)).clamp(max=1.0)
      q = torch.maximum(torch.minimum(q + dq * scale.unsqueeze(1), self.q_upper), self.q_lower)
    q = best_q
    p, R, _, _ = self.forward(q)
    pos_err = (target_pos - p).norm(dim=-1)
    rot_err = rotation_error(R, target_rot).norm(dim=-1) if use_rot else torch.zeros_like(pos_err)
    return q, pos_err, rot_err
