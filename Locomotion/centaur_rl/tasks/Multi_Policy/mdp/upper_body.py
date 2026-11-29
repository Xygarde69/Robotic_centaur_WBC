"""Upper-body observations, rewards and terminations (centaur_ub_train.xml only).

Sensors (from mjcf/build_train_xml.py, "active" mode), all prefixed "robot/":
  torso_imu_ang_vel  gyro on Torso_2 (rad/s, torso frame)
  torso_imu_quat     framequat of the torso IMU site (world frame, wxyz)
  com_robot          whole-robot centre of mass (world)
  com_upper          upper-body (Torso_1 subtree) centre of mass (world)
  imu_lin_acc        accelerometer on the base IMU site (specific force, base frame)
Torso frame = the IMU site: x forward, y left, z up with the waist at zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

TORSO_GYRO = "robot/torso_imu_ang_vel"
TORSO_QUAT = "robot/torso_imu_quat"
COM_ROBOT = "robot/com_robot"
COM_UPPER = "robot/com_upper"
BASE_ACC = "robot/imu_lin_acc"

_ROBOT = SceneEntityCfg("robot")


def _sensor(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
  s: BuiltinSensor = env.scene[name]
  return s.data


# ---------------------------------------------------------------- observations
def torso_projected_gravity(env: ManagerBasedRlEnv, sensor_name: str = TORSO_QUAT) -> torch.Tensor:
  """Unit gravity in the torso IMU frame [B, 3] ((0, 0, -1) when the torso is upright)."""
  asset: Entity = env.scene["robot"]
  return quat_apply_inverse(_sensor(env, sensor_name), asset.data.gravity_vec_w)


def com_in_base(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """A subtreecom sensor's centre of mass relative to the base, in the base frame [B, 3]."""
  asset: Entity = env.scene[asset_cfg.name]
  rel = _sensor(env, sensor_name) - asset.data.root_link_pos_w
  return quat_apply_inverse(asset.data.root_link_quat_w, rel)


# ---------------------------------------------------------------- rewards
def torso_upright(env: ManagerBasedRlEnv, std: float, sensor_name: str = TORSO_QUAT) -> torch.Tensor:
  """exp(-g_x^2 / std^2), g = gravity in the torso frame: the torso's PITCH from vertical.

  Pitch only: the waist (yaw + pitch) can cancel the base's pitch but not its roll, and
  base roll is already scored by body_orientation_l2 / track_turn_lean."""
  g = torso_projected_gravity(env, sensor_name)
  return torch.exp(-g[:, 0].square() / std**2)


def torso_ang_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  yaw_weight: float = 0.5,
  sensor_name: str = TORSO_GYRO,
) -> torch.Tensor:
  """Torso roll-rate^2 + pitch-rate^2 + yaw_weight * (yaw rate - commanded yaw rate)^2.

  A steady torso (rider-like) instead of one that swings with every footfall; on a turn
  the torso should yaw with the commanded rate, not hold its heading."""
  w = _sensor(env, sensor_name)
  yaw_cmd = env.command_manager.get_term(command_name).yaw_rate
  return w[:, 0].square() + w[:, 1].square() + yaw_weight * (w[:, 2] - yaw_cmd).square()


def com_over_support(
  env: ManagerBasedRlEnv,
  std: float,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
  com_sensor: str = COM_ROBOT,
) -> torch.Tensor:
  """exp(-d^2 / std^2), d = horizontal distance from the whole-body centre of mass to the
  centroid of the feet on the ground (of all four feet when none is down).

  With the arms moving, the centre of mass wanders by tens of cm; this asks the legs and
  the waist to keep it over the support, which is what keeps a slow walk statically
  stable (the walk always has 2-3 feet down)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact: ContactSensor = env.scene[sensor_name]
  feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # [B, 4, 2]
  down = (contact.data.found > 0).float()
  none = down.sum(dim=1, keepdim=True) == 0
  w = torch.where(none, torch.ones_like(down), down)
  centroid = (feet * w.unsqueeze(-1)).sum(dim=1) / w.sum(dim=1, keepdim=True)
  d2 = (_sensor(env, com_sensor)[:, :2] - centroid).square().sum(dim=-1)
  return torch.exp(-d2 / std**2)


class waist_posture:
  """exp(-mean(((q - q_default) / std)^2)) over the waist joints; std per joint (rad)."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    ids, names = asset.find_joints(asset_cfg.joint_names, preserve_order=True)
    self.ids = torch.tensor(ids, device=env.device)
    self.std = torch.tensor([cfg.params["std"][n] for n in names], device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, std: dict[str, float], asset_cfg: SceneEntityCfg) -> torch.Tensor:
    del std
    asset: Entity = env.scene[asset_cfg.name]
    err = asset.data.joint_pos[:, self.ids] - asset.data.default_joint_pos[:, self.ids]
    return torch.exp(-(err / self.std).square().mean(dim=1))


# ---------------------------------------------------------------- terminations
def torso_bad_orientation(env: ManagerBasedRlEnv, limit_angle: float, sensor_name: str = TORSO_QUAT) -> torch.Tensor:
  """Torso tilted more than limit_angle (rad) from vertical."""
  g = torso_projected_gravity(env, sensor_name)
  return torch.acos((-g[:, 2]).clamp(-1.0, 1.0)) > limit_angle


# ---------------------------------------------------------------- stand
def feet_air_time_penalty(
  env: ManagerBasedRlEnv, sensor_name: str, grace_s: float = 0.3, max_air_s: float = 1.0
) -> torch.Tensor:
  """sum over feet of (1 + min(air time, max_air_s)): every foot off the ground costs 1
  per second, and the longer it stays up the more (capped, so one bad episode cannot
  dwarf everything else). The stand adjusts its legs, never steps. Zero for the first
  grace_s of an episode: the feet spawn ~4 cm above the ground and drop onto it."""
  contact: ContactSensor = env.scene[sensor_name]
  assert contact.data.current_air_time is not None
  up = (contact.data.found == 0).float()
  cost = (up * (1.0 + contact.data.current_air_time.clamp(max=max_air_s))).sum(dim=1)
  settled = (env.episode_length_buf * env.step_dt >= grace_s).float()
  return cost * settled


def base_drift(env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-d^2 / std^2), d = horizontal distance of the base from where it spawned (the env
  origin): stand your ground, also while being pushed."""
  asset: Entity = env.scene[asset_cfg.name]
  d2 = (asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]).square().sum(dim=-1)
  return torch.exp(-d2 / std**2)


class SustainedPush:
  """Sustained horizontal force on an upper-body link (event, mode="step").

  Each env holds a force for a random `hold_s` duration, then draws a new one: x and y
  components each with magnitude in `force_range` (N) and a random sign, in the robot's
  heading frame (x forward, y left; base yaw only), z = 0. The force is applied at the
  link's centre of mass. `ramp_steps` > 0 grows the upper magnitude from force_range[0]
  to force_range[1] over that many env steps. A new episode draws a new force at once.

  Every few seconds the legs face a new steady pull of up to ~113 N (80 N per axis) and
  have to lean away from it (rewards: com_against_push) rather than step.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.asset_cfg: SceneEntityCfg = p["asset_cfg"]
    self.asset: Entity = env.scene[self.asset_cfg.name]
    ids, _ = self.asset.find_bodies(self.asset_cfg.body_names, preserve_order=True)
    self.body_ids = list(ids)
    n = env.num_envs
    self.force_h = torch.zeros(n, 2, device=env.device)  # heading frame
    self.time_left = torch.zeros(n, device=env.device)
    self.force_w = torch.zeros(n, 3, device=env.device)  # current force (world), read by com_against_push
    self.env = env

  def _max_force(self, force_range: tuple[float, float], ramp_steps: int) -> float:
    lo, hi = force_range
    if ramp_steps <= 0:
      return hi
    return lo + (hi - lo) * min(1.0, self.env.common_step_counter / ramp_steps)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    force_range: tuple[float, float] = (1.0, 15.0),
    hold_s: tuple[float, float] = (1.0, 4.0),
    ramp_steps: int = 0,
  ) -> None:
    del env_ids, asset_cfg
    dev = env.device
    self.time_left -= env.step_dt
    new = (self.time_left <= 0) | (env.episode_length_buf <= 1)
    k = int(new.sum())
    if k:
      lo, hi = force_range[0], self._max_force(force_range, ramp_steps)
      mag = lo + (hi - lo) * torch.rand(k, 2, device=dev)
      sign = torch.where(torch.rand(k, 2, device=dev) < 0.5, -1.0, 1.0)
      self.force_h[new] = mag * sign
      self.time_left[new] = hold_s[0] + (hold_s[1] - hold_s[0]) * torch.rand(k, device=dev)
    # Heading frame -> world (yaw of the base only).
    q = self.asset.data.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    c, s = torch.cos(yaw), torch.sin(yaw)
    fx, fy = self.force_h[:, 0], self.force_h[:, 1]
    f = torch.stack([c * fx - s * fy, s * fx + c * fy, torch.zeros_like(fx)], dim=-1)
    nb = len(self.body_ids)
    forces = f.unsqueeze(1).expand(-1, nb, -1).contiguous()
    self.force_w = f
    self.asset.write_external_wrench_to_sim(forces, torch.zeros_like(forces), body_ids=self.body_ids)
    env.extras.setdefault("log", {})["Metrics/push_force_mean"] = f[:, :2].norm(dim=-1).mean()


# ---------------------------------------------------------------- stand: pull / lean / posture
def _yaw(q: torch.Tensor) -> torch.Tensor:
  return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


class com_against_push:
  """exp(-|c - c*|^2 / std^2): the whole-body COM c (horizontal) at the static-equilibrium
  lean against the push, c* = support centroid - F_xy * h / (m g).

  A horizontal force F at height h above the feet tips the robot with moment F h; gravity
  balances it only if the COM sits F h / (m g) on the OTHER side of the support centroid,
  so the robot leans away from the force and resists it through the legs' ground
  friction, like pulling on a rope. With no push (no `push_event` term in the env, or a
  zero force) this is com_over_support: COM over the feet."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    asset: Entity = env.scene[p["asset_cfg"].name]
    model = env.sim.mj_model
    self.weight = float(model.body_subtreemass[model.body(f"{p['asset_cfg'].name}/base_link").id]) * 9.81
    name = p.get("push_event", "push")
    self.push = None
    if any(name in names for names in env.event_manager.active_terms.values()):
      self.push = env.event_manager.get_term_cfg(name).func  # the SustainedPush instance
      self.push_body = self.push.body_ids[0]
    del asset

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    push_event: str = "push",
    com_sensor: str = COM_ROBOT,
  ) -> torch.Tensor:
    del push_event
    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    feet = asset.data.site_pos_w[:, asset_cfg.site_ids]  # [B, 4, 3]
    down = (contact.data.found > 0).float()
    none = down.sum(dim=1, keepdim=True) == 0
    w = torch.where(none, torch.ones_like(down), down)
    target = (feet[..., :2] * w.unsqueeze(-1)).sum(dim=1) / w.sum(dim=1, keepdim=True)
    if self.push is not None:
      h = asset.data.body_link_pos_w[:, self.push_body, 2] - feet[..., 2].mean(dim=1)
      target = target - self.push.force_w[:, :2] * (h / self.weight).unsqueeze(1)
    d2 = (_sensor(env, com_sensor)[:, :2] - target).square().sum(dim=-1)
    return torch.exp(-d2 / std**2)


class legs_parallel:
  """exp(-mean_i |d_i - d_mean|^2 / std^2), d_i = u_i - u0_i: how far leg i's hip->foot
  direction u_i (unit, base frame; hip = body of the leg's first joint) has tilted from
  its direction u0_i in the default stance. All four legs tilting by the same amount
  scores 1: the stance's outward splay is kept and the robot leans as a parallelogram
  (legs tilting together, base level) instead of splaying, crossing or bending one leg.
  |d_i - d_mean| ~ leg i's tilt mismatch in rad."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    import mujoco

    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    legs = tuple(cfg.params["legs"])
    model, pre = env.sim.mj_model, f"{asset_cfg.name}/"
    hip_bodies = [int(model.joint(f"{pre}{leg}_1").bodyid[0]) for leg in legs]
    hips = [model.body(b).name.removeprefix(pre) for b in hip_bodies]
    self.hip_ids = asset.find_bodies(hips, preserve_order=True)[0]
    self.foot_ids = asset.find_sites(legs, preserve_order=True)[0]
    # Stance directions: forward kinematics of the default joint angles, base at identity.
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    q_def = asset.data.default_joint_pos[0].cpu().numpy()
    for name, q in zip(asset.joint_names, q_def):
      d.qpos[model.joint(pre + name).qposadr[0]] = q
    mujoco.mj_kinematics(model, d)
    base = model.body(pre + "base_link").id
    R = d.xmat[base].reshape(3, 3)
    u0 = [R.T @ (d.site_xpos[model.site(pre + leg).id] - d.xpos[b]) for leg, b in zip(legs, hip_bodies)]
    self.u0 = torch.nn.functional.normalize(torch.tensor(u0, dtype=torch.float32, device=env.device), dim=-1)

  def __call__(self, env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg, legs: tuple[str, ...]) -> torch.Tensor:
    del legs
    asset: Entity = env.scene[asset_cfg.name]
    v = asset.data.site_pos_w[:, self.foot_ids] - asset.data.body_link_pos_w[:, self.hip_ids]  # [B, 4, 3]
    q = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, v.shape[1], -1)
    tilt = torch.nn.functional.normalize(quat_apply_inverse(q, v), dim=-1) - self.u0
    dev = (tilt - tilt.mean(dim=1, keepdim=True)).square().sum(dim=-1).mean(dim=1)
    return torch.exp(-dev / std**2)


class base_yaw_drift:
  """(yaw - yaw at the episode start)^2, wrapped to [-pi, pi]: the stand should not turn
  at all (roll / pitch are body_orientation_l2's)."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.yaw0 = torch.zeros(env.num_envs, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    yaw = _yaw(asset.data.root_link_quat_w)
    fresh = env.episode_length_buf <= 1  # first step after a reset
    self.yaw0 = torch.where(fresh, yaw, self.yaw0)
    err = torch.remainder(yaw - self.yaw0 + torch.pi, 2 * torch.pi) - torch.pi
    return err.square()

  def reset(self, env_ids=None) -> None:
    pass


class torso_accel_tilt:
  """Torso pitch tracks the tilt equivalent of the base's forward acceleration.

    a      = forward (heading) component of the base IMU's linear acceleration (the
             accelerometer's specific force rotated to world, gravity removed), low-pass
             filtered with time constant `tau` s so footfall spikes don't move the target
    target = atan(a / g)                         (lean forward when speeding up, back
                                                  when slowing down; 0 at steady speed)
    pitch  = asin(g_x) of the torso IMU          (+ = leaning forward)
    reward = exp(-max(|pitch - target| - window, 0)^2 / std^2)

  1 anywhere inside +-window of the target, then a Gaussian falloff (std, rad) beyond
  the window edge. Replaces torso_upright (target 0, no window) on the centaur trot,
  canter and gallop. The filter state is reset with the episode."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.acc = torch.zeros(env.num_envs, device=env.device)
    dt = env.step_dt
    self.alpha = dt / (cfg.params["tau"] + dt)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.acc[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    window: float,
    std: float,
    tau: float,
    gravity: float = 9.81,
    acc_sensor: str = BASE_ACC,
    sensor_name: str = TORSO_QUAT,
  ) -> torch.Tensor:
    del tau
    asset: Entity = env.scene["robot"]
    quat = asset.data.root_link_quat_w
    a_w = quat_apply(quat, _sensor(env, acc_sensor))  # specific force = a - g_vec
    a_w[:, 2] -= gravity
    fwd = quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(quat.shape[0], 3))[:, :2]
    fwd = fwd / fwd.norm(dim=1, keepdim=True).clamp(min=1e-6)
    a_fwd = (a_w[:, :2] * fwd).sum(dim=1)
    self.acc += self.alpha * (a_fwd - self.acc)
    target = torch.atan(self.acc / gravity)
    pitch = torch.asin(torso_projected_gravity(env, sensor_name)[:, 0].clamp(-1.0, 1.0))
    excess = ((pitch - target).abs() - window).clamp(min=0.0)
    return torch.exp(-excess.square() / std**2)
