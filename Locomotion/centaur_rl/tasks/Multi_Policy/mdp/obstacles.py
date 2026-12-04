"""Obstacle course for the centaur jump gallop (gaits.JUMP_GALLOP, env_cfg._obstacles).

Scene
  wall      one mocap box per env, WALL_LENGTH (3 m) across the path. Its thickness t
            (along the path) and height h come from JumpSGS per wall: t 0.20-0.50 m, h 0.30-0.7 m,
            with t * h <= WALL_AREA_CAP (none). t is the geom's size, per env (>=
            WALL_MIN_GEOM; geom_size, geom_rbound and geom_aabb are
            expanded per world by the startup event wall_size_fields). h is set by sinking
            the WALL_MAX_HEIGHT box into the ground (centre z = h - WALL_MAX_HEIGHT / 2).
  contacts  the only collision pairs are foot-ground and foot-wall: the feet are
            contype 1 / conaffinity 0 (CALF_ONLY_COLLISION), the wall contype 0 /
            conaffinity 1, and nothing else on the robot collides. The wall and the
            ground are both static, so they never collide.
  scan      RayCastSensor on base_link, yaw-aligned, rays straight down from 1 m above the
            base: ForwardGridPatternCfg, 2 rows of 100 rays (200) parallel to the roll
            axis (x 0.2 .. 6.14 m at 6 cm, ahead of the robot, not centred on it), 15 cm
            apart across (y -0.075, 0.075 m). Geom
            group 0 only (terrain and wall; the robot's geoms are groups 2 / 3).

WallCourse (command term "obstacle")
  Walls follow the path the centaur is actually running: the arc through the base,
  tangent to run_dir (the direction of an EMA, RUN_DIR_TAU, of the base's horizontal
  velocity; its heading until it moves), with the measured curvature kappa (EMA of
  yaw rate / speed, |kappa| <= KAPPA_MAX; ~0 = straight). This is the current path
  radius 1 / kappa, not the commanded one. The first wall goes one gap (arc length)
  ahead on the first control step of an episode (after the reset has moved the robot);
  the next one once the robot is NEXT_WALL_AFTER past the last one's far face. Gap =
  U(WALL_GAP) x v_cmd / GAP_REF_SPEED (20-30 m at 6 m/s, 40-60 m at 12 m/s). The arc
  length left to the wall (s_rem) goes down by the base's horizontal speed x dt. Until
  the near face is LOCK_DIST away (beyond the scan's reach, so the robot never sees it
  move) the wall is re-placed every step on the current arc, s_rem ahead, perpendicular
  to the path there. Then it is locked, and so is the path (that last arc). The path is
  PATH_HALF_WIDTH (1.5 m, the wall's half span) to each side of the arc.

  Jump phase: starts when the gait clock enters its flight window (the gallop's one
  flight per stride: every leg in its swing window; the feet need not be off the ground
  yet) inside the take-off zone: base to the near face within TAKEOFF_HALF (0.6 m) of
  d* = v_cmd * sqrt(2 (h + TAKEOFF_MARGIN) / g) + TAKEOFF_OFFSET, the ballistic
  distance to the apex of a jump that clears h + 5 cm, plus 0.35 m. Latched; ends when
  the base is JUMP_END_DIST past the wall's far face (hind feet over). A centaur that
  crosses the zone without a flight in it gets no jump phase for that wall. While it is on, the gait clock does not time the flight: once every
  foot is off the ground inside the clock's flight window, the clock holds at the end of
  that window until a foot touches, then runs on (GaitCommand.flight_hold).

  Phase lock (a rider "seeing a stride"): from the wall's placement until the base
  reaches the take-off point (d* before the near face), the gait clock's stride frequency
  is steered so the centre of its flight window arrives exactly there. At placement (and
  again whenever the plan leaves the allowed band while still >= PHASE_LOCK_REPLAN_T away)
  a target cycle count C* = cycles + N + delta is chosen: delta the phase to the flight
  window's centre, N whole strides, the f = (C* - cycles) / t closest to f(v_cmd) inside
  f(v_cmd) x (1 +- PHASE_LOCK_BAND) and the gait's f_min..f_max; t = distance to go /
  the base's speed (velocity EMA). Every step f = (C* - cycles) / t (clamped), so it is
  closed loop on the actual speed, except in the last PHASE_LOCK_HOLD_T, where f is
  held. The duty stays f(v_cmd)'s. Outside the approach the
  frequency is f(v_cmd). With 25-60 m of approach the change is ~5%.

  Cleared: the base crosses the wall's far face inside the path without a foot having
  touched that wall (wall_cleared bonus). A foot touching the wall does not end the
  episode: the first contact with each wall is charged once (wall_hit).
  Each wall is one SGS outcome (JumpSGS.record_walls): cleared with the speed and yaw
  rate tracked since it was placed and never touched = success; crossed after a touch,
  or the episode ending in a failure while it is pending = failure.
  Termination: the base more than PATH_HALF_WIDTH off the locked path (a wall still
  following the robot keeps it on the path).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.entity import Entity, EntityCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.sensor import ContactSensor, GridPatternCfg

from .rewards import _grf_substeps, _robot_weight

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.curriculum_manager import CurriculumTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  from .command import GaitCommand

OBSTACLE = "obstacle"  # command term name
WALL_ENTITY = "wall"
SCAN_SENSOR = "obstacle_scan"
WALL_CONTACT_SENSOR = "wall_contact"

WALL_LENGTH = 3.0  # m, across the path
WALL_MAX_HEIGHT = 0.7  # m, the box's real height (sunk to set the visible one)
WALL_HEIGHT_RANGE = (0.30, 0.70)  # SGS axis, m
WALL_THICKNESS_RANGE = (0.20, 0.50)  # SGS axis, m, along the path
WALL_MIN_GEOM = WALL_THICKNESS_RANGE[0]  # m, never thinner
WALL_AREA_CAP = math.inf  # m^2: thickness x height cap (none: t and h independent)

# Course (m, along the path).
WALL_GAP = (20.0, 30.0)  # at GAP_REF_SPEED; scales linearly with the commanded speed
GAP_REF_SPEED = 6.0  # m/s
PATH_HALF_WIDTH = WALL_LENGTH / 2  # off the path beyond this terminates
JUMP_END_DIST = 0.6  # base past the far face: hind feet (0.23 m behind the base) over
NEXT_WALL_AFTER = 1.5  # base past the far face before the next wall is placed
RUN_DIR_TAU = 0.5  # s, EMA of the horizontal velocity that sets the running direction
RUN_DIR_MIN_SPEED = 0.5  # m/s: below this the heading is the running direction
KAPPA_MAX = 0.25  # 1/m: the gallop's tightest turn (4 m)
KAPPA_STRAIGHT = 1e-4  # 1/m: below this the path is a straight line
GRAVITY = 9.81
TAKEOFF_MARGIN = 0.05  # m, hoof clearance above the wall the take-off distance plans for
TAKEOFF_OFFSET = 0.35  # m, added to the ballistic take-off distance
TAKEOFF_HALF = 0.6  # m, take-off zone half width
LANDING_WINDOW = 0.3  # s after the jump phase in which landing_impact still counts
# Phase lock: on the approach the stride frequency may move this far from f(v_cmd) (and
# stays inside the gait's f_min..f_max) so a clock flight window lands on the take-off point.
PHASE_LOCK_BAND = 0.15
PHASE_LOCK_REPLAN_T = 0.5  # s: closer than this to the take-off point the plan is kept (only clamped)
PHASE_LOCK_HOLD_T = 0.3  # s: closer than this the frequency is held (no terminal correction)

# Scan.
SCAN_RAYS_X = 100  # per row
SCAN_X_MIN = 0.2  # m ahead of the base
SCAN_RES_X = 0.06  # along the path: reaches past the farthest take-off zone (5.34 m)
SCAN_X_MAX = SCAN_X_MIN + (SCAN_RAYS_X - 1) * SCAN_RES_X  # 6.14 m
SCAN_X = (SCAN_X_MIN, SCAN_X_MAX)
LOCK_DIST = SCAN_X_MAX + 2.0  # m, base to the near face: the wall locks out of the scan's reach
SCAN_Y = (-0.075, 0.075)  # 2 rows across
SCAN_RES_Y = 0.15  # across it
SCAN_ORIGIN_Z = 1.0  # rays start this far above the base (above the tallest wall)
SCAN_MAX_DISTANCE = 3.0


def cap_thickness(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  return torch.minimum(t, WALL_AREA_CAP / h.clamp(min=1e-6))


def cap_height(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  return torch.minimum(h, WALL_AREA_CAP / t.clamp(min=1e-6))


# ---------------------------------------------------------------------- scan pattern
@dataclass
class ForwardGridPatternCfg(GridPatternCfg):
  """Grid of parallel rays over [x_range] x [y_range] in the frame (x forward), rays
  starting origin_z above the frame, `resolution` apart along x and `y_resolution` across.
  Ray order: for each y (right to left), all x (back to front), i.e. the lateral columns
  are stacked along the direction of motion."""

  x_range: tuple[float, float] = SCAN_X
  y_range: tuple[float, float] = SCAN_Y
  resolution: float = SCAN_RES_X
  y_resolution: float = SCAN_RES_Y
  origin_z: float = SCAN_ORIGIN_Z

  def generate_rays(self, mj_model, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    del mj_model
    rx, ry = self.resolution, self.y_resolution
    x = torch.arange(self.x_range[0], self.x_range[1] + rx * 0.5, rx, device=device, dtype=torch.float32)
    y = torch.arange(self.y_range[0], self.y_range[1] + ry * 0.5, ry, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")  # [ny, nx]: row = one lateral column
    n = grid_x.numel()
    offsets = torch.zeros((n, 3), device=device, dtype=torch.float32)
    offsets[:, 0] = grid_x.flatten()
    offsets[:, 1] = grid_y.flatten()
    offsets[:, 2] = self.origin_z
    directions = torch.zeros((n, 3), device=device, dtype=torch.float32)
    directions[:] = torch.tensor(self.direction, device=device, dtype=torch.float32)
    return offsets, directions

  @property
  def shape(self) -> tuple[int, int]:
    """(lateral columns, rays per column)."""
    nx = int(round((self.x_range[1] - self.x_range[0]) / self.resolution)) + 1
    ny = int(round((self.y_range[1] - self.y_range[0]) / self.y_resolution)) + 1
    return ny, nx


# ---------------------------------------------------------------------- scene pieces
def _wall_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="wall", mocap=True, pos=[0.0, 0.0, -10.0])
  body.add_geom(
    name="wall",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    # x half-size: the thickest wall (set per env in WallCourse._set_thickness).
    size=[WALL_THICKNESS_RANGE[1] / 2, WALL_LENGTH / 2, WALL_MAX_HEIGHT / 2],
    rgba=[0.85, 0.35, 0.15, 1.0],
    group=0,
    contype=0,
    conaffinity=1,  # the feet only (contype 1); static vs the ground
    density=0.0,  # massless: rewards use the model's total mass as the robot's
  )
  return spec


def wall_entity_cfg() -> EntityCfg:
  return EntityCfg(spec_fn=_wall_spec)


@requires_model_fields("geom_size", "geom_rbound", "geom_aabb")
def wall_size_fields(env: ManagerBasedRlEnv, env_ids) -> None:
  """Startup event, no-op: makes the wall's size per env (WallCourse._place writes it)."""
  del env, env_ids


# ---------------------------------------------------------------------- wall course
def _heading(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class WallCourse(CommandTerm):
  cfg: WallCourseCfg

  def __init__(self, cfg: WallCourseCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.wall: Entity = env.scene[cfg.wall_name]
    self.wall_gid = int(self.wall.indexing.geom_ids[0])
    n, dev = self.num_envs, self.device
    self.wall_xy = torch.zeros(n, 2, device=dev)
    self.wall_yaw = torch.zeros(n, device=dev)  # = the path's direction
    self.wall_h = torch.zeros(n, device=dev)
    self.wall_t = torch.zeros(n, device=dev)
    self.placed = torch.zeros(n, dtype=torch.bool, device=dev)
    self.locked = torch.zeros(n, dtype=torch.bool, device=dev)  # stops following run_dir
    self.vel_ema = torch.zeros(n, 2, device=dev)
    self.kappa_ema = torch.zeros(n, device=dev)  # signed path curvature, + = left
    self.s_rem = torch.zeros(n, device=dev)  # arc length base -> wall mid plane (unlocked)
    self.path_p0 = torch.zeros(n, 2, device=dev)  # the arc of the last placement:
    self.path_yaw0 = torch.zeros(n, device=dev)  # start point, direction, curvature
    self.path_kappa = torch.zeros(n, device=dev)
    self.prev_x = torch.full((n,), -math.inf, device=dev)  # base past the far face, last step
    self.jump = torch.zeros(n, dtype=torch.bool, device=dev)
    self.landing_t = torch.zeros(n, device=dev)  # s left in the post-jump landing window
    self.cleared = torch.zeros(n, device=dev)  # walls cleared this episode
    # Tracking since the current wall was placed (its SGS outcome).
    self.w_err_x = torch.zeros(n, device=dev)
    self.w_err_yaw = torch.zeros(n, device=dev)
    self.w_cmd = torch.zeros(n, device=dev)
    self.w_cmd_yaw = torch.zeros(n, device=dev)
    self.w_steps = torch.zeros(n, device=dev)
    self.metrics["walls_cleared"] = torch.zeros(n, device=dev)
    self.metrics["walls_hit"] = torch.zeros(n, device=dev)
    self.wall_hit = torch.zeros(n, dtype=torch.bool, device=dev)  # a foot touched the current wall
    self.hits = torch.zeros(n, device=dev)  # walls touched this episode
    self._hit_step = -1
    self._new_hit = torch.zeros(n, dtype=torch.bool, device=dev)
    self.metrics["highest_cleared"] = torch.zeros(n, device=dev)
    self.metrics["thickest_cleared"] = torch.zeros(n, device=dev)
    self.metrics["jump_phase"] = torch.zeros(n, device=dev)
    self.metrics["path_offset"] = torch.zeros(n, device=dev)
    self.metrics["path_radius"] = torch.zeros(n, device=dev)
    # Phase lock: target gait cycle count at the take-off point (nan = no plan).
    self.lock_target = torch.full((n,), math.nan, device=dev)
    self.lock_on = torch.zeros(n, dtype=torch.bool, device=dev)
    # |phase error| (cycles, 0-0.5) to the flight window's centre at the last take-off point.
    self.metrics["takeoff_phase_err"] = torch.zeros(n, device=dev)
    self._events_step = -1
    self._over = torch.zeros(n, dtype=torch.bool, device=dev)
    self._buried = torch.tensor([0.0, 0.0, -10.0, 1.0, 0.0, 0.0, 0.0], device=dev)

  # ---------------------------------------------------------------- queries
  @property
  def command(self) -> torch.Tensor:
    """[B, 4] (distance from the base to the wall's near face, wall height, wall
    thickness, jump phase)."""
    x = -self.rel()[0] - self.wall_t / 2
    x = torch.where(self.placed, x, torch.full_like(x, 10.0)).clamp(-2.0, 10.0)
    return torch.stack([x, self.wall_h * self.placed, self.wall_t * self.placed, self.jump.float()], dim=1)

  def rel(self, pos_w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(x, y) of points in the wall frame (x along the path, 0 = the wall's mid plane;
    y across the path, 0 = the path's centre line). pos_w [B, 3] or [B, K, 3]; default
    the base."""
    if pos_w is None:
      pos_w = self.robot.data.root_link_pos_w
    c, s = torch.cos(self.wall_yaw), torch.sin(self.wall_yaw)
    if pos_w.dim() == 3:
      c, s = c.unsqueeze(1), s.unsqueeze(1)
      d = pos_w[..., :2] - self.wall_xy.unsqueeze(1)
    else:
      d = pos_w[:, :2] - self.wall_xy
    return c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]

  def hit_events(self) -> torch.Tensor:
    """[B] this step a foot touched the current wall for the first time (cached per step)."""
    step = int(self._env.common_step_counter)
    if step != self._hit_step:
      self._hit_step = step
      sensor: ContactSensor = self._env.scene[self.cfg.wall_contact_sensor]
      touching = (sensor.data.found > 0).any(dim=1) & self.placed
      self._new_hit = touching & ~self.wall_hit
      self.wall_hit |= self._new_hit
      self.hits += self._new_hit.float()
    return self._new_hit

  def past_far_face(self) -> torch.Tensor:
    """[B] base distance past the wall's far face (negative before it)."""
    return self.rel()[0] - self.wall_t / 2

  def path_offset(self) -> torch.Tensor:
    """[B] distance from the base to the path (the arc of the last placement)."""
    p = self.robot.data.root_link_pos_w[:, :2]
    c0, s0 = torch.cos(self.path_yaw0), torch.sin(self.path_yaw0)
    d = p - self.path_p0
    line = (-s0 * d[:, 0] + c0 * d[:, 1]).abs()
    k = self.path_kappa
    straight = k.abs() < KAPPA_STRAIGHT
    r = 1.0 / torch.where(straight, torch.ones_like(k), k)  # signed radius
    centre = self.path_p0 + r.unsqueeze(1) * torch.stack([-s0, c0], dim=1)
    arc = ((p - centre).norm(dim=1) - r.abs()).abs()
    return torch.where(straight, line, arc)

  def off_path(self) -> torch.Tensor:
    return self.placed & self.locked & (self.path_offset() > PATH_HALF_WIDTH)

  def run_dir(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """[k] yaw of the running direction (velocity EMA; the heading when slow)."""
    v = self.vel_ema if env_ids is None else self.vel_ema[env_ids]
    q = self.robot.data.root_link_quat_w if env_ids is None else self.robot.data.root_link_quat_w[env_ids]
    moving = v.norm(dim=1) > RUN_DIR_MIN_SPEED
    return torch.where(moving, torch.atan2(v[:, 1], v[:, 0]), _heading(q))

  def events(self) -> torch.Tensor:
    """[B] over: this step the base crossed the wall's far face inside the path."""
    step = int(self._env.common_step_counter)
    if step != self._events_step:
      self._events_step = step
      x = self.past_far_face()
      crossed = self.placed & (self.prev_x < 0.0) & (x >= 0.0)
      self.hit_events()  # this step's touches first: a touched wall is not cleared
      self._over = crossed & (self.rel()[1].abs() <= PATH_HALF_WIDTH) & ~self.wall_hit
    return self._over

  def takeoff_dist(self) -> torch.Tensor:
    """[B] centre of the take-off zone, base to the near face (m)."""
    gait: GaitCommand = self._env.command_manager.get_term(self.cfg.gait_command)
    v = gait.speed.abs()
    return v * torch.sqrt(2.0 * (self.wall_h + TAKEOFF_MARGIN) / GRAVITY) + TAKEOFF_OFFSET

  def target_tilt(self) -> torch.Tensor:
    """[B] jump tilt magnitude (rad): the take-off flight-path angle
    atan(sqrt(2 g (h + TAKEOFF_MARGIN)) / v_cmd)."""
    gait: GaitCommand = self._env.command_manager.get_term(self.cfg.gait_command)
    vz = torch.sqrt(2.0 * GRAVITY * (self.wall_h + TAKEOFF_MARGIN))
    return torch.atan2(vz, gait.speed.abs().clamp(min=0.1))

  def wall_tracked(self, env_ids: torch.Tensor, err_abs: float = 0.1, err_rel: float = 0.1,
                   err_yaw: float = 0.2, err_yaw_rel: float = 0.2) -> torch.Tensor:
    """Speed and yaw rate tracked since the current wall was placed: |mean(v_x - v_cmd)|
    <= max(err_abs, err_rel * mean|v_cmd|), |mean(w_z - w_cmd)| <= max(err_yaw,
    err_yaw_rel * mean|w_cmd|) (the episode success test of SpeedSGS, per wall)."""
    sgs = getattr(self._env, "sgs", None)
    if isinstance(sgs, JumpSGS):
      err_abs, err_rel, err_yaw, err_yaw_rel = sgs.err_abs, sgs.err_rel, sgs.err_yaw, sgs.err_yaw_rel
    n = self.w_steps[env_ids].clamp(min=1.0)
    ex, ey = self.w_err_x[env_ids] / n, self.w_err_yaw[env_ids] / n
    tol = (err_rel * self.w_cmd[env_ids] / n).clamp(min=err_abs)
    tol_yaw = (err_yaw_rel * self.w_cmd_yaw[env_ids] / n).clamp(min=err_yaw)
    return (ex.abs() <= tol) & (ey.abs() <= tol_yaw)

  def landing(self) -> torch.Tensor:
    return self.jump | (self.landing_t > 0.0)

  def lava_zone(self) -> torch.Tensor:
    """[B] the base is between the take-off point (d* before the near face) and
    JUMP_END_DIST past the far face: the stretch a jump crosses in the air."""
    x = self.past_far_face()
    near = -x - self.wall_t
    return self.placed & self.locked & (near <= self.takeoff_dist()) & (x <= JUMP_END_DIST)

  def _flight_centre(self, gait: GaitCommand, ids: torch.Tensor, samples: int = 100) -> torch.Tensor:
    """[k] cycle fraction (0-1) of the centre of the clock's flight window (every leg in
    swing; the gallop has one per stride): circular mean of the flight phases."""
    grid = (torch.arange(samples, device=self.device) + 0.5) / samples  # [G]
    phase = (grid.view(1, -1, 1) + gait.offsets.unsqueeze(1)) % 1.0  # [1, G, feet]
    flight = ~(phase < gait.duty[ids].unsqueeze(1)).any(dim=2)  # [k, G]
    ang = 2.0 * math.pi * grid
    s = (flight.float() * torch.sin(ang)).sum(dim=1)
    c = (flight.float() * torch.cos(ang)).sum(dim=1)
    return (torch.atan2(s, c) / (2.0 * math.pi)) % 1.0

  def _phase_lock(self, gait: GaitCommand, near: torch.Tensor) -> None:
    """Set gait.stride_freq for the next step (see the module docstring)."""
    f_nom = gait.frequency_of(gait.speed)
    dist = near - self.takeoff_dist()
    active = self.placed & ~self.jump & (dist > 0.0) & gait.is_moving()
    # Lock released (take-off point reached, or the jump phase opened just before it): log
    # the clock's phase error to its flight centre, projected to the take-off point.
    arrived = (self.lock_on & ~active & ~torch.isnan(self.lock_target)).nonzero().flatten()
    if len(arrived):
      speed = self.vel_ema[arrived].norm(dim=1).clamp(min=RUN_DIR_MIN_SPEED)
      proj = gait.gait_cycles[arrived] + gait.stride_freq[arrived] * dist[arrived].clamp(min=0.0) / speed
      err = (self._flight_centre(gait, arrived) - proj) % 1.0
      self.metrics["takeoff_phase_err"][arrived] = torch.minimum(err, 1.0 - err)
    self.lock_on = active
    f = f_nom.clone()
    ids = active.nonzero().flatten()
    if len(ids):
      c = gait.gait_cycles[ids]
      fn = f_nom[ids]
      lo = (fn * (1.0 - PHASE_LOCK_BAND)).clamp(min=gait.cfg.f_min)
      hi = (fn * (1.0 + PHASE_LOCK_BAND)).clamp(max=gait.cfg.f_max)
      lo = torch.minimum(lo, fn)
      hi = torch.maximum(hi, fn)
      speed = self.vel_ema[ids].norm(dim=1).clamp(min=RUN_DIR_MIN_SPEED)
      t = (dist[ids] / speed).clamp(min=self._env.step_dt)
      target = self.lock_target[ids]
      f_keep = (target - c) / t
      bad = torch.isnan(target) | (target <= c) | (f_keep < lo) | (f_keep > hi)
      replan = torch.isnan(target) | (bad & (t >= PHASE_LOCK_REPLAN_T))
      if replan.any():
        delta = (self._flight_centre(gait, ids) - c) % 1.0
        n0 = torch.floor(fn * t - delta).clamp(min=0.0)
        fa, fb = (n0 + delta) / t, (n0 + 1.0 + delta) / t
        # Distance outside [lo, hi] (0 when feasible), then closeness to f(v_cmd).
        out_a = (lo - fa).clamp(min=0.0) + (fa - hi).clamp(min=0.0)
        out_b = (lo - fb).clamp(min=0.0) + (fb - hi).clamp(min=0.0)
        pick_b = (out_b < out_a) | ((out_b == out_a) & ((fb - fn).abs() < (fa - fn).abs()))
        new_target = c + torch.where(pick_b, n0 + 1.0, n0) + delta
        target = torch.where(replan, new_target, target)
        self.lock_target[ids] = target
      f_new = ((target - c) / t).clamp(lo, hi)
      # The last PHASE_LOCK_HOLD_T: keep the frequency (a residual over a vanishing t would
      # swing it to the band's edge for a ~0.01-cycle correction).
      f[ids] = torch.where(t < PHASE_LOCK_HOLD_T, gait.stride_freq[ids], f_new)
    done = ~active
    self.lock_target[done] = math.nan
    gait.stride_freq = f

  # ---------------------------------------------------------------- CommandTerm
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if not (self.command_counter[env_ids] == 0).all():
      return  # resampling_time is huge: only episode starts land here
    self.placed[env_ids] = False
    self.locked[env_ids] = False
    self.vel_ema[env_ids] = 0.0
    self.kappa_ema[env_ids] = 0.0
    self.prev_x[env_ids] = -math.inf
    self.jump[env_ids] = False
    self.landing_t[env_ids] = 0.0
    self.cleared[env_ids] = 0.0
    self.wall_hit[env_ids] = False
    self.hits[env_ids] = 0.0
    self.wall_h[env_ids] = 0.0
    self.wall_t[env_ids] = 0.0
    self.lock_target[env_ids] = math.nan
    self.lock_on[env_ids] = False
    self.wall.write_mocap_pose_to_sim(self._buried.repeat(len(env_ids), 1), env_ids)

  def _gap(self, env_ids: torch.Tensor) -> torch.Tensor:
    gait: GaitCommand = self._env.command_manager.get_term(self.cfg.gait_command)
    v = gait.speed[env_ids].abs().clamp(min=1e-3)
    lo, hi = self.cfg.wall_gap
    return (lo + (hi - lo) * torch.rand(len(env_ids), device=self.device)) * v / self.cfg.gap_ref_speed

  def _place(self, env_ids: torch.Tensor) -> None:
    """A new wall for env_ids, one gap ahead along the running direction (the robot is
    NEXT_WALL_AFTER past the last one, or at the start)."""
    d = self._gap(env_ids)
    h, t = self._draw_dims(env_ids)
    self._set_thickness(env_ids, t)
    self.wall_h[env_ids], self.wall_t[env_ids] = h, t
    self.placed[env_ids] = True
    self.locked[env_ids] = False
    self.jump[env_ids] = False
    self.wall_hit[env_ids] = False
    self.lock_target[env_ids] = math.nan  # a new wall: a new plan
    for buf in (self.w_err_x, self.w_err_yaw, self.w_cmd, self.w_cmd_yaw, self.w_steps):
      buf[env_ids] = 0.0
    self.s_rem[env_ids] = d
    self._follow(env_ids)
    self.prev_x[env_ids] = self.past_far_face()[env_ids]

  def _follow(self, env_ids: torch.Tensor) -> None:
    """Place the wall of env_ids on the current path (arc through the base along
    run_dir with curvature kappa_ema), its mid plane s_rem ahead, perpendicular to the
    path there. The arc becomes the path."""
    k = len(env_ids)
    yaw0 = self.run_dir(env_ids)
    p0 = self.robot.data.root_link_pos_w[env_ids, :2]
    kap = self.kappa_ema[env_ids]
    s = self.s_rem[env_ids]
    straight = kap.abs() < KAPPA_STRAIGHT
    ks = torch.where(straight, torch.ones_like(kap), kap)
    yaw = yaw0 + torch.where(straight, 0.0, kap * s)
    arc = torch.stack([(torch.sin(yaw) - torch.sin(yaw0)) / ks, (torch.cos(yaw0) - torch.cos(yaw)) / ks], dim=1)
    line = torch.stack([torch.cos(yaw0) * s, torch.sin(yaw0) * s], dim=1)
    xy = p0 + torch.where(straight.unsqueeze(1), line, arc)
    self.path_p0[env_ids], self.path_yaw0[env_ids], self.path_kappa[env_ids] = p0, yaw0, kap
    pose = torch.zeros(k, 7, device=self.device)
    pose[:, :2] = xy
    pose[:, 2] = self.wall_h[env_ids] - WALL_MAX_HEIGHT / 2
    pose[:, 3] = torch.cos(yaw / 2)
    pose[:, 6] = torch.sin(yaw / 2)
    self.wall.write_mocap_pose_to_sim(pose, env_ids)
    self.wall_xy[env_ids], self.wall_yaw[env_ids] = xy, yaw

  def _set_thickness(self, env_ids: torch.Tensor, t: torch.Tensor) -> None:
    """The wall geom's x half-size per env, and its broadphase bounds."""
    m = self._env.sim.model
    g = self.wall_gid
    size = m.geom_size[env_ids, g].clone()
    size[:, 0] = t.clamp(min=WALL_MIN_GEOM) / 2
    m.geom_size[env_ids, g] = size
    m.geom_rbound[env_ids, g] = size.norm(dim=1)
    aabb = m.geom_aabb[env_ids, g].clone()  # [k, 2, 3]: centre, half-size
    aabb[:, 1] = size
    m.geom_aabb[env_ids, g] = aabb

  def _draw_dims(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sgs = getattr(self._env, "sgs", None)
    if isinstance(sgs, JumpSGS):
      return sgs.wall_dims(env_ids)
    k = len(env_ids)
    (hl, hh), (tl, th) = self.cfg.play_height_range, self.cfg.play_thickness_range
    h = hl + (hh - hl) * torch.rand(k, device=self.device)
    t = tl + (th - tl) * torch.rand(k, device=self.device)
    return h, cap_thickness(h, t)

  def _update_command(self) -> None:
    dt = self._env.step_dt
    alpha = min(dt / RUN_DIR_TAU, 1.0)
    v_w = self.robot.data.root_link_lin_vel_w[:, :2]
    self.vel_ema += alpha * (v_w - self.vel_ema)
    kap = self.robot.data.root_link_ang_vel_w[:, 2] / self.vel_ema.norm(dim=1).clamp(min=RUN_DIR_MIN_SPEED)
    self.kappa_ema += alpha * (kap.clamp(-KAPPA_MAX, KAPPA_MAX) - self.kappa_ema)
    self.s_rem -= v_w.norm(dim=1) * dt
    # First wall of an episode: now that the reset has moved the robot.
    was_placed = self.placed.clone()
    new = (~self.placed).nonzero().flatten()
    if len(new):
      self._place(new)
    # Walls out of the scan's reach follow the current path; then lock (wall and path).
    follow = (self.placed & ~self.locked).nonzero().flatten()
    if len(follow):
      self._follow(follow)
      self.prev_x[follow] = self.past_far_face()[follow]
    self.locked |= self.placed & (self.s_rem - self.wall_t / 2 <= LOCK_DIST)
    x = self.past_far_face()
    # Tracking since the wall was placed.
    gait: GaitCommand = self._env.command_manager.get_term(self.cfg.gait_command)
    cmd = gait.vel_command_b
    on = self.placed.float()
    self.w_err_x += on * (self.robot.data.root_link_lin_vel_b[:, 0] - cmd[:, 0])
    self.w_err_yaw += on * (self.robot.data.root_link_ang_vel_b[:, 2] - cmd[:, 2])
    self.w_cmd += on * cmd[:, 0].abs()
    self.w_cmd_yaw += on * cmd[:, 2].abs()
    self.w_steps += on
    # Jump phase.
    near = -x - self.wall_t  # base to the near face
    in_zone = self.placed & self.locked & ((near - self.takeoff_dist()).abs() <= TAKEOFF_HALF)
    clock_flight = ~(gait.leg_phase() < gait.duty).any(dim=1)
    seen = in_zone & clock_flight
    ended = self.jump & (x > JUMP_END_DIST)
    self.landing_t = torch.where(ended, torch.full_like(self.landing_t, LANDING_WINDOW),
                                 (self.landing_t - dt).clamp(min=0.0))
    self.jump = (self.jump | seen) & ~ended
    # Bookkeeping for the crossing events, then the next wall.
    self.hit_events()
    crossed_any = self.placed & (self.prev_x < 0.0) & (x >= 0.0) & was_placed
    over = self.events() & was_placed  # a crossing on a reset step belongs to the old episode
    self.cleared += over.float()
    sgs = getattr(self._env, "sgs", None)
    if isinstance(sgs, JumpSGS) and over.any():
      ids = over.nonzero().flatten()
      sgs.record_walls(ids, self.wall_tracked(ids))
    failed = crossed_any & self.wall_hit  # crossed after a touch: that wall failed
    if isinstance(sgs, JumpSGS) and failed.any():
      ids = failed.nonzero().flatten()
      sgs.record_walls(ids, torch.zeros(len(ids), dtype=torch.bool, device=self.device))
    self.metrics["highest_cleared"] = torch.maximum(self.metrics["highest_cleared"], self.wall_h * over)
    self.metrics["thickest_cleared"] = torch.maximum(self.metrics["thickest_cleared"], self.wall_t * over)
    self.prev_x = x
    passed = (self.placed & (x > NEXT_WALL_AFTER) & ~self.jump).nonzero().flatten()
    if len(passed):
      self._place(passed)
    gait.flight_hold = self.jump
    self._phase_lock(gait, -self.past_far_face() - self.wall_t)

  def _update_metrics(self) -> None:
    self.metrics["walls_cleared"] = self.cleared.clone()
    self.metrics["walls_hit"] = self.hits.clone()
    self.metrics["jump_phase"] += self.jump.float() * self._env.step_dt
    self.metrics["path_offset"] = torch.maximum(self.metrics["path_offset"], self.path_offset() * self.locked)
    self.metrics["path_radius"] = 1.0 / self.kappa_ema.abs().clamp(min=1e-3)

  def _debug_vis_impl(self, visualizer) -> None:
    pass


@dataclass(kw_only=True)
class WallCourseCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (1e9, 1e9)
  entity_name: str = "robot"
  wall_name: str = WALL_ENTITY
  scan_sensor: str = SCAN_SENSOR
  gait_command: str = "gait"
  wall_contact_sensor: str = WALL_CONTACT_SENSOR
  wall_gap: tuple[float, float] = WALL_GAP
  gap_ref_speed: float = GAP_REF_SPEED
  play_height_range: tuple[float, float] = WALL_HEIGHT_RANGE  # no SGS (play)
  play_thickness_range: tuple[float, float] = WALL_THICKNESS_RANGE

  def build(self, env: ManagerBasedRlEnv) -> WallCourse:
    return WallCourse(self, env)


def _course(env: ManagerBasedRlEnv, name: str = OBSTACLE) -> WallCourse:
  return env.command_manager.get_term(name)


# ---------------------------------------------------------------------- observations
def reserved_input(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[B, 1] zeros: a spare actor input, no function yet."""
  return torch.zeros(env.num_envs, 1, device=env.device)


def wall_state(env: ManagerBasedRlEnv, command_name: str = OBSTACLE) -> torch.Tensor:
  """Critic only: (distance to the near face, wall height, wall thickness, jump phase)."""
  return _course(env, command_name).command


# ---------------------------------------------------------------------- terminations
def wall_contact(env: ManagerBasedRlEnv, sensor_name: str = WALL_CONTACT_SENSOR) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  return (sensor.data.found > 0).any(dim=1)


def off_path(env: ManagerBasedRlEnv, command_name: str = OBSTACLE) -> torch.Tensor:
  """The base more than PATH_HALF_WIDTH from the path's centre line."""
  return _course(env, command_name).off_path()


# ---------------------------------------------------------------------- rewards
def outside_jump(env: ManagerBasedRlEnv, term, command_name_obstacle: str = OBSTACLE, **params) -> torch.Tensor:
  """`term(env, **params)`, zero during the jump phase (the flight terms: the jump's
  flight is not timed by the clock)."""
  return term(env, **params) * (~_course(env, command_name_obstacle).jump).float()


def scaled_in_jump(env: ManagerBasedRlEnv, term, scale: float, command_name_obstacle: str = OBSTACLE,
                   **params) -> torch.Tensor:
  """`term(env, **params)` times `scale` during the jump phase (1 outside it)."""
  jump = _course(env, command_name_obstacle).jump
  return term(env, **params) * torch.where(jump, scale, 1.0)


def jump_hip_roll(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg,
                  command_name_obstacle: str = OBSTACLE) -> torch.Tensor:
  """Jump phase only: sum over `asset_cfg`'s joints (the hip ab/ad <leg>_1, default 0) of
  their squared deviation from the default pose, so the legs tuck instead of rolling out."""
  robot: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  dev = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
  return dev.square().sum(dim=1) * _course(env, command_name_obstacle).jump.float()


def track_linear_velocity_jump(
  env: ManagerBasedRlEnv, std: float, command_name: str, z_weight: float = 2.0, std_rel: float = 0.0,
  command_name_obstacle: str = OBSTACLE,
) -> torch.Tensor:
  """mdp.track_linear_velocity with the vertical-velocity term off during the jump phase."""
  robot: Entity = env.scene["robot"]
  cmd = env.command_manager.get_command(command_name)
  v = robot.data.root_link_lin_vel_b
  zw = torch.where(_course(env, command_name_obstacle).jump, 0.0, z_weight)
  err = (cmd[:, :2] - v[:, :2]).square().sum(dim=1) + zw * v[:, 2].square()
  s = torch.clamp(std_rel * torch.norm(cmd[:, :2], dim=1), min=std)
  return torch.exp(-err / s.square())


def _nose_up(robot: Entity) -> torch.Tensor:
  return -torch.asin(robot.data.projected_gravity_b[:, 0].clamp(-1.0, 1.0))  # + = nose up


def jump_tilt(env: ManagerBasedRlEnv, std: float = 0.1, command_name: str = OBSTACLE) -> torch.Tensor:
  """Jump phase only: exp(-(pitch - target)^2 / std^2), pitch nose-up in rad. Rising
  (v_z >= 0) the target is +theta* (nose up), falling -theta* (nose down), theta* =
  WallCourse.target_tilt (the take-off flight-path angle for the wall's height)."""
  course = _course(env, command_name)
  robot: Entity = env.scene["robot"]
  vz = robot.data.root_link_lin_vel_w[:, 2]
  target = torch.where(vz >= 0.0, 1.0, -1.0) * course.target_tilt()
  return torch.exp(-(_nose_up(robot) - target).square() / std**2) * course.jump.float()


class jump_limbs:
  """Jump phase only, in [-1, 1]: tanh(difference / std) of the knee opening angles
  (straight = pi, folded smaller; mean of the two fore vs the two hind knees). Rising
  (v_z >= 0): + when the fore knees are more folded than the hind (fore tucked, hind
  pushing), - when less. Falling: flipped (hind tucked, fore reaching for the landing)."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    from centaur_rl.assets.robots.centaur.centaur_constants import KNEE_FLEX_SIGN

    robot: Entity = env.scene["robot"]
    fore, hind = ("FL", "FR"), ("RL", "RR")
    self.fore_ids, _ = robot.find_joints([f"{leg}_3" for leg in fore], preserve_order=True)
    self.hind_ids, _ = robot.find_joints([f"{leg}_3" for leg in hind], preserve_order=True)
    self.fore_sign = torch.tensor([KNEE_FLEX_SIGN[leg] for leg in fore], device=env.device)
    self.hind_sign = torch.tensor([KNEE_FLEX_SIGN[leg] for leg in hind], device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, std: float = 0.3, command_name: str = OBSTACLE) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    q = robot.data.joint_pos
    fore_open = math.pi - (q[:, self.fore_ids] * self.fore_sign).mean(dim=1)
    hind_open = math.pi - (q[:, self.hind_ids] * self.hind_sign).mean(dim=1)
    rising = robot.data.root_link_lin_vel_w[:, 2] >= 0.0
    diff = torch.where(rising, hind_open - fore_open, fore_open - hind_open)
    return torch.tanh(diff / std) * _course(env, command_name).jump.float()


def wall_hit(env: ManagerBasedRlEnv, command_name: str = OBSTACLE) -> torch.Tensor:
  """1 on the step a foot first touches the current wall (sparse, once per wall)."""
  return _course(env, command_name).hit_events().float()


def jump_takeoff(env: ManagerBasedRlEnv, command_name: str = OBSTACLE) -> torch.Tensor:
  """Jump phase while rising (v_z > 0): clamp(v_z / v_z*, 0, 1), a linear ramp to v_z* =
  sqrt(2 g (h + TAKEOFF_MARGIN)), the take-off vertical speed that clears the wall by
  TAKEOFF_MARGIN (1.6 m/s for 7 cm, 2.2 m/s for 20 cm): partial credit for any upward
  push (an exp kernel around v_z* paid ~0 at a gallop's 0.2-0.4 m/s, jump_v8)."""
  course = _course(env, command_name)
  robot: Entity = env.scene["robot"]
  vz = robot.data.root_link_lin_vel_w[:, 2]
  target = torch.sqrt(2.0 * GRAVITY * (course.wall_h + TAKEOFF_MARGIN))
  rising = course.jump & (vz > 0.0)
  return (vz / target).clamp(0.0, 1.0) * rising.float()


def jump_lava(env: ManagerBasedRlEnv, sensor_name: str, command_name: str = OBSTACLE) -> torch.Tensor:
  """Negative weight ("the floor is lava"): the number of feet touching the ground while
  the base is in WallCourse.lava_zone (take-off point d* before the near face to
  JUMP_END_DIST past the far face, ~3 m at 8 m/s for 30 cm: too long to step over)."""
  sensor: ContactSensor = env.scene[sensor_name]
  feet = (sensor.data.found > 0).float().sum(dim=1)
  return feet * _course(env, command_name).lava_zone().float()


def wall_cleared(env: ManagerBasedRlEnv, command_name: str = OBSTACLE) -> torch.Tensor:
  """1 on the step the base crosses the wall's far face inside the path, the wall
  untouched (sparse)."""
  return _course(env, command_name).events().float()


class landing_impact:
  """Negative weight: during the jump phase and LANDING_WINDOW after it, the peak vertical
  ground force on each foot over the step's substeps above `bw_factor` x body weight,
  in body weights, summed over the feet."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    _, self.weight = _robot_weight(env)

  def __call__(self, env: ManagerBasedRlEnv, sensor_name: str, bw_factor: float = 3.0,
               command_name: str = OBSTACLE) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    f, _ = _grf_substeps(env, sensor)  # [B, feet, H, 3]
    peak = f[..., 2].max(dim=2).values  # [B, feet]
    excess = ((peak - bw_factor * self.weight) / self.weight).clamp(min=0.0).sum(dim=1)
    return excess * _course(env, command_name).landing().float()


# ---------------------------------------------------------------------- SGS
AXES = ("speed", "height", "thickness", "turn")  # turn: commanded curvature |1 / r|, 1/m


class JumpSGS:
  """Continuous success-guided curriculum over (speed, wall height, wall thickness, turn
  curvature): no bins, each axis has a frontier value F_a that moves up by `steps[a]`
  once mastered.

  Episode draw. With prob `frontier_prob` a frontier episode: one axis a, uniform over
  the axes not yet finished, is pushed past its frontier, at F_a + U(0, step_a) (capped
  at the axis max); the other axes are drawn as in replay. Otherwise a replay episode:
  every axis uniform over [floor_a, F_a] (floor: the `floor` param, default the range's
  min; the height's is above what the scan can see, so no replay wall is a flat strip). Speed and turn are drawn once per episode (the
  speed again when the command resamples it mid-episode, same rule; the turn's direction
  is random, GaitCommand); height and thickness per wall.
  Thickness x height <= WALL_AREA_CAP: when the frontier axis is thickness, height is
  capped to WALL_AREA_CAP / t, otherwise thickness is capped to WALL_AREA_CAP / h.
  v^2 x kappa <= `turn_max_lat_accel`: when the frontier axis is turn, the speed is
  capped (never below the speed range's min: the turn range's max is a_lat / v_min^2),
  otherwise the curvature is; mid-episode speeds are capped to the episode's curvature.

  Outcomes are per wall, not per episode (an episode meets ~4 walls; per episode, 80%
  success would need ~95% per wall). A wall succeeds when the base clears it with the
  speed and yaw rate tracked since it was placed (WallCourse.wall_tracked: |mean(v_x -
  v_cmd)| <= max(err_abs, err_rel * mean|v_cmd|), |mean(w_z - w_cmd)| <= max(err_yaw,
  err_yaw_rel * mean|w_cmd|)); it fails when the episode ends in a failure termination
  (wall contact, off the path, a fall) while it is pending. A pending wall at time-out is
  no outcome. Each wall of a frontier episode goes into its axis's ring of the last
  `history` outcomes; F_a moves up one step when that ring holds >= `min_outcomes`
  outcomes at >= `advance_threshold` success (the ring is then cleared). An axis at its
  max whose ring passes the test is finished."""

  axis = "jump"  # GaitCommand: resample mid-episode speeds through resample_speed

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self._env = env
    self.device = dev = env.device
    self.command_name: str = p["command_name"]
    self.obstacle_name: str = p.get("obstacle_name", OBSTACLE)
    n = env.num_envs
    ranges = [p[f"{a}_range"] for a in AXES]
    self.lo = torch.tensor([r[0] for r in ranges], device=dev, dtype=torch.float32)
    self.hi = torch.tensor([r[1] for r in ranges], device=dev, dtype=torch.float32)
    self.a_lat = float(p["turn_max_lat_accel"])
    A = len(AXES)
    self.steps = torch.tensor(p["steps"], device=dev, dtype=torch.float32)
    start = torch.tensor(p["start"], device=dev, dtype=torch.float32)
    self.F = torch.minimum(torch.maximum(start, self.lo), self.hi)  # frontiers
    floor = torch.tensor(p.get("floor", self.lo.tolist()), device=dev, dtype=torch.float32)
    self.floor = torch.minimum(torch.maximum(floor, self.lo), self.F)  # replay lower bound
    self.done = torch.zeros(A, dtype=torch.bool, device=dev)
    self.frontier_prob = float(p.get("frontier_prob", 0.5))
    self.history = int(p.get("history", 100))
    self.min_outcomes = int(p.get("min_outcomes", 50))
    self.advance_threshold = float(p.get("advance_threshold", 0.8))
    self.start_steps = int(p.get("start_steps", 0))  # frontiers hold until this many env steps
    self.err_abs = p.get("err_abs", 0.1)
    self.err_rel = p.get("err_rel", 0.1)
    self.err_yaw = p.get("err_yaw", 0.2)
    self.err_yaw_rel = p.get("err_yaw_rel", 0.2)
    self._n_walls = 0  # outcomes since the last __call__ (logging)
    self._n_ok = 0
    self.hist = torch.zeros(A, self.history, dtype=torch.bool, device=dev)
    self.hist_ptr = torch.zeros(A, dtype=torch.long, device=dev)
    self.hist_count = torch.zeros(A, dtype=torch.long, device=dev)
    self.env_axis = torch.full((n,), -1, dtype=torch.long, device=dev)  # -1 replay
    self.env_speed = torch.zeros(n, device=dev)
    self.env_kappa = torch.zeros(n, device=dev)
    self.assigned = torch.zeros(n, dtype=torch.bool, device=dev)
    # SpeedSGS-compatible fields (rl/runner.py result file).
    self.frontier, self.num_bins = 0, 1
    env.sgs = self
    print(
      "[JumpSGS] continuous frontiers "
      + ", ".join(f"{a} {float(self.lo[i]):.3f}-{float(self.hi[i]):.3f} (start {float(self.F[i]):.3f}, "
                  f"floor {float(self.floor[i]):.3f}, "
                  f"step {float(self.steps[i]):.3f})" for i, a in enumerate(AXES))
      + f" | t*h <= {WALL_AREA_CAP * 1e4:.0f} cm^2, v^2*kappa <= {self.a_lat:.2f} m/s^2 | frontier_prob {self.frontier_prob} "
      f"advance@{self.advance_threshold} over >= {self.min_outcomes} walls (outcomes per wall)"
    )

  # ---------------------------------------------------------------- queries
  @property
  def v_current(self) -> float:
    return float(self.F[0])

  def speed_of(self, env_ids: torch.Tensor) -> torch.Tensor:
    return self.env_speed[env_ids]

  def radius_of(self, env_ids: torch.Tensor) -> torch.Tensor:
    k = self.env_kappa[env_ids]
    return torch.where(k > 0.0, 1.0 / k.clamp(min=1e-9), math.inf)

  def _speed_cap(self, kappa: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(self.a_lat / kappa.clamp(min=1e-9)).clamp(min=float(self.lo[0]))

  def _draw(self, env_ids: torch.Tensor, a: int) -> torch.Tensor:
    """Values of axis a for env_ids under each env's episode type."""
    k = len(env_ids)
    u = torch.rand(k, device=self.device)
    replay = self.floor[a] + (self.F[a] - self.floor[a]) * u
    push = (self.F[a] + self.steps[a] * u).clamp(max=self.hi[a])
    return torch.where(self.env_axis[env_ids] == a, push, replay)

  def resample_speed(self, env_ids: torch.Tensor) -> torch.Tensor:
    v = torch.minimum(self._draw(env_ids, 0), self._speed_cap(self.env_kappa[env_ids]))
    self.env_speed[env_ids] = v
    return v

  def wall_dims(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(height, thickness) of the next wall of each env."""
    h, t = self._draw(env_ids, 1), self._draw(env_ids, 2)
    thick_front = self.env_axis[env_ids] == 2
    h = torch.where(thick_front, cap_height(h, t), h)
    t = torch.where(thick_front, t, cap_thickness(h, t))
    return h, t

  # ---------------------------------------------------------------- core
  def record_walls(self, env_ids: torch.Tensor, success: torch.Tensor) -> None:
    """One outcome per wall of env_ids (frontier episodes only)."""
    axis = self.env_axis[env_ids]
    keep = self.assigned[env_ids]
    self._n_walls += int(keep.sum())
    self._n_ok += int((success & keep).sum())
    for a in range(len(AXES)):
      outcomes = success[keep & (axis == a)]
      k = outcomes.numel()
      if k == 0:
        continue
      pos = (self.hist_ptr[a] + torch.arange(k, device=self.device)) % self.history
      self.hist[a, pos[-self.history:]] = outcomes[-self.history:]
      self.hist_ptr[a] = (self.hist_ptr[a] + k) % self.history
      self.hist_count[a] = min(int(self.hist_count[a]) + k, self.history)

  def _record(self, env_ids: torch.Tensor) -> None:
    """Episodes ending in a failure: their pending wall failed."""
    tm = self._env.termination_manager
    course = _course(self._env, self.obstacle_name)
    failed = tm.terminated[env_ids] & course.placed[env_ids]
    if failed.any():
      ids = env_ids[failed]
      self.record_walls(ids, torch.zeros(len(ids), dtype=torch.bool, device=self.device))

  def success_rates(self) -> torch.Tensor:
    return self.hist.sum(-1).float() / self.hist_count.clamp(min=1).float()

  def _update_frontiers(self) -> None:
    if int(self._env.common_step_counter) < self.start_steps:
      return
    mastered = (self.hist_count >= self.min_outcomes) & (self.success_rates() >= self.advance_threshold) & ~self.done
    if not mastered.any():
      return
    at_max = self.F >= self.hi - 1e-6
    self.done |= mastered & at_max
    move = mastered & ~at_max
    self.F = torch.where(move, (self.F + self.steps).clamp(max=self.hi), self.F)
    self.hist[mastered] = False
    self.hist_ptr[mastered] = 0
    self.hist_count[mastered] = 0

  def __call__(self, env: ManagerBasedRlEnv, env_ids, **_params) -> dict[str, torch.Tensor]:
    if isinstance(env_ids, slice):
      env_ids = torch.arange(env.num_envs, device=self.device)[env_ids]
    self._record(env_ids)
    self._update_frontiers()

    k = len(env_ids)
    open_axes = (~self.done).float()
    axis = torch.full((k,), -1, dtype=torch.long, device=self.device)
    if open_axes.sum() > 0:
      front = torch.rand(k, device=self.device) < self.frontier_prob
      pick = torch.multinomial(open_axes.expand(k, len(AXES)), 1).squeeze(1)
      axis = torch.where(front, pick, axis)
    self.env_axis[env_ids] = axis
    v, kap = self._draw(env_ids, 0), self._draw(env_ids, 3)
    turn_front = axis == 3
    v = torch.where(turn_front, torch.minimum(v, self._speed_cap(kap)), v)
    kap = torch.where(turn_front, kap, torch.minimum(kap, self.a_lat / v.square()))
    self.env_speed[env_ids], self.env_kappa[env_ids] = v, kap
    self.assigned[env_ids] = True

    sr = self.success_rates()
    out = {
      "wall_success": torch.tensor(self._n_ok / max(self._n_walls, 1)),
      "sampled_speed": self.env_speed[env_ids].mean(),
      "frontier_share": (axis >= 0).float().mean(),
      "sampled_radius": self.radius_of(env_ids).clamp(max=1e4).median(),
    }
    self._n_walls = self._n_ok = 0
    for i, a in enumerate(AXES):
      out[f"frontier_{a}"] = self.F[i]
      out[f"frontier_success_{a}"] = sr[i]
      out[f"finished_{a}"] = self.done[i].float()
    return out

  def state_dict(self) -> dict:
    return {
      "axis": "jump",
      "frontier": self.frontier,
      "frontiers": dict(zip(AXES, self.F.tolist())),
      "done": self.done.cpu(),
      "hist": self.hist.cpu(),
      "hist_ptr": self.hist_ptr.cpu(),
      "hist_count": self.hist_count.cpu(),
    }

  def reset(self, env_ids=None) -> None:
    pass
