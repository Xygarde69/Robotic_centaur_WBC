"""Drive the gait policies with a DualSense: the centaur (active upper body) from a stand
all the way to the gallop, or the legs-only robot's four gaits.

    python Multiplay.py                        # centaur, bundled policies (policies/centaur/)
    python Multiplay.py --run kgf_2            # centaur policies of a pipeline run in logs/
    python Multiplay.py --gallop <model_N.pt>  # override one gait
    python Multiplay.py --legs-only            # legs-only robot (policies/multigait/)
    python Multiplay.py --legs-only --run gaits_v4

Controls (DualSense, Linux joystick API):
  R2 (hold)   speed up    (rate scales with how far the trigger is pressed)
  L2 (hold)   slow down
  Triangle    next gait up    (stand -> walk -> trot -> canter -> gallop)
  Circle      next gait down
  L1 / R1     turn left / right (the turn tightens while held, straightens on release)

How it works:
  * One simulation for every gait, at the gallop's 100 Hz control rate (physics 5 ms,
    2 substeps per step). The stand, walk, trot and canter policies were trained at 50 Hz:
    they are queried every second step and their action is held for both, which is
    exactly what they saw in training (decimation 4).
  * The gait command (clock, stride frequency, duty, gait one-hot, speed range, turn
    limits) is switched live to the selected gait; the stride phase carries on.
  * The commanded speed stays inside the selected gait's trained range. Switching gait
    clamps it into the new gait's range (a step change, as refine trained with its
    mid-episode speed resamples). Switch inside the overlaps for a smooth change:
    walk/trot 1.20-1.30, trot/canter 2.24-2.80, canter/gallop 4.47-6.00 m/s.
  * Centaur: the stand holds still (speed 0). Triangle from the stand starts the walk at
    its lowest speed (0.15 m/s) with the startup hold it trained with (feet held down
    until each one's first lift-off). Circle from the walk stops into the stand; do it at
    0.15 m/s. The arms keep moving to random IK poses throughout (the arm_pose command):
    the policies only see their load, through the waist and the IMUs.
  * Turns are arcs: curvature = stick * min(1 / r_min, 0.4 g / v^2) for the gait,
    yaw rate = v * curvature, as in training.
  * Terminations use the loosest limits of the lineup (the gallop's tilt and height),
    so a gait is not cut off by a slower gait's limit.
  * After a fall the robot respawns at rest in the first gait (stand, or walk legs-only).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from typing import Callable  # noqa: E402

import torch  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

import centaur_rl.tasks  # noqa: E402, F401
from centaur_rl.tasks.Multi_Policy.env_cfg import PUSH_PHASE  # noqa: E402
from centaur_rl.tasks.Multi_Policy.gaits import CENTAUR_GAITS, GAITS, SIM_DT, STAND, GaitSpec  # noqa: E402
from centaur_rl.tasks.Multi_Policy.pipeline import (  # noqa: E402
  EXPERIMENT_ROOT,
  UB_EXPERIMENT_ROOT,
  stage_task_id,
  ub_stage_task_id,
)
from centaur_rl.tasks.Multi_Policy.tools import dualsense as ds  # noqa: E402

CONTROL_DECIMATION = 2  # 100 Hz, the gallop's rate (the fastest gait)


# ---------------------------------------------------------------------- lineups
@dataclass(frozen=True)
class Lineup:
  """Which robot and policies Multiplay drives."""

  name: str
  gaits: tuple[GaitSpec, ...]  # slowest first; the first is where it starts / respawns
  task_of: Callable[[GaitSpec], str]  # task id of each gait's deployed policy
  stages_of: Callable[[GaitSpec], tuple[str, ...]]  # its stage dirs in a run, preferred first
  bundled: Path  # <gait>.pt, committed with the repo
  log_root: str  # scripts/logs/rsl_rl/<log_root>/<run>/
  env_task: str  # task whose play env config the one shared simulation is built from


def _ub_task(g: GaitSpec) -> str:
  return ub_stage_task_id(g, PUSH_PHASE if g is STAND else "refine")


def _ub_stages(g: GaitSpec) -> tuple[str, ...]:
  # The stand's deployed policy is stand-push; a run that skipped it falls back to the refine.
  return ("stand-push", "stand-refine") if g is STAND else (f"{g.name}-refine",)


CENTAUR = Lineup(
  name="centaur",
  gaits=CENTAUR_GAITS,
  task_of=_ub_task,
  stages_of=_ub_stages,
  bundled=REPO_ROOT / "policies" / "centaur",
  log_root=UB_EXPERIMENT_ROOT,
  # The stand's refine (not push) env: no pushes on the torso during play.
  env_task=ub_stage_task_id(STAND, "refine"),
)

LEGS_ONLY = Lineup(
  name="legs-only",
  gaits=GAITS,
  task_of=lambda g: stage_task_id(g, "refine"),
  stages_of=lambda g: (f"{g.name}-refine",),
  bundled=REPO_ROOT / "policies" / "multigait",
  log_root=EXPERIMENT_ROOT,
  env_task=stage_task_id(GAITS[0], "refine"),
)


# ---------------------------------------------------------------------- checkpoints
def latest_checkpoint(stage_dir: Path) -> Path | None:
  runs = sorted(p for p in stage_dir.glob("*/") if p.is_dir())
  for run in reversed(runs):
    ckpts = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if ckpts:
      return ckpts[-1]
  return None


def resolve_checkpoints(lineup: Lineup, run_dir: Path | None, overrides: dict[str, str | None]) -> dict[str, Path]:
  """Per gait: --<gait> override; else, with --run, the run's final checkpoint of the
  gait's deployed stage (pipeline.json) or the newest checkpoint of a stage still
  training; else the lineup's bundled policies."""
  jobs = {}
  if run_dir is not None:
    if not run_dir.is_dir():
      raise SystemExit(f"no run at {run_dir}")
    manifest = run_dir / "pipeline.json"
    jobs = json.loads(manifest.read_text())["jobs"] if manifest.exists() else {}
  out = {}
  for g in lineup.gaits:
    if overrides.get(g.name):
      path = Path(overrides[g.name]).resolve()
    elif run_dir is None:
      path = lineup.bundled / f"{g.name}.pt"
    else:
      path = None
      for stage in lineup.stages_of(g):
        job = jobs.get(stage, {})
        final = (job.get("result") or {}).get("final_checkpoint") if job.get("status") == "done" else None
        path = Path(final) if final else latest_checkpoint(run_dir / stage)
        if path is not None:
          break
    if path is None or not path.exists():
      where = run_dir or lineup.bundled
      raise SystemExit(f"no {g.name} policy in {where} (pass --{g.name} <model.pt>)")
    out[g.name] = path
  return out


# ---------------------------------------------------------------------- gait switching
def set_gait(cmd, spec: GaitSpec, from_rest: bool = False) -> None:
  """Switch the live GaitCommand to `spec`'s clock, speed range and turn limits.
  from_rest: start the gait like a standing start (clock at 0, feet held down until each
  one's first lift-off), as the walk trained."""
  c = cmd.cfg
  c.gait_name, c.gait_index = spec.name, spec.index
  c.speed_range = spec.sgs_speed_range
  c.offsets, c.duty_factor = spec.clock.offsets, spec.clock.duty_factor
  c.air_time, c.duty_min, c.duty_max = spec.clock.air_time, spec.clock.duty_min, spec.clock.duty_max
  c.stance_sweep, c.f_min, c.f_max = spec.stride.stance_sweep, spec.stride.f_min, spec.stride.f_max
  c.f_slope, c.f_offset = spec.stride.slope, spec.stride.offset
  c.turn_radii, c.turn_max_lat_accel = spec.turn_radii, spec.turn_max_lat_accel
  c.track_footfalls = False  # metric only, built for the first gait's clock
  perm = [list(c.foot_geoms).index(name) for name in cmd.foot_order]
  dev = cmd.device
  cmd.offsets = torch.tensor(c.offsets, device=dev)[perm].view(1, -1)
  if c.air_time is None:
    cmd._air_time = None
  else:
    air = c.air_time if isinstance(c.air_time, tuple) else (c.air_time,) * cmd.num_feet
    cmd._air_time = torch.tensor(air, device=dev)[perm].view(1, -1)
  cmd.gait_onehot.zero_()
  cmd.gait_onehot[:, spec.index] = 1.0
  cmd.from_rest[:] = from_rest
  if from_rest:
    cmd.gait_cycles[:] = 0.0


# ---------------------------------------------------------------------- controller
class Controller:
  """Installed as GaitCommand.joystick: called every control step with (command, dt)."""

  def __init__(self, pad, gaits: tuple[GaitSpec, ...], accel: float, decel: float,
               ramp_time: float = 1.5, release_time: float = 0.5):
    self.pad = pad
    self.gaits = gaits
    self.accel, self.decel = accel, decel
    self.ramp_time, self.release_time = ramp_time, release_time
    self.gait = 0
    self.v = gaits[0].sgs_speed_range[0]
    self.s = 0.0  # turn stick in [-1, 1], + = left
    self.switched = False
    self._since_print = 0.0

  @property
  def spec(self) -> GaitSpec:
    return self.gaits[self.gait]

  @staticmethod
  def _stationary(spec: GaitSpec) -> bool:
    return spec.sgs_speed_range[1] <= 0.0

  def _switch(self, cmd, k: int) -> None:
    k = max(0, min(len(self.gaits) - 1, k))
    if k == self.gait:
      return
    old = self.spec
    self.gait = k
    lo, hi = self.spec.sgs_speed_range
    v0 = self.v
    self.v = min(max(self.v, lo), hi)
    # Leaving the stand = a standing start, the way the walk was trained.
    set_gait(cmd, self.spec, from_rest=self._stationary(old))
    if self._stationary(self.spec):
      self.s = 0.0
    jump = "" if abs(self.v - v0) < 1e-6 else f" (speed {v0:.2f} -> {self.v:.2f} m/s)"
    print(f"\n[gait] {old.name} -> {self.spec.name}{jump}")
    self.switched = True

  def respawn(self, cmd) -> None:
    """After a fall: back to the first gait at its lowest speed, straight."""
    self.gait = 0
    set_gait(cmd, self.spec, from_rest=True)
    self.v, self.s = self.spec.sgs_speed_range[0], 0.0
    self.switched = True
    print(f"\n[reset] fell: respawned at rest in the {self.spec.name}")

  def __call__(self, cmd, dt: float) -> None:
    pad = self.pad
    pad.poll()
    up, down = pad.presses(ds.BTN_NORTH), pad.presses(ds.BTN_EAST)
    if up or down:
      self._switch(cmd, self.gait + up - down)
    lo, hi = self.spec.sgs_speed_range
    self.v += (self.accel * pad.trigger(ds.ABS_RZ) - self.decel * pad.trigger(ds.ABS_Z)) * dt
    self.v = min(max(self.v, lo), hi)
    left, right = pad.pressed(ds.BTN_TL), pad.pressed(ds.BTN_TR)
    if self._stationary(self.spec):
      self.s = 0.0
    elif left != right:
      self.s += (1.0 if left else -1.0) * dt / self.ramp_time
    elif not left:
      step = dt / self.release_time
      self.s = max(0.0, self.s - step) if self.s > 0 else min(0.0, self.s + step)
    self.s = max(-1.0, min(1.0, self.s))
    ids = torch.arange(cmd.num_envs, device=cmd.device)
    cmd._set_speed(ids, torch.full((cmd.num_envs,), self.v, device=cmd.device))
    cmd.set_stick_turn(self.s)
    self._since_print += dt
    if self._since_print >= 0.2:
      self._since_print = 0.0
      self._hud(cmd)

  def _hud(self, cmd) -> None:
    lo, hi = self.spec.sgs_speed_range
    v_meas = float(cmd.robot.data.root_link_lin_vel_b[0, 0])
    w = float(cmd.yaw_rate[0])
    turn = "straight" if abs(w) < 1e-3 else f"{'L' if w > 0 else 'R'} r {self.v / abs(w):5.1f} m"
    eps = 1e-6
    hint = []
    if self.gait + 1 < len(self.gaits):
      nxt = self.gaits[self.gait + 1]
      # Up: inside the overlap, or from the stand (the walk starts from rest).
      if nxt.sgs_speed_range[0] <= self.v + eps or self._stationary(self.spec):
        hint.append(f"Triangle -> {nxt.name}")
    if self.gait > 0:
      prev = self.gaits[self.gait - 1]
      # Down: inside the overlap, or at the bottom of the range when the slower gait
      # does not reach it (walk -> stand at 0.15 m/s).
      if self.v <= max(prev.sgs_speed_range[1], lo) + eps:
        hint.append(f"Circle -> {prev.name}")
    print(
      f"\r[{self.spec.name:>6}] cmd {self.v:4.2f} m/s (actual {v_meas:5.2f}) range {lo:.2f}-{hi:.2f} | "
      f"{turn:<12} | {' / '.join(hint) or 'no clean shift here':<34}",
      end="", flush=True,
    )


# ---------------------------------------------------------------------- policy switch
class MultiGaitPolicy:
  """policy(obs) for the viewer, called once per 100 Hz step. Queries the selected gait's
  policy at its own control rate and holds its action in between."""

  def __init__(self, env, ctrl: Controller, policies: dict):
    self.env, self.ctrl, self.policies = env, ctrl, policies
    self.cmd = env.unwrapped.command_manager.get_term("gait")
    self.action = None
    self.since = 0
    self.started = False

  def __call__(self, obs):
    unwrapped = self.env.unwrapped
    if self.started and int(unwrapped.episode_length_buf[0]) == 0:
      self.ctrl.respawn(self.cmd)
    self.started = True
    spec = self.ctrl.spec
    every = spec.decimation // CONTROL_DECIMATION  # 2 for the 50 Hz gaits, 1 for the gallop
    if self.action is None or self.ctrl.switched or self.since >= every:
      with torch.no_grad():
        self.action = self.policies[spec.name](obs)
      self.since = 0
      self.ctrl.switched = False
    self.since += 1
    return self.action


# ---------------------------------------------------------------------- main
def build(args, lineup: Lineup):
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  run_dir = (Path(__file__).resolve().parent / "logs" / "rsl_rl" / lineup.log_root / args.run) if args.run else None
  ckpts = resolve_checkpoints(lineup, run_dir, {g.name: getattr(args, g.name) for g in lineup.gaits})
  for name, path in ckpts.items():
    print(f"[INFO]: {name:>6}: {path}")

  env_cfg = load_env_cfg(lineup.env_task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.decimation = CONTROL_DECIMATION
  for sensor in env_cfg.scene.sensors:
    if hasattr(sensor, "history_length"):
      sensor.history_length = CONTROL_DECIMATION
  assert abs(env_cfg.sim.mujoco.timestep - SIM_DT) < 1e-9
  for g in lineup.gaits:
    if g.decimation % CONTROL_DECIMATION:
      raise SystemExit(f"{g.name} decimation {g.decimation} is not a multiple of {CONTROL_DECIMATION}")
  # One env for every gait: the loosest termination limits of the lineup.
  terms = env_cfg.terminations
  terms["fell_over"].params["limit_angle"] = math.radians(max(g.max_tilt_deg for g in lineup.gaits))
  terms["base_too_low"].params["minimum_height"] = min(g.min_base_height for g in lineup.gaits)
  gait_cmd = env_cfg.commands["gait"]
  gait_cmd.resample_mid_episode = False
  gait_cmd.resampling_time_range = (1e6, 1e6)
  gait_cmd.debug_vis = True
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  # Rewards / metrics are not needed to play (and the stand's would be scored on every gait).
  env.reward_manager.compute = lambda dt: env.reward_manager._reward_buf
  env.metrics_manager.compute = lambda: None
  venv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(lineup.env_task).clip_actions)

  policies = {}
  for g in lineup.gaits:
    task = lineup.task_of(g)
    agent_cfg = load_rl_cfg(task)
    runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device=device)
    runner.load(str(ckpts[g.name]), load_cfg={"actor": True}, strict=True, map_location=device)
    policies[g.name] = runner.get_inference_policy(device=device)
  return env, venv, policies


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--legs-only", action="store_true",
                 help="the legs-only robot's walk/trot/canter/gallop instead of the centaur")
  p.add_argument("--run", default=None,
                 help="pipeline run under scripts/logs/rsl_rl/multigait_ub/ (multigait/ with "
                 "--legs-only); default: the bundled policies in policies/centaur/ (multigait/)")
  for g in CENTAUR_GAITS:
    p.add_argument(f"--{g.name}", default=None, help=f"{g.name} checkpoint (default: from the run)")
  p.add_argument("--accel", type=float, default=1.0, help="m/s^2 at full R2")
  p.add_argument("--decel", type=float, default=1.5, help="m/s^2 at full L2")
  p.add_argument("--viewer", choices=("native", "viser"), default="native")
  p.add_argument("--device", default=None)
  args = p.parse_args()
  lineup = LEGS_ONLY if args.legs_only else CENTAUR
  extra = [g.name for g in CENTAUR_GAITS if g not in lineup.gaits and getattr(args, g.name)]
  if extra:
    raise SystemExit(f"--{extra[0]} is not part of the {lineup.name} lineup")

  pad = ds.Gamepad(required_buttons=(ds.BTN_TL, ds.BTN_TR, ds.BTN_NORTH, ds.BTN_EAST), required_axes=(ds.ABS_Z, ds.ABS_RZ))
  print(f"[INFO]: Gamepad {pad.name} ({pad.path})")
  print(f"[INFO]: {lineup.name}: {' -> '.join(g.name for g in lineup.gaits)}")
  print("[INFO]: R2 faster, L2 slower, Triangle gait up, Circle gait down, L1 / R1 turn")

  env, venv, policies = build(args, lineup)
  cmd = env.command_manager.get_term("gait")
  ctrl = Controller(pad, lineup.gaits, args.accel, args.decel)
  set_gait(cmd, ctrl.spec, from_rest=True)
  cmd.joystick = ctrl
  policy = MultiGaitPolicy(venv, ctrl, policies)

  from mjlab.viewer import ViserPlayViewer

  from centaur_rl.viewer import PlotlessNativeViewer

  try:
    (PlotlessNativeViewer if args.viewer == "native" else ViserPlayViewer)(venv, policy).run()
  finally:
    print()
    pad.close()
    env.close()


if __name__ == "__main__":
  main()
