"""Env config for one (gait, phase) stage: straight line, flat ground, speed SGS.

make_env_cfg(spec, phase) is the only factory; every stage task is registered from it
(config/centaur/__init__.py). What differs between stages:

  gait   clock, speed range, stride frequency, spawn, terminations, rewards (GaitSpec +
         rewards/<gait>.py)
  phase  ladder   SpeedSGS "ladder" (V_current climbs), command fixed per episode, straight
         refine   SpeedSGS "refine" (whole speed range x turn radius 2 km -> R_min),
                  non-holonomic arcs ang_z = lin_x_cmd / r, speed resampled mid-episode
         handoff  as refine but straight, and a large share of resets start from banks

What NEVER differs (each gait starts from the previous gait's weights): observation
layout, action space, action scale, PD gains, torque limit. The control rate is per gait
(GaitSpec.decimation): 50 Hz for walk/trot/canter, 100 Hz for the gallop, whose 60-100 ms
stances are only 3-5 steps at 50 Hz. The gallop forks from the 50 Hz canter: the obs
layout is identical, but the policy now acts every 10 ms (critic warmup + std floor
absorb the change).

upper_body=True (Multi-Gait-UB tasks: stand, walk, trot, canter, gallop) swaps in the robot with the active
upper body (assets/robots/centaur/centaur_ub_constants.py) and changes the layout:
  actions   legs (12) + waist yaw/pitch (2) = 14
  actor     + torso IMU (gyro 3, projected gravity 3); joint_pos / joint_vel are the
            14 policy joints (so the waist motors' position and velocity feedback is in)
  critic    + arm joint pos / vel / IK target (12 each), whole-body and upper-body
            centre of mass in the base frame (3 each)
  commands  + arm_pose (mdp.ArmPoseCommand: random IK pose every 5 s = 250 steps)
  rewards   rewards/<gait>_ub.py;  terminations + torso tilt > 50 deg
  one-hot   NUM_GAITS_UB (5) wide: the stand (gaits.STAND) is index 4
Centaur stand: no speed curriculum (the command is always 0); phase "push" adds
mdp.SustainedPush (10-80 N per horizontal axis on Torso_2).
The arms never appear in the actor: it sees the load only through the IMUs, the waist
and the legs. See docs/upper_body.md.
"""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from centaur_rl.assets.robots import get_centaur_robot_cfg
from centaur_rl.assets.robots.centaur.centaur_constants import FOOT_GEOM_NAMES, LEG_NAMES
from centaur_rl.assets.robots.centaur.centaur_ub_constants import (
  ARM_JOINTS,
  HAND_SITES,
  NECK_JOINTS,
  POLICY_JOINTS,
  get_centaur_ub_robot_cfg,
)
from centaur_rl.tasks.Multi_Policy import mdp
from centaur_rl.tasks.Multi_Policy.gaits import NUM_GAITS, NUM_GAITS_UB, SIM_DT, GaitSpec
from centaur_rl.tasks.Multi_Policy.pipeline import LADDER_ADVANCE_THRESHOLD, LADDER_MIN_OUTCOMES
from centaur_rl.tasks.Multi_Policy.rewards import build_rewards
from centaur_rl.tasks.Multi_Policy.rewards.common import COMMAND, CONTACT_SENSOR, FOOT_SITES, RAMPED_PENALTIES

JUMP_START_THICKNESS = 0.10  # m, the jump SGS's thickness frontier (and replay floor) start
FRONTIER_START_ITERATIONS = 300  # the jump SGS holds every frontier until this iteration
STEPS_PER_ITERATION = 48  # num_steps_per_env at 100 Hz (rl/cfg.py: round(24 / k))

PHASES = ("ladder", "refine", "handoff")
# Centaur stand only: after its refine, the same task with sustained pushes on the torso.
PUSH_PHASE = "push"

##
# Fixed for every gait (changing any of these invalidates every checkpoint).
##

# Sim-only robot (never goes to hardware): torque limit raised so it is not what caps
# the gallop. 120 Nm was the motor's real peak. Check Metrics/peak_torque per gait.
EFFORT_LIMIT = 400.0  # Nm
# Joint-position action scale, sized for the gallop's joint excursions (the walking task
# used 0.25). Fixed from the walk on because it sets what the network's outputs mean.
ACTION_SCALE = 0.5
EPISODE_LENGTH_S = 20.0

# Upper body: torso-tilt termination, and the iterations over which the arms' random
# workspace grows from 25% to full size (mdp.ArmPoseCommand).
TORSO_MAX_TILT_DEG = 50.0
# Stand push phase: per-axis force magnitude (N), hold time (s), and the iterations over
# which the largest force ramps from 10 N to 80 N.
PUSH_FORCE_RANGE = (10.0, 80.0)  # N per horizontal axis (58 kg robot: <= ~5 cm of lean)
PUSH_HOLD_S = (1.0, 4.0)
PUSH_RAMP_ITERATIONS = 200
ARM_WORKSPACE_RAMP_ITERATIONS = 1000
ARM_COMMAND = "arm_pose"


def robot_cfg():
  cfg = get_centaur_robot_cfg()
  art = cfg.articulation
  assert art is not None
  actuators = tuple(replace(a, effort_limit=EFFORT_LIMIT) for a in art.actuators)
  cfg.articulation = replace(art, actuators=actuators)
  return cfg


def _observations(upper_body: bool = False) -> dict[str, ObservationGroupCfg]:
  cmd = {"command_name": COMMAND}
  actor = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
    ),
    "gait_command": ObservationTermCfg(func=mdp.gait_command, params=cmd),
    "gait_clock": ObservationTermCfg(func=mdp.gait_clock, params=cmd),
    "gait_onehot": ObservationTermCfg(func=mdp.gait_onehot, params=cmd),
    "gait_duty": ObservationTermCfg(func=mdp.gait_duty, params=cmd),
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  if upper_body:
    policy_joints = {"asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINTS, preserve_order=True)}
    actor["joint_pos"] = replace(actor["joint_pos"], params=dict(policy_joints))
    actor["joint_vel"] = replace(actor["joint_vel"], params=dict(policy_joints))
    actor["torso_ang_vel"] = ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": mdp.TORSO_GYRO}, noise=Unoise(n_min=-0.2, n_max=0.2)
    )
    actor["torso_projected_gravity"] = ObservationTermCfg(
      func=mdp.torso_projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
    )
  feet_sites = SceneEntityCfg("robot", site_names=FOOT_SITES)
  sensor = {"sensor_name": CONTACT_SENSOR}
  critic = {
    **{k: replace(v, noise=None) for k, v in actor.items()},
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
    ),
    "gait_stance": ObservationTermCfg(func=mdp.gait_stance, params=cmd),
    "foot_height": ObservationTermCfg(func=mdp.foot_height, params={"asset_cfg": feet_sites}),
    "foot_air_time": ObservationTermCfg(func=mdp.foot_air_time, params=sensor),
    "foot_contact": ObservationTermCfg(func=mdp.foot_contact, params=sensor),
    "foot_contact_forces": ObservationTermCfg(func=mdp.foot_contact_forces, params=sensor),
  }
  if upper_body:
    arms = SceneEntityCfg("robot", joint_names=(*ARM_JOINTS["r"], *ARM_JOINTS["l"]), preserve_order=True)
    critic |= {
      "arm_joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": arms}),
      "arm_joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": arms}),
      "arm_command": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": ARM_COMMAND}),
      "com_robot": ObservationTermCfg(func=mdp.com_in_base, params={"sensor_name": mdp.COM_ROBOT}),
      "com_upper": ObservationTermCfg(func=mdp.com_in_base, params={"sensor_name": mdp.COM_UPPER}),
    }
  return {
    "actor": ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=True),
    "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False),
  }


def _command(spec: GaitSpec, phase: str, play: bool, upper_body: bool = False) -> mdp.GaitCommandCfg:
  held = phase == "ladder" and not play
  hold = EPISODE_LENGTH_S + 1.0
  return mdp.GaitCommandCfg(
    entity_name="robot",
    command_name=COMMAND,
    resampling_time_range=(hold, hold) if held else spec.refine_resample_time,
    resample_mid_episode=not held,
    debug_vis=play,
    gait_name=spec.name,
    gait_index=spec.index,
    num_gaits=NUM_GAITS_UB if upper_body else NUM_GAITS,
    speed_range=spec.sgs_speed_range,
    foot_geoms=FOOT_GEOM_NAMES,
    offsets=spec.clock.offsets,
    duty_factor=spec.clock.duty_factor,
    air_time=spec.clock.air_time,
    duty_min=spec.clock.duty_min,
    duty_max=spec.clock.duty_max,
    stance_sweep=spec.stride.stance_sweep,
    f_min=spec.stride.f_min,
    f_max=spec.stride.f_max,
    f_slope=spec.stride.slope,
    f_offset=spec.stride.offset,
    track_footfalls=spec.success_timing_tol is not None,
    contact_sensor=CONTACT_SENSOR,
    random_start_phase=spec.random_start_phase,
    settle_time=spec.settle_time,
    # Turns in the refine stage only (ladder and handoff stay straight).
    turns=phase == "refine" and spec.turns,
    turn_radii=spec.turn_radii,
    turn_max_lat_accel=spec.turn_max_lat_accel,
  )


def _steps_per_iteration(spec: GaitSpec) -> int:
  return round(24 * 0.02 / spec.control_dt)  # rl/cfg.py NUM_STEPS_PER_ENV rescaled


def _push_event(spec: GaitSpec, play: bool) -> EventTermCfg:
  return EventTermCfg(
    func=mdp.SustainedPush,
    mode="step",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("Torso_2",)),
      "force_range": PUSH_FORCE_RANGE,
      "hold_s": PUSH_HOLD_S,
      "ramp_steps": 0 if play else PUSH_RAMP_ITERATIONS * _steps_per_iteration(spec),
    },
  )


def _events(spec: GaitSpec, phase: str) -> dict[str, EventTermCfg]:
  bank_prob = {"ladder": 0.0, "refine": spec.refine_handoff_prob, "handoff": spec.handoff_stage_prob,
               PUSH_PHASE: 0.0}[phase]
  return {
    "reset_gait_state": EventTermCfg(
      func=mdp.GaitStateReset,
      mode="reset",
      params={
        "command_name": COMMAND,
        "spawn_from_rest": spec.spawn_from_rest,
        "joint_noise": spec.spawn_joint_noise,
        "bank_paths": (),  # filled per stage by the runner (pipeline)
        "bank_prob": bank_prob,
      },
    ),
    # Mild domain randomisation (sim only, but keeps the gaits from relying on exact
    # friction / mass distribution).
    "foot_friction": EventTermCfg(
      mode="startup", func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES),
        "operation": "abs", "ranges": (1.0, 1.5), "shared_random": True,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup", func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "operation": "add", "ranges": {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.03, 0.03)},
      },
    ),
  }


def _terminations(spec: GaitSpec, upper_body: bool = False) -> dict[str, TerminationTermCfg]:
  terms = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(spec.max_tilt_deg)}
    ),
    "base_too_low": TerminationTermCfg(
      func=mdp.base_too_low,
      params={
        "minimum_height": spec.min_base_height,
        "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
      },
    ),
  }
  if upper_body:
    terms["torso_tilt"] = TerminationTermCfg(
      func=mdp.torso_bad_orientation, params={"limit_angle": math.radians(TORSO_MAX_TILT_DEG)}
    )
  return terms


def _arm_command(spec: GaitSpec, play: bool) -> mdp.ArmPoseCommandCfg:
  steps_per_iteration = round(24 * 0.02 / spec.control_dt)  # rl/cfg.py NUM_STEPS_PER_ENV rescaled
  return mdp.ArmPoseCommandCfg(
    entity_name="robot",
    # 250 policy steps at 50 Hz. 4.99, not 5.0: time_left -= 0.02 drifts in float32 and 5.0
    # resamples after 251 steps every other time.
    resampling_time_range=(4.99, 4.99),
    debug_vis=play,
    arm_joints=ARM_JOINTS,
    hand_sites=HAND_SITES,
    neck_joints=NECK_JOINTS,
    # Play: full workspace at once (no curriculum).
    scale_ramp_steps=0 if play else ARM_WORKSPACE_RAMP_ITERATIONS * steps_per_iteration,
    scale_start=1.0 if play else 0.25,
  )


def _metrics() -> dict[str, MetricsTermCfg]:
  cs = {"command_name": COMMAND, "sensor_name": CONTACT_SENSOR}
  s = {"sensor_name": CONTACT_SENSOR}
  return {
    "gait_foot_match": MetricsTermCfg(func=mdp.gait_foot_match, params=cs),
    "gait_exact_match": MetricsTermCfg(func=mdp.gait_exact_match, params=cs),
    "duty_factor": MetricsTermCfg(func=mdp.duty_factor, params=s),
    "flight_phase": MetricsTermCfg(func=mdp.flight_phase, params=s),
    "footfall_timing_error": MetricsTermCfg(func=mdp.footfall_timing_error, params={"command_name": COMMAND}),
    "forward_speed_error": MetricsTermCfg(func=mdp.forward_speed_error, params={"command_name": COMMAND}),
    "peak_torque": MetricsTermCfg(func=mdp.peak_torque),
    "mechanical_power": MetricsTermCfg(func=mdp.mechanical_power),
    "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
  }


def _sgs(spec: GaitSpec, phase: str) -> CurriculumTermCfg:
  return CurriculumTermCfg(
    func=mdp.SpeedSGS,
    params={
      "command_name": COMMAND,
      "mode": "ladder" if phase == "ladder" else "refine",
      "speed_range": spec.sgs_speed_range,
      "num_bins": spec.speed_bins,
      # Paper's locomotion hyper-parameters.
      "target": 0.66, "kappa": 5.0, "temperature": 2.0, "eps": 1e-8, "history": 100,
      # Success test.
      "err_abs": spec.success_err_abs,
      "err_rel": spec.success_err_rel,
      "err_yaw": spec.success_err_yaw,
      # Footfall timing is logged (Metrics/footfall_timing_error) but NOT part of the
      # success test: in run gaits_v2 the walk refine's error sat at ~0.26 against a 0.05
      # tolerance, so every episode failed, the radius frontier never left the widest
      # radius and the policy never saw a turn. The clock rewards still shape footfalls.
      "timing_tol": None,
      "err_yaw_rel": 0.2,  # turns: |mean yaw-rate error| <= max(err_yaw, 0.2 |w_cmd|)
      "min_counted_time": 2.0,
      # Turn-radius axis (refine only): per-speed radius frontier, widest radius first.
      "turn_radii": spec.turn_radii if phase == "refine" else (),
      "turn_max_lat_accel": spec.turn_max_lat_accel,
      "refine_frontier_prob": 0.5,
      # Ladder: mostly at V_current, the rest replays slower mastered speeds.
      "frontier_prob": 0.8,
      "advance_threshold": LADDER_ADVANCE_THRESHOLD,
      "retreat_threshold": 0.0,
      "min_outcomes": LADDER_MIN_OUTCOMES,
    },
  )


# Extra terms ramped for stages that have them (the centaur stand's air-time penalty).
EXTRA_RAMPED_PENALTIES = ("feet_air_time",)


def _curriculum(spec: GaitSpec, phase: str, rewards: dict | None = None) -> dict[str, CurriculumTermCfg]:
  # The stand has no speed to schedule: no SGS.
  terms = {} if spec.speed_range[1] <= 0.0 else {"sgs": _sgs(spec, phase)}
  iters = spec.budget.penalty_ramp_iterations
  if iters > 0 and phase == "refine":
    steps_per_iteration = round(24 * 0.02 / spec.control_dt)  # rl/cfg.py NUM_STEPS_PER_ENV rescaled
    terms["penalty_ramp"] = CurriculumTermCfg(
      func=mdp.PenaltyRamp,
      params={
        "terms": tuple(t for t in RAMPED_PENALTIES + EXTRA_RAMPED_PENALTIES if rewards is None or t in rewards),
        "start_scale": 0.1,
        "ramp_steps": iters * steps_per_iteration,
      },
    )
  return terms


def make_env_cfg(
  spec: GaitSpec, phase: str = "ladder", play: bool = False, upper_body: bool = False
) -> ManagerBasedRlEnvCfg:
  assert phase in PHASES or (upper_body and phase == PUSH_PHASE), phase
  commands = {COMMAND: _command(spec, phase, play, upper_body)}
  rewards = build_rewards(spec, upper_body)
  if upper_body:
    commands[ARM_COMMAND] = _arm_command(spec, play)
  feet_contact = ContactSensorCfg(
    name=CONTACT_SENSOR,
    primary=ContactMatch(mode="geom", pattern=FOOT_GEOM_NAMES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
    # Every physics substep of the last policy step: the gallop's impulse / peak-force
    # terms integrate it (stance is only a few policy steps long).
    history_length=spec.decimation,
  )
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_centaur_ub_robot_cfg() if upper_body else robot_cfg()},
      sensors=(feet_contact,),
      num_envs=1,
      extent=2.0,
    ),
    observations=_observations(upper_body),
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=POLICY_JOINTS if upper_body else (".*",),
        scale=ACTION_SCALE,
        use_default_offset=True,
      )
    },
    commands=commands,
    events=_events(spec, phase) | ({"push": _push_event(spec, play)} if phase == PUSH_PHASE else {}),
    rewards=rewards,
    terminations=_terminations(spec, upper_body),
    curriculum=_curriculum(spec, phase, rewards),
    metrics=_metrics(),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=4.0 if upper_body else 3.0,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=None,
      njmax=300,
      contact_sensor_maxmatch=64,
      mujoco=MujocoCfg(timestep=SIM_DT, iterations=10, ls_iterations=20, ccd_iterations=50),
    ),
    decimation=spec.decimation,
    episode_length_s=EPISODE_LENGTH_S,
  )
  assert len(LEG_NAMES) == len(FOOT_SITES)

  if spec.obstacles:
    assert upper_body, "the obstacle course is built for the centaur (upper-body) layout"
    _obstacles(cfg, spec, phase)

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}  # no SGS: speeds uniform over the range, changed every 4-8 s
  return cfg


##
# Obstacle course (gaits.JUMP_GALLOP; mdp/obstacles.py).
##

# Height-scan noise (m). Off: the walls start at 3.5 cm and a 5 cm thick wall is one
# or two 3 cm rays; noise would hide them.
SCAN_NOISE = 0.0


def _obstacles(cfg: ManagerBasedRlEnvCfg, spec: GaitSpec, phase: str) -> None:
  """Walls, the forward height scan and the wall-height SGS on top of a centaur config.

  The new observation terms go at the END of the actor and critic vectors: the expand
  init (rl/runner.py) widens the parent's input layer by zero columns on the right.
    actor   + height_scan (2 x 100 = 200, base height above each hit, m) + reserved (1)
    critic  + height_scan (200) + reserved (1) + wall_state (4: distance to the wall's
              near face, wall height, wall thickness, jump phase)
  """
  # Collision pairs: foot-ground and foot-wall only (mdp/obstacles.py).
  cfg.scene.entities = {**cfg.scene.entities, mdp.WALL_ENTITY: mdp.wall_entity_cfg()}
  cfg.events["wall_size_fields"] = EventTermCfg(func=mdp.wall_size_fields, mode="startup")
  scan = RayCastSensorCfg(
    name=mdp.SCAN_SENSOR,
    frame=ObjRef(type="body", name="base_link", entity="robot"),
    ray_alignment="yaw",
    pattern=mdp.ForwardGridPatternCfg(),
    max_distance=mdp.SCAN_MAX_DISTANCE,
    exclude_parent_body=True,
    include_geom_groups=(0,),  # terrain + wall; the robot's geoms are groups 2 / 3
    debug_vis=True,
  )
  wall_contact = ContactSensorCfg(
    name=mdp.WALL_CONTACT_SENSOR,
    primary=ContactMatch(mode="geom", pattern="wall", entity=mdp.WALL_ENTITY),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = (*cfg.scene.sensors, scan, wall_contact)
  cfg.commands[mdp.OBSTACLE] = mdp.WallCourseCfg()

  scan_obs = {"sensor_name": mdp.SCAN_SENSOR}
  actor = cfg.observations["actor"].terms
  critic = cfg.observations["critic"].terms
  actor["height_scan"] = ObservationTermCfg(
    func=mdp.height_scan, params=scan_obs,
    noise=Unoise(n_min=-SCAN_NOISE, n_max=SCAN_NOISE) if SCAN_NOISE > 0 else None,
  )
  actor["reserved"] = ObservationTermCfg(func=mdp.reserved_input)
  critic["height_scan"] = ObservationTermCfg(func=mdp.height_scan, params=scan_obs)
  critic["reserved"] = ObservationTermCfg(func=mdp.reserved_input)
  critic["wall_state"] = ObservationTermCfg(func=mdp.wall_state)

  # Foot-wall contact does not terminate: it is the wall_hit penalty, once per wall.
  cfg.terminations["off_path"] = TerminationTermCfg(func=mdp.off_path)

  if "sgs" in cfg.curriculum:
    sgs = cfg.curriculum["sgs"]
    sgs.func = mdp.JumpSGS
    sgs.params = {
      k: sgs.params[k] for k in ("command_name", "speed_range", "err_abs", "err_rel", "err_yaw", "err_yaw_rel",
                                  "history", "min_outcomes", "advance_threshold", "turn_max_lat_accel")
    } | {
      "height_range": mdp.WALL_HEIGHT_RANGE,
      "thickness_range": mdp.WALL_THICKNESS_RANGE,
      # Curvature 0 (straight) .. the tightest turn the lateral cap allows at the lowest
      # speed (0.4 g at 6 m/s: r 9.2 m), and the gallop's own r_min.
      "turn_range": (0.0, min(1.0 / spec.turn_radius_min, spec.turn_max_lat_accel / spec.sgs_speed_range[0] ** 2)),
      # Frontiers (speed m/s, height m, thickness m, curvature 1/m): the gallop-refine
      # parent runs to 8 m/s; the walls start at 30 cm x 10 cm, the turn straight.
      "start": (8.0, mdp.WALL_HEIGHT_RANGE[0], JUMP_START_THICKNESS, 0.0),
      "floor": (spec.sgs_speed_range[0], mdp.WALL_HEIGHT_RANGE[0], JUMP_START_THICKNESS, 0.0),
      # No frontier advances before this many iterations (env steps = iterations x steps/it).
      "start_steps": FRONTIER_START_ITERATIONS * STEPS_PER_ITERATION,
      "steps": (0.25, 0.035, 0.05, 0.01),
      "frontier_prob": 0.5,
      # Per-wall success to step a frontier up (the ladders keep 0.8): jump_v4 sat at
      # ~0.5-0.6 per wall on every axis for 700 iterations at 0.8.
      "advance_threshold": 0.65,
    }
