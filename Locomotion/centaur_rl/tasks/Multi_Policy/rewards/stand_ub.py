"""Centaur stand: stay on four planted feet while the arms move (stand-refine) and while
being pushed (stand-push, same rewards; the push leans it away from the force). The legs adjust and bend to keep the shifting
centre of mass over the feet; stepping is punished hard.

Joint penalties cover the policy's joints only (legs + waist), as in walk_ub.py: the
arms are driven by mdp.ArmPoseCommand and the neck is held.

  Task
    track_linear_velocity   +1.0   exp(-|v_xy|^2 / 0.2^2): no drift (command is 0)
    track_angular_velocity  +0.5   exp(-|w_z|^2 / 0.5^2) (+ roll/pitch rate, mjlab term)
    base_drift              +1.0   exp(-d^2 / 0.15^2), d = base distance from its spawn
  Feet (severe: the stand never steps)
    feet_air_time           -10    sum over feet off the ground of (1 + air time) per s
    foot_slip               -1.0   planted-foot sliding
  Balance / posture
    com_against_push        +1.5   whole-body COM at the static lean against the push:
                                   support centroid - F h / (m g) (std 10 cm), i.e. lean
                                   AWAY from the force and hold it with the legs; with no
                                   push, COM over the four-foot centroid
    legs_parallel           +1.0   all four hip->foot directions equal (std 0.1 rad): lean
                                   as a parallelogram, legs tilting together
    torso_upright           +0.75  torso pitch vertical (waist cancels base pitch)
    torso_ang_vel           -0.05  steady torso
    body_orientation_l2     -1.5   base roll / pitch
    base_yaw                -1.5   base yaw away from its heading at the episode start
    body_ang_vel            -0.05
    pose                    +0.5   legs near the stance, LOOSE stds (0.25 / 0.35 / 0.7 rad)
                                   so they can bend against a push
    waist_posture           +0.3,  waist_torque_l2 -2e-5
  Survival
    is_alive                +2.0   per second alive (see ALIVE_WEIGHT)
  Regularisation (feet_air_time, foot_slip, action_rate, joint_acc and torque ramp in from
  10% over the stand's first 500 iterations: StageBudget.penalty_ramp_iterations)
    is_terminated -200, action_rate_l2 -0.2, joint_acc_l2 -2.5e-7, joint_pos_limits -10,
    torque_l2 (legs) -1e-5
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from centaur_rl.assets.robots.centaur.centaur_ub_constants import LEG_JOINTS, POLICY_JOINTS, WAIST_JOINTS
from centaur_rl.tasks.Multi_Policy import mdp
from centaur_rl.tasks.Multi_Policy.gaits import STAND, GaitSpec

from .common import COMMAND, CONTACT_SENSOR, FOOT_SITES
from .walk_ub import WAIST_STD, _actuators, _joints

# Alive bonus (per second). Without it the first stand run learned to fall on purpose:
# a fresh policy paid ~-35/s alive against a one-off -4 for terminating (gaits.STAND).
ALIVE_WEIGHT = 2.0

# Loose stance stds (rad): the stand's legs must bend and lean under load.
POSE_STD = {r".*_1": 0.25, r".*_2": 0.35, r".*_3": 0.7}


def rewards(spec: GaitSpec = STAND) -> dict[str, RewardTermCfg]:
  cmd = {"command_name": COMMAND}
  base = SceneEntityCfg("robot", body_names=("base_link",))
  feet = SceneEntityCfg("robot", site_names=FOOT_SITES)
  return {
    # Task.
    "track_linear_velocity": RewardTermCfg(
      func=mdp.track_linear_velocity, weight=1.0, params={**cmd, "std": spec.tracking_std}
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_angular_velocity, weight=0.5, params={**cmd, "std": 0.5}
    ),
    "base_drift": RewardTermCfg(func=mdp.base_drift, weight=1.0, params={"std": 0.15}),
    # Feet.
    "feet_air_time": RewardTermCfg(
      func=mdp.feet_air_time_penalty, weight=-10.0, params={"sensor_name": CONTACT_SENSOR}
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip, weight=-1.0, params={"sensor_name": CONTACT_SENSOR, "asset_cfg": feet}
    ),
    # Balance / posture.
    "com_against_push": RewardTermCfg(
      func=mdp.com_against_push, weight=1.5,
      params={"std": 0.10, "sensor_name": CONTACT_SENSOR, "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
    ),
    "legs_parallel": RewardTermCfg(
      func=mdp.legs_parallel, weight=1.0,
      params={"std": 0.1, "asset_cfg": SceneEntityCfg("robot"), "legs": FOOT_SITES},
    ),
    "torso_upright": RewardTermCfg(func=mdp.torso_upright, weight=0.75, params={"std": 0.1}),
    "torso_ang_vel": RewardTermCfg(func=mdp.torso_ang_vel, weight=-0.05, params={**cmd, "yaw_weight": 0.5}),
    "body_orientation_l2": RewardTermCfg(
      func=mdp.body_orientation_roll_pitch, weight=-1.5,
      params={"roll_weight": 1.0, "pitch_weight": 1.0, **cmd, "asset_cfg": base},
    ),
    "base_yaw": RewardTermCfg(func=mdp.base_yaw_drift, weight=-1.5),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_roll_pitch, weight=-0.05,
      params={"roll_weight": 1.0, "pitch_weight": 1.0, "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
    ),
    "pose": RewardTermCfg(
      func=mdp.variable_posture, weight=0.5,
      params={
        **cmd, "asset_cfg": _joints(LEG_JOINTS),
        "std_standing": POSE_STD, "std_walking": POSE_STD, "std_running": POSE_STD,
      },
    ),
    "waist_posture": RewardTermCfg(
      func=mdp.waist_posture, weight=0.3, params={"std": WAIST_STD, "asset_cfg": _joints(WAIST_JOINTS)}
    ),
    "waist_torque_l2": RewardTermCfg(
      func=mdp.joint_torques_l2, weight=-2e-5, params={"asset_cfg": _actuators(WAIST_JOINTS)}
    ),
    # Survival / regularisation.
    "is_alive": RewardTermCfg(func=mdp.is_alive, weight=ALIVE_WEIGHT),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.2),
    "joint_acc_l2": RewardTermCfg(
      func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": _joints(POLICY_JOINTS)}
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": _joints(POLICY_JOINTS)}
    ),
    "torque_l2": RewardTermCfg(
      func=mdp.joint_torques_l2, weight=-1e-5, params={"asset_cfg": _actuators(LEG_JOINTS)}
    ),
  }
