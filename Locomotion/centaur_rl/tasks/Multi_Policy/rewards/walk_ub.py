"""Walk with the active upper body (Multi-Gait-UB task): the walk's terms plus upper-body
terms, with every joint penalty limited to the joints the POLICY drives.

The arms are moved by mdp.ArmPoseCommand (random IK poses every 5 s) and the neck is
held, so penalising their torques / accelerations / posture would punish the policy for
motion it does not control (and teach it that "arms moving" means "bad state"). Legs and
waist only, everywhere: torque_l2, joint_acc_l2, joint_pos_limits, stand_still; pose
(variable_posture) covers the legs, waist_posture the waist.

New terms (docs/upper_body.md):
  torso_upright     +0.75  exp(-g_x^2 / 0.1^2) on the torso IMU: torso pitch vertical
                           (the waist cancels the base's pitch); roll stays the base's.
  torso_ang_vel     -0.05  torso roll/pitch rate^2 + 0.5 (yaw rate - commanded)^2.
  com_over_support  +0.5   whole-body COM over the stance-feet centroid (std 15 cm; the
                           upper body alone puts the COM 12 cm ahead of the feet
                           centroid in the default stance, which scores 0.53).
  waist_posture     +0.3   weak pull to neutral (std 0.4 rad yaw, 0.4 rad pitch).
  waist_torque_l2   -2e-5  waist effort (its torques are much larger than the legs').
Plus a torso-tilt termination (50 deg) in env_cfg.
"""

from __future__ import annotations

import math

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from centaur_rl.assets.robots.centaur.centaur_ub_constants import LEG_JOINTS, POLICY_JOINTS, WAIST_JOINTS
from centaur_rl.tasks.Multi_Policy import mdp
from centaur_rl.tasks.Multi_Policy.gaits import WALK, GaitSpec

from . import walk
from .common import COMMAND, CONTACT_SENSOR, FOOT_SITES

WAIST_STD = {"Torso_1": 0.4, "Torso_2": 0.4}


def _joints(names) -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=names, preserve_order=True)


def _actuators(names) -> SceneEntityCfg:
  return SceneEntityCfg("robot", actuator_names=names, preserve_order=True)


def add_upper_body(r: dict[str, RewardTermCfg], torso: RewardTermCfg | None = None) -> dict[str, RewardTermCfg]:
  """The centaur layer on a legs-only gait's reward set (in place): joint penalties
  limited to the policy's joints, plus the upper-body terms. `torso` replaces
  torso_upright (trot / canter / gallop: mdp.torso_accel_tilt, see trot_ub.py)."""
  cmd = {"command_name": COMMAND}

  # Policy joints only.
  r["pose"].params["asset_cfg"] = _joints(LEG_JOINTS)
  if "stand_still" in r:
    r["stand_still"].params["asset_cfg"] = _joints(POLICY_JOINTS)
  r["joint_acc_l2"].params["asset_cfg"] = _joints(POLICY_JOINTS)
  r["joint_pos_limits"].params["asset_cfg"] = _joints(POLICY_JOINTS)
  r["torque_l2"] = RewardTermCfg(
    func=mdp.joint_torques_l2, weight=r["torque_l2"].weight, params={"asset_cfg": _actuators(LEG_JOINTS)}
  )

  # Upper body.
  if torso is None:
    r["torso_upright"] = RewardTermCfg(func=mdp.torso_upright, weight=0.75, params={"std": 0.1})
  else:
    r["torso_accel_tilt"] = torso
  r["torso_ang_vel"] = RewardTermCfg(func=mdp.torso_ang_vel, weight=-0.05, params={**cmd, "yaw_weight": 0.5})
  r["com_over_support"] = RewardTermCfg(
    func=mdp.com_over_support,
    weight=0.5,
    params={"std": 0.15, "sensor_name": CONTACT_SENSOR, "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
  )
  r["waist_posture"] = RewardTermCfg(
    func=mdp.waist_posture, weight=0.3, params={"std": WAIST_STD, "asset_cfg": _joints(WAIST_JOINTS)}
  )
  r["waist_torque_l2"] = RewardTermCfg(
    func=mdp.joint_torques_l2, weight=-2e-5, params={"asset_cfg": _actuators(WAIST_JOINTS)}
  )
  return r


def accel_tilt(window_deg: float) -> RewardTermCfg:
  """torso_accel_tilt for the faster centaur gaits: weight 0.5, full reward within
  +-window_deg of atan(a_fwd / g), std 0.1 rad beyond it, base IMU filtered over 0.2 s."""
  return RewardTermCfg(
    func=mdp.torso_accel_tilt, weight=0.5,
    params={"window": math.radians(window_deg), "std": 0.1, "tau": 0.2},
  )


def rewards(spec: GaitSpec = WALK) -> dict[str, RewardTermCfg]:
  return add_upper_body(walk.rewards(spec))
