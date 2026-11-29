"""Centaur trot (Multi-Gait-UB task): rewards/trot.py plus the centaur layer of walk_ub.py
(joint penalties on the policy's joints only; torso_ang_vel, com_over_support,
waist_posture, waist_torque_l2 at the walk's weights), with torso_upright replaced by

  torso_accel_tilt  +0.5  torso pitch within +-2 deg of atan(a_fwd / g), a_fwd = the base
                          IMU's forward acceleration filtered over 0.2 s; std 0.1 rad
                          beyond the window (mdp.torso_accel_tilt).
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg

from centaur_rl.tasks.Multi_Policy.gaits import TROT, GaitSpec

from . import trot
from .walk_ub import accel_tilt, add_upper_body

TILT_WINDOW_DEG = 2.0


def rewards(spec: GaitSpec = TROT) -> dict[str, RewardTermCfg]:
  return add_upper_body(trot.rewards(spec), torso=accel_tilt(TILT_WINDOW_DEG))
