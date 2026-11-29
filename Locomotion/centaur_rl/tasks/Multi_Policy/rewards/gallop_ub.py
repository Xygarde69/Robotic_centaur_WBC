"""Centaur gallop (Multi-Gait-UB task): rewards/gallop.py plus the centaur layer of walk_ub.py
(joint penalties on the policy's joints only; torso_ang_vel, com_over_support,
waist_posture, waist_torque_l2 at the walk's weights), with torso_upright replaced by

  torso_accel_tilt  +0.5  torso pitch within +-10 deg of atan(a_fwd / g), a_fwd = the base
                          IMU's forward acceleration filtered over 0.2 s; std 0.1 rad
                          beyond the window (mdp.torso_accel_tilt).
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg

from centaur_rl.tasks.Multi_Policy.gaits import GALLOP, GaitSpec

from . import gallop
from .walk_ub import accel_tilt, add_upper_body

TILT_WINDOW_DEG = 10.0


def rewards(spec: GaitSpec = GALLOP) -> dict[str, RewardTermCfg]:
  return add_upper_body(gallop.rewards(spec), torso=accel_tilt(TILT_WINDOW_DEG))
