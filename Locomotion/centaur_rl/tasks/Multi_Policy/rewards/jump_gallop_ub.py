"""Centaur jump gallop (Multi-Gait-UB ...-Jump_gallop-Refine): the centaur gallop's reward
set (rewards/gallop_ub.py) over walls, with the jump phase of mdp/obstacles.WallCourse
(from the moment the scan sees the wall until the hind feet are over it).

During the jump phase:
  - the flight terms do not count (the jump's flight is not timed by the clock, which
    holds in its flight window until a foot touches down, see GaitCommand.flight_hold):
    foot_suspension, unscheduled_flight, flight_duration. Every other gallop term,
    clock terms included, stays on.
  - track_linear_velocity drops its vertical-velocity term (z_weight 0.2 -> 0): it would
    penalise the jump itself.

New terms (weights from the user, 2026-12-02; jump_pitch replaced by jump_tilt / jump_limbs;
2026-12-03: wall_hit -200, jump terms x2, jump-phase regularisation cut, jump_hip_roll;
2026-12-04: jump_takeoff / jump_tilt / jump_limbs / wall_cleared x2 again):
  jump_takeoff    +4.0         jump phase while rising: clamp(v_z / v_z*, 0, 1),
                                v_z* = sqrt(2 g (h + 0.05)).
  wall_hit        -200 x event  sparse, once per wall: the first foot-wall contact
                                (-4 per wall; contact does not terminate).
  action_rate_l2  x0.25         in the jump phase (a take-off is a large action change);
  joint_acc_l2    x0.25         likewise, and
  torque_l2       x0.5          (outside the jump phase all three are unchanged).
  jump_tilt       +2.0         jump phase: exp(-(pitch - target)^2 / 0.1^2), target
                                +theta* nose up while rising, -theta* nose down while
                                falling, theta* = atan(sqrt(2 g (h + 0.05)) / v_cmd).
  jump_limbs      +1.0         jump phase, in [-1, 1]: tanh(knee opening difference /
                                0.3 rad). Rising: fore knees more folded than hind is
                                +, less is -; falling: flipped.
  wall_cleared    +40 x event   sparse, the base crosses the wall's far face inside the path
                                (EVENT = REFERENCE_DT / control_dt = 2, as every sparse
                                gallop term: +0.8 per wall, is_terminated -4 per fall).
  landing_impact  -0.5          jump phase + 0.3 s: per-foot peak vertical GRF above
                                3 x body weight, in body weights.
  jump_lava       -2.0          per foot on the ground while the base is between the take-off
                                point (d* before the near face) and 0.6 m past the far face
                                (2026-12-04, "the floor is lava"; with the clock phase lock).
  jump_hip_roll   -2.0          jump phase: sum of squared hip ab/ad angles (<leg>_1,
                                default 0), so the legs tuck instead of rolling out.
Termination (env_cfg._obstacles): the base off the 3 m path (foot-wall contact is wall_hit).
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from centaur_rl.tasks.Multi_Policy import mdp
from centaur_rl.tasks.Multi_Policy.gaits import JUMP_GALLOP, REFERENCE_DT, GaitSpec

from . import gallop_ub
from .common import CONTACT_SENSOR

FLIGHT_TERMS = ("foot_suspension", "unscheduled_flight", "flight_duration")
# Regularisation scaled down in the jump phase (1 outside it).
JUMP_REG_SCALE = {"action_rate_l2": 0.25, "joint_acc_l2": 0.25, "torque_l2": 0.5}
HIP_ROLL_JOINTS = ("FL_1", "FR_1", "RL_1", "RR_1")


def rewards(spec: GaitSpec = JUMP_GALLOP) -> dict[str, RewardTermCfg]:
  event = REFERENCE_DT / spec.control_dt
  r = gallop_ub.rewards(spec)

  for name in FLIGHT_TERMS:
    t = r[name]
    r[name] = RewardTermCfg(func=mdp.outside_jump, weight=t.weight, params={"term": t.func, **t.params})

  t = r["track_linear_velocity"]
  r["track_linear_velocity"] = RewardTermCfg(func=mdp.track_linear_velocity_jump, weight=t.weight, params=dict(t.params))

  r["jump_takeoff"] = RewardTermCfg(func=mdp.jump_takeoff, weight=4.0)
  r["wall_hit"] = RewardTermCfg(func=mdp.wall_hit, weight=-200.0 * event)
  for name, scale in JUMP_REG_SCALE.items():
    t = r[name]
    r[name] = RewardTermCfg(func=mdp.scaled_in_jump, weight=t.weight, params={"term": t.func, "scale": scale, **t.params})
  r["jump_tilt"] = RewardTermCfg(func=mdp.jump_tilt, weight=2.0, params={"std": 0.1})
  r["jump_limbs"] = RewardTermCfg(func=mdp.jump_limbs, weight=1.0, params={"std": 0.3})
  r["wall_cleared"] = RewardTermCfg(func=mdp.wall_cleared, weight=40.0 * event)
  r["landing_impact"] = RewardTermCfg(
    func=mdp.landing_impact, weight=-0.5, params={"sensor_name": CONTACT_SENSOR, "bw_factor": 3.0}
  )
  r["jump_lava"] = RewardTermCfg(func=mdp.jump_lava, weight=-2.0, params={"sensor_name": CONTACT_SENSOR})
  r["jump_hip_roll"] = RewardTermCfg(
    func=mdp.jump_hip_roll, weight=-2.0,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_ROLL_JOINTS, preserve_order=True)},
  )
  return r
