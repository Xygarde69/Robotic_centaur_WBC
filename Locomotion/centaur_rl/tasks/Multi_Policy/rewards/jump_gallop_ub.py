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

New terms (weights from the user, 2026-12-02; jump_pitch replaced by jump_tilt / jump_limbs):
  jump_takeoff    +1.0          jump phase while rising: clamp(v_z / v_z*, 0, 1),
                                v_z* = sqrt(2 g (h + 0.05)).
  wall_hit        -150 x event  sparse, once per wall: the first foot-wall contact
                                (-3 per wall; contact does not terminate).
  action_rate_l2  x0.25         in the jump phase (a take-off is a large action change).
  jump_tilt       +0.5          jump phase: exp(-(pitch - target)^2 / 0.1^2), target
                                +theta* nose up while rising, -theta* nose down while
                                falling, theta* = atan(sqrt(2 g (h + 0.05)) / v_cmd).
  jump_limbs      +0.25         jump phase, in [-1, 1]: tanh(knee opening difference /
                                0.3 rad). Rising: fore knees more folded than hind is
                                +, less is -; falling: flipped.
  wall_cleared    +10 x event   sparse, the base crosses the wall's far face inside the path
                                (EVENT = REFERENCE_DT / control_dt = 2, as every sparse
                                gallop term: +0.2 per wall, is_terminated -4 per fall).
  landing_impact  -0.5          jump phase + 0.3 s: per-foot peak vertical GRF above
                                3 x body weight, in body weights.
Termination (env_cfg._obstacles): the base off the 3 m path (foot-wall contact is wall_hit).
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg

from centaur_rl.tasks.Multi_Policy import mdp
from centaur_rl.tasks.Multi_Policy.gaits import JUMP_GALLOP, REFERENCE_DT, GaitSpec

from . import gallop_ub
from .common import CONTACT_SENSOR

FLIGHT_TERMS = ("foot_suspension", "unscheduled_flight", "flight_duration")


def rewards(spec: GaitSpec = JUMP_GALLOP) -> dict[str, RewardTermCfg]:
  event = REFERENCE_DT / spec.control_dt
  r = gallop_ub.rewards(spec)

  for name in FLIGHT_TERMS:
    t = r[name]
    r[name] = RewardTermCfg(func=mdp.outside_jump, weight=t.weight, params={"term": t.func, **t.params})

  t = r["track_linear_velocity"]
  r["track_linear_velocity"] = RewardTermCfg(func=mdp.track_linear_velocity_jump, weight=t.weight, params=dict(t.params))

  r["jump_takeoff"] = RewardTermCfg(func=mdp.jump_takeoff, weight=1.0)
  r["wall_hit"] = RewardTermCfg(func=mdp.wall_hit, weight=-150.0 * event)
  t = r["action_rate_l2"]
  r["action_rate_l2"] = RewardTermCfg(
    func=mdp.scaled_in_jump, weight=t.weight, params={"term": t.func, "scale": 0.25, **t.params}
  )
  r["jump_tilt"] = RewardTermCfg(func=mdp.jump_tilt, weight=0.5, params={"std": 0.1})
  r["jump_limbs"] = RewardTermCfg(func=mdp.jump_limbs, weight=0.25, params={"std": 0.3})
  r["wall_cleared"] = RewardTermCfg(func=mdp.wall_cleared, weight=10.0 * event)
  r["landing_impact"] = RewardTermCfg(
    func=mdp.landing_impact, weight=-0.5, params={"sensor_name": CONTACT_SENSOR, "bw_factor": 3.0}
  )
  return r
