"""Per-gait reward sets. One module per gait, each exposing `rewards(spec) -> dict`.

The env config calls `build_rewards(spec)`, so a gait's reward design is entirely inside
its own module and changing one gait never touches another.
"""

from __future__ import annotations

from collections.abc import Callable

from mjlab.managers.reward_manager import RewardTermCfg

from centaur_rl.tasks.Multi_Policy.gaits import GaitSpec

from . import canter, canter_ub, gallop, gallop_ub, jump_gallop_ub, stand_ub, trot, trot_ub, walk, walk_ub

REWARD_BUILDERS: dict[str, Callable[[GaitSpec], dict[str, RewardTermCfg]]] = {
  "walk": walk.rewards,
  "trot": trot.rewards,
  "canter": canter.rewards,
  "gallop": gallop.rewards,
}


# Centaur (active upper body): stand, walk, trot, canter, gallop.
UB_REWARD_BUILDERS: dict[str, Callable[[GaitSpec], dict[str, RewardTermCfg]]] = {
  "stand": stand_ub.rewards,
  "walk": walk_ub.rewards,
  "trot": trot_ub.rewards,
  "canter": canter_ub.rewards,
  "gallop": gallop_ub.rewards,
  "jump_gallop": jump_gallop_ub.rewards,
}


def build_rewards(spec: GaitSpec, upper_body: bool = False) -> dict[str, RewardTermCfg]:
  if upper_body:
    if spec.name not in UB_REWARD_BUILDERS:
      raise KeyError(f"no upper-body reward module for gait '{spec.name}'")
    return UB_REWARD_BUILDERS[spec.name](spec)
  if spec.name not in REWARD_BUILDERS:
    raise KeyError(f"no reward module for gait '{spec.name}' (add rewards/{spec.name}.py)")
  return REWARD_BUILDERS[spec.name](spec)
