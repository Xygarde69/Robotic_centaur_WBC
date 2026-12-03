"""Register one task per (gait, phase) stage plus the pipeline task itself.

  Multi-Gait_straight_flat_SGS                 the whole pipeline (train.py hands it to
                                               orchestrator.py). Its env/agent configs
                                               are the walk ladder's, so play/list work.
  Multi-Gait_straight_flat_SGS-<Gait>-<Phase>  one stage, trainable on its own, e.g.
                                               ...-Trot-Ladder, ...-Gallop-Refine.
  Centaur_straight_flat_SGS                    the centaur pipeline (train.py --centaur):
                                               stand-refine -> stand-push -> walk-refine
                                               -> trot / canter / gallop-refine
  Multi-Gait-UB_straight_flat_SGS-<Stage>      one centaur stage: -Stand-Refine,
                                               -Stand-Push, -Walk-Refine, -Trot-Refine,
                                               -Canter-Refine, -Gallop-Refine,
                                               -Jump_gallop-Refine (walls, height scan).
                                               Waist in the
                                               policy, arms on random IK poses. See
                                               docs/upper_body.md.
"""

from mjlab.tasks.registry import register_mjlab_task

from centaur_rl.tasks.Multi_Policy.env_cfg import PHASES, PUSH_PHASE, make_env_cfg
from centaur_rl.tasks.Multi_Policy.gaits import CANTER, GAITS, GALLOP, JUMP_GALLOP, STAND, TROT, WALK
from centaur_rl.tasks.Multi_Policy.pipeline import (
  CENTAUR_PIPELINE_TASK_ID,
  EXPERIMENT_ROOT,
  PIPELINE_TASK_ID,
  UB_EXPERIMENT_ROOT,
  stage_task_id,
  ub_stage_task_id,
)
from centaur_rl.tasks.Multi_Policy.rl import MultiGaitRunner, multigait_ppo_cfg

_ITERS = {
  "ladder": lambda g: g.budget.ladder_iterations,
  "refine": lambda g: g.budget.refine_iterations,
  "handoff": lambda g: max(g.budget.handoff_iterations, 1),
}

for _gait in GAITS:
  for _phase in PHASES:
    register_mjlab_task(
      task_id=stage_task_id(_gait, _phase),
      env_cfg=make_env_cfg(_gait, _phase),
      play_env_cfg=make_env_cfg(_gait, _phase, play=True),
      rl_cfg=multigait_ppo_cfg(
        f"{EXPERIMENT_ROOT}/{_gait.name}-{_phase}", _ITERS[_phase](_gait), _gait.control_dt,
        _gait.budget.scratch_init_std,
      ),
      runner_cls=MultiGaitRunner,
    )

register_mjlab_task(
  task_id=PIPELINE_TASK_ID,
  env_cfg=make_env_cfg(WALK, "ladder"),
  play_env_cfg=make_env_cfg(WALK, "ladder", play=True),
  rl_cfg=multigait_ppo_cfg(f"{EXPERIMENT_ROOT}/walk-ladder", WALK.budget.ladder_iterations),
  runner_cls=MultiGaitRunner,
)

# Centaur (active upper body): stand-refine, stand-push, walk-refine, plus the pipeline
# task (train.py --centaur hands it to orchestrator.py; its configs are stand-refine's).
_UB_STAGES = (
  (STAND, "refine"), (STAND, PUSH_PHASE),
  (WALK, "refine"), (TROT, "refine"), (CANTER, "refine"), (GALLOP, "refine"),
  (JUMP_GALLOP, "refine"),  # walls + forward height scan (mdp/obstacles.py)
)
for _gait, _phase in _UB_STAGES:
  _iters = _gait.budget.push_iterations if _phase == PUSH_PHASE else _gait.budget.refine_iterations
  register_mjlab_task(
    task_id=ub_stage_task_id(_gait, _phase),
    env_cfg=make_env_cfg(_gait, _phase, upper_body=True),
    play_env_cfg=make_env_cfg(_gait, _phase, play=True, upper_body=True),
    rl_cfg=multigait_ppo_cfg(
      f"{UB_EXPERIMENT_ROOT}/{_gait.name}-{_phase}", _iters, _gait.control_dt, _gait.budget.scratch_init_std,
    ),
    runner_cls=MultiGaitRunner,
  )

register_mjlab_task(
  task_id=CENTAUR_PIPELINE_TASK_ID,
  env_cfg=make_env_cfg(STAND, "refine", upper_body=True),
  play_env_cfg=make_env_cfg(STAND, "refine", play=True, upper_body=True),
  rl_cfg=multigait_ppo_cfg(f"{UB_EXPERIMENT_ROOT}/stand-refine", STAND.budget.refine_iterations),
  runner_cls=MultiGaitRunner,
)
