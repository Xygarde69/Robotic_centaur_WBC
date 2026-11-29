"""Script to train RL agent with RSL-RL."""

import sys as _sys
from pathlib import Path as _Path

# Make the repo root importable (centaur_rl) without needing `pip install -e .`.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import tyro
import wandb


def _configure_wandb_compatibility() -> None:
  """Keep rsl_rl's legacy W&B writer compatible with current W&B releases.

  rsl_rl 5.0.1 still passes ``start_method`` to ``wandb.Settings``.  W&B 0.30
  removed that setting, so discard only that obsolete keyword before rsl_rl
  initializes its writer.
  """
  settings_fields = getattr(wandb.Settings, "model_fields", None)
  if settings_fields is None:
    settings_fields = getattr(wandb.Settings, "__fields__", {})
  if "start_method" in settings_fields:
    return

  settings_cls = wandb.Settings

  def settings_without_start_method(*args, **kwargs):
    kwargs.pop("start_method", None)
    return settings_cls(*args, **kwargs)

  wandb.Settings = settings_without_start_method


_configure_wandb_compatibility()

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  motion_file: str | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # Set EGL device to match the CUDA device.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # Set seed to have diversity in different processes.
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    if not cfg.motion_file:
      raise ValueError("For tracking tasks, --motion-file must be set ...")
    motion_path = Path(cfg.motion_file).expanduser().resolve()
    if not motion_path.exists():
      raise FileNotFoundError(f"Motion file not found: {motion_path}")
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = str(motion_path)
    print(f"[INFO] Using motion file: {motion_cmd.motion_file}")

    # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")

  # Enable NaN guard if requested.
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  env = ManagerBasedRlEnv(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  log_root_path = log_dir.parent  # Go up from specific run dir to experiment dir.

  resume_path: Path | None = None
  if cfg.agent.resume:
      # Load checkpoint from local filesystem.
      resume_path = get_checkpoint_path(
        log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
      )

  # Only record videos on rank 0 to avoid multiple workers writing to the same files.
  if cfg.video and rank == 0:
    env = VideoRecorder(
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner

  runner_kwargs = {}
  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)

  runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))

  # Only write config files from rank 0 to avoid race conditions.
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
  )

  env.close()


def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  # Create log directory once before launching workers.
  log_root_path = Path("logs") / "rsl_rl" / args.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    run_train(task_id, args, log_dir)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    # Configure torchrunx logging directory.
    # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # User specified a value via flag (could be "" to disable).
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # Default: put logs in training directory.
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir)


def main():
  # --task chooses the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import centaur_rl.tasks  # noqa: F401  (registers Centaur-* tasks)

  all_tasks = sorted(list_tasks())
  tasks_help = "Available tasks:\n" + "\n".join(f"  {t}" for t in all_tasks)

  from centaur_rl.tasks.Multi_Policy.pipeline import CENTAUR_PIPELINE_TASK_ID, PIPELINE_TASK_ID

  # Pull --task NAME / --task=NAME out of argv; everything else goes to tyro.
  # `--multi-Gait_straight_flat_SGS` is shorthand for `--task Multi-Gait_straight_flat_SGS`,
  # `--centaur` for `--task Centaur_straight_flat_SGS` (upper body: stand -> walk).
  pipeline_flag = "--" + PIPELINE_TASK_ID[0].lower() + PIPELINE_TASK_ID[1:]
  argv: list[str] = []
  for a in sys.argv[1:]:
    if a == pipeline_flag:
      argv += ["--task", PIPELINE_TASK_ID]
    elif a == "--centaur":
      argv += ["--task", CENTAUR_PIPELINE_TASK_ID]
    else:
      argv.append(a)
  chosen_task: str | None = None
  remaining_args: list[str] = []
  i = 0
  while i < len(argv):
    if argv[i] == "--task":
      chosen_task = argv[i + 1] if i + 1 < len(argv) else None
      i += 2
    elif argv[i].startswith("--task="):
      chosen_task = argv[i].split("=", 1)[1]
      i += 1
    else:
      remaining_args.append(argv[i])
      i += 1

  if chosen_task is None:
    if any(a in ("-h", "--help") for a in remaining_args):
      print(f"usage: {sys.argv[0]} --task TASK [options]\n\n{tasks_help}")
      print("\nRun with --task TASK --help for that task's options.")
      sys.exit(0)
    print(f"error: --task is required\n\n{tasks_help}")
    sys.exit(2)
  if chosen_task not in all_tasks:
    print(f"error: unknown task '{chosen_task}'\n\n{tasks_help}")
    sys.exit(2)

  # Multi-gait pipeline: one command runs every stage (each as its own train.py process).
  if chosen_task == PIPELINE_TASK_ID:
    from centaur_rl.tasks.Multi_Policy.orchestrator import main_pipeline

    main_pipeline(remaining_args)
  if chosen_task == CENTAUR_PIPELINE_TASK_ID:
    from centaur_rl.tasks.Multi_Policy.orchestrator import main_pipeline

    main_pipeline(remaining_args, centaur=True)

  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" --task {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
