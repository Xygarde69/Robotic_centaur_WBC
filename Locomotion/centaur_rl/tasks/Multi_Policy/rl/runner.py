"""Runner for multi-gait stages: how a stage inherits from its parent checkpoint.

fork      (new gait)  actor weights + actor obs normalizer from the parent; critic and
                      optimizer fresh; actor frozen for critic_warmup_iterations; action
                      std raised to std_floor; actor normalizer count capped so it
                      re-adapts (and it keeps updating throughout, never frozen).
continue  (same gait) actor, critic and optimizer from the parent.
expand    (same gait, new inputs) actor AND critic from the parent, each input layer
                      widened for observation terms appended at the end of the vector:
                      the new columns of the first Linear layer are zero (the network
                      computes exactly the parent's function at the start), the obs
                      normalizer gets mean 0 / var 1 for them. Optimizer fresh; then as
                      fork: critic warmup, std floor, normalizer counts capped (actor and
                      critic) so the new inputs' statistics adapt.

Console: the compact dashboard of rl/dashboard.py (CENTAUR_FULL_LOG=1 for rsl_rl's own).
Also: loads handoff banks into the reset event, exports ONNX on every save and writes a
result JSON at the end (the orchestrator chains stages through it).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.rl.runner import MjlabOnPolicyRunner

from . import dashboard


class MultiGaitRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"):
    self.stage: dict = dict(train_cfg.pop("stage", None) or {})
    super().__init__(env, train_cfg, log_dir, device)
    self._log_dir = log_dir
    self._updates = 0
    self._actor_frozen = False
    self._warmup = 0
    self._wrap_update()
    dashboard.install(self.logger)  # compact console output (rl/dashboard.py)

  # ------------------------------------------------------------------ stage init
  def _apply_stage_init(self) -> None:
    mode = self.stage.get("init_mode", "none")
    ckpt = self.stage.get("init_checkpoint", "")
    if mode != "none":
      if not ckpt:
        raise ValueError(f"stage init_mode={mode} needs --agent.stage.init-checkpoint")
      loaded = torch.load(ckpt, map_location=self.device, weights_only=False)
      if mode == "fork":
        self.alg.load(loaded, {"actor": True}, strict=True)
        self._raise_std(float(self.stage.get("std_floor", 0.0)))
        self._cap_normalizer(int(self.stage.get("normalizer_window", 0)))
        self._warmup = int(self.stage.get("critic_warmup_iterations", 0))
      elif mode == "expand":
        self._expand_into(self.alg.actor, loaded["actor_state_dict"], "actor")
        self._expand_into(self.alg.critic, loaded["critic_state_dict"], "critic")
        self._raise_std(float(self.stage.get("std_floor", 0.0)))
        window = int(self.stage.get("normalizer_window", 0))
        self._cap_normalizer(window)
        self._cap_normalizer(window, self.alg.critic)
        self._warmup = int(self.stage.get("critic_warmup_iterations", 0))
      elif mode == "continue":
        self.alg.load(loaded, {"actor": True, "critic": True, "optimizer": True}, strict=True)
      else:
        raise ValueError(f"unknown init_mode {mode}")
      print(f"[MultiGait] {self.stage.get('name', '')}: {mode} from {ckpt}")

    banks = [b for b in str(self.stage.get("handoff_banks", "") or "").split(",") if b]
    if banks:
      prob = float(self.stage.get("handoff_prob", -1.0))
      self.env.unwrapped.gait_reset.load_banks(banks, None if prob < 0 else prob)

  def _raise_std(self, floor: float) -> None:
    if floor <= 0:
      return
    dist = getattr(self.alg.actor, "distribution", None)
    with torch.no_grad():
      if hasattr(dist, "std_param"):
        dist.std_param.clamp_(min=floor)
      elif hasattr(dist, "log_std_param"):
        dist.log_std_param.clamp_(min=float(torch.log(torch.tensor(floor))))
      else:
        print("[MultiGait] WARNING: no std parameter found; std floor not applied")
        return
    print(f"[MultiGait] action std floor {floor}")

  def _cap_normalizer(self, window: int, model=None) -> None:
    model = self.alg.actor if model is None else model
    norm = getattr(model, "obs_normalizer", None)
    if window <= 0 or norm is None or not hasattr(norm, "count"):
      return
    with torch.no_grad():
      norm.count.clamp_(max=window)
    which = "actor" if model is self.alg.actor else "critic"
    print(f"[MultiGait] {which} obs normalizer count capped at {window}")

  @staticmethod
  def _expand_into(model, parent: dict[str, torch.Tensor], which: str) -> None:
    """Load `parent` into `model`, whose observation vector is the parent's plus new
    terms at the end. Only the first Linear layer and the obs normalizer may be wider."""
    own = model.state_dict()
    if set(own) != set(parent):
      raise ValueError(f"expand {which}: state dict keys differ: {sorted(set(own) ^ set(parent))}")
    first = next(k for k in own if k.endswith(".weight") and own[k].dim() == 2)
    out: dict[str, torch.Tensor] = {}
    n_old = n_new = None
    for k, mine in own.items():
      old = parent[k].to(mine.device, mine.dtype)
      if old.shape == mine.shape:
        out[k] = old
        continue
      grow = mine.shape[-1] - old.shape[-1]
      if grow <= 0 or old.shape[:-1] != mine.shape[:-1]:
        raise ValueError(f"expand {which}: {k} {tuple(old.shape)} -> {tuple(mine.shape)} is not a widening")
      if k == first:
        fill = torch.zeros(*mine.shape[:-1], grow, device=mine.device, dtype=mine.dtype)
      elif k.startswith("obs_normalizer.") and k.split(".")[-1] in ("_mean", "_var", "_std"):
        value = 0.0 if k.endswith("_mean") else 1.0
        fill = torch.full((*mine.shape[:-1], grow), value, device=mine.device, dtype=mine.dtype)
      else:
        raise ValueError(f"expand {which}: unexpected size change in {k}")
      out[k] = torch.cat([old, fill], dim=-1)
      if k == first:
        n_old, n_new = old.shape[-1], mine.shape[-1]
    model.load_state_dict(out, strict=True)
    if n_old is None:
      print(f"[MultiGait] expand {which}: same input size, loaded as is")
    else:
      print(f"[MultiGait] expand {which}: inputs {n_old} -> {n_new} (+{n_new - n_old} zero-weight columns)")

  # ------------------------------------------------------------------ critic warmup
  def _set_actor_trainable(self, trainable: bool) -> None:
    for p in self.alg.actor.parameters():
      p.requires_grad_(trainable)
    self._actor_frozen = not trainable

  def _set_learning_rate(self, lr: float) -> None:
    self.alg.learning_rate = lr
    for group in self.alg.optimizer.param_groups:
      group["lr"] = lr

  def _wrap_update(self) -> None:
    """Critic warmup: the actor is frozen for the first `_warmup` updates.

    The learning rate is held at its configured base value during the warmup (schedule
    "fixed") and the configured schedule resumes from the base value at the first unfrozen
    update. With the actor frozen the KL between rollout and
    updated policy is ~0 (only the re-adapting obs normalizer moves it), so PPO's adaptive
    schedule raised the rate by 1.5x per minibatch to its 1e-2 cap (10x the base 1e-3).
    In gaits_v4 the first unfrozen update then ran at 1e-2 and wrecked the forked actor
    in one iteration (trot episode length 148 -> 5 steps), after which the schedule
    dropped the rate to 1e-5 and the policy recovered into falling, then standing."""
    update = self.alg.update
    base_lr = float(self.alg.learning_rate)
    schedule = self.alg.schedule

    def update_with_warmup() -> dict[str, float]:
      frozen = self._updates < self._warmup
      if frozen != self._actor_frozen:
        self._set_actor_trainable(not frozen)
        if not frozen:
          self._set_learning_rate(base_lr)
        print(f"[MultiGait] actor {'FROZEN (critic warmup)' if frozen else 'unfrozen'} "
              f"at update {self._updates} (lr {self.alg.learning_rate:.1e})")
      if frozen:
        # Fixed rate while frozen: the adaptive schedule steps the rate after every
        # minibatch, so it would still climb to the cap within each update.
        self.alg.schedule = "fixed"
        self._set_learning_rate(base_lr)
      else:
        self.alg.schedule = schedule
      out = update()
      out["actor_frozen"] = float(frozen)
      self._updates += 1
      return out

    self.alg.update = update_with_warmup  # type: ignore[method-assign]

  # ------------------------------------------------------------------ learn / save
  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    resumed = self.current_learning_iteration > 0
    if resumed:
      print("[MultiGait] resumed run: stage init skipped")
    else:
      self._apply_stage_init()
    super().learn(num_learning_iterations, init_at_random_ep_len)
    self._write_result()

  def save(self, path: str, infos=None) -> None:
    sgs = getattr(self.env.unwrapped, "sgs", None)
    infos = {**(infos or {}), "stage": self.stage, "sgs": sgs.state_dict() if sgs else None}
    super().save(path, infos)
    policy_dir = os.path.dirname(path)
    try:
      self.export_policy_to_onnx(policy_dir, "policy.onnx")
      attach_metadata_to_onnx(
        os.path.join(policy_dir, "policy.onnx"), get_base_metadata(self.env.unwrapped, "local")
      )
    except Exception as e:  # export must never kill a long run
      print(f"[MultiGait] ONNX export failed: {e}")

  def _write_result(self) -> None:
    out = self.stage.get("result_file", "")
    if not out or self.logger.writer is None:
      return
    log_dir = Path(self.logger.log_dir)
    ckpts = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    sgs = getattr(self.env.unwrapped, "sgs", None)
    result = {
      "stage": self.stage.get("name", ""),
      "log_dir": str(log_dir.resolve()),
      "final_checkpoint": str(ckpts[-1].resolve()) if ckpts else "",
      "checkpoints": {int(p.stem.split("_")[1]): str(p.resolve()) for p in ckpts},
      "iterations": self.current_learning_iteration + 1,
      "v_current": sgs.v_current if sgs else None,
      "frontier_bin": sgs.frontier if sgs else None,
      "num_bins": sgs.num_bins if sgs else None,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    print(f"[MultiGait] result -> {out}")
