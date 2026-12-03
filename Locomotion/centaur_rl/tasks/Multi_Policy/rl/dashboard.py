"""Console dashboard for training (replaces rsl_rl's one-line-per-value printout).

Every logged value is shown, in category panels laid side by side (masonry: each panel
goes into the currently shortest column; as many columns as the terminal fits):
  header         iteration, run, s/it, steps/s, elapsed, ETA (full width)
  Train          mean reward, episode length, action std, learning rate, losses
  Curriculum     Curriculum/*: frontiers as "axis value (success)", the other values
  Episode ends   Episode_Termination/* as a share of all endings
  Rewards: ...   Episode_Reward/* split into task / clock / forces / posture / feet /
                 regularisation / upper body / jump (+ other), each with its sum
  Metrics: ...   Metrics/* and Episode_Metrics/* split into tracking / gait / forces /
                 effort / obstacle / arm (+ other)

TensorBoard / W&B logging is unchanged. CENTAUR_FULL_LOG=1 prints rsl_rl's original
output instead.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import statistics
import time

import torch

PANEL = 32  # visible characters per panel
GAP = " | "
BOLD, RESET = "\033[1m", "\033[0m"

# (panel title, regex on the term name); first match wins, unmatched -> "other".
REWARD_GROUPS = (
  ("task", r"^track_"),
  ("jump", r"^(jump_|wall_|landing_)"),
  ("clock", r"^(foot_gait|touchdown_timing|footfall_sequence|excess_contact|foot_suspension|"
            r"unscheduled_flight|flight_duration|feet_air_time)"),
  ("forces", r"^(grf_|vertical_impulse|propulsion)"),
  ("posture", r"^(body_|angular_momentum|pose)"),
  ("feet", r"^foot_"),
  ("upper body", r"^(torso_|com_|waist_|arm_|hand_)"),
  ("regularisation", r"^(is_|joint_|action_|torque_)"),
)
METRIC_GROUPS = (
  ("obstacle", r"^Metrics/obstacle/"),
  ("arm", r"^Metrics/arm_pose/"),
  ("tracking", r"(error_vel|speed_error|tracking)"),
  ("gait", r"(gait_|duty|flight|footfall|unscheduled)"),
  ("forces", r"(grf_|impulse)"),
  ("effort", r"(torque|power|action_acc|angular_momentum)"),
)


def _fmt(v: float) -> str:
  a = abs(v)
  if a >= 1000:
    return f"{v:.0f}"
  if a >= 100:
    return f"{v:.1f}"
  if a >= 1e-3 or a == 0:
    return f"{v:.3f}"
  return f"{v:.1e}"


def _means(ep_extras: list[dict]) -> dict[str, float]:
  out: dict[str, float] = {}
  if not ep_extras:
    return out
  for key in ep_extras[0]:
    vals = []
    for info in ep_extras:
      if key not in info:
        continue
      v = info[key]
      v = v if isinstance(v, torch.Tensor) else torch.tensor([float(v)])
      vals.append(v.reshape(-1).float().cpu())
    if vals:
      out[key] = float(torch.cat(vals).mean())
  return out


def _row(name: str, val: str) -> str:
  name = name[: PANEL - len(val) - 1]
  return f"{name:<{PANEL - len(val)}}{val}"


def _panel(title: str, rows: list[tuple[str, str]], note: str = "") -> list[str]:
  head = f"{title} {note}".strip() if note else title
  head = head[:PANEL]
  return [BOLD + f"{head:<{PANEL}}" + RESET, "-" * PANEL] + [_row(n, v) for n, v in rows]


def _layout(panels: list[list[str]], width: int) -> list[str]:
  ncols = max(1, (width + len(GAP)) // (PANEL + len(GAP)))
  cols: list[list[str]] = [[] for _ in range(ncols)]
  for p in panels:
    c = min(range(ncols), key=lambda i: len(cols[i]))
    if cols[c]:
      cols[c].append("")
    cols[c].extend(p)
  height = max(len(c) for c in cols)
  blank = " " * PANEL
  lines = []
  for r in range(height):
    cells = []
    for c in cols:
      cell = c[r] if r < len(c) else blank
      cells.append(cell if cell else blank)
    lines.append(GAP.join(cells).rstrip())
  return lines


def _split(items: list[tuple[str, float]], groups, key=lambda k: k) -> list[tuple[str, list[tuple[str, float]]]]:
  out: dict[str, list[tuple[str, float]]] = {g: [] for g, _ in groups}
  out["other"] = []
  for k, v in items:
    for g, pat in groups:
      if re.search(pat, key(k)):
        out[g].append((k, v))
        break
    else:
      out["other"].append((k, v))
  return [(g, kv) for g, kv in out.items() if kv]


def render(logger, kw: dict, extras: dict[str, float], width: int) -> str:
  it, start_it, total_it = kw["it"], kw["start_it"], kw["total_it"]
  it_time = kw["collect_time"] + kw["learn_time"]
  size = logger.cfg["num_steps_per_env"] * logger.num_envs * logger.gpu_world_size
  done = it + 1 - start_it
  eta = logger.tot_time / max(done, 1) * (total_it - start_it - done)
  hms = lambda s: time.strftime("%H:%M:%S", time.gmtime(s))  # noqa: E731
  run = logger.cfg.get("run_name") or ""
  head = (f" it {it}/{total_it} | {run} | {it_time:.2f} s/it | {size / max(it_time, 1e-9) / 1e3:.0f}k steps/s"
          f" | elapsed {hms(logger.tot_time)} | ETA {hms(eta)} ")
  panels: list[list[str]] = []

  # Train.
  train = []
  if len(logger.rewbuffer) > 0:
    train += [("reward", _fmt(statistics.mean(logger.rewbuffer))),
              ("episode length", _fmt(statistics.mean(logger.lenbuffer)))]
  train += [("action std", _fmt(kw["action_std"].mean().item())), ("learning rate", f"{kw['learning_rate']:.1e}")]
  train += [(f"loss {k}", _fmt(v)) for k, v in kw["loss_dict"].items()]
  panels.append(_panel("Train", train))

  cur, end, rew, met = [], [], [], []
  for k, v in extras.items():
    if k.startswith("Curriculum/"):
      cur.append((k.split("/")[-1], v))
    elif k.startswith("Episode_Termination/"):
      end.append((k.split("/")[-1], v))
    elif k.startswith("Episode_Reward/"):
      rew.append((k.split("/")[-1], v))
    else:
      met.append((k, v))

  # Curriculum: frontier_<axis> with frontier_success_<axis> (and finished_<axis>).
  if cur:
    d = dict(cur)
    used, front = set(), []
    for name in d:
      if not name.startswith("frontier_") or name.startswith("frontier_success_"):
        continue
      axis = name[len("frontier_"):]
      if f"frontier_success_{axis}" not in d:
        continue
      fin = " done" if d.get(f"finished_{axis}", 0.0) > 0.5 else ""
      front.append((axis, f"{_fmt(d[name])} ({d[f'frontier_success_{axis}']:.0%}){fin}"))
      used |= {name, f"frontier_success_{axis}", f"finished_{axis}"}
    rest = [(n, _fmt(v)) for n, v in cur if n not in used]
    if front:
      panels.append(_panel("Curriculum", front, "frontier (succ)"))
      if rest:
        panels.append(_panel("Curriculum: other", rest))
    else:
      panels.append(_panel("Curriculum", rest))

  if end:
    total = sum(v for _, v in end) or 1.0
    panels.append(_panel("Episode ends", [(n, f"{v / total:.0%}") for n, v in sorted(end, key=lambda kv: -kv[1])]))

  if rew:
    pos = sum(v for _, v in rew if v > 0)
    neg = sum(v for _, v in rew if v < 0)
    panels[0] = _panel("Train", train + [("rewards +", _fmt(pos)), ("rewards -", _fmt(neg))])
    for g, kv in _split(rew, REWARD_GROUPS):
      kv = sorted(kv, key=lambda x: -x[1])
      panels.append(_panel(f"Rewards: {g}", [(n, _fmt(v)) for n, v in kv], f"{_fmt(sum(v for _, v in kv))}"))

  if met:
    for g, kv in _split(met, METRIC_GROUPS):
      names = [k.split("/")[-1] for k, _ in kv]
      rows = sorted((n, _fmt(v)) for n, (_, v) in zip(names, kv))
      panels.append(_panel(f"Metrics: {g}", rows))

  lines = [BOLD + head.center(width, "=") + RESET]
  lines += _layout(panels, width)
  lines.append("=" * width)
  return "\n".join(lines)


def install(logger) -> None:
  """Wrap logger.log: TensorBoard logging as before, the console gets the dashboard."""
  if os.environ.get("CENTAUR_FULL_LOG", "0") == "1":
    return
  original = logger.log

  def log(*args, **kw):
    extras = _means(logger.ep_extras)  # before the original clears them
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      original(*args, **kw)
    if logger.writer is None:  # not the logging rank
      return
    try:
      width = max(PANEL, min(shutil.get_terminal_size((140, 40)).columns, 240))
      print(render(logger, kw, extras, width), flush=True)
    except Exception as e:  # the dashboard must never kill a run
      print(buf.getvalue())
      print(f"[dashboard] fell back to the full log: {e}")

  logger.log = log
