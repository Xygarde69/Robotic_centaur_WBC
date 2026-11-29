"""Gamepad driving for play: L1/R1 turn, R2/L2 speed up / slow down.

Reads the Linux joystick API (/dev/input/js*) through tools/dualsense.py, no extra
packages. Any pad exposing BTN_TL / BTN_TR works for turning (DualSense, Xbox, ...); the
analog triggers (ABS_RZ = R2, ABS_Z = L2) change the speed when the pad has them. The
pad's user needs read access to /dev/input (group "input").

Turn: the stick position s in [-1, 1] ramps while a shoulder button is held and returns to
0 when both are released. The commanded curvature is s * kappa_max(v) with
kappa_max = min(1 / r_min, a_lat_max / v^2) (the refine curriculum's tightest radius and
lateral-acceleration cap), and ang_z = v * curvature, as in training.

Speed: starts at the episode's commanded speed (--speed, or the sampled one) and changes at
accel * R2 - decel * L2 (m/s^2, trigger travel in [0, 1]), clamped to the task's trained
speed range. It carries over episode resets.
"""

from __future__ import annotations

import sys

import torch

from centaur_rl.tasks.Multi_Policy.tools import dualsense as ds


class JoystickTurn:
  """Callable (command, dt) -> None; installed as GaitCommand.joystick."""

  def __init__(self, speed_range: tuple[float, float], accel: float = 1.0, decel: float = 1.5,
               ramp_time: float = 1.5, release_time: float = 0.5):
    self.pad = ds.Gamepad(required_buttons=(ds.BTN_TL, ds.BTN_TR))
    self.speed_range = speed_range
    self.accel, self.decel = accel, decel  # m/s^2 at full R2 / full L2
    self.ramp_time = ramp_time  # s from 0 to full lock while held
    self.release_time = release_time  # s from full lock back to 0 after release
    self.s = 0.0
    self.v: float | None = None  # taken from the command on the first step
    self._since_print = 0.0
    lo, hi = speed_range
    print(f"[INFO]: Joystick {self.pad.name} ({self.pad.path}): L1/R1 = turn left/right, "
          f"R2/L2 = speed up/down ({lo:.2f}-{hi:.2f} m/s)")

  def __call__(self, command, dt: float) -> None:
    pad = self.pad
    pad.poll()
    lo, hi = self.speed_range
    if self.v is None:
      self.v = float(command.speed[0])
    r2, l2 = pad.trigger(ds.ABS_RZ), pad.trigger(ds.ABS_Z)
    self.v = min(max(self.v + (self.accel * r2 - self.decel * l2) * dt, lo), hi)
    ids = torch.arange(command.num_envs, device=command.device)
    command._set_speed(ids, torch.full((command.num_envs,), self.v, device=command.device))

    left, right = pad.pressed(ds.BTN_TL), pad.pressed(ds.BTN_TR)
    if left != right:
      self.s += (1.0 if left else -1.0) * dt / self.ramp_time
    elif not left:
      step = dt / self.release_time
      self.s = max(0.0, self.s - step) if self.s > 0 else min(0.0, self.s + step)
    self.s = max(-1.0, min(1.0, self.s))
    command.set_stick_turn(self.s)

    self._since_print += dt
    if self._since_print >= 0.25:
      self._since_print = 0.0
      w = float(command.yaw_rate[0])
      r = "straight" if abs(w) < 1e-3 else f"radius {self.v / abs(w):.1f} m"
      print(f"\r[pad] speed {self.v:.2f} m/s  stick {self.s:+.2f}  yaw rate {w:+.2f} rad/s  {r}        ",
            end="", file=sys.stdout, flush=True)

  def close(self) -> None:
    self.pad.close()


def attach(env, speed_range: tuple[float, float] | None = None) -> JoystickTurn:
  """Install a JoystickTurn on the env's gait command (refine tasks only). speed_range:
  the trained range the triggers may move within (default: the command's own range)."""
  term = env.unwrapped.command_manager.get_term("gait")
  if not term.cfg.turn_radii:
    raise ValueError("--joystick needs a Refine task (the only phase trained with turns)")
  pad = JoystickTurn(speed_range or tuple(term.cfg.speed_range))
  term.joystick = pad
  return pad
