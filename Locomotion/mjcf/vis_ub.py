"""Visualise centaur_ub_train.xml (active upper body) with the arms on random poses.

The arm poses come from the same joint-space sampler training uses
(mdp.ArmTargetSampler), so what you see is what the walk policy carries:
a new pose every --period s, reached along a minimum-jerk path. Red / blue spheres are
where the right / left hands end up; the small green sphere is the whole-body centre of mass
(projected onto the ground as well).

    python mjcf/vis_ub.py                    # kinematic: base held in the stance, arms move
    python mjcf/vis_ub.py --physics          # simulate; PD holds legs + waist, arms track the pose
    python mjcf/vis_ub.py --physics --fix-base   # simulate with the base pinned in the air
    python mjcf/vis_ub.py --scale 0.25       # workspace size at the start of training
    python mjcf/vis_ub.py --waist-pitch -0.3 # waist pitch (rad): + leans the torso back, - forward

Keys (viewer window): SPACE = new arm pose now, N = toggle arm motion on/off.
Run with the training venv (mjlab + torch), from the repo root or from mjcf/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from centaur_rl.assets.robots.centaur.centaur_constants import KNEE_BEND, KNEE_FLEX_SIGN  # noqa: E402
from centaur_rl.assets.robots.centaur.centaur_ub_constants import (  # noqa: E402
  ARM_EFFORT_LIMIT,
  ARM_JOINTS,
  HAND_SITES,
  LEG_EFFORT_LIMIT,
  NECK_EFFORT_LIMIT,
  NECK_JOINTS,
  WAIST_EFFORT_LIMIT,
  WAIST_JOINTS,
)
from centaur_rl.tasks.Multi_Policy.mdp.arm_command import (  # noqa: E402
  ArmPoseCommandCfg,
  ArmTargetSampler,
  min_jerk,
)

MODEL_PATH = Path(__file__).with_name("centaur_ub_train.xml")
BASE_POS = (0.0, 0.0, 0.62)

# (kp, kd, armature, effort limit) per joint group: the training actuators
# (centaur_ub_constants.py). kd goes in as joint damping, which MuJoCo integrates
# implicitly, so the stiff wrist joints stay stable without mjlab's actuator setup.
GAINS = {
  "leg": (250.0, 8.0, 0.025, LEG_EFFORT_LIMIT),
  "waist": (400.0, 20.0, 0.05, WAIST_EFFORT_LIMIT),
  "arm": (100.0, 8.0, 0.02, ARM_EFFORT_LIMIT),
  "neck": (100.0, 3.0, 0.01, NECK_EFFORT_LIMIT),
}


def joint_group(name: str) -> str:
  if name in WAIST_JOINTS:
    return "waist"
  if name in NECK_JOINTS:
    return "neck"
  if name[:2] in ("r_", "l_"):
    return "arm"
  return "leg"


def stance(model: mujoco.MjModel, waist_pitch: float) -> np.ndarray:
  qpos = model.qpos0.copy()
  qpos[0:3] = BASE_POS
  qpos[3:7] = (1, 0, 0, 0)
  for leg, s in KNEE_FLEX_SIGN.items():
    qpos[model.joint(f"{leg}_2").qposadr[0]] = -0.5 * KNEE_BEND * s
    qpos[model.joint(f"{leg}_3").qposadr[0]] = KNEE_BEND * s
  # Torso_2 (axis -y): + leans the torso backward, - forward.
  qpos[model.joint("Torso_2").qposadr[0]] = waist_pitch
  return qpos


def add_sphere(scn, pos, radius, rgba) -> None:
  if scn.ngeom >= scn.maxgeom:
    return
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                      np.asarray(pos, dtype=np.float64), np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
  scn.ngeom += 1


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--physics", action="store_true", help="simulate (PD control) instead of kinematic")
  ap.add_argument("--fix-base", action="store_true", help="with --physics: pin the base in the air")
  ap.add_argument("--period", type=float, default=5.0, help="s between arm poses (training: 5 s = 250 steps)")
  ap.add_argument("--scale", type=float, default=1.0, help="workspace scale (training ramps 0.25 -> 1)")
  ap.add_argument("--waist-pitch", type=float, default=0.0, help="waist pitch target (rad)")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  torch.manual_seed(args.seed)

  model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
  data = mujoco.MjData(model)
  cfg = ArmPoseCommandCfg(arm_joints=ARM_JOINTS, hand_sites=HAND_SITES, neck_joints=NECK_JOINTS)
  sampler = ArmTargetSampler(model, cfg)

  # Joint bookkeeping (all hinges after the free joint).
  hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
  qadr = np.array([model.jnt_qposadr[j] for j in hinges])
  dadr = np.array([model.jnt_dofadr[j] for j in hinges])
  groups = [joint_group(model.joint(j).name) for j in hinges]
  kp = np.array([GAINS[g][0] for g in groups])
  lim = np.array([GAINS[g][3] for g in groups])
  model.dof_damping[dadr] = [GAINS[g][1] for g in groups]
  model.dof_armature[dadr] = [GAINS[g][2] for g in groups]
  arm_qadr = {s: np.array([model.joint(n).qposadr[0] for n in ARM_JOINTS[s]]) for s in sampler.sides}

  q_ref = stance(model, args.waist_pitch)
  arm_q = {s: sampler.nominal_q[s].numpy().astype(np.float64) for s in sampler.sides}
  for s in sampler.sides:
    q_ref[arm_qadr[s]] = arm_q[s]
  data.qpos[:] = q_ref
  mujoco.mj_forward(model, data)

  state = {"t_pose": 0.0, "T": 1.0, "q0": dict(arm_q), "q1": dict(arm_q), "targets_b": {}, "moving": True,
           "new_pose": True}

  def new_pose(now: float) -> None:
    for s in sampler.sides:
      q = sampler.sample(s, 1, args.scale)
      state["q0"][s] = current_arm(s)
      state["q1"][s] = q[0].numpy().astype(np.float64)
      state["targets_b"][s] = sampler.hand_pos(s, q)[0].numpy()
    fast = np.random.rand() < cfg.fast_move_prob
    state["T"] = cfg.fast_move_time if fast else np.random.uniform(*cfg.move_time_range)
    state["t_pose"] = now
    print(f"[t={now:6.1f}s] new arm pose, move {state['T']:.2f} s{' (fast)' if fast else ''}")

  def current_arm(s: str) -> np.ndarray:
    a = min_jerk(torch.tensor((data.time - state["t_pose"]) / state["T"])).item()
    return state["q0"][s] + (state["q1"][s] - state["q0"][s]) * a

  def key_callback(key: int) -> None:
    if key == ord(" "):
      state["new_pose"] = True
    elif key in (ord("N"), ord("n")):
      state["moving"] = not state["moving"]
      print(f"arm motion {'on' if state['moving'] else 'off'}")

  torso = model.body("Torso_2").id
  com_body = model.body("base_link").id
  with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    viewer.opt.geomgroup[2] = 1
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 4.0, 135, -20
    viewer.cam.lookat[:] = (0.0, 0.0, 0.7)
    next_pose = 0.0
    while viewer.is_running():
      t0 = time.perf_counter()
      if state["new_pose"] or (state["moving"] and data.time >= next_pose):
        new_pose(data.time)
        next_pose = data.time + args.period
        state["new_pose"] = False
      for s in sampler.sides:
        q_ref[arm_qadr[s]] = current_arm(s)

      if args.physics:
        frc = np.clip(kp * (q_ref[qadr] - data.qpos[qadr]), -lim, lim)
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dadr] = frc
        if args.fix_base:
          data.qpos[0:7] = q_ref[0:7]
          data.qvel[0:6] = 0.0
        mujoco.mj_step(model, data)
      else:
        data.qpos[:] = q_ref
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        data.time += model.opt.timestep

      # Markers: hand goals (torso frame -> world), centre of mass and its ground shadow.
      scn = viewer.user_scn
      scn.ngeom = 0
      R, p = data.xmat[torso].reshape(3, 3), data.xpos[torso]
      for s, rgba in (("r", (1, 0.2, 0.2, 0.8)), ("l", (0.2, 0.4, 1, 0.8))):
        if s in state["targets_b"]:
          add_sphere(scn, p + R @ state["targets_b"][s], 0.035, rgba)
      com = data.subtree_com[com_body]
      add_sphere(scn, com, 0.04, (0.1, 0.9, 0.2, 0.9))
      add_sphere(scn, (com[0], com[1], 0.01), 0.03, (0.1, 0.9, 0.2, 0.5))
      viewer.sync()

      dt = model.opt.timestep - (time.perf_counter() - t0)
      if dt > 0:
        time.sleep(dt)


if __name__ == "__main__":
  main()
