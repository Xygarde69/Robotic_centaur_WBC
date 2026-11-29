# Centaur: active upper body (stand -> walk -> trot -> canter -> gallop)

The legs-only multi-gait pipeline (`Multi-Gait_straight_flat_SGS`) and its policies are
unchanged. The centaur is a separate robot model, observation layout and pipeline.

```bash
python scripts/train.py --centaur                 # stand -> stand-push -> walk -> trot -> canter -> gallop
python scripts/train.py --centaur --dry-run       # print the plan
python scripts/train.py --centaur --gaits stand   # stand only (--gaits: any contiguous subset)
python mjcf/vis_ub.py [--physics] [--scale 0.25]  # look at the model + random arm poses
```

Logs: `logs/rsl_rl/multigait_ub/<run>/`. Same pipeline options as the legs-only pipeline
(`--resume`, `--only`, `--stage-init JOB=PATH`, ...), plus `--push-iterations N`.

## Plan

| job | init | what it learns | budget |
|---|---|---|---|
| stand-refine | scratch | stand on 4 planted feet while the arms move to random poses | 1500 |
| stand-push | continue <- stand-refine | + sustained 10-80 N pushes per horizontal axis on Torso_2 | 1500 |
| walk-refine | fork <- stand-push (critic warmup 50, std floor 0.4) | the WALK gait (same clock, speeds, turns as legs-only) | 5000 |
| trot-refine | fork <- walk-refine (warmup 50, std floor 0.4) | the TROT gait | 10000 |
| canter-refine | fork <- trot-refine (warmup 50, std floor 0.4) | the CANTER gait | 10000 |
| gallop-refine | scratch (std 0.4, penalty ramp 500 it), 100 Hz | the GALLOP gait | 10000 |

Same chain as the legs-only plan, but no handoff banks / handoff stages.
Deployed: `stand` = stand-push, then each gait's refine.

## Model (`mjcf/centaur_ub_train.xml`, `centaur_ub_constants.py`)

- Built by `mjcf/build_train_xml.py` ("active" mode) next to the unchanged legs-only file.
- Waist: `Torso_1` yaw, `Torso_2` pitch (+ leans back). Policy-controlled. kp 400, 200 Nm.
- Arms `r_h1..6`, `l_h1..6`: PD-tracked random joint targets (kp 200, 80 Nm). Neck held at 0.
- Legs kp 250, 400 Nm (the CAD's joint-level `actuatorfrcrange` caps are stripped in this
  model; in the legs-only model the 120 Nm joint cap still binds).
- Nothing in the upper body collides. 58 kg total; the upper body puts the COM 12 cm ahead
  of the feet centroid in the default stance.
- Sensors: `torso_imu` on Torso_2 (gyro, accelerometer, framequat; axes = base axes at
  zero waist), `com_robot`, `com_upper` (subtreecom), hand sites `r_hand` / `l_hand`.

## Arms (`mdp/arm_ik.py`, `mdp/arm_command.py`)

- Poses are sampled in joint space, no IK per resample: 12 angles uniform in the soft
  joint limits (range x 0.9), blended from the nominal pose by the workspace scale. IK
  (`mdp/arm_ik.py`) runs once at startup, only to find the nominal (relaxed) pose.
- `ArmPoseCommand`: new arm pose every 250 policy steps (4.99 s), minimum-jerk move
  4-15 s (10% of moves 2 s), episodes start at a random pose. Workspace grows from
  25% to 100% over the first 1000 iterations of each stage.

## Network

- Actor (71): base IMU, gait command/clock/one-hot(5)/duty, leg + waist joint pos/vel (14
  each), last action (14), torso gyro (3), torso projected gravity (3). No arm state.
- Critic (144): actor terms + base lin vel, foot terms, arm joint pos/vel/target, whole-body
  and upper-body COM in the base frame.
- Actions (14): legs + waist yaw/pitch.

## Rewards

Stand (`rewards/stand_ub.py`): zero-velocity tracking, base drift from spawn, **feet air
time -10** (each lifted foot costs 1 + air time per second), foot slip -1, COM over the
four feet (+1.5), torso upright, steady torso, loose leg posture (so the legs can bend
against pushes), waist posture and torque, regularisation on legs + waist only.

Walk (`rewards/walk_ub.py`): the legs-only walk set, joint penalties limited to legs +
waist, plus torso_upright, torso_ang_vel, com_over_support (stance feet), waist_posture,
waist_torque_l2. Termination: torso tilt > 50 deg (all centaur gaits).

Trot / canter / gallop (`rewards/<gait>_ub.py`): the legs-only gait set plus the same
centaur layer as the walk (`walk_ub.add_upper_body`), except torso_upright is replaced by
**torso_accel_tilt** (+0.5, `mdp.torso_accel_tilt`): the torso pitch should match the
tilt equivalent of the forward acceleration, target = atan(a / g), where a = the base
IMU's forward (heading) acceleration (accelerometer, gravity removed) low-pass filtered
over 0.2 s. Full reward within +-2 deg of the target (gallop +-10 deg), exp falloff with
std 0.1 rad beyond. So: lean forward while speeding up, back while braking, upright at
steady speed (2 m/s^2 -> 11.5 deg).

Push (`mdp.SustainedPush`, stand-push only): x and y each |F| in [1, 15] N, random sign,
heading frame, held 1-4 s; upper bound ramps 10 -> 80 N over 200 iterations; the stand rewards lean the robot away from it (com_against_push).
