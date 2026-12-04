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

## Jump gallop (walls)

Task `Multi-Gait-UB_straight_flat_SGS-Jump_gallop-Refine`, the stage after `gallop-refine`
in the centaur pipeline (`gaits.JUMP_GALLOP`, `mdp/obstacles.py`, `rewards/jump_gallop_ub.py`).

- **Init (`expand`)**: the gallop-refine actor and critic, input layers widened with
  zero-weight columns for the new terms appended at the end (actor 71 -> 272, critic
  144 -> 349). At iteration 0 it gallops exactly like the gallop. Critic warmup 10 (the
  critic is inherited too: 50 jolted v3-v5 at the unfreeze, 0 jolted v8 at iteration 0), std floor 0.35, normalizer counts capped at 2M so the new inputs' statistics adapt.
- **Actor inputs**: `height_scan`, 200 rays: 2 rows parallel to the roll axis (15 cm
  apart, y -0.075 / 0.075 m) of 100 rays at 6 cm, 0.2 to 6.14 m ahead; base height above
  each hit, no noise; and
  `reserved`, one spare input (zeros, no function yet). Critic: the same, plus
  `wall_state` (distance to the near face, wall height, wall thickness, jump phase).
- **Walls**: 3 m long, placed on the path the centaur is actually running: the arc
  through the base along its running direction (EMA of the horizontal velocity, tau
  0.5 s) with the measured curvature (EMA of yaw rate / speed), not the commanded
  radius. Until a wall's near face is 8.14 m ahead (beyond the 6.14 m scan) it is
  re-placed on the current arc every step, perpendicular to the path, then wall and arc
  lock. Gap between walls (arc length, and to the first one) = U(20, 30) m x v_cmd / 6 m/s.
  Thickness 0.20-0.50 m and height 0.30-0.7 m per wall, drawn independently (no
  thickness x height cap). Thickness is the wall geom's per-env size.
- **SGS (continuous, `JumpSGS`)**: frontiers on speed (6-12 m/s, starts at 8, step 0.25),
  height (0.30-0.7 m, starts 0.30, step 0.035), thickness (0.20-0.50 m, starts 0.20, step 0.05; no frontier moves before iteration 300) and turn
  curvature (0-0.109 1/m, i.e. down to r 9.2 m, starts straight, step 0.01; random
  direction), with v^2 / r <= 0.4 g. Half the
  episodes push one open axis to F + U(0, step); the rest replay uniform below the
  frontiers. Outcomes are per wall: cleared with speed and yaw rate tracked since it
  was placed = success; the episode failing while it is pending = failure (time-out: no
  outcome). An axis steps up at >= 0.65 success over >= 50 of its frontier walls.
- **Collisions**: only foot-ground and foot-wall (wall contype 0 / conaffinity 1).
- **Terminations**: the base more than 1.5 m off the locked arc. A foot touching a wall
  does not end the episode: wall_hit -150 x event once per wall (-3), and that wall
  counts as failed (no wall_cleared).
- **Jump phase**: starts when the gallop clock enters its flight window (every leg in
  its swing window; the feet need not be up yet) inside the take-off zone: base to the
  near face within 0.6 m of d* = v_cmd * sqrt(2 (h + 0.05) / g) + 0.35 m. Ends 0.6 m past
  the far face. The clock holds in its flight window while every foot is up, and runs on
  at touchdown. foot_suspension, unscheduled_flight and flight_duration are off, and
  track_linear_velocity's v_z term is off.
- **Phase lock** (2026-12-04): from a wall's placement to the take-off point, the clock's
  stride frequency is steered (within +-15% of f(v_cmd) and the gait's f range; held
  for the last 0.3 s) so the centre of a flight window arrives at d*: a rider "seeing a
  stride". Without it 20-35% of walls never opened a jump phase (the flight window
  missed the 1.2 m take-off zone); with it, ~0%. Stub-clock test: phase error at d*
  ~0.02 cycle, frequency change 2-5% on a steady approach. Metric: takeoff_phase_err.
- **New rewards**: jump_takeoff +4.0 (rising part of the jump: clamp(v_z / v_z*, 0, 1),
  v_z* = sqrt(2 g (h + 0.05))), wall_hit -200 x event (once per wall), action_rate_l2
  x0.25, joint_acc_l2 x0.25 and torque_l2 x0.5 in the jump phase, jump_tilt +2.0 (exp(-(pitch - target)^2 / 0.1^2); target nose-up
  theta* while rising, nose-down -theta* while falling, theta* = atan(sqrt(2 g (h + 0.05))
  / v_cmd)), jump_limbs +1.0 (tanh(knee opening difference / 0.3 rad); rising: fore
  knees more folded than hind +, falling: flipped), wall_cleared +40 x event (base past
  the far face, inside the path), landing_impact -0.5 (> 3 BW, jump phase + 0.3 s),
  jump_hip_roll -2.0 (jump phase: sum of squared hip ab/ad angles <leg>_1, so the legs
  tuck instead of rolling out), jump_lava -2.0 (per foot on the ground while the base is
  between the take-off point d* and 0.6 m past the far face: "the floor is lava"). Weights as of 2026-12-04 (2026-12-03: jump terms were
  half; before that wall_hit was -150 and jump terms a quarter).
