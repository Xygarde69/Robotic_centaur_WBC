"""Centaur with an active upper body (waist, neck, two 6-DoF arms): `centaur_ub_train.xml`.

The legs-only robot in centaur_constants.py is untouched (every existing policy uses it).
This variant shares its frame, foot geometry, knee directions and default leg stance.

Upper body (all joints zero = CAD pose: torso upright, arms straight out sideways):
  Torso_1  waist yaw   (vertical axis)      policy-controlled
  Torso_2  waist pitch (lateral axis)       policy-controlled; carries both arms + neck
  Neck_2, Neck_1                            PD-held at 0
  r_h1..r_h6, l_h1..l_h6                    PD-tracked IK targets (mdp.ArmPoseCommand)

Torque limits are the actuators' effort_limit: the builder strips the CAD's joint-level
actuatorfrcrange (120 Nm legs, 40 Nm upper body) from this model. Sim-only robot, so the
limits are sized to what the motions need, not to a real motor:
  arms 80 Nm   gravity alone puts 33 Nm on the shoulder (r_h2) with the arm raised
  waist 200 Nm both arms reaching forward put ~80 Nm of static load on the waist pitch
  legs 400 Nm  as the multi-gait task intends (EFFORT_LIMIT there)
Leg stiffness is 250 (150 in the legs-only model): at kp 150 the 58 kg robot sagged
0.2-0.3 rad in the welded-upper-body tests (centaur_constants.py).
Nothing in the upper body collides (no self-collision either): only the foot spheres do.
"""

from pathlib import Path

import mujoco

from centaur_rl import REPO_ROOT
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .centaur_constants import CALF_ONLY_COLLISION, INIT_STATE, get_assets

CENTAUR_UB_XML: Path = REPO_ROOT / "mjcf" / "centaur_ub_train.xml"
assert CENTAUR_UB_XML.exists(), f"{CENTAUR_UB_XML} missing: run `python mjcf/build_train_xml.py`"

LEG_JOINTS = r"(FR|FL|RR|RL)_[123]"
WAIST_JOINTS = ("Torso_1", "Torso_2")  # yaw, pitch
NECK_JOINTS = ("Neck_2", "Neck_1")
ARM_JOINTS = {
  "r": tuple(f"r_h{i}" for i in range(1, 7)),
  "l": tuple(f"l_h{i}" for i in range(1, 7)),
}
HAND_SITES = {"r": "r_hand", "l": "l_hand"}
TORSO_BODY = "Torso_2"
UPPER_BODY_ROOT = "Torso_1"

# Joints the policy drives (actions, joint observations, joint penalties), in this order.
POLICY_JOINTS = (LEG_JOINTS, *WAIST_JOINTS)

LEG_EFFORT_LIMIT = 400.0
WAIST_EFFORT_LIMIT = 200.0
ARM_EFFORT_LIMIT = 80.0
NECK_EFFORT_LIMIT = 40.0


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(CENTAUR_UB_XML))
  floor = spec.geom("floor")
  if floor is not None:
    spec.delete(floor)
  spec.assets = get_assets(spec.meshdir)
  return spec


ACTUATOR_HIP = BuiltinPositionActuatorCfg(
  target_names_expr=(r"(FR|FL|RR|RL)_1",), stiffness=250.0, damping=8.0,
  effort_limit=LEG_EFFORT_LIMIT, armature=0.02,
)
ACTUATOR_THIGH = BuiltinPositionActuatorCfg(
  target_names_expr=(r"(FR|FL|RR|RL)_2",), stiffness=250.0, damping=8.0,
  effort_limit=LEG_EFFORT_LIMIT, armature=0.02,
)
ACTUATOR_CALF = BuiltinPositionActuatorCfg(
  target_names_expr=(r"(FR|FL|RR|RL)_3",), stiffness=250.0, damping=8.0,
  effort_limit=LEG_EFFORT_LIMIT, armature=0.03,
)
# Waist: carries ~22 kg (upper-body pitch inertia ~1 kg m^2 about Torso_2), so kp 400 is
# ~20 rad/s, damping ratio ~0.5.
ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
  target_names_expr=WAIST_JOINTS, stiffness=400.0, damping=20.0,
  effort_limit=WAIST_EFFORT_LIMIT, armature=0.05,
)
# Arms: kp 200, soft on purpose so the arms ease into each new random pose instead of
# snapping (sag under the 33 Nm raised-arm gravity load is accepted).
ACTUATOR_ARM = BuiltinPositionActuatorCfg(
  target_names_expr=(*ARM_JOINTS["r"], *ARM_JOINTS["l"]), stiffness=200.0, damping=8.0,
  effort_limit=ARM_EFFORT_LIMIT, armature=0.02,
)
ACTUATOR_NECK = BuiltinPositionActuatorCfg(
  target_names_expr=NECK_JOINTS, stiffness=100.0, damping=3.0,
  effort_limit=NECK_EFFORT_LIMIT, armature=0.01,
)

UB_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=INIT_STATE.pos,
  joint_pos={**INIT_STATE.joint_pos, r"(Torso|Neck)_[12]": 0.0, r"[rl]_h[1-6]": 0.0},
  joint_vel={".*": 0.0},
)

CENTAUR_UB_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(ACTUATOR_HIP, ACTUATOR_THIGH, ACTUATOR_CALF, ACTUATOR_WAIST, ACTUATOR_ARM, ACTUATOR_NECK),
  soft_joint_pos_limit_factor=0.9,
)


def get_centaur_ub_robot_cfg() -> EntityCfg:
  """Fresh config of the Centaur with the active upper body."""
  return EntityCfg(
    init_state=UB_INIT_STATE,
    collisions=(CALF_ONLY_COLLISION,),
    spec_fn=get_spec,
    articulation=CENTAUR_UB_ARTICULATION,
  )


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_centaur_ub_robot_cfg())
  viewer.launch(robot.spec.compile())
