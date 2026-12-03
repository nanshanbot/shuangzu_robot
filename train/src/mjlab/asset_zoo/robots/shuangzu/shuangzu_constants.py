"""Asset configuration for the six-joint Shuangzu biped."""

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import GeomCfg

SHUANGZU_XML = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "shuangzu" / "robot.xml"

# Right precedes left in the XML. Keep foot sensors and rewards in that order.
SHUANGZU_FOOT_SITES = ("right_foot", "left_foot")
SHUANGZU_FOOT_GEOMS = ("R3_link_collision_0", "L3_link_collision_0")


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(SHUANGZU_XML))


def get_shuangzu_robot_cfg() -> EntityCfg:
  """Load the supplied model with its six XML position actuators."""
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      # Height measured at the configured joint angles, with 3 mm of clearance.
      pos=(0.0, 0.0, 0.695),
      joint_pos={
        ".*_hip_(pitch|roll)_joint": 0.0,
        "right_knee_joint": 0.25,
        "left_knee_joint": -0.25,
      },
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        XmlActuatorCfg(target_names_expr=(".*_joint",), command_field="position"),
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
    # Use the foot friction coefficients for ground contacts.
    geoms=(GeomCfg(geom_names_expr=SHUANGZU_FOOT_GEOMS, priority=1),),
  )
