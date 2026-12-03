"""Shuangzu flat-ground velocity environment configuration."""

import math

from mjlab.asset_zoo.robots.shuangzu.shuangzu_constants import (
  SHUANGZU_FOOT_GEOMS,
  SHUANGZU_FOOT_SITES,
  get_shuangzu_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .gait import (
  foot_spacing_error,
  gait_clearance,
  gait_contacts,
  gait_phase,
  walking_base_stability,
  x_hip_roll_motion,
  x_joint_gait,
)


def shuangzu_flat_env_cfg(
  play: bool = False, *, observe_base_lin_vel: bool = False
) -> ManagerBasedRlEnvCfg:
  """Track forward, lateral, and yaw velocity commands on a plane."""
  cfg = make_velocity_env_cfg()

  # Resolve foot impacts at 400 Hz while keeping the policy at 50 Hz.
  cfg.sim.mujoco.timestep = 0.0025
  cfg.sim.mujoco.ls_iterations = 50
  cfg.decimation = 8

  cfg.scene.entities = {"robot": get_shuangzu_robot_cfg()}
  cfg.scene.num_envs = 1 if play else 2048
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = (
    TerrainHeightSensorCfg(
      name="foot_height_scan",
      frame=tuple(
        ObjRef(type="site", name=site, entity="robot") for site in SHUANGZU_FOOT_SITES
      ),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(0.0, 0.0)),
      include_geom_groups=(0,),
      max_distance=1.0,
    ),
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="geom", pattern=SHUANGZU_FOOT_GEOMS, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      reduce="netforce",
      track_air_time=True,
    ),
  )
  movement_params = {"command_name": "twist", "command_threshold": 0.08}
  gait_params = {**movement_params, "period": 0.8}
  for group in cfg.observations.values():
    del group.terms["height_scan"]
    group.terms["gait_phase"] = ObservationTermCfg(func=gait_phase, params=gait_params)
  if not observe_base_lin_vel:
    del cfg.observations["actor"].terms["base_lin_vel"]

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = 0.25

  command = cfg.commands["twist"]
  assert isinstance(command, UniformVelocityCommandCfg)
  command.heading_command = False
  command.ranges.heading = None
  command.ranges.lin_vel_x = (-0.5, 0.5)
  command.ranges.lin_vel_y = (-0.5, 0.5)
  command.ranges.ang_vel_z = (-0.2, 0.2)
  command.rel_standing_envs = 0.2
  command.rel_forward_envs = 0.0
  if observe_base_lin_vel:
    command.ranges.lin_vel_x = (0.20, 0.55)
    command.ranges.lin_vel_y = (-0.08, 0.08)
    command.rel_forward_envs = 0.4
  command.init_velocity_prob = 0.3 if not play else 0.0
  command.viz.z_offset = 0.9
  cfg.curriculum.clear()

  cfg.viewer.body_name = "base_link"
  cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.008)
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = SHUANGZU_FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["base_com"].params["ranges"] = {axis: (-0.005, 0.005) for axis in range(3)}
  del cfg.events["push_robot"]

  for reward_name in ("upright", "body_ang_vel"):
    cfg.rewards[reward_name].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["walking_base_stability"] = RewardTermCfg(
    func=walking_base_stability,
    weight=1.5,
    params={
      **movement_params,
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "tilt_std": 0.25,
      "ang_vel_std": 1.0,
    },
  )
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = SHUANGZU_FOOT_SITES
  del cfg.rewards["foot_clearance"], cfg.rewards["foot_swing_height"]
  cfg.rewards["gait_contacts"] = RewardTermCfg(
    func=gait_contacts,
    weight=2.0,
    params={**gait_params, "sensor_name": "feet_ground_contact"},
  )
  cfg.rewards["gait_clearance"] = RewardTermCfg(
    func=gait_clearance,
    weight=4.0,
    params={
      **gait_params,
      "asset_cfg": SceneEntityCfg(
        "robot", geom_names=SHUANGZU_FOOT_GEOMS, preserve_order=True
      ),
      "stance_height": 0.275,
      "swing_height": 0.33,
      "std": 0.03,
    },
  )
  cfg.rewards["x_joint_gait"] = RewardTermCfg(
    func=x_joint_gait,
    weight=1.0,
    params={
      **gait_params,
      # Joints 3/6 lift the swing foot, with 1/4 assisting the fore-aft sweep.
      "knee_cfg": SceneEntityCfg(
        "robot",
        joint_names=("right_knee_joint", "left_knee_joint"),
        preserve_order=True,
      ),
      "knee_amplitude": 0.45,
      "knee_std": 0.2,
      "knee_weight": 1.0,
      "hip_pitch_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_pitch_joint",)),
      "hip_pitch_scale": 0.35,
      "hip_pitch_std": 0.15,
      "hip_pitch_weight": 0.45,
    },
  )
  cfg.rewards["x_hip_roll_motion"] = RewardTermCfg(
    func=x_hip_roll_motion,
    weight=-0.08,
    params={
      **movement_params,
      # Joints 2/5 can still adjust for balance and side steps.
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_roll_joint",)),
    },
  )
  if not observe_base_lin_vel:
    cfg.rewards["foot_spacing"] = RewardTermCfg(
      func=foot_spacing_error,
      weight=-1.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", site_names=SHUANGZU_FOOT_SITES, preserve_order=True
        ),
        "target": 0.23,
        "tolerance": 0.05,
      },
    )

  pose = cfg.rewards["pose"].params
  pose["std_standing"] = {".*": 0.15}
  pose["std_walking"] = {
    ".*_hip_pitch_joint": 0.35,
    ".*_hip_roll_joint": 0.2,
    ".*_knee_joint": 0.45,
  }
  pose["std_running"] = {".*": 0.5}
  cfg.rewards["track_linear_velocity"].params["std"] = 0.3
  cfg.rewards["track_angular_velocity"].params["std"] = 0.6
  cfg.rewards["body_ang_vel"].weight = -0.05
  if not observe_base_lin_vel:
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = 0.25
    cfg.rewards["body_ang_vel"].weight = -0.2
    cfg.rewards["action_rate_l2"].weight = -0.2
  cfg.rewards["termination"] = RewardTermCfg(func=mdp.is_terminated, weight=-10.0)

  del cfg.terminations["out_of_terrain_bounds"]
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(55)
  cfg.terminations["base_too_low"] = TerminationTermCfg(
    func=mdp.root_height_below_minimum, params={"minimum_height": 0.40}
  )

  if play:
    cfg.observations["actor"].enable_corruption = False
    for event_name in ("foot_friction", "encoder_bias", "base_com"):
      del cfg.events[event_name]

  return cfg
