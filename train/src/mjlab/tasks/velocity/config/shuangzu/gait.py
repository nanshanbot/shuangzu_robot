"""Gait clock and rewards for the Shuangzu walking task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from scipy.spatial import ConvexHull

from mjlab.entity import Entity
from mjlab.envs.mdp.rewards import flat_orientation_l2, joint_vel_l2
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity.mdp.rewards import body_angular_velocity_penalty

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg


def _is_moving(command: torch.Tensor, threshold: float) -> torch.Tensor:
  return command[:, :2].norm(dim=-1) + command[:, 2].abs() > threshold


def _x_command_weight(command: torch.Tensor, threshold: float) -> torch.Tensor:
  speed_x = command[:, 0].abs()
  speed_xy = command[:, :2].norm(dim=-1).clamp_min(1e-6)
  return (speed_x > threshold) * (speed_x / speed_xy)


def gait_phase(
  env: ManagerBasedRlEnv, command_name: str, period: float, command_threshold: float
) -> torch.Tensor:
  """Observe the sine and cosine of one stride, with zero phase input at standstill."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = _is_moving(command, command_threshold)
  phase = env.episode_length_buf * (math.tau * env.step_dt / period)
  return torch.stack((phase.sin(), phase.cos()), dim=-1) * moving.unsqueeze(-1)


def _swing_height_fraction(
  env: ManagerBasedRlEnv, command_name: str, period: float, command_threshold: float
) -> torch.Tensor:
  sine = gait_phase(env, command_name, period, command_threshold)[:, 0]
  # Right and left swing in opposite half-cycles, in the model's foot order.
  return torch.stack((sine, -sine), dim=-1).clamp_min(0.0)


def walking_base_stability(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float,
  tilt_std: float,
  ang_vel_std: float,
) -> torch.Tensor:
  """Reward an upright base with low roll and pitch rates during locomotion."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  tilt = flat_orientation_l2(env, asset_cfg)
  ang_vel = body_angular_velocity_penalty(env, asset_cfg)
  score = torch.exp(-tilt / tilt_std**2 - ang_vel / ang_vel_std**2)
  return score * _is_moving(command, command_threshold)


def x_joint_gait(
  env: ManagerBasedRlEnv,
  knee_cfg: SceneEntityCfg,
  hip_pitch_cfg: SceneEntityCfg,
  command_name: str,
  period: float,
  command_threshold: float,
  knee_amplitude: float,
  knee_std: float,
  knee_weight: float,
  hip_pitch_scale: float,
  hip_pitch_std: float,
  hip_pitch_weight: float,
) -> torch.Tensor:
  """Track swing knee flexion and sagittal hip sweep for X velocity commands."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  robot: Entity = env.scene[knee_cfg.name]
  default_pos = robot.data.default_joint_pos
  assert default_pos is not None
  joint_offsets = robot.data.joint_pos - default_pos

  sine, cosine = gait_phase(env, command_name, period, command_threshold).unbind(-1)
  # Bend the right knee for positive sine and the left knee for negative sine.
  # Positive joint angles bend the right knee, and negative angles bend the left.
  knee_target = knee_amplitude * torch.stack((sine.relu(), sine.clamp_max(0.0)), dim=-1)
  knee_error = (
    (joint_offsets[:, knee_cfg.joint_ids] - knee_target) / knee_std
  ).square()

  # Sweep the swing leg from rear to front. The hip axes are mirrored, so the
  # opposite fore-aft positions of the legs have the same joint angle sign.
  hip_target = (-hip_pitch_scale * command[:, 0] * cosine).unsqueeze(-1)
  hip_error = (joint_offsets[:, hip_pitch_cfg.joint_ids] - hip_target) / hip_pitch_std
  knee_score = torch.exp(-knee_error.mean(dim=-1))
  hip_score = torch.exp(-hip_error.square().mean(dim=-1))
  score = knee_weight * knee_score + hip_pitch_weight * hip_score
  return score * _x_command_weight(command, command_threshold)


def x_hip_roll_motion(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """Measure squared hip roll speed during sagittal locomotion."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return joint_vel_l2(env, asset_cfg) * _x_command_weight(command, command_threshold)


def gait_contacts(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  period: float,
  command_threshold: float,
) -> torch.Tensor:
  """Reward alternating ground support, with both feet grounded at standstill."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  assert found is not None

  lift = _swing_height_fraction(env, command_name, period, command_threshold)
  # Both feet may support the robot around phase transitions.
  stance = 1.0 - ((lift - 0.15) / 0.30).clamp(0.0, 1.0)
  return 1.0 - (stance - (found > 0).float()).square().mean(dim=-1)


def foot_spacing_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  target: float,
  tolerance: float,
) -> torch.Tensor:
  """Measure normalized step-width error outside the allowed band."""
  robot: Entity = env.scene[asset_cfg.name]
  right, left = robot.data.site_pos_w[:, asset_cfg.site_ids].unbind(dim=1)
  delta = left - right
  heading = robot.data.heading_w
  width = -heading.sin() * delta[:, 0] + heading.cos() * delta[:, 1]
  return ((width - target).abs() - tolerance).clamp_min(0.0) / tolerance


class gait_clearance:
  """Track swing clearance of the lowest point of each foot mesh on flat ground."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    robot: Entity = env.scene[asset_cfg.name]
    model = env.sim.mj_model
    self._geom_ids = robot.indexing.geom_ids[asset_cfg.geom_ids].tolist()
    self._hull_vertices: list[torch.Tensor] = []
    for geom_id in self._geom_ids:
      mesh = model.geom_dataid[geom_id]
      start = model.mesh_vertadr[mesh]
      vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
      hull = vertices[ConvexHull(vertices).vertices]
      self._hull_vertices.append(torch.as_tensor(hull, device=env.device))

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    command_threshold: float,
    stance_height: float,
    swing_height: float,
    std: float,
  ) -> torch.Tensor:
    del asset_cfg
    data = env.sim.data
    foot_heights = []
    for geom_id, vertices in zip(self._geom_ids, self._hull_vertices, strict=True):
      up = data.geom_xmat[:, geom_id, 2, :]
      lowest_point = (up @ vertices.T).amin(dim=-1) + data.geom_xpos[:, geom_id, 2]
      foot_heights.append(lowest_point)
    clearance = torch.stack(foot_heights, dim=-1) - env.scene.env_origins[:, 2:3]

    lift = _swing_height_fraction(env, command_name, period, command_threshold)
    target_clearance = (swing_height - stance_height) * lift
    score = torch.exp(-((clearance - target_clearance) / std).square())
    return (score * lift).sum(dim=-1)
