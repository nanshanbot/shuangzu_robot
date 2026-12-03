"""Register the Shuangzu velocity tracking task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import shuangzu_flat_env_cfg


def _runner_cfg(experiment_name: str) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 128, 64),
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.6,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(256, 128, 64), obs_normalization=True),
    experiment_name=experiment_name,
    logger="tensorboard",
    max_iterations=10_000,
  )


register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Shuangzu",
  env_cfg=shuangzu_flat_env_cfg(),
  play_env_cfg=shuangzu_flat_env_cfg(play=True),
  rl_cfg=_runner_cfg("shuangzu_gait_no_base_lin_vel"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Shuangzu-With-Base-Lin-Vel",
  env_cfg=shuangzu_flat_env_cfg(observe_base_lin_vel=True),
  play_env_cfg=shuangzu_flat_env_cfg(play=True, observe_base_lin_vel=True),
  rl_cfg=_runner_cfg("shuangzu_gait"),
  runner_cls=VelocityOnPolicyRunner,
)
