# Shuangzu 双足机器人

本仓库用于六关节 Shuangzu 双足机器人的平地速度跟踪训练和 MuJoCo 仿真验证。只想体验仿真时，可以直接使用仓库内的 ONNX 策略，无需先训练或连接真机。

| 目录 | 内容 |
| --- | --- |
| [`sim2sim/`](sim2sim/) | 启动 Viser 仿真回放 |
| [`train/`](train/) | 基于 [mjlab](https://github.com/mujocolab/mjlab) 的训练代码、机器人模型、配置和测试 |
| [`train/policies/policy.onnx`](train/policies/policy.onnx) | 真机部署策略，用于 Viser 仿真回放 |

发布到 GitHub 的工程只包含训练和仿真相关文件。

## 获取代码

```bash
git clone https://github.com/nanshanbot/shuangzu_robot.git
cd shuangzu_robot
```

## Sim2Sim 仿真回放

如果服务已运行，在仿真电脑的浏览器直接打开 [http://localhost:8080](http://localhost:8080)。在 **Controls → Commands → Twist** 勾选 **Enable**，使用 `lin_vel_x`、`lin_vel_y` 和 `ang_vel_z` 调节前进、横移和转向速度。速度指令和仿真参数沿用 `Mjlab-Velocity-Flat-Shuangzu` 训练任务的设置。

从仓库根目录启动回放。脚本会加载 `train/policies/policy.onnx`。

```bash
./sim2sim/run.sh
```

首次运行时，在配有 NVIDIA GPU 和兼容驱动的 Linux x86_64 仿真电脑上安装 [uv](https://docs.astral.sh/uv/)，再创建 Python 3.13 和 CUDA 12.6 环境。

```bash
cd train
uv venv --python 3.13.14 .venv
uv pip sync --python .venv/bin/python --preview-features pylock \
  artifacts/training-environment/pylock.toml
cd ..
./sim2sim/run.sh
```

策略包含 29 维观测和 6 维动作，观测包括步态相位。更换策略时，请核对观测顺序、动作顺序和输入输出维度。

## 训练和回放训练检查点

完成上述依赖安装后，从仓库根目录执行以下命令。

```bash
cd train
export PYTHONPATH=src
uv run --no-project .venv/bin/python -m mjlab.scripts.list_envs --keyword Shuangzu
uv run --no-project .venv/bin/python -m mjlab.scripts.train Mjlab-Velocity-Flat-Shuangzu --env.scene.num-envs 1024
uv run --no-project .venv/bin/python -m mjlab.scripts.play Mjlab-Velocity-Flat-Shuangzu --checkpoint-file latest
```

- 默认任务不向策略提供基座线速度；如需该观测，训练和回放都改用 `Mjlab-Velocity-Flat-Shuangzu-With-Base-Lin-Vel`。
- 训练默认使用 TensorBoard，产物写入 `train/logs/rsl_rl/`。可按显存调整并行环境数量，或将回放参数 `latest` 换成具体的 `.pt` 文件路径。

更多框架用法见 [mjlab README](train/README.md)。训练框架沿用其 [Apache 2.0 许可证](train/LICENSE)。
