# Shuangzu 双足机器人

本仓库用于六关节 Shuangzu 双足机器人的平地速度跟踪训练和 MuJoCo 仿真验证。只想体验仿真时，可以直接使用仓库内的 ONNX 策略，无需先训练或连接真机。

| 目录 | 内容 |
| --- | --- |
| [`train/`](train/) | 基于 [mjlab](https://github.com/mujocolab/mjlab) 的训练代码、机器人模型、配置和测试 |
| [`sim2sim/local-sim2sim/`](sim2sim/local-sim2sim/) | 仿真入口、机器人模型、运行配置和配套 ONNX 策略 |

本仓库不包含顶层 `real/` 真机部署工程、训练日志或本地虚拟环境，也不包含 mjlab 上游专用的 CI 和发布配置。Sim2Sim 下的 `sim2real/` 仅为可选的只读观测对比提供协议和配置。

## 获取代码

```bash
git clone https://github.com/nanshanbot/shuangzu_robot.git
cd shuangzu_robot
```

## 运行 Sim2Sim

从仓库根目录执行以下命令。仿真不需要 GPU；打开速度滑块则需要 Tkinter 和支持 OpenGL 的桌面会话。

```bash
cd sim2sim/local-sim2sim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r sim2sim/requirements.txt

# 无窗口运行 1000 步，检查模型和策略能否加载
python my_sim2sim/run.py --headless --steps 1000

# 打开速度滑块，调节前进、横移和转向速度
python my_sim2sim/run.py
```

无窗口运行的结果保存在 `my_sim2sim/sim2sim_report.json`。键盘控制和调试选项见 [Sim2Sim 运行手册](sim2sim/local-sim2sim/my_sim2sim/README.md)。

## 训练和回放

从仓库根目录开始。训练需要 NVIDIA GPU、兼容的显卡驱动和 [uv](https://docs.astral.sh/uv/)；训练目录默认使用 Python 3.13。下面以 CUDA 12.6 版 PyTorch 为例；也可以按驱动和 GPU 选择 `cu130`。

```bash
cd train
uv sync --extra cu126
uv run list-envs --keyword Shuangzu
uv run train Mjlab-Velocity-Flat-Shuangzu --env.scene.num-envs 1024
uv run play Mjlab-Velocity-Flat-Shuangzu --checkpoint-file latest
```

- 默认任务不向策略提供基座线速度；如需该观测，训练和回放都改用 `Mjlab-Velocity-Flat-Shuangzu-With-Base-Lin-Vel`。
- 训练默认使用 TensorBoard，产物写入 `train/logs/rsl_rl/`。可按显存调整并行环境数量，或将回放参数 `latest` 换成具体的 `.pt` 文件路径。
- 替换 Sim2Sim 的 ONNX 策略前，请核对策略与仿真配置的观测顺序、动作顺序和输入输出维度。仓库配套策略为 27 维输入、6 维输出。

更多框架用法见 [mjlab README](train/README.md)；训练框架沿用其 [Apache 2.0 许可证](train/LICENSE)。
