# Shuangzu 双足机器人

本项目包含六关节 Shuangzu 双足机器人的强化学习训练和 MuJoCo 仿真验证。可以在 `train/` 中训练或回放平地速度跟踪策略，也可以用 `sim2sim/` 自带的 ONNX 策略直接运行仿真，无需训练检查点或连接真机。

| 目录 | 内容 |
| --- | --- |
| [`train/`](train/) | 基于 [mjlab](https://github.com/mujocolab/mjlab) 的训练环境、机器人模型和任务配置 |
| [`sim2sim/local-sim2sim/`](sim2sim/local-sim2sim/) | MuJoCo 仿真入口、MJCF 模型、STL 网格、运行配置和示例 ONNX 策略 |

本仓库不包含顶层 `real/` 真机部署目录。Sim2Sim 目录内的 `sim2real/` 子目录是仿真工具用于只读观测对比的配套文件，不是完整的真机部署工程。

## 快速开始：运行 Sim2Sim

从仓库根目录执行。建议使用独立的 Python 虚拟环境；运行滑块界面还需要 Tkinter 和可用的桌面图形环境。

```bash
git clone https://github.com/nanshanbot/shuangzu_robot.git
cd shuangzu_robot/sim2sim/local-sim2sim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r sim2sim/requirements.txt

# 无窗口运行，检查模型和策略能否加载
python my_sim2sim/run.py --headless --steps 1000

# 打开速度滑块，调节前进、横移和转向速度
python my_sim2sim/run.py
```

无窗口运行后可查看 `my_sim2sim/sim2sim_report.json`。更多选项见 [Sim2Sim 运行手册](sim2sim/local-sim2sim/my_sim2sim/README.md)。

## 训练与回放

从仓库根目录开始。训练需要 NVIDIA GPU、兼容的驱动和 [uv](https://docs.astral.sh/uv/)；项目默认使用 Python 3.13。下面用 TensorBoard 记录训练日志，无需登录 Weights & Biases。

```bash
cd train
uv sync
uv run train Mjlab-Velocity-Flat-Shuangzu --env.scene.num-envs 1024 --agent.logger tensorboard

# 回放最近一次本地训练的检查点
uv run play Mjlab-Velocity-Flat-Shuangzu --checkpoint-file latest
```

训练产物默认写入 `train/logs/rsl_rl/`。可按显存调整 `--env.scene.num-envs`，也可以给 `--checkpoint-file` 指定某个 `.pt` 文件。默认任务的策略观测不包含基座线速度；需要该观测时，训练和回放都使用 `Mjlab-Velocity-Flat-Shuangzu-With-Base-Lin-Vel`。更换 Sim2Sim 策略时，需核对 ONNX 的观测与动作维度、顺序及运行配置；不能仅凭任务名判断兼容性。

更多训练说明见 [mjlab README](train/README.md)。`train/` 内保留了 [mjlab 的许可证](train/LICENSE)。
