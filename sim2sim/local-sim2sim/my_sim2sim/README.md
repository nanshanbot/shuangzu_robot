# MuJoCo 仿真运行手册

## 环境准备

在 Linux 终端执行以下命令。本机使用 Conda 环境 `mujoco_to_ros2`，已验证 Python 3.10 和 MuJoCo 3.9。

```bash
# 从仓库根目录执行
cd sim2sim/local-sim2sim
conda activate mujoco_to_ros2
python -m pip install -r sim2sim/requirements.txt
```

如果 Bash 找不到 `conda activate`，先执行 `source "$HOME/miniconda3/etc/profile.d/conda.sh"`。如果需要新建环境，可执行 `conda create -n mujoco_to_ros2 python=3.10 tk pip`，然后再激活并安装依赖。

速度滑块和真机对比窗口需要 Tkinter、有显示会话的终端及可用的 OpenGL。可以用 `python -m tkinter` 检查 Tk 窗口。原生 MuJoCo 窗口同样需要可用的显示会话和 OpenGL。

## 启动仿真

### 速度滑块

```bash
python my_sim2sim/run.py
python my_sim2sim/run.py --command-vx 0.2 --viewer-seconds 30
```

拖动滑块调节前进速度 `vx`、横移速度 `vy`（m/s）和转向速度 `yaw`（rad/s）。点击「速度归零」或按空格，将三个速度指令归零。第二条命令将初始前进速度设为 0.2 m/s，并在打开窗口 30 秒后结束。

### 原生 MuJoCo 窗口

```bash
python my_sim2sim/run.py --classic
```

点击窗口获得焦点。按 `I` / ↑ 前进，`S` / ↓ 后退，`A` / ← 左转，`D` / → 右转，`Q` / `E` 左右横移。松开按键后指令保持，按空格将速度清零。

### 无窗口运行

```bash
python my_sim2sim/run.py --headless --steps 1000
python my_sim2sim/run.py --headless --steps 1000 --observation-trace /tmp/sim2sim-observations.jsonl
```

`--steps` 是物理步数，默认 240，也用于图形窗口打开前的检查。当前配置每个物理步为 1 ms，每 20 步进行一次策略推理。1000 步对应 1 秒仿真时间和 50 次推理。需要按实际时间节奏运行时加上 `--realtime`。当前配置下，无窗口仿真的 `vx` 保持为 0，需在默认窗口或 `--classic` 模式中使用 `--command-vx` 设置初始前进速度。

## 仿真与真机观测对比

```bash
python my_sim2sim/run.py --compare-real
python my_sim2sim/run.py --headless-compare --viewer-seconds 30
```

第一条命令打开原生 MuJoCo 窗口和观测对比窗口。第二条只打开对比窗口，窗口内仍有 3D 仿真视图。两种模式均会尝试只读连接下位机，要求控制器处于 `DISARMED` 且当前用户有权访问默认串口 `/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`。对比窗口支持固件 1.4 至 1.9、协议版本 2。实时真机数据可以重建 21 维观测，余下 6 维前次动作显示为未知。表格索引从 0 开始，第 9–14 维记录相对默认姿态的关节角偏差，绝对角显示在 `qpos` 列。两侧采样时钟各自独立，左右腿与膝关节修正候选用于诊断。

`--viewer-seconds` 在对比模式下限制仿真时长，结束后可继续查看对比窗口。默认值为 0，原生仿真会持续到关闭窗口，`--headless-compare` 的仿真最长运行两小时。关闭对比窗口会结束本次会话。对比参数应与 `--headless`、`--classic` 和 `--observation-trace` 分开使用。

## 输出和排查

- `my_sim2sim/sim2sim_report.json` 记录模型加载、ONNX 输入输出和前置仿真结果。每次运行会覆盖上一次报告。可以用 `status`、`simulation.steps` 和 `policy_runtime.inference_steps` 核对无窗口运行结果。
- `--observation-trace 路径` 逐行输出 JSON，记录每次策略推理的仿真时间、27 维输入和 MuJoCo `qpos`。图形模式按 `headless` 和 `viewer` 区分前置检查与窗口运行阶段。重复使用同一路径会覆盖旧文件。
- 对比模式自动在 `my_sim2sim/` 生成 `observation_trace_live_*.jsonl` 和 `observation_live_runner.log`。原生窗口退出时若出现 `corrupted double-linked list`，可改用速度滑块。需要继续对比时可使用 `--headless-compare`。
- 图形初始化报错时，可先运行 `python my_sim2sim/run.py --headless --steps 1000` 检查模型和策略是否可加载，再检查图形终端、Tkinter 和 OpenGL。
- 保持项目内的相对目录结构，尤其是 `manifest.json`、`module/asset/`、`module/config/` 和 `module/policy/`。运行 `python my_sim2sim/run.py --help` 查看命令行选项。
