"""Read-only sim-to-real joint comparison with two MuJoCo views."""

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, ttk

import matplotlib

matplotlib.use("TkAgg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "module/asset/mjcf/robot.xml"
JOINT_NAMES = ("R1_joint", "R2_joint", "R3_joint", "L1_joint", "L2_joint", "L3_joint")
REAL_CONFIG = json.loads((ROOT / "sim2real/config.json").read_text(encoding="utf-8"))
REAL_JOINT_NAMES = tuple(REAL_CONFIG["physical_slot_names"])
SWAPPED_LEGS = tuple(REAL_CONFIG["real_to_policy_joint_order"])
KNEE_DIRECTIONS = np.asarray(REAL_CONFIG["real_to_policy_joint_sign"])
if tuple(REAL_JOINT_NAMES[index] for index in SWAPPED_LEGS) != JOINT_NAMES:
    raise ValueError("Real slot names and candidate joint order disagree")
OBS_NAMES = (tuple(f"gyro_{axis}" for axis in "xyz") +
             tuple(f"gravity_{axis}" for axis in "xyz") +
             ("command_vx", "command_vy", "command_yaw") +
             tuple(f"joint_position_{name}" for name in JOINT_NAMES) +
             tuple(f"joint_velocity_{name}" for name in JOINT_NAMES) +
             tuple(f"previous_action_{name}" for name in JOINT_NAMES))
sys.path.insert(0, str(ROOT / "sim2sim"))
from run_mujoco import load_model_with_ground


def joint_addresses(model):
    result = []
    for name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Missing hinge joint: {name}")
        result.append(int(model.jnt_qposadr[joint_id]))
    return result


def simulation(seconds, trace_path):
    model, _ = load_model_with_ground(mujoco, MODEL, ROOT / "sim2sim")
    steps = max(1, round(seconds / model.opt.timestep))
    command = [sys.executable, str(ROOT / "my_sim2sim/run.py"), "--headless", "--steps", str(steps),
               "--observation-trace", str(trace_path)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180, check=False)
    if result.returncode:
        raise RuntimeError(f"my_sim2sim/run.py failed:\n{result.stdout[-1500:]}\n{result.stderr[-1500:]}")
    addresses = joint_addresses(model)
    times, positions, poses, observations = [], [], [], []
    with trace_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["phase"] != "headless":
                continue
            pose = np.asarray(record["qpos"], dtype=float)
            observation = np.asarray(record["observation"], dtype=float)
            if pose.shape != (model.nq,) or observation.shape != (27,) or not np.isfinite(pose).all() or not np.isfinite(observation).all():
                raise ValueError("The sim2sim trace contains an invalid policy observation or pose")
            times.append(float(record["time"]))
            poses.append(pose)
            positions.append(pose[addresses])
            observations.append(observation)
    if len(times) < 2:
        raise RuntimeError("The simulation did not produce two policy observations")
    profile = json.loads((ROOT / "module/config/sim2sim.profile.json").read_text(encoding="utf-8"))
    joint_positions = profile["runtime"]["pose"]["jointPositions"]
    defaults = np.asarray([joint_positions[name] for name in JOINT_NAMES], dtype=float)
    return (model, np.asarray(times), np.asarray(positions), np.asarray(poses),
            np.asarray(observations), defaults)


def observation_from_state(state, default_positions):
    observation = np.full(27, np.nan)
    if state["imu_flags"] & 7 == 7 and state["imu_age_s"] <= 0.02:
        observation[:3] = state["gyro"]
        observation[3:6] = state["gravity"]
    observation[6:9] = 0
    valid = np.array([bool(state["feedback_mask"] & state["ready_mask"] & (1 << index))
                      for index in range(6)])
    observation[9:15] = np.where(valid, np.asarray(state["position"]) - default_positions, np.nan)
    observation[15:21] = np.where(valid, state["velocity"], np.nan)
    return observation


def map_joint_values(values, swap_legs=True, reverse_knees=True):
    converted = np.asarray(values, dtype=float).copy()
    if swap_legs:
        converted = converted[..., SWAPPED_LEGS]
    if reverse_knees:
        converted = converted * KNEE_DIRECTIONS
    return converted


def map_real_observations(observations, default_positions, swap_legs=True, reverse_knees=True):
    converted = np.asarray(observations, dtype=float).copy()
    converted[..., [0, 1, 3, 4]] *= -1
    converted[..., 9:15] = map_joint_values(converted[..., 9:15] + default_positions,
                                             swap_legs, reverse_knees) - default_positions
    converted[..., 15:21] = map_joint_values(converted[..., 15:21], swap_legs, reverse_knees)
    return converted


def observation_source(index, swap_legs, reverse_knees):
    if index < 3:
        return f"{'−' if index < 2 else '+'} MCU IMU gyro_{'xyz'[index]}"
    if index < 6:
        return f"{'−' if index < 5 else '+'} MCU projected_gravity_{'xyz'[index - 3]}"
    if index < 9:
        return f"上位机指令 {('vx', 'vy', 'yaw')[index - 6]}（实时为0）"
    if index < 27:
        joint_index = (index - 9) % 6
        if index >= 21:
            return f"上一帧动作 {JOINT_NAMES[joint_index]}（实时真机未知）"
        source_index = SWAPPED_LEGS[joint_index] if swap_legs else joint_index
        direction = "−" if reverse_knees and joint_index in (2, 5) else "+"
        prefix = "q" if index < 15 else "dq"
        suffix = " − q0" if index < 15 else ""
        return (f"{prefix} {JOINT_NAMES[joint_index]}: {direction} "
                f"MCU槽位{source_index + 1}（实物 {REAL_JOINT_NAMES[source_index]}）{suffix}")
    raise IndexError(index)


def load_real_log(path, default_positions):
    records = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            state = item["state"]
            if state["feedback_mask"] != 63 or state["ready_mask"] != 63 or state["fault"]:
                continue
            position = np.asarray(state["position"], dtype=float)
            if position.shape != (6,) or not np.isfinite(position).all():
                continue
            if item.get("observation") is None:
                observation = observation_from_state(state, default_positions)
            else:
                observation = np.asarray(item["observation"], dtype=float).reshape(-1)
                if observation.shape != (27,) or not np.isfinite(observation).all():
                    raise ValueError("Log contains an invalid policy observation")
                observation[:21] = observation_from_state(state, default_positions)[:21]
            records.append((float(item["host_time"]), position, observation))
    if not records:
        raise ValueError("No valid six-joint records in the selected log")
    times = np.asarray([item[0] for item in records])
    if np.any(np.diff(times) < 0):
        raise ValueError("Real log timestamps are not monotonic")
    return (times - times[0], np.asarray([item[1] for item in records]),
            np.asarray([item[2] for item in records]))


def read_live(port, updates, stop):
    link = None
    try:
        from sim2real.protocol import DISARMED, ReadOnlyLink

        link = ReadOnlyLink(port)
        link.handshake()
        if link.state.system != DISARMED:
            raise RuntimeError("Live comparison requires DISARMED")
        previous = None
        while not stop.is_set():
            link.poll()
            state = link.state
            if state and state.timestamp_us != previous:
                if state.system != DISARMED or state.fault:
                    raise RuntimeError("Controller changed state or faulted")
                previous = state.timestamp_us
                updates.put(("state", state.received_at, state))
            time.sleep(0.003)
    except Exception as error:
        updates.put(("error", str(error)))
    finally:
        if link is not None:
            link.close()


def stream_simulation(trace_path, updates, stop, viewer_seconds, command_vx, process_holder, sim_dt,
                      headless_sim):
    command = [sys.executable, str(ROOT / "my_sim2sim/run.py"), "--observation-trace", str(trace_path)]
    if headless_sim:
        steps = round(viewer_seconds / sim_dt) if viewer_seconds else round(7200 / sim_dt)
        command.extend(("--headless", "--realtime", "--steps", str(max(1, steps))))
    else:
        command.extend(("--classic", "--steps", "0", "--viewer-seconds", str(viewer_seconds)))
    if command_vx is not None:
        command.extend(("--command-vx", str(command_vx)))
    try:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        log_path = ROOT / "my_sim2sim/observation_live_runner.log"
        with log_path.open("w", encoding="utf-8") as runner_log:
            environment = os.environ.copy()
            environment["SIM_REAL_VIEWER_PARENT_PID"] = str(os.getpid())
            process = subprocess.Popen(command, cwd=ROOT, stdout=runner_log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=environment)
        process_holder.append(process)
        while not stop.is_set() and not trace_path.exists():
            if process.poll() is not None:
                raise RuntimeError(f"MuJoCo exited before opening the trace; see {log_path}")
            time.sleep(0.02)
        if stop.is_set():
            return
        with trace_path.open(encoding="utf-8") as trace:
            while not stop.is_set():
                line = trace.readline()
                if line:
                    record = json.loads(line)
                    if record.get("phase") == ("headless" if headless_sim else "viewer"):
                        updates.put(("sample", record))
                elif process.poll() is not None:
                    updates.put(("finished", process.returncode, str(log_path)))
                    return
                else:
                    time.sleep(0.02)
    except Exception as error:
        updates.put(("error", str(error)))


class Viewer:
    def __init__(self, model, sim_times, sim_positions, sim_poses, sim_observations,
                 default_positions, real_times, real_positions, real_observations, port):
        self.model = model
        self.sim_times, self.sim_positions, self.sim_poses = sim_times, sim_positions, sim_poses
        self.sim_observations = sim_observations
        self.default_positions = default_positions
        self.real_times, self.real_positions, self.real_observations = real_times, real_positions, real_observations
        self.port = port
        self.addresses = joint_addresses(model)
        self.real_data, self.sim_data = mujoco.MjData(model), mujoco.MjData(model)
        self.real_data.qpos[:] = sim_poses[0]
        self.root = tk.Tk()
        self.root.title("Sim2real · 仿真与真机 27 维观测值（真机只读）")
        self.root.geometry("1400x1000")
        self.playing = False
        self.last_tick = time.monotonic()
        self.live_start = None
        self.last_live = None
        self.last_real_chart = 0.0
        self.live_updates = queue.SimpleQueue()
        self.live_stop = threading.Event()
        self.live_thread = None
        self.real_connected = False
        self.history = deque(maxlen=2000)
        self.sim_updates = queue.SimpleQueue()
        self.sim_stop = threading.Event()
        self.sim_thread = None
        self.sim_processes = []
        self.sim_live = False
        self.sim_last_received = None
        self.follow_sim = False
        self.closed = False
        self.status = tk.StringVar(value="历史日志；曲线仅按各自起点对齐，不代表同一实验条件")
        self.real_health = tk.StringVar(value="真机：等待只读连接")
        self.real_values = tk.StringVar(value="真机实物关节绝对角 (rad)：等待反馈")
        toolbar = ttk.Frame(self.root)
        toolbar.pack(fill="x", padx=12, pady=6)
        ttk.Label(toolbar, textvariable=self.status).pack(side="left", expand=True, fill="x")
        ttk.Label(self.root, textvariable=self.real_health, foreground="#b45309").pack(fill="x", padx=12)
        ttk.Button(toolbar, text="打开真机日志", command=self.open_log).pack(side="left", padx=4)
        ttk.Button(toolbar, text="连接只读实时", command=self.start_live).pack(side="left", padx=4)
        ttk.Button(toolbar, text="播放/暂停", command=self.toggle).pack(side="left", padx=4)
        self.swap_legs = tk.BooleanVar(value=True)
        self.reverse_knees = tk.BooleanVar(value=True)
        ttk.Label(toolbar, text="观测维度").pack(side="left")
        self.selected = tk.StringVar(value=OBS_NAMES[0])
        ttk.Combobox(toolbar, textvariable=self.selected, values=OBS_NAMES, width=31, state="readonly").pack(side="left", padx=4)
        self.selected.trace_add("write", lambda *_: self.draw_chart())
        self.cursor = tk.DoubleVar(value=0)
        self.slider = ttk.Scale(self.root, from_=0, to=float(sim_times[-1]), variable=self.cursor,
                                command=lambda _: self.draw())
        self.slider.pack(fill="x", padx=16)
        self.time_label = ttk.Label(self.root)
        self.time_label.pack()
        views = ttk.Frame(self.root)
        views.pack(fill="both", expand=True, padx=12, pady=6)
        self.sim_label = ttk.Label(views, text="MuJoCo 策略仿真", anchor="center")
        self.sim_label.pack(side="left", fill="both", expand=True)
        self.real_label = ttk.Label(views, text="真机反馈映射到同一 MJCF", anchor="center")
        self.real_label.pack(side="left", fill="both", expand=True)
        self.figure, self.axis = plt.subplots(figsize=(11, 3), dpi=90)
        self.figure.tight_layout(pad=2)
        self.chart = FigureCanvasTkAgg(self.figure, master=self.root)
        self.chart.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=6)
        table_frame = ttk.Frame(self.root)
        table_frame.pack(fill="both", expand=True, padx=12, pady=6)
        self.table = ttk.Treeview(table_frame, columns=("sim", "real"),
                                  show="tree headings", height=11)
        self.table.heading("#0", text="ONNX 输入索引 [0:26]")
        self.table.column("#0", width=220)
        for key, title in (("sim", "仿真观测值（ONNX 输入）"), ("real", "真机观测值（按策略约定重建）")):
            self.table.heading(key, text=title)
            self.table.column(key, width=280, anchor="center")
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.table.tag_configure("unknown", foreground="#888888")
        for index, name in enumerate(OBS_NAMES):
            self.table.insert("", "end", iid=str(index), text=f"{index:02d}  {name}")
        self.table.bind("<<TreeviewSelect>>", self.select_row)
        self.render_sim = mujoco.Renderer(model, height=320, width=530)
        self.render_real = mujoco.Renderer(model, height=320, width=530)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw_chart()
        self.draw()
        self.tick_id = self.root.after(40, self.tick)

    def open_log(self):
        path = filedialog.askopenfilename(filetypes=[("JSONL logs", "*.jsonl"), ("All files", "*")])
        if path:
            try:
                real_times, real_positions, real_observations = load_real_log(Path(path), self.default_positions)
                self.live_stop.set()
                if self.live_thread:
                    self.live_thread.join(timeout=1)
                while not self.live_updates.empty():
                    self.live_updates.get_nowait()
                self.live_start = None
                self.last_live = None
                self.history.clear()
                self.real_times, self.real_positions = real_times, real_positions
                self.real_observations = real_observations
                self.status.set(f"历史日志：{path}；按各自起点对齐")
                self.draw_chart()
                self.draw()
            except (ValueError, KeyError, OSError, json.JSONDecodeError) as error:
                self.status.set(f"无法加载日志：{error}")

    def start_live(self):
        if self.live_thread and self.live_thread.is_alive():
            return
        self.live_stop.clear()
        self.live_start = None
        self.last_live = None
        self.real_connected = False
        self.real_health.set("真机：正在连接只读串口")
        self.real_values.set("真机原始关节角 (rad)：正在连接")
        self.history.clear()
        self.real_times = np.array([])
        self.real_positions = np.empty((0, 6))
        self.real_observations = np.empty((0, 27))
        self.draw_chart()
        self.draw()
        self.live_thread = threading.Thread(target=read_live, args=(self.port, self.live_updates, self.live_stop), daemon=True)
        self.live_thread.start()
        self.status.set("实时只读连接中；要求控制器 DISARMED、六轴反馈正常")

    def start_live_sim(self, trace_path, viewer_seconds, command_vx, headless_sim=False):
        self.sim_live = True
        self.follow_sim = True
        self.sim_times = np.array([0.0])
        self.sim_positions = np.zeros((1, 6))
        self.sim_poses = self.model.qpos0.reshape(1, -1).copy()
        self.sim_observations = np.full((1, 27), np.nan)
        self.slider.configure(to=0.02)
        self.status.set("正在启动原生 MuJoCo 窗口；等待实时观测" if not headless_sim else
                        "正在启动实时 MuJoCo；等待观测")
        self.draw_chart()
        self.draw()
        self.sim_thread = threading.Thread(target=stream_simulation,
                                           args=(trace_path, self.sim_updates, self.sim_stop,
                                                 viewer_seconds, command_vx, self.sim_processes,
                                                 float(self.model.opt.timestep), headless_sim), daemon=True)
        self.sim_thread.start()

    def toggle(self):
        if self.sim_live:
            self.follow_sim = not self.follow_sim
        else:
            self.playing = not self.playing
        self.last_tick = time.monotonic()

    def select_row(self, _event):
        selection = self.table.selection()
        if selection:
            self.selected.set(OBS_NAMES[int(selection[0])])

    def update_mapping(self):
        self.draw_chart()
        self.draw()

    def displayed_observations(self):
        return map_real_observations(self.real_observations, self.default_positions,
                                     self.swap_legs.get(), self.reverse_knees.get())

    def draw_chart(self):
        index = OBS_NAMES.index(self.selected.get())
        self.axis.clear()
        self.axis.plot(self.sim_times, self.sim_observations[:, index], label="仿真观测值", color="#2563eb")
        if len(self.real_times):
            self.axis.plot(self.real_times, self.displayed_observations()[:, index], label="真机观测值",
                           color="#e97132")
        self.axis.set(xlabel="Time since each run started (s)", ylabel=OBS_NAMES[index])
        self.axis.legend(loc="upper right")
        self.axis.grid(alpha=0.25)
        self.chart.draw_idle()

    def render(self, renderer, data, label):
        mujoco.mj_forward(self.model, data)
        renderer.update_scene(data)
        photo = ImageTk.PhotoImage(Image.fromarray(renderer.render()))
        label.configure(image=photo)
        label.image = photo

    def draw(self):
        cursor = self.cursor.get()
        sim_index = np.searchsorted(self.sim_times, cursor, side="right") - 1
        self.sim_data.qpos[:] = self.sim_poses[max(0, sim_index)]
        sim_observation = self.sim_observations[max(0, sim_index)]
        sim_fresh = not self.sim_live or (self.sim_last_received is not None and
                                          time.monotonic() - self.sim_last_received < 0.5)
        if not sim_fresh:
            sim_observation = np.full(27, np.nan)
        if len(self.real_times):
            live = self.live_start is not None and bool(self.history)
            real_index = (len(self.real_times) - 1 if live else
                          min(len(self.real_times) - 1, max(0, np.searchsorted(self.real_times, cursor, side="right") - 1)))
            real_position = self.real_positions[real_index]
            mapped_position = map_joint_values(real_position, self.swap_legs.get(), self.reverse_knees.get())
            self.real_data.qpos[self.addresses] = np.where(np.isfinite(mapped_position), mapped_position,
                                                            self.default_positions)
            real_observation = self.displayed_observations()[real_index]
            label = "实时最新反馈与当前仿真帧（不同步）" if live else "历史日志按起点对齐（不同步）"
            known = np.isfinite(real_observation) & np.isfinite(sim_observation)
            error = float(np.linalg.norm((real_observation - sim_observation)[known]))
            sim_age = time.monotonic() - self.sim_last_received if self.sim_live and self.sim_last_received else None
            real_age = time.monotonic() - self.last_live if live and self.last_live else None
            freshness = (f"仿真延迟 {sim_age * 1000:.0f}ms / 真机延迟 {real_age * 1000:.0f}ms；"
                         if sim_age is not None and real_age is not None else "")
            self.time_label.configure(text=f"仿真 t={cursor:.2f}s    {freshness}双侧可用 {known.sum()}/27，L2={error:.3f}；{label}")
        else:
            self.real_label.configure(image="", text="无有效真机反馈")
            self.time_label.configure(text=f"仿真 t={cursor:.2f}s    等待真机日志或实时数据")
            real_observation = np.full(27, np.nan)
        for index in range(27):
            real_value = real_observation[index]
            sim_value = sim_observation[index]
            available = np.isfinite(real_value) and np.isfinite(sim_value)
            self.table.item(str(index), values=(f"{sim_value:+.4f}" if np.isfinite(sim_value) else "等待/过期",
                                                  f"{real_value:+.4f}" if np.isfinite(real_value) else "未知"),
                            tags=() if available else ("unknown",))
        if sim_fresh:
            self.render(self.render_sim, self.sim_data, self.sim_label)
        else:
            self.sim_label.configure(image="", text="等待仿真观测 / MuJoCo 数据已过期")
        if len(self.real_times):
            self.render(self.render_real, self.real_data, self.real_label)

    def tick(self):
        changed = False
        sim_changed = False
        now = time.monotonic()
        while not self.sim_updates.empty():
            message = self.sim_updates.get_nowait()
            if message[0] == "sample":
                record = message[1]
                pose = np.asarray(record["qpos"], dtype=float)
                observation = np.asarray(record["observation"], dtype=float)
                if pose.shape != (self.model.nq,) or observation.shape != (27,) or not np.isfinite(pose).all() or not np.isfinite(observation).all():
                    self.status.set("仿真观测格式无效；请关闭 MuJoCo 检查运行日志")
                    continue
                sim_time = float(record["time"])
                if self.sim_last_received is None:
                    self.sim_times = np.array([sim_time])
                    self.sim_poses = pose[None, :]
                    self.sim_observations = observation[None, :]
                    self.sim_positions = pose[self.addresses][None, :]
                else:
                    self.sim_times = np.append(self.sim_times, sim_time)
                    self.sim_poses = np.vstack((self.sim_poses, pose))
                    self.sim_observations = np.vstack((self.sim_observations, observation))
                    self.sim_positions = np.vstack((self.sim_positions, pose[self.addresses]))
                if len(self.sim_times) > 2000:
                    self.sim_times = self.sim_times[-2000:]
                    self.sim_poses = self.sim_poses[-2000:]
                    self.sim_observations = self.sim_observations[-2000:]
                    self.sim_positions = self.sim_positions[-2000:]
                self.sim_last_received = time.monotonic()
                sim_changed = True
            elif message[0] == "finished":
                self.follow_sim = False
                self.status.set((f"原生 MuJoCo 关闭时异常退出（code={message[1]}），仿真数据已停止；"
                                 if message[1] else "MuJoCo 已退出，仿真数据已停止；") +
                                f"日志：{message[2]}")
            else:
                self.follow_sim = False
                self.status.set(f"MuJoCo 读取失败：{message[1]}")
        if sim_changed:
            self.slider.configure(from_=float(self.sim_times[0]), to=max(0.02, float(self.sim_times[-1])))
            if self.follow_sim:
                self.cursor.set(self.sim_times[-1])
            self.draw_chart()
        while not self.live_updates.empty():
            message = self.live_updates.get_nowait()
            if message[0] == "error":
                self.live_stop.set()
                self.status.set(f"实时读取停止：{message[1]}；不显示过期状态")
                self.real_health.set(f"真机读取停止：{message[1]}")
                self.real_values.set("真机原始关节角 (rad)：无有效反馈")
                self.history.clear()
                self.last_live = None
                self.live_start = None
                self.real_times = np.array([])
                self.real_positions = np.empty((0, 6))
                self.real_observations = np.empty((0, 27))
                changed = True
                continue
            _, received_at, state = message
            invalid = [f"槽位{index + 1}（实物 {REAL_JOINT_NAMES[index]}）" for index in range(6)
                       if not (state.feedback_mask & state.ready_mask & (1 << index))]
            self.real_health.set(f"真机 DISARMED，反馈 0x{state.feedback_mask:02x}，就绪 0x{state.ready_mask:02x}；"
                                 + (f"未就绪/无反馈：{', '.join(invalid)}（不参与比较；禁止使能）" if invalid else "六轴有效")
                                 + (f"；IMU 失效 flags=0x{state.imu_flags:02x} age={state.imu_age_s:.3f}s（不参与比较）"
                                    if state.imu_flags & 7 != 7 or state.imu_age_s > 0.02 else "；IMU 有效"))
            self.live_start = received_at if self.live_start is None else self.live_start
            self.last_live = received_at
            valid_positions = np.asarray(state.position, dtype=float).copy()
            for index in range(6):
                if not (state.feedback_mask & state.ready_mask & (1 << index)):
                    valid_positions[index] = np.nan
            self.real_values.set("真机实物关节绝对角 (rad)：" + "  ".join(
                f"槽位{index + 1}({name})={value:+.4f}" if np.isfinite(value)
                else f"槽位{index + 1}({name})=未就绪"
                for index, (name, value) in enumerate(zip(REAL_JOINT_NAMES, valid_positions))))
            self.history.append((received_at - self.live_start, valid_positions,
                                 observation_from_state(vars(state), self.default_positions)))
            changed = True
        if self.last_live is not None and time.monotonic() - self.last_live > 1.0:
            self.last_live = None
            self.live_start = None
            self.history.clear()
            self.real_times = np.array([])
            self.real_positions = np.empty((0, 6))
            self.real_observations = np.empty((0, 27))
            self.real_connected = False
            self.status.set("真机数据超过 1 秒未更新；等待重新接收，不显示过期反馈")
            self.real_health.set("真机反馈超时；持续监听，只读连接未使能电机")
            self.real_values.set("真机原始关节角 (rad)：反馈超时")
            changed = True
        if changed:
            if self.history:
                self.real_times = np.array([sample[0] for sample in self.history])
                self.real_positions = np.array([sample[1] for sample in self.history])
                self.real_observations = np.array([sample[2] for sample in self.history])
                if not self.real_connected:
                    self.real_connected = True
                    self.status.set("实时只读：DISARMED；MuJoCo 和真机持续刷新（未就绪轴不参与比较）")
            if now - self.last_real_chart >= 0.2:
                self.draw_chart()
                self.last_real_chart = now
        if self.playing:
            self.cursor.set((self.cursor.get() + now - self.last_tick) % max(0.02, self.sim_times[-1]))
            self.draw()
        elif changed or sim_changed or (self.sim_live and self.sim_last_received and now - self.sim_last_received > 0.5):
            self.draw()
        self.last_tick = now
        self.tick_id = self.root.after(40, self.tick)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.live_stop.set()
        self.sim_stop.set()
        try:
            self.root.after_cancel(self.tick_id)
        except tk.TclError:
            pass
        if self.sim_thread:
            self.sim_thread.join(timeout=2)
        for process in self.sim_processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=3)
        self.render_sim.close()
        self.render_real.close()
        plt.close(self.figure)
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="Existing real/ deploy JSONL log")
    parser.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0")
    parser.add_argument("--seconds", type=float, default=5.0, help="MuJoCo reference duration (0.1 <= seconds <= 20)")
    parser.add_argument("--sim-trace", type=Path, default=ROOT / "my_sim2sim/observation_trace.jsonl")
    parser.add_argument("--live", action="store_true", help="Connect to the MCU read-only when the window opens")
    parser.add_argument("--live-sim", action="store_true", help="Run my_sim2sim/run.py at real-time pace and stream current observations")
    parser.add_argument("--headless-sim", action="store_true", help="Render sim in comparison UI only; skip original MuJoCo window")
    parser.add_argument("--sim-viewer-seconds", type=float, default=0, help="Realtime simulation duration; 0 means until closed (up to 2 hours)")
    parser.add_argument("--command-vx", type=float)
    args = parser.parse_args()
    if not 0.1 <= args.seconds <= 20:
        parser.error("--seconds must be within [0.1, 20]")
    if args.sim_viewer_seconds < 0:
        parser.error("--sim-viewer-seconds must be nonnegative")
    if args.live_sim:
        model, _ = load_model_with_ground(mujoco, MODEL, ROOT / "sim2sim")
        times = np.array([0.0])
        poses = model.qpos0.reshape(1, -1).copy()
        positions = poses[:, joint_addresses(model)]
        observations = np.full((1, 27), np.nan)
        profile = json.loads((ROOT / "module/config/sim2sim.profile.json").read_text(encoding="utf-8"))
        defaults = profile["runtime"]["pose"]["jointPositions"]
        default_positions = np.asarray([defaults[name] for name in JOINT_NAMES], dtype=float)
    else:
        model, times, positions, poses, observations, default_positions = simulation(args.seconds, args.sim_trace)
    real_times, real_positions, real_observations = (load_real_log(args.log, default_positions) if args.log else
                                                     (np.array([]), np.empty((0, 6)), np.empty((0, 27))))
    viewer = Viewer(model, times, positions, poses, observations, default_positions,
                    real_times, real_positions, real_observations, args.port)
    if args.live_sim:
        live_trace = ROOT / "my_sim2sim" / f"observation_trace_live_{time.time_ns()}.jsonl"
        viewer.start_live_sim(live_trace, args.sim_viewer_seconds, args.command_vx, args.headless_sim)
    if args.live:
        viewer.start_live()
    try:
        viewer.root.mainloop()
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
