"""Display the local MuJoCo policy simulation with interactive velocity sliders."""

from __future__ import annotations

import sys
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk
from typing import Any

import mujoco
from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim2sim"))
import run_mujoco as sim  # noqa: E402


class VelocityGui:
    def __init__(
        self,
        root: tk.Tk,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller: sim.ProfilePolicyController,
        renderer: mujoco.Renderer,
        seconds: float,
    ) -> None:
        self.root = root
        self.model = model
        self.data = data
        self.controller = controller
        self.renderer = renderer
        self.seconds = seconds
        self.step_index = 0
        self.accumulator = 0.0
        self.error: Exception | None = None
        self.photo = None

        self.camera_bodies = sim.robot_camera_body_ids(model)
        lookat, distance = sim.robot_camera_pose(model, data, self.camera_bodies)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.distance = distance * 1.45
        self.camera.azimuth = 135
        self.camera.elevation = -18
        self.camera.lookat[:] = lookat

        root.title("Shuangzu MuJoCo 速度控制（本地仿真）")
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.bind("<space>", self.zero)

        shell = ttk.Frame(root, padding=12)
        shell.pack(fill="both", expand=True)
        self.image = ttk.Label(shell)
        self.image.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(0, weight=1)

        controls = ttk.LabelFrame(shell, text="速度指令", padding=12)
        controls.grid(row=0, column=1, sticky="ne")
        controls.columnconfigure(0, weight=1)
        self.slider_values: dict[str, tk.DoubleVar] = {}
        self.axis_labels: dict[str, str] = {}
        self.readouts: dict[str, tk.StringVar] = {}
        for row, (axis, label, unit) in enumerate(
            (("vx", "前进 vx", "m/s"), ("vy", "横移 vy", "m/s"), ("yaw", "转向 yaw", "rad/s"))
        ):
            low, high = controller.remote_axis_range(axis)
            self.axis_labels[axis] = f"{label}  {{:+.3f}} {unit}"
            self.readouts[axis] = tk.StringVar()
            ttk.Label(controls, textvariable=self.readouts[axis]).grid(
                row=2 * row, column=0, sticky="w", pady=(0, 3)
            )
            value = self.slider_values[axis] = tk.DoubleVar(value=controller.remote_axes[axis])
            ttk.Scale(
                controls,
                from_=low,
                to=high,
                variable=value,
                orient="horizontal",
                length=250,
                command=lambda raw, name=axis: self.set_axis(name, float(raw)),
            ).grid(row=2 * row + 1, column=0, sticky="ew", pady=(0, 14))
            self.update_readout(axis)
        ttk.Button(controls, text="速度归零（空格）", command=self.zero).grid(
            row=6, column=0, sticky="ew"
        )

        self.started_at = self.last_tick = time.perf_counter()
        root.after_idle(self.tick)

    def update_readout(self, axis: str) -> None:
        self.readouts[axis].set(self.axis_labels[axis].format(self.controller.remote_axes[axis]))

    def set_axis(self, axis: str, value: float) -> None:
        self.controller.set_remote_axis(axis, value)
        self.update_readout(axis)

    def zero(self, _event: tk.Event | None = None) -> str:
        for axis, value in self.slider_values.items():
            self.set_axis(axis, 0.0)
            value.set(self.controller.remote_axes[axis])
        return "break"

    def tick(self) -> None:
        now = time.perf_counter()
        if self.seconds > 0 and now - self.started_at >= self.seconds:
            self.root.quit()
            return

        self.accumulator, steps = sim.realtime_step_budget(
            self.accumulator, now - self.last_tick, self.model.opt.timestep
        )
        self.last_tick = now
        try:
            for _ in range(steps):
                if self.controller.should_infer(self.step_index):
                    self.controller.infer()
                self.controller.apply_control()
                mujoco.mj_step(self.model, self.data)
                self.step_index += 1

            lookat, _ = sim.robot_camera_pose(self.model, self.data, self.camera_bodies)
            self.camera.lookat[:] = lookat
            self.renderer.update_scene(self.data, camera=self.camera)
            self.photo = ImageTk.PhotoImage(Image.fromarray(self.renderer.render()))
            self.image.configure(image=self.photo)
        except Exception as error:
            self.error = error
            self.root.quit()
            return

        delay_ms = max(1, round(1000 * (1 / 30 - (time.perf_counter() - now))))
        self.root.after(delay_ms, self.tick)


def launch_velocity_gui(
    mujoco_module: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root: Path,
    manifest: dict[str, Any],
    profile: dict[str, Any] | None,
    seconds: float,
    command_vx: float | None,
    policy_control: bool,
    observation_callback: Callable[[Any], None] | None = None,
) -> None:
    if not policy_control or profile is None:
        raise RuntimeError("速度控制界面需要启用 ONNX 策略。")
    controller = sim.ProfilePolicyController(mujoco_module, model, data, root, manifest, profile, command_vx)
    controller.observation_callback = observation_callback

    window = tk.Tk()
    try:
        width, height = 800, 600
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        with mujoco.Renderer(model, width=width, height=height) as renderer:
            gui = VelocityGui(window, model, data, controller, renderer, seconds)
            window.mainloop()
            if gui.error is not None:
                raise gui.error
    finally:
        window.destroy()


def main() -> int:
    try:
        return sim.main(
            [
                "--steps", "0",
                "--policy-control",
                "--viewer",
                "--enable-keyboard-remote",
                "--report", str(ROOT / "my_sim2sim" / "sim2sim_report.json"),
                *sys.argv[1:],
            ],
            viewer_launcher=launch_velocity_gui,
        )
    except Exception as error:
        print(f"MuJoCo 速度控制界面运行失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
