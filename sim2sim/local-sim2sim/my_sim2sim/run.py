"""Launch this package's MuJoCo sim-to-sim policy in an existing environment."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RUNNER = PACKAGE_ROOT / "sim2sim" / "run_mujoco.py"
VELOCITY_GUI = Path(__file__).resolve().with_name("velocity_gui.py")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the exported ONNX policy in MuJoCo with velocity sliders.")
    parser.add_argument("--headless", action="store_true", help="Validate and simulate without opening a viewer.")
    parser.add_argument("--steps", type=int, default=240, help="Headless policy-control steps before opening the viewer (default: 240).")
    parser.add_argument("--viewer-seconds", type=float, default=0, help="Close the viewer after this many seconds; 0 means until closed.")
    parser.add_argument("--command-vx", type=float, help="Override the profile's initial forward command.")
    parser.add_argument("--observation-trace", type=Path, help="Write policy observations and MuJoCo poses to JSONL.")
    parser.add_argument("--realtime", action="store_true", help="Pace headless simulation to wall-clock time.")
    parser.add_argument("--compare-real", action="store_true", help="Open live MuJoCo and read-only real-observation comparison.")
    parser.add_argument("--classic", action="store_true", help="Open the native MuJoCo viewer with keyboard control.")
    parser.add_argument("--headless-compare", action="store_true", help="Compare without a separate native MuJoCo window.")
    args = parser.parse_args()
    if args.steps < 0 or args.viewer_seconds < 0:
        parser.error("--steps and --viewer-seconds must be nonnegative")
    comparison_conflict = args.headless or args.classic or args.observation_trace is not None
    if args.compare_real and comparison_conflict:
        parser.error("--compare-real cannot be combined with --headless, --classic, or --observation-trace")
    if (args.compare_real or args.headless_compare) and not comparison_conflict:
        comparison = [
            sys.executable,
            str(PACKAGE_ROOT / "tools/sim_real_viewer.py"),
            "--live-sim",
            "--live",
            "--sim-viewer-seconds",
            str(args.viewer_seconds),
        ]
        if args.headless_compare:
            comparison.append("--headless-sim")
        if args.command_vx is not None:
            comparison.extend(("--command-vx", str(args.command_vx)))
        return subprocess.call(comparison, cwd=PACKAGE_ROOT)

    use_velocity_gui = not args.headless and not args.classic
    command = [
        sys.executable,
        str(VELOCITY_GUI if use_velocity_gui else RUNNER),
        "--validate-policy",
        "--policy-control",
        "--steps",
        str(args.steps),
        "--report",
        str(Path(__file__).resolve().parent / "sim2sim_report.json"),
    ]
    if not args.headless:
        command.extend(("--viewer-seconds", str(args.viewer_seconds)))
        if args.classic:
            command.extend(("--viewer", "--enable-keyboard-remote"))
    if args.command_vx is not None:
        command.extend(("--command-vx", str(args.command_vx)))
    if args.observation_trace is not None:
        command.extend(("--observation-trace", str(args.observation_trace.resolve())))
    if args.realtime:
        command.append("--realtime")
    return subprocess.call(command, cwd=PACKAGE_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
