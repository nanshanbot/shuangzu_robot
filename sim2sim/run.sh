#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../train"

PYTHONPATH=src exec uv run --no-project .venv/bin/python -u -m mjlab.scripts.play \
  Mjlab-Velocity-Flat-Shuangzu \
  --checkpoint-file policies/policy.onnx \
  --viewer viser --num-envs 1
