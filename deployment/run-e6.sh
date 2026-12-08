#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 || ( $# -eq 4 && $4 != --resume ) ]]; then
  printf 'Usage: %s {pi4b|jetson-thor} /path/to/mvtec-ad output-dir [--resume]\n' "$0" >&2
  exit 2
fi

board=$1
data_dir=$(realpath "$2")
out_dir=$(realpath -m "$3")
shift 3
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${EDGEAD_PYTHON:-python}
model='unavailable'
compatible=''

if [[ -r /proc/device-tree/model ]]; then
  model=$(tr -d '\0' < /proc/device-tree/model)
fi
if [[ -r /proc/device-tree/compatible ]]; then
  compatible=$(tr '\0' ' ' < /proc/device-tree/compatible)
fi

case "$board" in
  pi4b)
    device=cpu
    if [[ "$model" != *'Raspberry Pi 4 Model B'* ]]; then
      printf 'Expected Raspberry Pi 4 Model B. Device-tree model is %s.\n' "$model" >&2
      exit 2
    fi
    ;;
  jetson-thor)
    device=cuda
    if [[ "$model" != *'Thor'* && "$compatible" != *'nvidia,tegra264'* ]]; then
      printf 'Expected Jetson Thor. Device-tree model is %s.\n' "$model" >&2
      exit 2
    fi
    ;;
  *)
    printf 'Invalid E6 target: %s\n' "$board" >&2
    exit 2
    ;;
esac

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

cd "$repo_dir"
mkdir -p -- "$out_dir"
exec 9>"$out_dir/.e6.lock"
if ! flock -n 9; then
  printf 'An E6 benchmark is already using %s.\n' "$out_dir" >&2
  exit 2
fi
if [[ -f "$out_dir/runs.json" && $# -eq 0 ]]; then
  printf 'Results already exist in %s. Use --resume or another output directory.\n' "$out_dir" >&2
  exit 2
fi
"$python_bin" - "$board" "$device" "$model" "$out_dir" <<'PY'
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision

board, device, model, output = sys.argv[1:]
if device == "cuda" and not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this Python environment.")
if device == "cuda":
    torch.zeros(1, device="cuda").add_(1)
    torch.cuda.synchronize()

tool_checks = {"pi4b": ("vcgencmd", "get_throttled"), "jetson-thor": ("nvpmodel", "-q")}
command = tool_checks[board]
power_status = None
if shutil.which(command[0]):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            power_status = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass

now = datetime.now(timezone.utc)
context = {
    "recorded_at_utc": now.isoformat(),
    "board": board,
    "device_tree_model": model,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "device": device,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda if device == "cuda" else None,
    "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    "runtime_environment": {
        name: os.environ[name]
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    },
    "power_status_before": power_status,
}
path = Path(output) / "hardware-context.json"
if path.exists():
    path = path.with_name(f"hardware-context-{now:%Y%m%dT%H%M%SZ}.json")
path.write_text(json.dumps(context, indent=2) + "\n", encoding="utf-8")
print(f"Hardware context saved to {path}")
PY

exec "$python_bin" -m edgead.benchmark \
  --data "$data_dir" --out "$out_dir" --device "$device" --hardware "$board" \
  --experiments E6 --categories bottle screw metal_nut capsule --seeds 11 22 33 --shots 1 2 4 \
  --scratch "$out_dir" "$@"
