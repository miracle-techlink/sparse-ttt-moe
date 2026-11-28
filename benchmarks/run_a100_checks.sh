#!/usr/bin/env bash
# Synthetic verification + profiling only; this script does not pretrain a model.
set -euo pipefail
cd "$(dirname "$0")/.."
output_dir="${1:-artifacts/a100-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$output_dir"

if [[ -n "${TTT_PYTHON:-}" ]]; then
  python_bin="$TTT_PYTHON"
elif command -v python >/dev/null 2>&1; then
  python_bin="python"
elif command -v python3 >/dev/null 2>&1; then
  python_bin="python3"
else
  echo 'Python not found. Activate the intended environment or set TTT_PYTHON.' >&2
  exit 1
fi
if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Python interpreter not found: $python_bin" >&2
  exit 1
fi
trap 'status=$?; echo "A100 check stopped (exit $status). Inspect logs in $output_dir" >&2; exit "$status"' ERR

"$python_bin" - <<'PY' > "$output_dir/environment.txt"
import importlib.metadata
import platform
import sys
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; no A100 validation was performed')
name=torch.cuda.get_device_name()
cap=torch.cuda.get_device_capability()
if 'A100' not in name.upper() or cap != (8,0):
    raise SystemExit(f'Expected A100 SM80; got {name!r} {cap}')
import tilelang
try:
    tilelang_version=importlib.metadata.version('tilelang')
except importlib.metadata.PackageNotFoundError:
    tilelang_version=getattr(tilelang,'__version__','unknown (no package metadata)')
print('python:',platform.python_version())
print('interpreter:',sys.executable)
print('torch:',torch.__version__,'torch CUDA:',torch.version.cuda)
print('tilelang:',tilelang_version)
print('device:',name,'capability:',cap)
PY
if command -v nvidia-smi >/dev/null 2>&1; then
  if ! nvidia-smi > "$output_dir/nvidia-smi.txt" 2>&1; then
    echo 'Warning: nvidia-smi failed; driver, clock and utilization are not fully recorded.' >&2
  fi
else
  echo 'nvidia-smi is unavailable; driver, clock and utilization are not fully recorded.' > "$output_dir/nvidia-smi.txt"
  echo 'Warning: nvidia-smi unavailable; GPU identification uses PyTorch.' >&2
fi

echo 'Running CPU and CUDA component tests; failures stop the run.'
"$python_bin" -m unittest discover -s tests -p 'test_*.py' > "$output_dir/unittest.log" 2>&1

echo 'Checking single-event update and meta VJP.'
"$python_bin" benchmarks/verify_update.py --device cuda --backend tilelang \
  --dtype float32 --compute-dtype bfloat16 --valid mixed \
  --output "$output_dir/update-mixed.json" > "$output_dir/update-mixed.log"
"$python_bin" benchmarks/verify_update.py --device cuda --backend tilelang \
  --dtype float32 --compute-dtype bfloat16 --valid none \
  --output "$output_dir/update-none.json" > "$output_dir/update-none.log"

echo 'Checking two-event layer, all parameter gradients and experimental meta HVP.'
"$python_bin" benchmarks/verify_a100.py --device cuda --backend tilelang_native \
  --dtype float32 --compute-dtype bfloat16 --batch 2 --experts 4 --topk 2 \
  --width 32 --hidden 64 --sensor-dim 8 --events 2 --flow-steps 2 \
  --min-route-margin 0.001 --check-meta-hvp \
  --output "$output_dir/native-meta-hvp.json" > "$output_dir/native-meta-hvp.log"

echo 'Profiling matched eager/native candidates after numerical checks.'
for mode in online meta; do
  for backend in eager_native tilelang_native; do
    "$python_bin" benchmarks/profile_a100.py --device cuda --backend "$backend" --mode "$mode" \
      --dtype float32 --compute-dtype bfloat16 --batch 2 --experts 16 --topk 2 \
      --width 128 --hidden 256 --sensor-dim 8 --events 2 --flow-steps 4 \
      --warmup 30 --repeat 100 --output "$output_dir/$backend-$mode.json" \
      > "$output_dir/$backend-$mode.log"
  done
done
echo "Completed synthetic checks; reports: $output_dir"
