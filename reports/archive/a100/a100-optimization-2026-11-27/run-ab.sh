#!/usr/bin/env bash
set -euo pipefail
root=/home/liuyue/sparse-ttt-a100-20261127-ytSeTg
out=$root/run-logs/opt-20261127
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH
export TILELANG_CACHE_DIR=$root/cache TMPDIR=$root/tmp
cp "$root/opt-variants/cast/sparse_ttt/backends/tilelang/matmul_kernel.py" "$root/opt-variants/combined/sparse_ttt/backends/tilelang/"
cp "$root/opt-variants/sync/sparse_ttt/backends/tilelang/state_io_kernel.py" "$root/opt-variants/combined/sparse_ttt/backends/tilelang/"
cp "$root/opt-variants/sync/sparse_ttt/layers/sparse_ttt_moe.py" "$root/opt-variants/combined/sparse_ttt/layers/"
cp "$root/opt-variants/mask/sparse_ttt/backends/tilelang/packing_kernel.py" "$root/opt-variants/combined/sparse_ttt/backends/tilelang/"
for v in baseline cast sync mask combined baseline; do
  if [[ $v = baseline && -e $out/baseline-meta.json ]]; then label=baseline-repeat; else label=$v; fi
  cd "$root/opt-variants/$v"
  export PYTHONPATH=$PWD
  for mode in online meta; do
    printf '%s %s %s\n' "$(date -Is)" "$label" "$mode" >> "$out/progress.log"
    "$root/.venv/bin/python" benchmarks/profile_a100.py --device cuda --backend tilelang_native --mode "$mode" \
      --dtype float32 --compute-dtype bfloat16 --batch 2 --experts 16 --topk 2 \
      --width 128 --hidden 256 --sensor-dim 8 --events 2 --flow-steps 4 \
      --warmup 30 --repeat 100 --output "$out/$label-$mode.json" > "$out/$label-$mode.log" 2>&1
  done
done
printf '%s complete\n' "$(date -Is)" >> "$out/progress.log"
