#!/usr/bin/env bash
set -euo pipefail
root=/home/liuyue/sparse-ttt-a100-20261127-ytSeTg
out=$root/run-logs/opt-20261127
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH TILELANG_CACHE_DIR=$root/cache TMPDIR=$root/tmp
for label in combined3 transpose-bmm combined3-repeat; do
  if [[ $label = transpose-bmm ]]; then dir=$root/transpose-study/transpose-bmm; else dir=$root/opt-variants/combined; fi
  cd "$dir"; export PYTHONPATH=$PWD
  for mode in online meta; do
    printf '%s %s %s\n' "$(date -Is)" "$label" "$mode" >> "$out/bmm-progress.log"
    "$root/.venv/bin/python" benchmarks/profile_a100.py --device cuda --backend tilelang_native --mode "$mode" --dtype float32 --compute-dtype bfloat16 --batch 2 --experts 16 --topk 2 --width 128 --hidden 256 --sensor-dim 8 --events 2 --flow-steps 4 --warmup 30 --repeat 100 --output "$out/$label-$mode.json" > "$out/$label-$mode.log" 2>&1
  done
done
printf '%s complete\n' "$(date -Is)" >> "$out/bmm-progress.log"
