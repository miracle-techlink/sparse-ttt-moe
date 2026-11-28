#!/usr/bin/env bash
set -euo pipefail
root=/home/liuyue/sparse-ttt-a100-20261127-ytSeTg
probe=$root/lingbot-flash-probe
study=$root/route-reuse-study
src=$study/feedback-source
mkdir -p "$src/results" "$src/tmp" "$src/torch-cache" "$src/triton-cache" "$src/tilelang-cache"
cd "$src"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH
export PYTHONPATH="$study/isolate:$src" QWEN3VL_PATH="$probe/qwen3-vl-4b-tokenizer" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$src/torch-cache" TRITON_CACHE_DIR="$src/triton-cache" TILELANG_CACHE_DIR="$src/tilelang-cache" TMPDIR="$src/tmp" PYTHONDONTWRITEBYTECODE=1 TORCH_LOGS=recompiles
"$probe/.venv/bin/python" -u "$src/benchmark_lingbot_sampling.py" \
  --checkpoint /mnt/oss/liuyue/LingBotVLA_10000step_20260920/final_checkpoint/global_step_10000/hf_ckpt \
  --output "$src/results/paired-reuse-tiled-feedback.json" \
  --compile --vision-patch linear --require-flash-vision --require-robby \
  --plugin sparse_ttt.integrations.lingbot_reuse_route_feedback_tiled:attach \
  --plugin-args '{"layers":[0,4,8,12,16,20,24,28,32],"d":128,"h":256,"batch":1,"scale":0.1,"seed":123,"backend":"tilelang_opaque","feedback_backend":"tilelang"}' \
  --paired --paired-pipeline --dynamo-recompile-limit 32 \
  --warmup 3 --paired-max-warmup 20 --paired-stable-warmups 2 --repeat 10 \
  --pipeline-warmup 2 --pipeline-repeat 5 --feedback-warmup 2 --feedback-repeat 10
