#!/usr/bin/env bash
set -euo pipefail
root=/home/liuyue/sparse-ttt-a100-20261127-ytSeTg
probe=$root/lingbot-flash-probe
study=$root/route-reuse-study
mkdir -p "$study/results" "$study/tmp" "$study/torch-cache" "$study/triton-cache" "$study/tilelang-cache"
cd "$study"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH
export PYTHONPATH="$study/isolate:$study" QWEN3VL_PATH="$probe/qwen3-vl-4b-tokenizer" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$study/torch-cache" TRITON_CACHE_DIR="$study/triton-cache" TILELANG_CACHE_DIR="$study/tilelang-cache" TMPDIR="$study/tmp" PYTHONDONTWRITEBYTECODE=1 TORCH_LOGS=recompiles
"$probe/.venv/bin/python" -u benchmark_lingbot_sampling.py --checkpoint /mnt/oss/liuyue/LingBotVLA_10000step_20260920/final_checkpoint/global_step_10000/hf_ckpt --output "$study/results/paired-reuse-opaque.json" --compile --vision-patch linear --require-flash-vision --require-robby --plugin sparse_ttt.integrations.lingbot_reuse_route:attach --plugin-args '{"layers":[0,4,8,12,16,20,24,28,32],"d":128,"h":256,"batch":1,"scale":0.1,"seed":123,"backend":"tilelang_opaque"}' --paired --paired-pipeline --dynamo-recompile-limit 32 --warmup 3 --paired-max-warmup 20 --paired-stable-warmups 2 --repeat 10 --pipeline-warmup 2 --pipeline-repeat 5 --feedback-repeat 1
