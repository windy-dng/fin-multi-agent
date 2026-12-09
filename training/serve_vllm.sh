#!/usr/bin/env bash
# Private On-Premises vLLM Serving Script for Single 24GB GPU (RTX 4090 / A10 / L20)
# Usage:
#   MODEL_PATH=outputs/qwen25-7b-fin-merged MODEL_VARIANT=qwen25-7b QUANT=bf16 bash training/serve_vllm.sh
#   MODEL_PATH=outputs/qwen25-7b-fin-awq    MODEL_VARIANT=qwen25-7b QUANT=awq  bash training/serve_vllm.sh

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
SERVED_NAME="${SERVED_NAME:-fin-qwen-7b}"
MODEL_VARIANT="${MODEL_VARIANT:-qwen25-7b}"
QUANT="${QUANT:-bf16}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_UTIL="${GPU_UTIL:-0.85}"

# Select tool-call parser matching the deployed Qwen generation
if [[ "${MODEL_VARIANT}" == "qwen3-8b" ]]; then
  TOOL_PARSER="hermes"
else
  TOOL_PARSER="hermes"
fi

EXTRA_ARGS=()
if [[ "${QUANT}" == "awq" ]]; then
  EXTRA_ARGS+=(--quantization awq_marlin --dtype half)
elif [[ "${QUANT}" == "fp8" ]]; then
  EXTRA_ARGS+=(--quantization fp8 --kv-cache-dtype fp8)
else
  EXTRA_ARGS+=(--dtype bfloat16)
fi

echo "[vLLM] Starting private inference server:"
echo "  model=${MODEL_PATH} served_name=${SERVED_NAME} quant=${QUANT} max_len=${MAX_MODEL_LEN} gpu_util=${GPU_UTIL}"
echo "  Note: Keep BGE embedding/reranker on CPU/ONNX when sharing a single 24GB GPU."

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --enable-auto-tool-choice \
  --tool-call-parser "${TOOL_PARSER}" \
  --enable-prefix-caching \
  "${EXTRA_ARGS[@]}"
