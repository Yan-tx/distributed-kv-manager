#!/usr/bin/env bash
set -euo pipefail

MODEL_HOST_DIR="${MODEL_HOST_DIR:-/path/to/Qwen2.5-7B-Instruct-1M}"
AS13000_HOST_DIR="${AS13000_HOST_DIR:-/path/to/as13000/dkv_kv}"
OUTPUT_HOST_DIR="${OUTPUT_HOST_DIR:-/path/to/as13000/outputs}"
RUN_ID="${RUN_ID:-as13000_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$AS13000_HOST_DIR" "$OUTPUT_HOST_DIR"

docker run --rm --gpus all --ipc=host \
  -v "$MODEL_HOST_DIR":/models/Qwen2.5-7B-Instruct-1M:ro \
  -v "$AS13000_HOST_DIR":/as13000/dkv_kv \
  -v "$OUTPUT_HOST_DIR":/outputs \
  -e RUN_ID="$RUN_ID" \
  -e RUN_ROOT="/outputs/$RUN_ID" \
  -e MODEL_DIR=/models/Qwen2.5-7B-Instruct-1M \
  -e AS13000_DIR="/as13000/dkv_kv/$RUN_ID" \
  -e CASES="${CASES:-native lmcache_cpu dkv_as13000}" \
  -e GPU_UTIL="${GPU_UTIL:-0.50}" \
  -e MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-120000}" \
  -e MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-128}" \
  -e LMCACHE_CPU_GB="${LMCACHE_CPU_GB:-20.0}" \
  -e DKV_CLEAN="${DKV_CLEAN:-1}" \
  as13000:latest
