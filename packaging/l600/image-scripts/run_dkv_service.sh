#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/Qwen2.5-7B-Instruct-128K-yarn}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8100}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.40}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
CONFIG_PATH="${DKV_CONFIG_PATH:-/workspace/l600/distributed-kv-manager/configs/l600/config_l600_dkv_s8_r50.json}"
CONNECTOR_MODULE="${DKV_CONNECTOR_MODULE:-distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1}"
CONNECTOR_NAME="${DKV_CONNECTOR_NAME:-DKVEngineConnectorV1}"
DKV_START_LOCAL_ETCD="${DKV_START_LOCAL_ETCD:-1}"
ETCD_ENDPOINT="${ETCD_ENDPOINT:-http://127.0.0.1:2379}"
ETCD_DATA_DIR="${ETCD_DATA_DIR:-/kvcache_v1/etcd}"
ETCD_LOG_FILE="${ETCD_LOG_FILE:-/kvcache_v1/etcd.log}"
DKV_APC="${DKV_APC:-0}"

export TOPS_VISIBLE_DEVICES="${TOPS_VISIBLE_DEVICES:-0}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export DKV_AUTO_INJECT="${DKV_AUTO_INJECT:-0}"
export DKV_METRICS_LOG="${DKV_METRICS_LOG:-1}"
export DKV_TTFT_TRACE="${DKV_TTFT_TRACE:-1}"
export DKV_WAIT_TRACE="${DKV_WAIT_TRACE:-0}"
export DKV_PIPELINE_TRACE="${DKV_PIPELINE_TRACE:-0}"
export DKV_PROBE_TRACE="${DKV_PROBE_TRACE:-0}"
export ETCD_ENDPOINT ETCD_DATA_DIR ETCD_LOG_FILE

test -f "${MODEL_PATH}/config.json" || { echo "ERROR: model not found: ${MODEL_PATH}" >&2; exit 2; }
test -f "${CONFIG_PATH}" || { echo "ERROR: DKV config not found: ${CONFIG_PATH}" >&2; exit 2; }
mkdir -p /kvcache /kvcache_v1/local /kvcache_v1/remote /workspace/results

if [[ "${DKV_CLEAN_BEFORE_START:-0}" == "1" ]]; then
  if [[ -f "${ETCD_DATA_DIR}/etcd.pid" ]]; then
    kill "$(cat "${ETCD_DATA_DIR}/etcd.pid")" >/dev/null 2>&1 || true
    sleep 2
  fi
  find /kvcache -mindepth 1 -delete
  find /kvcache_v1/local -mindepth 1 -delete
  find /kvcache_v1/remote -mindepth 1 -delete
  rm -rf "${ETCD_DATA_DIR}"
fi

if [[ "${DKV_START_LOCAL_ETCD}" == "1" ]]; then
  /workspace/l600/scripts/start_local_etcd.sh
fi

KV_TRANSFER_CONFIG=$(python3.12 - <<PY
import json
print(json.dumps({
    "kv_connector": "${CONNECTOR_NAME}",
    "kv_connector_module_path": "${CONNECTOR_MODULE}",
    "kv_role": "kv_both",
    "kv_ip": "127.0.0.1",
    "kv_port": 14579,
    "kv_connector_extra_config": {"config_path": "${CONFIG_PATH}"},
}, separators=(",", ":")))
PY
)

echo "Starting L600 DKV service"
echo "  model=${MODEL_PATH}"
echo "  endpoint=http://${HOST}:${PORT}"
echo "  dkv_config=${CONFIG_PATH}"
echo "  gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
echo "  max_model_len=${MAX_MODEL_LEN}"
echo "  max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}"
echo "  max_num_seqs=${MAX_NUM_SEQS}"

VLLM_ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --model "${MODEL_PATH}"
  --served-model-name "${MODEL_PATH}"
  --trust-remote-code
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --kv-transfer-config "${KV_TRANSFER_CONFIG}"
)

[[ -n "${MAX_NUM_BATCHED_TOKENS}" ]] && VLLM_ARGS+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
[[ -n "${MAX_NUM_SEQS}" ]] && VLLM_ARGS+=(--max-num-seqs "${MAX_NUM_SEQS}")
case "${DKV_APC,,}" in
  1|true|yes|on) VLLM_ARGS+=(--enable-prefix-caching) ;;
  *) VLLM_ARGS+=(--no-enable-prefix-caching) ;;
esac

exec python3.12 -m vllm.entrypoints.openai.api_server "${VLLM_ARGS[@]}"
