#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:-as13000_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/outputs/$RUN_ID}"
AS13000_DIR="${AS13000_DIR:-/as13000/dkv_kv/$RUN_ID}"
MODEL_DIR="${MODEL_DIR:-/models/Qwen2.5-7B-Instruct-1M}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-7B-Instruct-1M}"
DATA_FILE="${DATA_FILE:-/opt/as13000/data/longbenchv2_sample8.json}"
TEMPLATE_FILE="${TEMPLATE_FILE:-/opt/as13000/prompts/longbenchv2_0shot.txt}"
CASES="${CASES:-native lmcache_cpu dkv_as13000}"
PHASE="${PHASE:-both}"
PORT="${PORT:-8106}"
GPU_UTIL="${GPU_UTIL:-0.50}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-120000}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-128}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
TIMEOUT_S="${TIMEOUT_S:-1800}"
LMCACHE_CPU_GB="${LMCACHE_CPU_GB:-20.0}"
DKV_CLEAN="${DKV_CLEAN:-1}"

mkdir -p "$RUN_ROOT"/{logs,results,configs,scripts} "$AS13000_DIR"

stop_server() {
  pkill -f "vllm.entrypoints.openai.api_server" >/dev/null 2>&1 || true
  sleep 3
}

cat > "$RUN_ROOT/scripts/stop_vllm.sh" <<'SH'
#!/usr/bin/env bash
pkill -f "vllm.entrypoints.openai.api_server" >/dev/null 2>&1 || true
sleep 3
SH
chmod +x "$RUN_ROOT/scripts/stop_vllm.sh"

write_dkv_config() {
  cat > "$RUN_ROOT/configs/dkv_as13000.json" <<JSON
{
  "kv_transfer_config": {
    "use_v1": true,
    "storage_type": "v1_layered",
    "storage_dir": "$AS13000_DIR/storage",
    "etcd_endpoints": ["127.0.0.1:2379"],
    "enable_ssd_caching": false,
    "ssd_cache_dir": "$AS13000_DIR/ssd_cache",
    "enable_prefetch": true,
    "v1_prefetch_top_k": 10,
    "cache_mode": "none",
    "mem_cache_capacity_gb": 8,
    "kv_expire_time": 86400,
    "cleanup_interval": 3600,
    "crail_dir": "$AS13000_DIR/crail_kvcache",
    "local_dir": "$AS13000_DIR/local",
    "dkv_storage_path": "$AS13000_DIR/dkv/v1",
    "store_after_prefill": true,
    "remote_dir": "$AS13000_DIR/remote",
    "remote_backend_type": "local",
    "layer_split_front": 0,
    "layer_stage_remote_to_local": false,
    "extra_config": {"min_store_tokens": 1},
    "radix_enable": true,
    "radix_chunk_strategy": "fixed",
    "radix_chunk_tokens": 256,
    "radix_chunk_min_tokens": 256,
    "radix_chunk_max_tokens": 256,
    "radix_chunk_boundary_detect": "token_id",
    "radix_chunk_boundary_mode": "paragraph_first",
    "radix_chunk_boundary_pick": "near_min",
    "radix_append_storage": true,
    "radix_append_layout": "per_layer",
    "radix_append_async": true,
    "radix_append_flush": false,
    "radix_buffered_writes": true,
    "radix_serialize_format": "raw",
    "radix_offset_meta": true,
    "radix_request_batch_io": true,
    "v1_pinned_cpu_save": true,
    "radix_store_every_n_chunks": 8,
    "radix_chunk_punct_token_ids": {
      "sentence_end_file": "configs/radix_sentence_end_token_ids.json",
      "clause_file": "configs/radix_clause_token_ids.json",
      "comma_file": "configs/radix_comma_token_ids.json"
    }
  },
  "rank": 0,
  "local_rank": 0
}
JSON
}

write_lmcache_config() {
  cat > "$RUN_ROOT/configs/lmcache_cpu.yaml" <<YAML
chunk_size: 256
local_cpu: true
max_local_cpu_size: $LMCACHE_CPU_GB
local_disk: null
max_local_disk_size: 0
remote_url: null
remote_serde: naive
save_unfull_chunk: true
YAML
}

write_start_script() {
  local case_name="$1"
  local script="$RUN_ROOT/scripts/start_${case_name}.sh"
  local log="$RUN_ROOT/logs/${case_name}_service.log"
  local tmp="/tmp/as13000_${case_name}"
  cat > "$script" <<SH
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/opt/dkv:\${PYTHONPATH:-}
export HOME=/tmp/as13000_home
export HF_HOME=/tmp/as13000_hf
export XDG_CACHE_HOME=/tmp/as13000_xdg
export TRITON_CACHE_DIR=/tmp/as13000_triton
export TMPDIR=$tmp
export VLLM_NO_USAGE_STATS=1
export VLLM_LOGGING_LEVEL=INFO
mkdir -p "\$TMPDIR" "\$HOME" "\$HF_HOME" "\$XDG_CACHE_HOME" "\$TRITON_CACHE_DIR"
cd /opt/dkv
SH
  case "$case_name" in
    native)
      cat >> "$script" <<SH
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model "$MODEL_DIR" \\
  --served-model-name "$MODEL_NAME" \\
  --host 0.0.0.0 \\
  --port "$PORT" \\
  --max-model-len "$MAX_MODEL_LEN" \\
  --gpu-memory-utilization "$GPU_UTIL" \\
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \\
  --max-num-seqs "$MAX_NUM_SEQS" \\
  --generation-config vllm \\
  --no-enable-log-requests \\
  >> "$log" 2>&1
SH
      ;;
    lmcache_cpu)
      cat >> "$script" <<SH
export LMCACHE_CONFIG_FILE="$RUN_ROOT/configs/lmcache_cpu.yaml"
export LMCACHE_TRACK_USAGE=false
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model "$MODEL_DIR" \\
  --served-model-name "$MODEL_NAME" \\
  --host 0.0.0.0 \\
  --port "$PORT" \\
  --max-model-len "$MAX_MODEL_LEN" \\
  --gpu-memory-utilization "$GPU_UTIL" \\
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \\
  --max-num-seqs "$MAX_NUM_SEQS" \\
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \\
  --generation-config vllm \\
  --no-enable-log-requests \\
  >> "$log" 2>&1
SH
      ;;
    dkv_as13000)
      cat >> "$script" <<SH
export MOCK_ETCD_DB="$RUN_ROOT/dkv_mock_etcd.sqlite"
export DKV_AUTO_INJECT=0
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model "$MODEL_DIR" \\
  --served-model-name "$MODEL_NAME" \\
  --host 0.0.0.0 \\
  --port "$PORT" \\
  --max-model-len "$MAX_MODEL_LEN" \\
  --gpu-memory-utilization "$GPU_UTIL" \\
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \\
  --max-num-seqs "$MAX_NUM_SEQS" \\
  --kv-transfer-config '{"kv_connector":"DKVEngineConnectorV1","kv_connector_module_path":"distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1","kv_role":"kv_both","kv_connector_extra_config":{"config_path":"$RUN_ROOT/configs/dkv_as13000.json"}}' \\
  --generation-config vllm \\
  --no-enable-log-requests \\
  >> "$log" 2>&1
SH
      ;;
  esac
  chmod +x "$script"
}

run_case() {
  local case_name="$1"
  local status_file="$RUN_ROOT/results/${case_name}.status"
  local result_json="$RUN_ROOT/results/${case_name}_sample8.json"
  local stdout_log="$RUN_ROOT/logs/${case_name}_bench_stdout.log"

  echo "START $(date -Iseconds) $case_name" | tee "$status_file"
  stop_server
  set +e
  python3 /opt/as13000/scripts/bench_longbenchv2_sample.py \
    --data-file "$DATA_FILE" \
    --template-file "$TEMPLATE_FILE" \
    --tokenizer "$MODEL_DIR" \
    --model "$MODEL_NAME" \
    --api-url "http://127.0.0.1:$PORT/v1/chat/completions" \
    --health-url "http://127.0.0.1:$PORT/health" \
    --max-prompt-tokens "$MAX_PROMPT_TOKENS" \
    --max-output-tokens "$MAX_OUTPUT_TOKENS" \
    --timeout-s "$TIMEOUT_S" \
    --ready-timeout-s "$READY_TIMEOUT_S" \
    --phase "$PHASE" \
    --start-cmd "$RUN_ROOT/scripts/start_${case_name}.sh" \
    --stop-cmd "$RUN_ROOT/scripts/stop_vllm.sh" \
    --result-json "$result_json" \
    > "$stdout_log" 2>&1
  local rc=$?
  set -e
  stop_server
  echo "END $(date -Iseconds) $case_name rc=$rc" | tee -a "$status_file"
  return 0
}

write_dkv_config
write_lmcache_config
write_start_script native
write_start_script lmcache_cpu
write_start_script dkv_as13000

if [[ " $CASES " == *" native "* ]]; then
  run_case native
fi

if [[ " $CASES " == *" lmcache_cpu "* ]]; then
  run_case lmcache_cpu
fi

if [[ " $CASES " == *" dkv_as13000 "* ]]; then
  if [[ "$DKV_CLEAN" == "1" ]]; then
    rm -rf "$AS13000_DIR"
    mkdir -p "$AS13000_DIR"
  fi
  run_case dkv_as13000
fi

du -sh "$AS13000_DIR" 2>/dev/null | tee "$RUN_ROOT/results/as13000_storage_usage.txt" || true
python3 /opt/as13000/scripts/summarize_as13000_results.py --run-root "$RUN_ROOT" --as13000-dir "$AS13000_DIR" || true

echo "Results: $RUN_ROOT"
