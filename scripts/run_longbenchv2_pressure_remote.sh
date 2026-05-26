#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-$(cat /home/ms-admin/workspace/tiexin/.codex_last_longbenchv2_run)}"
REPO="${REPO:-/home/ms-admin/workspace/tiexin/distributed-kv-manager-radix-codex-20260525_0248}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.21.0-cu129}"
MODEL_DIR="${MODEL_DIR:-/mnt/data/tiexin/models/Qwen2.5-7B-Instruct-1M}"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-7B-Instruct-1M}"
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-120000}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-128}"
GPU_UTIL="${GPU_UTIL:-0.50}"
LMCACHE_CPU_GB="${LMCACHE_CPU_GB:-4.0}"
RUN_CASES="${RUN_CASES:-native lmcache_limited dkv_radix}"

mkdir -p "$RUN_ROOT"/{logs,results,scripts,kv,lmcache,configs}

cat > "$RUN_ROOT/config_dkv_radix.json" <<JSON
{
  "kv_transfer_config": {
    "use_v1": true,
    "storage_type": "v1_layered",
    "storage_dir": "$RUN_ROOT/kv/dkv",
    "etcd_endpoints": ["127.0.0.1:2379"],
    "enable_ssd_caching": false,
    "ssd_cache_dir": "$RUN_ROOT/kv/ssd_cache",
    "enable_prefetch": true,
    "v1_prefetch_top_k": 10,
    "cache_mode": "none",
    "mem_cache_capacity_gb": 8,
    "kv_expire_time": 86400,
    "cleanup_interval": 3600,
    "crail_dir": "$RUN_ROOT/kv/crail_kvcache",
    "local_dir": "$RUN_ROOT/kv/local",
    "dkv_storage_path": "$RUN_ROOT/kv/dkv/v1",
    "store_after_prefill": true,
    "remote_dir": "$RUN_ROOT/kv/remote",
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

cat > "$RUN_ROOT/config_lmcache_limited.yaml" <<YAML
chunk_size: 256
local_cpu: true
max_local_cpu_size: $LMCACHE_CPU_GB
local_disk: null
max_local_disk_size: 0
remote_url: null
remote_serde: naive
save_unfull_chunk: true
YAML

cat > "$RUN_ROOT/scripts/stop_vllm.sh" <<'SH'
#!/usr/bin/env bash
pkill -f "vllm.entrypoints.openai.api_server" >/dev/null 2>&1 || true
sleep 3
SH
chmod +x "$RUN_ROOT/scripts/stop_vllm.sh"

write_start_script() {
  local kind="$1"
  local path="$RUN_ROOT/scripts/start_${kind}.sh"
  cat > "$path" <<SH
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/mnt/data/tiexin/vllm021_runtime_patch:/workspace/repo:\${PYTHONPATH:-}
export HOME=/mnt/data/tiexin/cache_home
export HF_HOME=/mnt/data/tiexin/hf_cache
export XDG_CACHE_HOME=/mnt/data/tiexin/xdg_cache
export TRITON_CACHE_DIR=/mnt/data/tiexin/triton_cache
case "$kind" in
  native) export TMPDIR=/tmp/na ;;
  lmcache_limited) export TMPDIR=/tmp/lm ;;
  dkv_radix) export TMPDIR=/tmp/dk ;;
esac
export VLLM_NO_USAGE_STATS=1
export VLLM_LOGGING_LEVEL=INFO
mkdir -p "\$TMPDIR"
cd /workspace/repo
SH
  case "$kind" in
    native)
      cat >> "$path" <<SH
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model $MODEL_DIR \\
  --served-model-name $MODEL_NAME \\
  --host 0.0.0.0 \\
  --port 8106 \\
  --max-model-len 131072 \\
  --gpu-memory-utilization $GPU_UTIL \\
  --max-num-batched-tokens 16384 \\
  --max-num-seqs 1 \\
  --generation-config vllm \\
  --no-enable-log-requests \\
  >> $RUN_ROOT/logs/native_service.log 2>&1
SH
      ;;
    lmcache_limited)
      cat >> "$path" <<SH
export LMCACHE_CONFIG_FILE=$RUN_ROOT/config_lmcache_limited.yaml
export LMCACHE_TRACK_USAGE=false
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model $MODEL_DIR \\
  --served-model-name $MODEL_NAME \\
  --host 0.0.0.0 \\
  --port 8106 \\
  --max-model-len 131072 \\
  --gpu-memory-utilization $GPU_UTIL \\
  --max-num-batched-tokens 16384 \\
  --max-num-seqs 1 \\
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \\
  --generation-config vllm \\
  --no-enable-log-requests \\
  >> $RUN_ROOT/logs/lmcache_limited_service.log 2>&1
SH
      ;;
    dkv_radix)
      cat >> "$path" <<SH
export MOCK_ETCD_DB=$RUN_ROOT/kv/mock_etcd.sqlite
export DKV_AUTO_INJECT=0
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model $MODEL_DIR \\
  --served-model-name $MODEL_NAME \\
  --host 0.0.0.0 \\
  --port 8106 \\
  --max-model-len 131072 \\
  --gpu-memory-utilization $GPU_UTIL \\
  --max-num-batched-tokens 16384 \\
  --max-num-seqs 1 \\
  --kv-transfer-config '{"kv_connector":"DKVEngineConnectorV1","kv_connector_module_path":"distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1","kv_role":"kv_both","kv_connector_extra_config":{"config_path":"$RUN_ROOT/config_dkv_radix.json"}}' \\
  --generation-config vllm \\
  --no-enable-log-requests \\
  >> $RUN_ROOT/logs/dkv_radix_service.log 2>&1
SH
      ;;
  esac
  chmod +x "$path"
}

write_start_script native
write_start_script lmcache_limited
write_start_script dkv_radix

run_case() {
  local case_name="$1"
  local start_script="$RUN_ROOT/scripts/start_${case_name}.sh"
  local result_json="$RUN_ROOT/results/${case_name}_sample8.json"
  local stdout_log="$RUN_ROOT/logs/${case_name}_bench_stdout.log"
  local status_file="$RUN_ROOT/results/${case_name}.status"
  local container="codex-lbv2-${case_name}"

  echo "START $(date -Iseconds) $case_name" | tee "$status_file"
  docker rm -f "$container" >/dev/null 2>&1 || true
  set +e
  docker run --rm --name "$container" --gpus all --ipc=host --entrypoint bash \
    -v /mnt/data/tiexin:/mnt/data/tiexin \
    -v "$REPO":/workspace/repo \
    -v /home/ms-admin/workspace/tiexin/LongBench:/workspace/LongBench:ro \
    "$IMAGE" -lc "python3 $RUN_ROOT/scripts/bench_longbenchv2_sample.py \
      --data-file $RUN_ROOT/data/sample8.json \
      --template-file /workspace/LongBench/prompts/0shot.txt \
      --tokenizer $MODEL_DIR \
      --model $MODEL_NAME \
      --max-prompt-tokens $MAX_PROMPT_TOKENS \
      --max-output-tokens $MAX_OUTPUT_TOKENS \
      --phase both \
      --start-cmd $start_script \
      --stop-cmd $RUN_ROOT/scripts/stop_vllm.sh \
      --result-json $result_json" > "$stdout_log" 2>&1
  local rc=$?
  set -e
  echo "END $(date -Iseconds) $case_name rc=$rc" | tee -a "$status_file"
  docker rm -f "$container" >/dev/null 2>&1 || true
  return 0
}

if [[ " $RUN_CASES " == *" native "* ]]; then
  rm -rf "$RUN_ROOT/kv" "$RUN_ROOT/lmcache"
  mkdir -p "$RUN_ROOT"/{kv,lmcache}
  run_case native
fi

if [[ " $RUN_CASES " == *" lmcache_limited "* ]]; then
  rm -rf "$RUN_ROOT/lmcache"
  mkdir -p "$RUN_ROOT"/lmcache
  run_case lmcache_limited
fi

if [[ " $RUN_CASES " == *" dkv_radix "* ]]; then
  rm -rf "$RUN_ROOT/kv"
  mkdir -p "$RUN_ROOT"/kv
  run_case dkv_radix
fi

du -sh "$RUN_ROOT"/kv "$RUN_ROOT"/lmcache 2>/dev/null | tee "$RUN_ROOT/results/storage_usage.txt"
