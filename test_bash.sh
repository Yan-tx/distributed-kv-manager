#!/usr/bin/env bash
set -euo pipefail

# Run inside the benchmark container, for example:
#   cd /workspace/distributed_kv_manager
#   bash test_bash.sh --dataset-path /tmp/datasets/hotpot_trunc_400.jsonl

REPO_DIR_DEFAULT="/workspace/distributed_kv_manager"
PYTHON_DEFAULT="python"
BENCH_PY_DEFAULT="${REPO_DIR_DEFAULT}/vllm/benchmarks/benchmark_serving.py"
CONFIG_PATH_DEFAULT="${REPO_DIR_DEFAULT}/config.json"

BACKEND_DEFAULT="vllm"
MODEL_DEFAULT="/tmp/ckpt/Qwen3-0.6B"
END_POINT_DEFAULT="/v1/completions"
DATASET_NAME_DEFAULT="custom"
DATASET_PATH_DEFAULT="/tmp/datasets/hotpot_trunc_800.jsonl"
PERCENTILE_METRICS_DEFAULT="ttft,tpot,itl,e2el"
CUSTOM_OUTPUT_LEN_DEFAULT="2"
GPU_MEMORY_UTILIZATION_DEFAULT="0.7"
MAX_NUM_BATCHED_TOKENS_DEFAULT="512"
MAX_NUM_SEQS_DEFAULT="16"

DP_SIZE_DEFAULT="1"
TP_SIZE_DEFAULT="1"
PP_SIZE_DEFAULT="1"
DIST_BACKEND_DEFAULT=""
VISIBLE_GPUS_DEFAULT="0"

HOST_DEFAULT="127.0.0.1"
PORT_DEFAULT="8100"
HEALTH_PATH_DEFAULT="/v1/models"

SWEEPS_DEFAULT=(
  "num_prompts=5 request_rate=0.5 max_concurrency=3"
)

MONITOR_INTERVAL_DEFAULT=1
WAIT_READY_TIMEOUT_SEC=600
WAIT_READY_INTERVAL_SEC=1

REPO_DIR="${REPO_DIR_DEFAULT}"
PYTHON="${PYTHON_DEFAULT}"
BENCH_PY="${BENCH_PY_DEFAULT}"
CONFIG_PATH="${CONFIG_PATH_DEFAULT}"
BACKEND="${BACKEND_DEFAULT}"
MODEL="${MODEL_DEFAULT}"
END_POINT="${END_POINT_DEFAULT}"
DATASET_NAME="${DATASET_NAME_DEFAULT}"
DATASET_PATH="${DATASET_PATH_DEFAULT}"
PERCENTILE_METRICS="${PERCENTILE_METRICS_DEFAULT}"
CUSTOM_OUTPUT_LEN="${CUSTOM_OUTPUT_LEN_DEFAULT}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION_DEFAULT}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS_DEFAULT}"
MAX_NUM_SEQS="${MAX_NUM_SEQS_DEFAULT}"
CUSTOM_SKIP_CHAT_TEMPLATE=1
DP_SIZE="${DP_SIZE_DEFAULT}"
TP_SIZE="${TP_SIZE_DEFAULT}"
PP_SIZE="${PP_SIZE_DEFAULT}"
DIST_BACKEND="${DIST_BACKEND_DEFAULT}"
VISIBLE_GPUS="${VISIBLE_GPUS_DEFAULT}"
HOST="${HOST_DEFAULT}"
PORT="${PORT_DEFAULT}"
HEALTH_PATH="${HEALTH_PATH_DEFAULT}"
SWEEPS_FILE=""
MONITOR_INTERVAL="${MONITOR_INTERVAL_DEFAULT}"
OUT_DIR=""
EXP_PREFIX=""
RESTART_BETWEEN_COLD_HOT=1
CLEAR_KV_BEFORE_SWEEP=1
ENABLE_TTFT_TRACE=1
SERVICE_LOG=""
PID_FILE=""
MONITOR_PID_FILE=""
MONITOR_LOG_FILE=""
NET_DEV=""

usage() {
  cat <<EOF
Usage:
  $0 [options]

Options:
  --repo-dir PATH              repo path in container (default: ${REPO_DIR_DEFAULT})
  --python PATH                python executable (default: ${PYTHON_DEFAULT})
  --bench-py PATH              benchmark_serving.py path
  --config-path PATH           DKV config path (default: ${CONFIG_PATH_DEFAULT})
  --model PATH                 model path (default: ${MODEL_DEFAULT})
  --dataset-name NAME          dataset name (default: ${DATASET_NAME_DEFAULT})
  --dataset-path PATH          dataset path (default: ${DATASET_PATH_DEFAULT})
  --custom-output-len N        output length for custom dataset (default: ${CUSTOM_OUTPUT_LEN_DEFAULT})
  --gpu-memory-utilization N   vLLM GPU memory utilization (default: ${GPU_MEMORY_UTILIZATION_DEFAULT})
  --max-num-batched-tokens N   vLLM max batched tokens (default: ${MAX_NUM_BATCHED_TOKENS_DEFAULT})
  --max-num-seqs N             vLLM max active sequences (default: ${MAX_NUM_SEQS_DEFAULT})
  --no-custom-skip-chat-template
  --backend NAME
  --endpoint PATH
  --percentile-metrics STR
  --host HOST
  --port PORT
  --health-path PATH
  --tp SIZE
  --dp SIZE
  --pp SIZE
  --dist-backend NAME
  --visible-gpus STR
  --sweeps-file PATH           one sweep per line: num_prompts=... request_rate=... max_concurrency=...
  --monitor-interval SEC
  --out-dir PATH
  --exp-prefix STR
  --no-restart-between         do not restart service between cold and hot
  --no-clear-kv                do not clear /kvcache_v1 and metadata before sweep
  --no-ttft-trace              disable DKV_TTFT_TRACE
  -h, --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-dir) REPO_DIR="$2"; shift 2;;
    --python) PYTHON="$2"; shift 2;;
    --bench-py) BENCH_PY="$2"; shift 2;;
    --config-path) CONFIG_PATH="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --dataset-name) DATASET_NAME="$2"; shift 2;;
    --dataset-path) DATASET_PATH="$2"; shift 2;;
    --custom-output-len) CUSTOM_OUTPUT_LEN="$2"; shift 2;;
    --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; shift 2;;
    --max-num-batched-tokens) MAX_NUM_BATCHED_TOKENS="$2"; shift 2;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2;;
    --no-custom-skip-chat-template) CUSTOM_SKIP_CHAT_TEMPLATE=0; shift;;
    --backend) BACKEND="$2"; shift 2;;
    --endpoint|--end-point) END_POINT="$2"; shift 2;;
    --percentile-metrics) PERCENTILE_METRICS="$2"; shift 2;;
    --host) HOST="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --health-path) HEALTH_PATH="$2"; shift 2;;
    --tp) TP_SIZE="$2"; shift 2;;
    --dp) DP_SIZE="$2"; shift 2;;
    --pp) PP_SIZE="$2"; shift 2;;
    --dist-backend) DIST_BACKEND="$2"; shift 2;;
    --visible-gpus) VISIBLE_GPUS="$2"; shift 2;;
    --sweeps-file) SWEEPS_FILE="$2"; shift 2;;
    --monitor-interval) MONITOR_INTERVAL="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --exp-prefix) EXP_PREFIX="$2"; shift 2;;
    --no-restart-between) RESTART_BETWEEN_COLD_HOT=0; shift;;
    --no-clear-kv) CLEAR_KV_BEFORE_SWEEP=0; shift;;
    --no-ttft-trace) ENABLE_TTFT_TRACE=0; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1;;
  esac
done

SWEEPS=("${SWEEPS_DEFAULT[@]}")
if [[ -n "${SWEEPS_FILE}" ]]; then
  [[ -f "${SWEEPS_FILE}" ]] || { echo "ERROR: sweeps file not found: ${SWEEPS_FILE}" >&2; exit 1; }
  mapfile -t SWEEPS < <(grep -v '^[[:space:]]*$' "${SWEEPS_FILE}" | grep -v '^[[:space:]]*#')
fi
BASE_GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}"
BASE_MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}"
BASE_MAX_NUM_SEQS="${MAX_NUM_SEQS}"

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_DIR}/exp_logs_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "${OUT_DIR}"
SUMMARY_CSV="${OUT_DIR}/summary.csv"
echo "exp,model,dataset_name,dataset_path,metric,cold,hot,abs_diff,rel_diff" > "${SUMMARY_CSV}"

log() { echo "[$(date '+%F %T')] $*"; }
HEALTH_URL="http://${HOST}:${PORT}${HEALTH_PATH}"

detect_net_dev() {
  awk -F: '
    NR > 2 {
      gsub(/^[ \t]+|[ \t]+$/, "", $1)
      if ($1 != "lo") { print $1; exit }
    }
  ' /proc/net/dev 2>/dev/null || true
}

stop_service() {
  log "Stopping service on port ${PORT}"
  pkill -TERM -f 'vllm.entrypoints.openai.api_server' 2>/dev/null || true
  for _ in {1..20}; do
    if ! pgrep -f 'vllm.entrypoints.openai.api_server' >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  pkill -KILL -f 'vllm.entrypoints.openai.api_server' 2>/dev/null || true
}

clear_kv_state() {
  log "Clearing external KV state"
  rm -rf /kvcache_v1/* /kvcache/v1/* 2>/dev/null || true
  rm -f /tmp/mock_etcd.sqlite /tmp/kv_engine_debug.log /tmp/vllm_ttft_trace.log 2>/dev/null || true
}

start_service() {
  local clear_flag="$1"
  SERVICE_LOG="$2"
  PID_FILE="$3"

  [[ "${clear_flag}" == "1" ]] && clear_kv_state
  : > "${SERVICE_LOG}"

  export USE_VLLM_V1=1
  export VLLM_USE_V1=1
  export KV_CLEAN_BEFORE_START=0
  export VLLM_LOG_LEVEL="${VLLM_LOG_LEVEL:-INFO}"
  export DKV_TTFT_TRACE="${ENABLE_TTFT_TRACE}"
  export VLLM_NO_USAGE_STATS=1
  export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
  export KV_DEBUG_DUMP=1
  export KV_DEBUG_DUMP_FILE=/tmp/kv_engine_debug.log
  if [[ -n "${VISIBLE_GPUS}" ]]; then
    export CUDA_VISIBLE_DEVICES="${VISIBLE_GPUS}"
    export TOPS_VISIBLE_DEVICES="${VISIBLE_GPUS}"
    export VISIBLE_GCUS="${VISIBLE_GPUS}"
  fi

  local kv_json
  kv_json='{"kv_connector":"DKVEngineConnectorV1","kv_connector_module_path":"distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1","kv_role":"kv_both","kv_connector_extra_config":{"config_path":"'"${CONFIG_PATH}"'"}}'

  local args=(
    -u -m vllm.entrypoints.openai.api_server
    --model "${MODEL}"
    --port "${PORT}"
    --enable-prefix-caching
    --max-model-len 2048
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --kv-transfer-config "${kv_json}"
    --disable-log-requests
    --enforce-eager
  )
  [[ "${TP_SIZE}" -gt 1 ]] && args+=(--tensor-parallel-size "${TP_SIZE}")
  [[ "${DP_SIZE}" -gt 1 ]] && args+=(--data-parallel-size "${DP_SIZE}")
  [[ "${PP_SIZE}" -gt 1 ]] && args+=(--pipeline-parallel-size "${PP_SIZE}" --distributed-executor-backend mp)
  [[ -n "${DIST_BACKEND}" ]] && args+=(--distributed-executor-backend "${DIST_BACKEND}")

  log "Starting service -> ${SERVICE_LOG}"
  (cd "${REPO_DIR}" && "${PYTHON}" "${args[@]}") >>"${SERVICE_LOG}" 2>&1 &
  echo $! > "${PID_FILE}"
  log "Service PID=$(cat "${PID_FILE}")"
}

wait_ready() {
  log "Waiting service ready: ${HEALTH_URL}"
  local start_ts now
  start_ts="$(date +%s)"
  while true; do
    if curl -sS --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1; then
      log "Service is ready"
      return 0
    fi
    now="$(date +%s)"
    if (( now - start_ts > WAIT_READY_TIMEOUT_SEC )); then
      log "ERROR: service not ready; tail service log:"
      tail -n 160 "${SERVICE_LOG}" || true
      return 1
    fi
    sleep "${WAIT_READY_INTERVAL_SEC}"
  done
}

start_monitor() {
  local exp_tag="$1"
  MONITOR_PID_FILE="${OUT_DIR}/monitor_${exp_tag}.pid"
  MONITOR_LOG_FILE="${OUT_DIR}/resource_monitor_${exp_tag}.csv"
  NET_DEV="${NET_DEV:-$(detect_net_dev)}"
  echo "timestamp,exp,hostname,gpu_idx,gpu_mem_used_mb,gpu_mem_total_mb,mem_used_mb,mem_total_mb,mem_buffer_mb,mem_cache_mb,disk_used_gb,disk_total_gb,net_rx,net_tx" > "${MONITOR_LOG_FILE}"

  log "Starting resource monitor dev=${NET_DEV:-none}, interval=${MONITOR_INTERVAL}s -> ${MONITOR_LOG_FILE}"
  bash -c '
    set +euo pipefail
    exp="$1"; interval="$2"; log_file="$3"; gpus="$4"; dev="$5"
    prev_rx=0; prev_tx=0; prev_ts=$(date +%s)
    if [[ -n "$dev" && -r /proc/net/dev ]]; then
      line=$(awk -v d="$dev" -F: "$1 ~ d {print \$2}" /proc/net/dev)
      prev_rx=$(echo "$line" | awk "{print \$1+0}")
      prev_tx=$(echo "$line" | awk "{print \$9+0}")
    fi
    while true; do
      ts_human=$(date "+%Y-%m-%d %H:%M:%S")
      ts=$(date +%s)
      host=$(hostname)
      mem_stats=$(free -m 2>/dev/null | awk "/^Mem:/ {print \$3,\$2,\$6,\$7}")
      mem_used=$(echo "$mem_stats" | awk "{print \$1+0}")
      mem_total=$(echo "$mem_stats" | awk "{print \$2+0}")
      mem_buffer=$(echo "$mem_stats" | awk "{print \$3+0}")
      mem_cache=$(echo "$mem_stats" | awk "{print \$4+0}")
      disk_stats=$(df -BG / 2>/dev/null | awk "NR==2 {gsub(/G/,\"\"); print \$3,\$2}")
      disk_used=$(echo "$disk_stats" | awk "{print \$1+0}")
      disk_total=$(echo "$disk_stats" | awk "{print \$2+0}")
      net_rx=0.00; net_tx=0.00
      if [[ -n "$dev" && -r /proc/net/dev ]]; then
        line=$(awk -v d="$dev" -F: "$1 ~ d {print \$2}" /proc/net/dev)
        rx=$(echo "$line" | awk "{print \$1+0}")
        tx=$(echo "$line" | awk "{print \$9+0}")
        dt=$((ts - prev_ts)); [[ "$dt" -le 0 ]] && dt=1
        net_rx=$(awk -v a="$rx" -v b="$prev_rx" -v d="$dt" "BEGIN {printf \"%.2f\", (a-b)*8/d/1000000}")
        net_tx=$(awk -v a="$tx" -v b="$prev_tx" -v d="$dt" "BEGIN {printf \"%.2f\", (a-b)*8/d/1000000}")
        prev_rx="$rx"; prev_tx="$tx"; prev_ts="$ts"
      fi
      gpu_list=${gpus:-0}
      for gpu_idx in $(echo "$gpu_list" | tr "," " "); do
        gpu_mem_used=0; gpu_mem_total=0
        gpu_stats=$(nvidia-smi --id="$gpu_idx" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr "," " " || true)
        if [[ -n "$gpu_stats" ]]; then
          gpu_mem_used=$(echo "$gpu_stats" | awk "{print \$1+0}")
          gpu_mem_total=$(echo "$gpu_stats" | awk "{print \$2+0}")
        fi
        echo "${ts_human},${exp},${host},${gpu_idx},${gpu_mem_used},${gpu_mem_total},${mem_used},${mem_total},${mem_buffer},${mem_cache},${disk_used},${disk_total},${net_rx},${net_tx}" >> "${log_file}"
      done
      sleep "$interval"
    done
  ' monitor "${exp_tag}" "${MONITOR_INTERVAL}" "${MONITOR_LOG_FILE}" "${VISIBLE_GPUS}" "${NET_DEV}" >/dev/null 2>&1 &
  echo $! > "${MONITOR_PID_FILE}"
}

stop_monitor() {
  if [[ -f "${MONITOR_PID_FILE}" ]]; then
    local pid
    pid="$(cat "${MONITOR_PID_FILE}" || true)"
    if [[ -n "${pid}" ]]; then
      kill -TERM "${pid}" 2>/dev/null || true
      sleep 1
      kill -KILL "${pid}" 2>/dev/null || true
    fi
    rm -f "${MONITOR_PID_FILE}"
  fi
}

plot_monitor_data() {
  local exp_tag="$1"
  local monitor_csv="${OUT_DIR}/resource_monitor_${exp_tag}.csv"
  local plot_png="${OUT_DIR}/resource_monitor_${exp_tag}.png"
  [[ -f "${monitor_csv}" ]] || { log "No monitor data for ${exp_tag}"; return 0; }
  log "Generating resource monitor plot -> ${plot_png}"
  "${PYTHON}" - <<'PY' "${monitor_csv}" "${plot_png}" "${exp_tag}"
import sys
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

csv_path, png_path, exp_tag = sys.argv[1:]
df = pd.read_csv(csv_path)
if df.empty:
    raise SystemExit(0)
df["timestamp"] = pd.to_datetime(df["timestamp"])
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle(f"Resource Monitor - {exp_tag}", fontsize=16, fontweight="bold")

ax = axes[0, 0]
for gpu_idx in sorted(df["gpu_idx"].unique()):
    g = df[df["gpu_idx"] == gpu_idx]
    ax.plot(g["timestamp"], g["gpu_mem_used_mb"], label=f"GPU {gpu_idx}")
ax.set_title("GPU Memory Used (MB)")
ax.legend()

ax = axes[0, 1]
sys_df = df.groupby("timestamp")[["mem_used_mb", "mem_buffer_mb", "mem_cache_mb"]].mean().reset_index()
ax.plot(sys_df["timestamp"], sys_df["mem_used_mb"], label="Used")
ax.plot(sys_df["timestamp"], sys_df["mem_buffer_mb"], label="Buffer")
ax.plot(sys_df["timestamp"], sys_df["mem_cache_mb"], label="Cache")
ax.set_title("Memory Usage (MB)")
ax.legend()

ax = axes[1, 0]
disk_df = df.groupby("timestamp")[["disk_used_gb"]].mean().reset_index()
ax.plot(disk_df["timestamp"], disk_df["disk_used_gb"], label="Used")
ax.set_title("Disk Usage (GB)")
ax.legend()

ax = axes[1, 1]
net_df = df.groupby("timestamp")[["net_rx", "net_tx"]].mean().reset_index()
ax.plot(net_df["timestamp"], net_df["net_rx"], label="Receive (Mbps)")
ax.plot(net_df["timestamp"], net_df["net_tx"], label="Transmit (Mbps)")
ax.set_title("Network Traffic (Mbps)")
ax.legend()

ax = axes[2, 0]
for gpu_idx in sorted(df["gpu_idx"].unique()):
    g = df[df["gpu_idx"] == gpu_idx].copy()
    total = g["gpu_mem_total_mb"].replace(0, pd.NA)
    ax.plot(g["timestamp"], g["gpu_mem_used_mb"] / total * 100, label=f"GPU {gpu_idx}")
ax.set_title("GPU Memory Usage (%)")
ax.set_xlabel("Time")
ax.legend()

ax = axes[2, 1]
mem_total = sys_df["mem_used_mb"].copy()
total_df = df.groupby("timestamp")[["mem_total_mb"]].mean().reset_index()
ax.plot(sys_df["timestamp"], sys_df["mem_used_mb"] / total_df["mem_total_mb"].replace(0, pd.NA) * 100, label="Memory Usage")
ax.set_title("Memory Usage (%)")
ax.set_xlabel("Time")
ax.legend()

for ax in axes.ravel():
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    for label in ax.get_xticklabels():
        label.set_rotation(45)
plt.tight_layout()
plt.savefig(png_path, dpi=180, bbox_inches="tight")
plt.close()
print(f"Monitor plot saved to: {png_path}")
PY
}

run_bench() {
  local tag="$1"
  local exp="$2"
  local log_file="${OUT_DIR}/${exp}_${tag}.log"
  local -a extra_args=("${@:3}")
  log "Running benchmark (${tag}) -> ${log_file}"
  local -a args=(
    "${BENCH_PY}"
    --backend "${BACKEND}"
    --model "${MODEL}"
    --dataset-name "${DATASET_NAME}"
    --dataset-path "${DATASET_PATH}"
    --host "${HOST}"
    --port "${PORT}"
    --endpoint "${END_POINT}"
    --percentile-metrics "${PERCENTILE_METRICS}"
    --custom-output-len "${CUSTOM_OUTPUT_LEN}"
  )
  [[ "${CUSTOM_SKIP_CHAT_TEMPLATE}" == "1" ]] && args+=(--custom-skip-chat-template)
  "${PYTHON}" "${args[@]}" "${extra_args[@]}" 2>&1 | tee "${log_file}"
  grep -q "Successful requests" "${log_file}" || {
    log "ERROR: benchmark (${tag}) did not produce serving metrics"
    return 1
  }
}

summarize_diff() {
  local exp="$1" cold_log="$2" hot_log="$3" out_csv="$4"
  "${PYTHON}" - <<'PY' "${exp}" "${MODEL}" "${DATASET_NAME}" "${DATASET_PATH}" "${cold_log}" "${hot_log}" "${out_csv}"
import csv, math, pathlib, re, sys
exp, model, dataset_name, dataset_path, cold_path, hot_path, out_csv = sys.argv[1:]
targets = {
  "successful_requests_cnt": r"^\s*Successful requests\s*:\s*([0-9]+)\s*$",
  "benchmark_duration_s": r"^\s*Benchmark duration\s*\(s\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "request_throughput_rps": r"^\s*Request throughput\s*\(req/s\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "output_tok_throughput_tps": r"^\s*Output token throughput\s*\(tok/s\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "total_tok_throughput_tps": r"^\s*Total Token throughput\s*\(tok/s\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "ttft_mean_ms": r"^\s*Mean\s+TTFT\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "ttft_median_ms": r"^\s*Median\s+TTFT\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "ttft_p99_ms": r"^\s*P99\s+TTFT\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "tpot_mean_ms": r"^\s*Mean\s+TPOT\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "tpot_median_ms": r"^\s*Median\s+TPOT\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "tpot_p99_ms": r"^\s*P99\s+TPOT\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "itl_mean_ms": r"^\s*Mean\s+ITL\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "itl_median_ms": r"^\s*Median\s+ITL\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "itl_p99_ms": r"^\s*P99\s+ITL\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "e2el_mean_ms": r"^\s*Mean\s+E2EL\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "e2el_median_ms": r"^\s*Median\s+E2EL\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
  "e2el_p99_ms": r"^\s*P99\s+E2EL\s*\(ms\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
}
compiled = {k: re.compile(v, re.I) for k, v in targets.items()}
def extract(path):
    out = {}
    for line in pathlib.Path(path).read_text(errors="ignore").splitlines():
        for key, pat in compiled.items():
            m = pat.match(line)
            if m:
                s = m.group(1)
                out[key] = float(s) if "." in s else int(s)
    return out
def is_num(x): return isinstance(x, (int, float)) and math.isfinite(float(x))
def fmt(x): return "NA" if not is_num(x) else f"{float(x):.6g}"
cold, hot = extract(cold_path), extract(hot_path)
with open(out_csv, "a", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    for metric in targets:
        c, h = cold.get(metric, float("nan")), hot.get(metric, float("nan"))
        if is_num(c) and is_num(h):
            diff = float(h) - float(c)
            rel = diff / float(c) if float(c) != 0 else float("nan")
            w.writerow([exp, model, dataset_name, dataset_path, metric, c, h, diff, rel])
        else:
            w.writerow([exp, model, dataset_name, dataset_path, metric, c, h, "", ""])
print(f"[summary] {exp}")
for metric in ["request_throughput_rps", "ttft_mean_ms", "ttft_median_ms", "ttft_p99_ms", "tpot_mean_ms", "e2el_mean_ms"]:
    c, h = cold.get(metric, float("nan")), hot.get(metric, float("nan"))
    if is_num(c) and is_num(h):
        diff = float(h) - float(c)
        rel = diff / float(c) if float(c) != 0 else float("nan")
        print(f"  {metric}: cold={fmt(c)} hot={fmt(h)} diff={fmt(diff)} rel={fmt(rel)}")
    else:
        print(f"  {metric}: cold={fmt(c)} hot={fmt(h)}")
PY
}

trap 'log "Exiting; cleanup"; stop_monitor; stop_service' EXIT

log "Outputs in: ${OUT_DIR}"
log "Summary CSV: ${SUMMARY_CSV}"
log "Dataset: ${DATASET_PATH}"
log "Sweeps: ${#SWEEPS[@]}"

for spec in "${SWEEPS[@]}"; do
  log "============================================================"
  log "SWEEP: ${spec}"
  declare -A P=()
  for kv in ${spec}; do
    k="${kv%%=*}"
    v="${kv#*=}"
    P["$k"]="$v"
  done

  num_prompts="${P[num_prompts]:-10}"
  request_rate="${P[request_rate]:-0.5}"
  max_concurrency="${P[max_concurrency]:-3}"
  MAX_NUM_BATCHED_TOKENS="${P[max_num_batched_tokens]:-${BASE_MAX_NUM_BATCHED_TOKENS}}"
  MAX_NUM_SEQS="${P[max_num_seqs]:-${BASE_MAX_NUM_SEQS}}"
  GPU_MEMORY_UTILIZATION="${P[gpu_memory_utilization]:-${BASE_GPU_MEMORY_UTILIZATION}}"
  dataset_path="${P[dataset_path]:-${DATASET_PATH}}"
  model="${P[model]:-${MODEL}}"
  DATASET_PATH="${dataset_path}"
  MODEL="${model}"

  model_tag="$(basename "${MODEL}")"
  data_tag="$(basename "${DATASET_PATH}")"
  prefix="${EXP_PREFIX:+${EXP_PREFIX}_}"
  exp="${prefix}${model_tag}_${data_tag}_np${num_prompts}_rr${request_rate}_mc${max_concurrency}_mbt${MAX_NUM_BATCHED_TOKENS}_ms${MAX_NUM_SEQS}"
  log "Service params: max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}, max_num_seqs=${MAX_NUM_SEQS}, gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
  service_log="${OUT_DIR}/${exp}_service.log"
  hot_service_log="${OUT_DIR}/${exp}_service_hot.log"
  pid_file="${OUT_DIR}/${exp}.pid"
  bench_args=(--max-concurrency "${max_concurrency}" --num-prompts "${num_prompts}" --request-rate "${request_rate}")

  stop_service
  stop_monitor
  start_monitor "${exp}"
  start_service "${CLEAR_KV_BEFORE_SWEEP}" "${service_log}" "${pid_file}"
  wait_ready
  run_bench cold "${exp}" "${bench_args[@]}"

  if [[ "${RESTART_BETWEEN_COLD_HOT}" == "1" ]]; then
    stop_service
    start_service 0 "${hot_service_log}" "${pid_file}"
    wait_ready
  fi
  run_bench hot "${exp}" "${bench_args[@]}"

  summarize_diff "${exp}" "${OUT_DIR}/${exp}_cold.log" "${OUT_DIR}/${exp}_hot.log" "${SUMMARY_CSV}"
  stop_service
  stop_monitor
  plot_monitor_data "${exp}"
  log "DONE: ${exp}"
done

log "ALL DONE. Summary: ${SUMMARY_CSV}"
log "Resource monitor CSV: ${OUT_DIR}/resource_monitor_*.csv"
log "Resource monitor PNG: ${OUT_DIR}/resource_monitor_*.png"
