#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-}"
[[ -n "${ACTION}" ]] && shift

ROOT_DIR="${ROOT_DIR:-/root/sjtu/l600-dkv-prototype}"
IMAGE_NAME="${IMAGE_NAME:-l600-gcu-vllm-dkv:0.11.0-s8-r50}"
IMAGE_TAR="${IMAGE_TAR:-}"
CONTAINER_NAME="${CONTAINER_NAME:-l600-dkv-prototype}"
HOST_MODEL_DIR="${HOST_MODEL_DIR:-}"
MODEL_PATH="${MODEL_PATH:-/models/Qwen2.5-7B-Instruct-128K-yarn}"
HOST_CACHE_ROOT="${HOST_CACHE_ROOT:-/data2/l600-dkv-prototype-cache}"
HOST_RESULTS_ROOT="${HOST_RESULTS_ROOT:-}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.40}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
PORT="${PORT:-8100}"
VISIBLE_GCUS="${VISIBLE_GCUS:-0}"
CLEAN_CACHE=0
NUM_PROMPTS=100
REQUEST_RATE=1
MAX_CONCURRENCY=1
INPUT_LEN=4096
OUTPUT_LEN=128

usage() {
  cat <<'EOF'
Usage: scripts/run_l600_dkv_prototype.sh ACTION [options]

Actions:
  install     Verify and load the image archive.
  start       Start the DKV OpenAI-compatible service.
  stop        Stop and remove the service container.
  status      Show container and endpoint status.
  logs        Follow the service log.
  smoke       Send one completion request.
  benchmark   Run a random-data serving benchmark.

Common options:
  --root-dir DIR                 Default: /root/sjtu/l600-dkv-prototype
  --image IMAGE                 Docker image tag
  --image-tar FILE              Image archive used by install
  --container NAME              Docker container name
  --host-model-dir DIR          Host directory mounted at /models
  --model PATH                  Model path inside the container
  --host-cache-root DIR         Persistent KV/etcd directory
  --host-results-root DIR       Result directory
  --gpu-memory-utilization N    Default: 0.40
  --max-model-len N             Default: 131072
  --max-num-batched-tokens N    Default: 16384
  --max-num-seqs N              Default: 1
  --port N                      Default: 8100
  --visible-gcus LIST           Default: 0
  --clean-cache                 Clear persistent KV at the next start

Benchmark options:
  --num-prompts N               Default: 100
  --request-rate N              Default: 1; use inf for all at once
  --max-concurrency N           Default: 1
  --input-len N                 Default: 4096
  --output-len N                Default: 128
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root-dir) ROOT_DIR="$2"; shift 2 ;;
    --image) IMAGE_NAME="$2"; shift 2 ;;
    --image-tar) IMAGE_TAR="$2"; shift 2 ;;
    --container) CONTAINER_NAME="$2"; shift 2 ;;
    --host-model-dir) HOST_MODEL_DIR="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --host-cache-root) HOST_CACHE_ROOT="$2"; shift 2 ;;
    --host-results-root) HOST_RESULTS_ROOT="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-num-batched-tokens) MAX_NUM_BATCHED_TOKENS="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --visible-gcus) VISIBLE_GCUS="$2"; shift 2 ;;
    --clean-cache) CLEAN_CACHE=1; shift ;;
    --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
    --request-rate) REQUEST_RATE="$2"; shift 2 ;;
    --max-concurrency) MAX_CONCURRENCY="$2"; shift 2 ;;
    --input-len) INPUT_LEN="$2"; shift 2 ;;
    --output-len) OUTPUT_LEN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

IMAGE_TAR="${IMAGE_TAR:-${ROOT_DIR}/packages/l600-gcu-vllm-dkv_0.11.0-s8-r50.tar.gz}"
HOST_MODEL_DIR="${HOST_MODEL_DIR:-${ROOT_DIR}/models}"
HOST_RESULTS_ROOT="${HOST_RESULTS_ROOT:-${ROOT_DIR}/results}"

CURRENT_RESULT_FILE="${ROOT_DIR}/.current_result_dir"

case "${ACTION}" in
  install)
    test -f "${IMAGE_TAR}" || { echo "ERROR: image archive not found: ${IMAGE_TAR}" >&2; exit 2; }
    sha_file="${IMAGE_TAR}.sha256"
    if [[ -f "${sha_file}" ]]; then
      (cd "$(dirname "${IMAGE_TAR}")" && sha256sum -c "$(basename "${sha_file}")")
    else
      echo "WARNING: checksum file not found: ${sha_file}" >&2
    fi
    docker load -i "${IMAGE_TAR}"
    docker image inspect "${IMAGE_NAME}" --format 'image={{.RepoTags}} id={{.Id}}'
    ;;
  start)
    model_relative_path="${MODEL_PATH#/models/}"
    test -f "${HOST_MODEL_DIR}/${model_relative_path}/config.json" || {
      echo "ERROR: model not found: ${HOST_MODEL_DIR}/${model_relative_path}" >&2
      exit 2
    }
    docker image inspect "${IMAGE_NAME}" >/dev/null
    mkdir -p "${HOST_CACHE_ROOT}/kvcache" "${HOST_CACHE_ROOT}/kvcache_v1" "${HOST_RESULTS_ROOT}"
    result_dir="${HOST_RESULTS_ROOT}/run_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "${result_dir}"
    printf '%s\n' "${result_dir}" > "${CURRENT_RESULT_FILE}"
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    container_id=$(docker run -d \
      --name "${CONTAINER_NAME}" \
      --privileged \
      --network host \
      --ipc=host \
      --shm-size=16g \
      -e TOPS_VISIBLE_DEVICES="${VISIBLE_GCUS}" \
      -e MODEL_PATH="${MODEL_PATH}" \
      -e PORT="${PORT}" \
      -e GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}" \
      -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
      -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS}" \
      -e MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
      -e DKV_CLEAN_BEFORE_START="${CLEAN_CACHE}" \
      -v "${HOST_MODEL_DIR}:/models:ro" \
      -v "${HOST_CACHE_ROOT}/kvcache:/kvcache" \
      -v "${HOST_CACHE_ROOT}/kvcache_v1:/kvcache_v1" \
      -v "${result_dir}:/workspace/results" \
      "${IMAGE_NAME}" \
      bash -lc 'set -o pipefail; bash /workspace/l600/scripts/run_dkv_service.sh 2>&1 | tee /workspace/results/service.log')
    cat > "${result_dir}/run_metadata.txt" <<EOF
image=${IMAGE_NAME}
container=${CONTAINER_NAME}
container_id=${container_id}
model=${MODEL_PATH}
profile=fixed1024-s8-r50
gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}
max_model_len=${MAX_MODEL_LEN}
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}
max_num_seqs=${MAX_NUM_SEQS}
port=${PORT}
visible_gcus=${VISIBLE_GCUS}
host_cache_root=${HOST_CACHE_ROOT}
result_dir=${result_dir}
EOF
    echo "container=${CONTAINER_NAME}"
    echo "result_dir=${result_dir}"
    echo "waiting for http://127.0.0.1:${PORT}/v1/models"
    for _ in $(seq 1 900); do
      if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
        echo "service_ready=http://127.0.0.1:${PORT}"
        exit 0
      fi
      if ! docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null | grep -qx true; then
        echo "ERROR: service stopped during startup" >&2
        docker logs --tail 200 "${CONTAINER_NAME}" >&2 || true
        exit 1
      fi
      sleep 1
    done
    echo "ERROR: service readiness timeout" >&2
    docker logs --tail 200 "${CONTAINER_NAME}" >&2 || true
    exit 1
    ;;
  stop)
    docker rm -f "${CONTAINER_NAME}"
    ;;
  status)
    docker inspect -f 'name={{.Name}} running={{.State.Running}} status={{.State.Status}} image={{.Config.Image}}' "${CONTAINER_NAME}"
    curl -sf "http://127.0.0.1:${PORT}/v1/models" && echo
    ;;
  logs)
    docker logs -f "${CONTAINER_NAME}"
    ;;
  smoke)
    curl -sS "http://127.0.0.1:${PORT}/v1/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"${MODEL_PATH}\",\"prompt\":\"Explain KV cache reuse in one sentence.\",\"max_tokens\":32,\"temperature\":0}"
    echo
    ;;
  benchmark)
    test -f "${CURRENT_RESULT_FILE}" || { echo "ERROR: start the service first" >&2; exit 2; }
    result_dir=$(cat "${CURRENT_RESULT_FILE}")
    test -d "${result_dir}" || { echo "ERROR: current result directory is missing: ${result_dir}" >&2; exit 2; }
    benchmark_name="benchmark_np${NUM_PROMPTS}_rr${REQUEST_RATE}_mc${MAX_CONCURRENCY}_in${INPUT_LEN}_out${OUTPUT_LEN}_$(date +%Y%m%d_%H%M%S).log"
    docker exec "${CONTAINER_NAME}" python3.12 /workspace/l600/scripts/bench_serve_entry.py \
      --backend openai \
      --model "${MODEL_PATH}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --endpoint /v1/completions \
      --dataset-name random \
      --random-input-len "${INPUT_LEN}" \
      --random-output-len "${OUTPUT_LEN}" \
      --num-prompts "${NUM_PROMPTS}" \
      --request-rate "${REQUEST_RATE}" \
      --max-concurrency "${MAX_CONCURRENCY}" \
      2>&1 | tee "${result_dir}/${benchmark_name}"
    echo "benchmark_log=${result_dir}/${benchmark_name}"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
