#!/usr/bin/env bash
# Run only the NVMe suites on this host. Container storage is ephemeral.
set -euo pipefail
cd "$(dirname "$0")/../.."
src="$PWD/benchmarks/radix1218_formal"
if [[ ${DKV_GPU_PRIORITY:-0} != 1 ]]; then
    exec python3 -B "$src/gpu_guard.py" --reserve bash "$src/run_versions.sh" "$@"
fi
cases=(radix021 radix261218)
rounds=${DKV_VERSION_ROUNDS:-3}
[[ $rounds =~ ^[123]$ ]] || exit 2
verify_loads=${DKV_BENCH_VERIFY_LOADS:-0}
[[ $verify_loads =~ ^[01]$ ]] || exit 2
if [[ $verify_loads == 1 ]]; then
    [[ ${DKV_SCBENCH:-0} == 0 && $# == 0 ]] || exit 2
fi
if (( $# )); then
    [[ $# == 1 && ( "$1" == radix021 || "$1" == radix261218 ) ]] || exit 2
    cases=("$1")
fi
load_workers=${DKV_SCBENCH_LOAD_WORKERS:-}
if [[ -n $load_workers ]]; then
    [[ $load_workers =~ ^[14]$ && ${DKV_SCBENCH:-0} == 1 && ${#cases[@]} == 1 && ${cases[0]} == radix261218 ]] || exit 2
fi
model=/mnt/data/tiexin/models/Qwen2.5-7B-Instruct
modern=${ETCD3_MODERN:-/tmp/dkv-v020-deps/etcd3-modern/etcd3}
deps=/mnt/data/tiexin/pydeps/etcd3_nodeps
image=tiexin/dkv-vllm021-lmcache-flexkv:20260609
docker_root=$(docker info --format '{{.DockerRootDir}}')
device=$(findmnt --target "$docker_root" -no SOURCE)
[[ "$device" == /dev/nvme* ]] || { echo "Check Docker storage: $device" >&2; exit 1; }
minimum_mib=85000
(( $(df -BM --output=avail "$docker_root" | tail -1 | tr -dc 0-9) >= minimum_mib )) || {
    echo "Insufficient NVMe space for this suite" >&2; exit 1; }
for path in "$model" "$model-128K-yarn" "$modern" "$deps"; do
    test -d "$path"
done
if [[ ${DKV_SCBENCH:-0} == 1 ]]; then
    out=$(mktemp -d /tmp/radix261218-scbench.XXXXXXXX)
else
    out=$(mktemp -d /tmp/radix1218-formal.XXXXXXXX)
fi
echo "Results in $out"
echo "$rounds" > "$out/rounds"
echo "$verify_loads" > "$out/verify_loads"
mkdir "$out/original"
git archive a4e3d09 distributed_kv_manager config.json configs sitecustomize.py | tar -x -C "$out/original"
git rev-parse a4e3d09 > "$out/baseline.commit"
sha256sum "$out/original/distributed_kv_manager/engine/v1/v1_engine.py" distributed_kv_manager/engine/v1/v1_engine.py | cut -d" " -f1 > "$out/engines.sha256"
cp "$src"/*.py "$out/"
if [[ ${DKV_SCBENCH:-0} == 1 ]]; then
    old=/mnt/data/tiexin/evaluation_v3_retests/scbench_expanded32_20260610_191717
    driver="$PWD/../mooncake_latest_repro/historical_replay_20260909/original_drivers/run_scbench_official_remote.py"
    cp "$driver" "$out/original_scbench.py"
    cp "$old/selected_items.json" "$out/inputs.json"
    cp "$old/results/dkv/summary.json" "$out/reference.json"
    (cd "$out" && sha256sum inputs.json original_scbench.py reference.json > inputs.sha256)
    python3 -B "$src/scbench_report.py" --verify-inputs "$out"
    sequence=scbench_sequence
    report=scbench_report
else
    python3 -B "$src/prepare.py" "$out/inputs.json" > "$out/inputs.sha256"
    sequence=sequence
    report=version_report
fi
tmp=""
container=""
monitor=""
guard_pid=""
cleanup() {
    trap '' INT TERM HUP
    touch "$out/monitor.stop"
    if [[ -n "$guard_pid" ]]; then wait "$guard_pid" || true; fi
    if [[ -n "$container" ]] && docker inspect "$container" >/dev/null 2>&1; then
        docker stop -t 15 "$container" >/dev/null || docker rm -f "$container" >/dev/null || {
            echo "Could not remove experiment container $container" >&2
            return 1
        }
    fi
    if [[ -n "$tmp" ]]; then docker rm "$tmp" >/dev/null || true; fi
    if [[ -n "$monitor" ]]; then wait "$monitor" || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if [[ -n $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]]; then
    echo "Waiting for an uncontended measurement on GPU 0"
    while [[ -n $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]]; do
        sleep 10
    done
fi
tmp=$(docker create --pull never --network none quay.io/coreos/etcd:v3.5.15)
docker cp "$tmp:/usr/local/bin/etcd" "$out/etcd"
docker rm "$tmp" >/dev/null
tmp=""
# Isolated single-node run. Resolve both IPv4 and mapped IPv6 loopback
# locally for PyTorch's process group and bind Gloo to the only interface.
container=$(docker run -d --rm --pull never --gpus device=0 --network none \
    --hostname localhost --add-host localhost:::ffff:127.0.0.1 -e GLOO_SOCKET_IFNAME=lo \
    --memory=64g --memory-swap=64g --cpus=12 --shm-size=4g \
    -w /repo -v "$PWD:/repo:ro" -v "$out/original:/original:ro" -v "$out:/exp" \
    -v "$model-128K-yarn:/model:ro" -v "$model:$model:ro" \
    -v "$modern:/run/modern/etcd3:ro" -v "$deps:/run/deps:ro" \
    -e PYTHONPATH=/repo:/run/modern:/run/deps -e PYTHONHASHSEED=0 \
    -e DKV_AUTO_INJECT=0 -e DKV_META_ACCESS_UPDATE_INTERVAL_SEC=0 \
    -e DKV_META_HASH_EXISTS_TTL_MISS_SEC=0 -e HF_HUB_OFFLINE=1 \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_LOGGING_LEVEL=WARNING \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e PYTHONDONTWRITEBYTECODE=1 \
    -e HOME=/exp/home -e OMP_NUM_THREADS=4 -e CUDA_MODULE_LOADING=LAZY \
    -e DKV_VERSION_ROUNDS="$rounds" -e DKV_SCBENCH_LOAD_WORKERS="$load_workers" \
    -e DKV_BENCH_LOAD_TIMES="${DKV_BENCH_LOAD_TIMES:-0}" \
    -e DKV_BENCH_VERIFY_LOADS="$verify_loads" \
    -e DKV_BENCH_FAST=1 --entrypoint sleep "$image" infinity)
(cd "$out" && exec python3 -B monitor.py) &
monitor=$!
(cd "$out" && exec python3 -B gpu_guard.py "$container") &
guard_pid=$!
docker exec "$container" mkdir /fast
docker exec -d "$container" sh -c 'exec /exp/etcd --data-dir /fast/etcd.data --log-level warn > /exp/etcd.fast.log 2>&1'
docker exec "$container" curl -fsS --retry 15 --retry-connrefused http://127.0.0.1:2379/health
run_radix_cases() {
    local log=$1 invariant=$2
    shift 2
    docker exec -e VLLM_BATCH_INVARIANT="$invariant" "$container" \
        python3 -u "/exp/$sequence.py" "$@" | tee -a "$out/$log" &
    wait "$!"
}
run_radix_cases versions.log "$verify_loads" "${cases[@]}"
docker exec "$container" sh -ec 'test -z "$(find /fast -name "*.kvlog" -o -name "*.kvbin")"'
docker exec "$container" cat /sys/fs/cgroup/memory.events > "$out/memory.events"
touch "$out/monitor.stop"
wait "$monitor"
monitor=""
wait "$guard_pid"
guard_pid=""
test ! -e "$out/guard.stop"
python3 -B "$src/$report.py" "$out" "${cases[@]}" > "$out/results.json"
echo "Audit saved to $out/results.json"
