#!/usr/bin/env bash
# Run only the NVMe suites on this host. Container storage is ephemeral.
set -euo pipefail
cd "$(dirname "$0")/../.."
src="$PWD/benchmarks/radix1218_formal"
model=/mnt/data/tiexin/models/Qwen2.5-7B-Instruct
modern=${ETCD3_MODERN:-/tmp/dkv-v020-deps/etcd3-modern/etcd3}
deps=/mnt/data/tiexin/pydeps/etcd3_nodeps
image=tiexin/dkv-vllm021-lmcache-flexkv:20260609
docker_root=$(docker info --format '{{.DockerRootDir}}')
device=$(findmnt --target "$docker_root" -no SOURCE)
[[ "$device" == /dev/nvme* ]] || { echo "Check Docker storage: $device" >&2; exit 1; }
# The largest case writes about 46 GiB. Reserve the 18000 MiB guard plus margin.
minimum_mib=70000
comparison=()
if [[ ${1:-} == --compare-values ]]; then
    comparison=(--compare-values)
    minimum_mib=120000
    shift
fi
(( $# == 0 )) || { echo "Usage: $0 [--compare-values]" >&2; exit 2; }
(( $(df -BM --output=avail "$docker_root" | tail -1 | tr -dc 0-9) >= minimum_mib )) || {
    echo "Insufficient NVMe space for this suite" >&2; exit 1; }
for path in "$model" "$model-128K-yarn" "$modern" "$deps"; do
    test -d "$path"
done
out=$(mktemp -d /tmp/radix1218-formal.XXXXXXXX)
echo "Results in $out"
cp "$src"/*.py "$out/"
python3 -B "$src/prepare.py" "$out/inputs.json" > "$out/inputs.sha256"
tmp=""
container=""
monitor=""
cleanup() {
    trap '' INT TERM HUP
    touch "$out/monitor.stop"
    if [[ -n "$container" ]]; then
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
tmp=$(docker create --pull never --network none quay.io/coreos/etcd:v3.5.15)
docker cp "$tmp:/usr/local/bin/etcd" "$out/etcd"
docker rm "$tmp" >/dev/null
tmp=""
container=$(docker run -d --rm --pull never --gpus device=0 --network none \
    --memory=64g --memory-swap=64g --cpus=12 --shm-size=4g \
    -w /repo -v "$PWD:/repo:ro" -v "$out:/exp" \
    -v "$model-128K-yarn:/model:ro" -v "$model:$model:ro" \
    -v "$modern:/run/modern/etcd3:ro" -v "$deps:/run/deps:ro" \
    -e PYTHONPATH=/repo:/run/modern:/run/deps -e PYTHONHASHSEED=0 \
    -e DKV_AUTO_INJECT=0 -e DKV_META_ACCESS_UPDATE_INTERVAL_SEC=0 \
    -e DKV_META_HASH_EXISTS_TTL_MISS_SEC=0 -e HF_HUB_OFFLINE=1 \
    -e VLLM_HOST_IP=127.0.0.1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_LOGGING_LEVEL=WARNING \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e PYTHONDONTWRITEBYTECODE=1 \
    -e HOME=/exp/home -e OMP_NUM_THREADS=4 -e CUDA_MODULE_LOADING=LAZY \
    -e DKV_BENCH_FAST=1 --entrypoint sleep "$image" infinity)
(cd "$out" && exec python3 -B monitor.py) &
monitor=$!
docker exec "$container" mkdir /fast
docker exec -d "$container" sh -c 'exec /exp/etcd --data-dir /fast/etcd.data --log-level warn > /exp/etcd.fast.log 2>&1'
docker exec "$container" curl -fsS --retry 15 --retry-connrefused http://127.0.0.1:2379/health
run_radix_cases() {
    local log=$1 invariant=$2
    shift 2
    docker exec -e VLLM_BATCH_INVARIANT="$invariant" "$container" \
        python3 -u /exp/sequence.py "$@" | tee -a "$out/$log" &
    wait "$!"
}
run_radix_cases fast.log 0 "${comparison[@]}" on2 off2
run_radix_cases fast.log 0 coarse dense
run_radix_cases fixed.log 1 "${comparison[@]}" off_fixed on_fixed
docker exec "$container" cat /sys/fs/cgroup/memory.events > "$out/memory.events"
touch "$out/monitor.stop"
wait "$monitor"
monitor=""
python3 -B "$src/analyze.py" "$out" > "$out/results.json"
echo "Audit saved to $out/results.json"
