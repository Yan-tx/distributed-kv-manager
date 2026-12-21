#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
base=$(docker info --format '{{.DockerRootDir}}')
[[ $(findmnt -no SOURCE -T "$base") == /dev/nvme* ]]
(( $(df -BM --output=avail "$base" | tail -1 | tr -dc 0-9) >= 15000 ))
out=$(mktemp -d /tmp/radix261218-store.XXXXXXXX)
echo "Results in $out"
mkdir "$out/original"
git archive a4e3d09 distributed_kv_manager config.json configs sitecustomize.py | tar -x -C "$out/original"
tmp=$(docker create --pull never --network none quay.io/coreos/etcd:v3.5.15)
trap 'docker rm "$tmp" >/dev/null' EXIT
docker cp "$tmp:/usr/local/bin/etcd" "$out/etcd"
docker rm "$tmp" >/dev/null
trap - EXIT
modern=${ETCD3_MODERN:-/tmp/dkv-v020-deps/etcd3-modern/etcd3}
deps=/mnt/data/tiexin/pydeps/etcd3_nodeps
docker run --rm --pull never --network none --cpus=8 --cpuset-cpus=2,4,6,8,10,12,14,16 \
    --memory=10g --memory-swap=10g -w /repo -v "$PWD:/repo:ro" -v "$out/original:/original:ro" \
    -v "$out/etcd:/bin/etcd:ro" -v "$modern:/run/modern/etcd3:ro" -v "$deps:/run/deps:ro" \
    -e DKV_AUTO_INJECT=0 -e DKV_META_ACCESS_UPDATE_INTERVAL_SEC=0 -e DKV_META_HASH_EXISTS_TTL_MISS_SEC=0 \
    -e DKV_BENCH_FAST=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= \
    --entrypoint bash tiexin/dkv-vllm021-lmcache-flexkv:20260609 -ec '
        mkdir /fast
        /bin/etcd --data-dir /fast/etcd.data --log-level error &
        curl -fsS --retry 15 --retry-connrefused http://127.0.0.1:2379/health > /dev/null
        for d in /original /repo /repo /original; do
            PYTHONPATH=$d:/run/modern:/run/deps python3 -B benchmarks/radix1218_formal/version_store.py "$d"
            test -z "$(find /fast -name "*.kvlog" -o -name "*.kvbin")"
        done' | tee "$out/io.jsonl"
