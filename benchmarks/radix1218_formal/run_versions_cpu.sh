#!/usr/bin/env bash
# ms-lab4. CPU-only metadata and scheduling measurements in alternating order.
set -euo pipefail
cd "$(dirname "$0")/../.."
bench=benchmarks/radix1218_formal
out=$(mktemp -d /tmp/radix261218-cpu.XXXXXXXX)
echo "Results in $out"
mkdir "$out/original"
git archive a4e3d09 distributed_kv_manager config.json configs sitecustomize.py | tar -x -C "$out/original"
export DKV_AUTO_INJECT=0 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
python3 -B "$bench/prepare.py" "$out/inputs.json" > "$out/inputs.sha256"
for compact in 0 1 1 0; do
    source="$PWD"
    if (( compact == 0 )); then source="$out/original"; fi
    TMPDIR=/dev/shm taskset -c 16 nice -n 10 python3 -B "$bench/version_cpu.py" "$source" "$compact" >> "$out/cpu.jsonl"
done
docker run --rm --pull never --network none --read-only --tmpfs /tmp:rw,exec,size=512m \
    --cpus 2 --cpuset-cpus 16,18 --memory 5g --memory-swap 5g \
    -v "$PWD:/repo:ro" -v "$out/original:/original:ro" -v "$out/inputs.json:/cases.json:ro" -w /repo \
    -e HOME=/tmp -e DKV_AUTO_INJECT=0 -e OMP_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= \
    -e PYTHONDONTWRITEBYTECODE=1 -e VLLM_TARGET_DEVICE=cpu --entrypoint bash \
    tiexin/dkv-vllm021-lmcache-flexkv:20260609 -ec '
        for v in 0 1 1 0; do
            d=/repo
            if [[ $v == 0 ]]; then d=/original; fi
            PYTHONPATH=$d python3 -B benchmarks/radix1218_formal/version_schedule.py "$d" "$v" /cases.json
        done' > "$out/schedule.log"
grep '^{"c":' "$out/schedule.log" > "$out/schedule.jsonl"
python3 -B "$bench/version_summary_cpu.py" "$out/cpu.jsonl" "$out/schedule.jsonl"
