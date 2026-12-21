#!/usr/bin/env bash
# Only "once" issues formal requests. No automatic retries.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
PY=${PY:-/root/autodl-tmp/f05/core/bin/python}
MODEL=${MODEL:-/root/autodl-tmp/f05/model}
OUT=${OUT:-/root/autodl-tmp/sc26/run}
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export PYTHONPATH="$PWD/deps:$PWD/archive"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false DKV_AUTO_INJECT=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
libs="$(dirname "$(dirname "$PY")")/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$libs/nvidia/cu13/lib:$libs/torch/lib:${LD_LIBRARY_PATH:-}"
test -x "$PY" && test -d "$MODEL" || { echo 'Missing Python venv or model' >&2; exit 1; }
mode=${1:-check}
case "$mode" in
  check|smoke) OUT="${OUT}-$mode-$(date +%s)" ;;
  once) test ! -e "$OUT" && test ! -e "$OUT.tar.gz" || { echo 'Existing run. Refusing to overwrite.'; exit 1; } ;;
  *) echo 'check | smoke | once'; exit 2 ;;
esac
[[ "$OUT" == /* && "$MODEL" == /* && "$PY" == /* ]]
"$PY" -Bu runner.py "$mode" "$MODEL" "$OUT"
if [[ "$mode" == once ]]; then
    grep -qx '72/72' "$OUT/COMPLETE"
    tar -C "$OUT" --exclude='./etcd.data' --exclude='./*/remote_dir' --exclude='./*/ssd_cache_dir' \
        --exclude='./*/crail_dir' --exclude='./*/local_dir' --exclude='./*/storage_dir' --exclude='./*/kv' \
        -czf "$OUT.tar.gz" .
    sha256sum "$OUT.tar.gz" > "$OUT.tar.gz.sha256"
fi
printf '%s finished at %s\n' "$mode" "$OUT"
