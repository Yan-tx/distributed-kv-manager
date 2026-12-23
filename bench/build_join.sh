#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")"/.. && pwd)"
src="$here/distributed_kv_manager/engine/v1"
dest="${1:-$src}"
mkdir -p "$dest"
gcc -O3 -fPIC -Wall -shared $(python3-config --includes) "$src/raw_join.c" -o "$dest/_raw_join$(python3-config --extension-suffix)"

# Optional A100 / A800 code path. Do not require a CUDA toolkit for CPU use.
if [[ "${DKV_BUILD_MOVE:-0}" == 1 ]]; then
    nvcc -O3 --shared -Xcompiler=-fPIC -arch=sm_80 --cudart=shared \
        "$src/kv_move.cu" -o "$dest/_kv_move.so"
fi
