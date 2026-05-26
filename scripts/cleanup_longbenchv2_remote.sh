#!/usr/bin/env bash
set -euo pipefail

docker run --rm --entrypoint bash \
  -v /mnt/data/tiexin/longctx_runs:/runs \
  -v /mnt/data/tiexin/tmp:/tiexin_tmp \
  vllm/vllm-openai:v0.21.0-cu129 \
  -lc '
set -euo pipefail
shopt -s nullglob
for p in \
  /runs/longctx_021_20260525_023559/kv \
  /runs/workingset_20260525_170556/kv \
  /runs/dkv_diag_20260525_053112/kv \
  /runs/metrics_20260525_184045/kv \
  /runs/longbenchv2_official_20260525_191746/kv \
  /runs/longbenchv2_official_20260525_191746/lmcache \
  /runs/longbenchv2_official_20260525_191746/tmp \
  /tiexin_tmp/lbv2-*
do
  case "$p" in
    /runs/*/kv|/runs/*/lmcache|/runs/*/tmp|/tiexin_tmp/lbv2-*)
      rm -rf "$p"
      case "$p" in
        /tiexin_tmp/lbv2-*) ;;
        *) mkdir -p "$p"; chown -R 1001:1001 "$p" || true ;;
      esac
      ;;
    *)
      echo "refuse cleanup $p" >&2
      exit 2
      ;;
  esac
done
'
