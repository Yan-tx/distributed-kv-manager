# AS13000 DKV Benchmark Image

Image tag: `as13000:latest`

This image bundles:

- vLLM 0.21 base runtime
- LMCache connector included in the vLLM 0.21 image
- distributed-kv-manager DKV source under `/opt/dkv`
- LongBench v2 sample8 data and benchmark scripts under `/opt/as13000`

Model weights are not included. Mount them at runtime.

## Run

```bash
docker run --rm --gpus all --ipc=host \
  -v /path/to/Qwen2.5-7B-Instruct-1M:/models/Qwen2.5-7B-Instruct-1M:ro \
  -v /path/to/as13000/dkv_kv:/as13000/dkv_kv \
  -v /path/to/output:/outputs \
  -e MODEL_DIR=/models/Qwen2.5-7B-Instruct-1M \
  -e AS13000_DIR=/as13000/dkv_kv/main_run \
  -e RUN_ROOT=/outputs/main_run \
  as13000:latest
```

Default cases:

```text
native lmcache_cpu dkv_as13000
```

Useful environment variables:

```text
CASES="native dkv_as13000"
GPU_UTIL=0.50
MAX_PROMPT_TOKENS=120000
MAX_OUTPUT_TOKENS=128
LMCACHE_CPU_GB=20.0
DKV_CLEAN=1
```

For a cross-instance reader test, first run a writer with `DKV_CLEAN=1`, then run a second container with the same `AS13000_DIR` and `DKV_CLEAN=0 CASES=dkv_as13000`.

## Outputs

Results are written to:

```text
$RUN_ROOT/results/as13000_summary.md
$RUN_ROOT/results/as13000_summary.json
```

The key phase is `restart-warm`. DKV should show a lower TTFT than native when KV is restored from AS13000. Cold `materialize` can be slower for DKV because it writes KV blocks to the backend.
