# Distributed KV Manager for Enflame L600

This branch contains the Enflame L600 adaptation of Distributed KV Manager (DKV). It integrates external KV cache persistence and restore with the vLLM V1 KV Connector interface provided by vLLM-GCU 0.11.

Chinese documentation: [README.zh-CN.md](README.zh-CN.md)

## Scope

- Target accelerator: Enflame L600, single GCU
- Inference stack: vLLM-GCU 0.11, Python 3.12
- Metadata: etcd
- KV data path: host-mounted local/NVMe storage
- Integration: third-party vLLM V1 KV Connector
- Validated lifecycle: populate, service restart, metadata match, external KV restore, and fallback

The vLLM-GCU runtime continues to own physical GPU KV blocks and PagedAttention execution. DKV manages logical chunks, radix metadata, persistence, restore admission, and asynchronous layer transfer outside the serving process.

## Main Features

- vLLM 0.11 connector compatibility for GCU
- Radix prefix matching and sparse restore frontiers
- Fixed, heuristic, semantic, and semantic-plus chunking
- Layered local/persistent storage
- Asynchronous load, stage, and save workers
- Ratio-based restore admission and recompute fallback
- LRU, LFU, and weighted host hash-cache policies
- Structured DKV, metadata, cache, and transfer metrics
- Local etcd startup and persistent state across container restarts

## Default L600 Profile

The validated single-GCU profile is stored in [`configs/l600/config_l600_dkv_s8_r50.json`](configs/l600/config_l600_dkv_s8_r50.json).

| Setting | Value | Meaning |
|---|---:|---|
| Chunk strategy | `fixed` | Stable token-aligned chunk boundaries |
| Chunk length | `1024` tokens | Logical DKV matching and persistence unit |
| Sparse frontier | `S8` | Publish one restore frontier every eight chunks |
| Layer pipeline | `p0` | No forced synchronous front layers or startup warmup barrier |
| Restore admission | `r50` | Restore when at least 50% of aligned input tokens are reusable |
| Async workers | `4/4/4` | Load, stage, and save workers |

These values are the validated defaults for L600, Qwen2.5-7B, local NVMe, and the tested workloads. They remain configurable for other models and storage devices.

## Repository Layout

```text
distributed-kv-manager/
├── distributed_kv_manager/       # DKV package and vLLM connector
├── configs/l600/                 # L600 delivery and experiment profiles
├── packaging/l600/               # L600 image and in-container entry points
├── scripts/                      # Host runner, metrics, and analysis tools
├── tests/                        # Integration and L600 compatibility tests
├── unittests/                    # Component-level tests
├── docs/                         # Deployment documentation
└── pyproject.toml
```

## Prerequisites

- Enflame L600 host driver and container runtime
- Enflame vLLM-GCU 0.11 base image
- Docker
- A local model directory, mounted read-only into the container
- A persistent host directory for KV data and etcd state

The repository does not contain model weights, vendor runtime packages, Docker image archives, or benchmark datasets.

## Install from Source

```bash
git clone --branch l600 https://github.com/Yan-tx/distributed-kv-manager.git
cd distributed-kv-manager
python3.12 -m pip install --no-deps --no-build-isolation .
```

The runtime environment must already provide vLLM-GCU, PyTorch/GCU, `etcd3`, and the required storage dependencies.

## Build the L600 Image

Load the vendor base image first, then run:

```bash
docker build \
  -f packaging/l600/Dockerfile \
  --build-arg BASE_IMAGE=qic_ubuntu_2404_gcc13_1.1.2:3.6.20260124 \
  -t l600-gcu-vllm-dkv:0.11.0-s8-r50 \
  .
```

The build installs the repository package and adds the validated L600 profile and service entry points. If the base image does not contain etcd, the build downloads etcd 3.6.4.

## Run

Detailed host deployment instructions are available in [docs/L600_DEPLOYMENT.zh-CN.md](docs/L600_DEPLOYMENT.zh-CN.md).

The host runner supports image loading, service startup, status checks, logs, smoke tests, and random-data serving benchmarks:

```bash
bash scripts/run_l600_dkv.sh start --clean-cache
bash scripts/run_l600_dkv.sh status
bash scripts/run_l600_dkv.sh smoke
```

Models and KV data are kept outside the image. The default host paths can be overridden with `--host-model-dir`, `--host-cache-root`, and `--host-results-root`.

## Validation

Basic source checks:

```bash
python3 -m compileall -q distributed_kv_manager tests
find configs/l600 -type f -name '*.json' -exec python3 -m json.tool {} /dev/null \;
pytest -q tests/test_l600_cache_policy.py \
  tests/test_l600_gcu_connector_v011.py \
  tests/test_l600_metrics_markers.py
```

Runtime validation should additionally verify successful requests and the `radix_match`, `restore_admission`, layer `load`, metadata backend, and fallback events.

## Notes

- `fixed-1024` is a DKV logical chunk size, not the vLLM physical block size.
- `p0` keeps asynchronous workers enabled; it removes forced synchronous front layers and the startup warmup barrier.
- etcd stores metadata only. KV tensor bytes are stored in the configured data backend.
- The current delivery profile targets a single L600. Multi-GCU rank mapping and shared remote storage require separate deployment validation.

