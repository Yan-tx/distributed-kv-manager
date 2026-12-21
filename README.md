> 当前版本和运行配置见 [vLLM 0.26 融合版说明](README-026.md)。

# Distributed KV Manager

Distributed KV Manager provides external KV cache storage and reload for LLM inference. The project currently supports both the legacy v0 engine path and the vLLM v1 external-cache path, with pluggable storage backends, ETCD metadata, background cleanup, layered local/remote storage, and radix-oriented v1 storage options.

For Chinese documentation, see [README.zh-CN.md](README.zh-CN.md).

## What This Project Supports

- v0 KV persistence and reload through `distributed_kv_manager.engine.kv_engine`
- v1 external KV flow for vLLM through `distributed_kv_manager.engine.v1.v1_engine`
- Storage backends: `local`, `crail`, `idfs` / `idfsfs` / `as13000`
- Mixed local/remote storage via `composite` and `v1_layered`
- Optional caching with `cache_mode = none | only_mem | mem_and_ssd`
- ETCD-backed metadata, expiration, cleanup, and metadata recovery
- v1 hash-group DRAM cache (`V1HashCachedStorage`) when `use_v1 = true`
- Radix chunking and optional append-log storage for v1 layered remote storage

## Repository Layout

```text
distributed_kv_manager/
├── distributed_kv_manager/
│   ├── engine/          # v0 and v1 KV engines
│   ├── metadata/        # ETCD metadata, cache, cleanup
│   ├── prefetch/        # prefetch and IO aggregation
│   ├── storage/         # storage backends and wrappers
│   └── vllm_adapter/    # vLLM connector integration
├── scripts/             # start scripts and cleanup tools
├── tests/               # pytest-based tests
├── config_v0.json       # example config for v0 path
├── config_v1.json       # example config for v1 path
└── config.json          # default config loaded by the project
```

## Prerequisites

- Python environment with `torch`
- `etcd3` Python package if you use ETCD-backed metadata
- vLLM if you use the connector scripts
- A reachable ETCD endpoint, typically `127.0.0.1:2379`
- Optional backend dependencies:
  - Crail runtime for `CrailStorage`
  - `libidfsfs` for `IdfsStorage`

Install the package in editable mode:

```bash
git clone https://github.com/Yan-tx/distributed-kv-manager.git
cd distributed-kv-manager
pip install -e .
```

Start a local ETCD for development if needed:

```bash
nohup ./etcd \
  --data-dir /tmp/etcd-data \
  --listen-client-urls http://0.0.0.0:2379 \
  --advertise-client-urls http://127.0.0.1:2379 \
  > /tmp/etcd.log 2>&1 &
```

## Quick Start

### v0 Path

Use the legacy connector and `config_v0.json`:

```bash
bash scripts/start_vllm_v0.sh
```

By default this starts vLLM on port `8200` with chunked prefill enabled.

### v1 Path

Use the v1 connector and `config_v1.json`:

```bash
USE_VLLM_V1=1 VLLM_USE_V1=1 bash scripts/start_vllm_v1.sh
```

By default this starts vLLM on port `8100`. The script:

- sets `kv_connector` to `DKVEngineConnectorV1`
- loads `config_v1.json`
- enables prefix caching
- can optionally clean `/kvcache_v1/*` before start

### Clear Stored KV State

Use the cleanup helper during development:

```bash
python scripts/clear_kv_store.py --dry-run
python scripts/clear_kv_store.py --yes
```

Useful flags:

- `--session-prefix PREFIX`
- `--etcd-only`
- `--storage-only`
- `--ssd`

## Configuration Model

The project reads configuration from one of these sources:

1. Explicit Python config passed to `init_engine(config=...)`
2. `config_path` passed to `init_engine(..., config_path=...)`
3. `config.json` in the repo root
4. `config.json` in the current working directory

For vLLM connector usage, `kv_connector_extra_config.config_path` is the recommended way to point to a config file.

Most settings live under `kv_transfer_config`.

## Core Configuration Fields

### Engine and Metadata

- `etcd_endpoints`: ETCD endpoints, for example `["127.0.0.1:2379"]`
- `kv_expire_time`: TTL in seconds for KV metadata
- `cleanup_interval`: background cleanup interval in seconds
- `store_after_prefill`: whether to store after prefill
- `extra_config.min_store_tokens`: minimum token threshold before storing

### Storage Selection

- `storage_type`
  - `local`
  - `memory` / `mem` / `dram`
  - `crail`
  - `idfs` / `idfsfs` / `as13000`
  - `composite`
  - `v1_layered`
- `storage_dir`: logical storage root, mainly used by v0 and as fallback
- `local_dir`: local storage root
- `remote_dir`: remote storage root for layered/composite storage
- `remote_backend_type`: `local`, `memory`, `crail`, `idfs`, `noop`, or a dotted class path
- `remote_backend_class`: fully qualified class path, higher priority than `remote_backend_type`
- `directory_layout`: `flat` or hash-bucket layout (`hash`, `hash2`, `hash_bucket`)
- `memory_storage_capacity_bytes` / `memory_storage_capacity_gb`: optional capacity for `memory` storage; older LRU entries are evicted when needed, while a single object larger than the capacity is rejected

### Cache Wrappers

- `cache_mode`
  - `none`
  - `only_mem`
  - `mem_and_ssd`
- `enable_ssd_caching`: legacy compatibility flag
- `ssd_cache_dir`: SSD cache path
- `mem_cache_capacity_bytes`: memory cache capacity in bytes
- `mem_cache_capacity_gb`: preferred memory cache capacity setting
- `enable_prefetch`: enable prefetch logic

### v1-Specific Fields

- `use_v1`: enables v1-specific behavior and hash-group DRAM cache
- `dkv_storage_path`: v1 external KV root
- `layer_split_front`: number of front layers to keep in local tier
- `layer_pipeline_back_m`: limits async stage/load/save pipelining to the last M layers; when unset, the existing behavior remains and all non-front layers may run asynchronously
- `layer_stage_remote_to_local`: read-through stage from remote to local
- `remote_write_metrics_log`: logs file size and elapsed time for each remote persist; you can also force it on with `DKV_REMOTE_WRITE_METRICS=1`
- `v1_prefetch_top_k`: initial prefetch count based on metadata access order

### Radix Fields

- `radix_enable`: enable radix-aware chunking logic
- `radix_chunk_strategy`
- `radix_chunk_tokens`
- `radix_chunk_min_tokens`
- `radix_chunk_max_tokens`
- `radix_append_storage`: enable append-log remote storage
- `radix_append_layout`: `per_layer` or `per_hash`
- `radix_append_async`
- `radix_append_flush`
- `radix_append_fsync`
- `radix_append_dedupe`
- `radix_request_batch_io`

Important: `radix_append_storage` currently wraps the v1 remote backend only when the remote backend is `LocalStorage`.

### IDFS Fields

- `idfs_dir`: root directory inside IDFS
- `idfs_config_path` / `idfs_conf_path`: config file passed to `idfs_conf_read_file`
- `idfs_mount_root`: mount root passed to `idfs_mount`
- `idfs_library_path`: explicit `libidfsfs` path
- `idfs_client_id`: optional client identifier
- `idfs_options`: key/value overrides applied through `idfs_conf_set`

## Example Configurations

### 1. Minimal v0 Local Storage

```json
{
  "kv_transfer_config": {
    "use_v1": false,
    "storage_type": "local",
    "storage_dir": "/kvcache_v0",
    "local_dir": "/kvcache_v0",
    "etcd_endpoints": ["127.0.0.1:2379"],
    "cache_mode": "none",
    "kv_expire_time": 86400,
    "cleanup_interval": 3600,
    "extra_config": {
      "min_store_tokens": 1
    }
  }
}
```

### 2. v1 Layered Local + Remote

```json
{
  "kv_transfer_config": {
    "use_v1": true,
    "storage_type": "v1_layered",
    "local_dir": "/kvcache_v1/local",
    "remote_dir": "/kvcache_v1/remote",
    "remote_backend_type": "local",
    "dkv_storage_path": "/kvcache/v1",
    "layer_split_front": 20,
    "layer_stage_remote_to_local": true,
    "cache_mode": "none",
    "mem_cache_capacity_gb": 8,
    "enable_prefetch": true,
    "v1_prefetch_top_k": 10,
    "etcd_endpoints": ["127.0.0.1:2379"]
  }
}
```

### 3. v1 Radix + Append Storage

```json
{
  "kv_transfer_config": {
    "use_v1": true,
    "storage_type": "v1_layered",
    "local_dir": "/kvcache_v1/local",
    "remote_dir": "/kvcache_v1/remote",
    "remote_backend_type": "local",
    "dkv_storage_path": "/kvcache/v1",
    "layer_split_front": 0,
    "radix_enable": true,
    "radix_chunk_strategy": "fixed",
    "radix_chunk_tokens": 256,
    "radix_chunk_min_tokens": 256,
    "radix_chunk_max_tokens": 256,
    "radix_append_storage": true,
    "radix_append_layout": "per_layer",
    "radix_append_async": true,
    "radix_append_flush": false,
    "radix_request_batch_io": true
  }
}
```

### 4. v1 Layered with IDFS Remote

```json
{
  "kv_transfer_config": {
    "use_v1": true,
    "storage_type": "v1_layered",
    "local_dir": "/kvcache_v1/local",
    "remote_dir": "/kvcache_v1/remote",
    "remote_backend_type": "idfs",
    "dkv_storage_path": "/kvcache/v1",
    "layer_split_front": 0,
    "idfs_dir": "/kvcache_v1/remote",
    "idfs_config_path": "/path/to/idfs.conf",
    "idfs_mount_root": "/",
    "idfs_library_path": "/path/to/libidfsfs.so"
  }
}
```

## Storage Backends and Wrappers

### `LocalStorage`

Reference filesystem backend. Good for development, local benchmarks, and as the base for radix append storage.

### `MemoryStorage`

Process-local DRAM backend. It keeps payload bytes in Python process memory and does not persist to SSD or remote storage. Data is lost when the serving process exits. Use `storage_type = "memory"` for a pure in-memory backend, or `remote_backend_type = "memory"` when a layered/composite remote tier should be in-process DRAM. When a capacity is configured, cleanup uses per-key LRU eviction.

### `CrailStorage`

Distributed storage backend accessed through a Java helper process.

### `IdfsStorage`

Distributed storage backend based on `libidfsfs`. It currently implements the high-level API required by this project:

- create / init / mount
- open / read / write / fsync
- mkdirs
- exists through open
- delete through unlink when available

### `CompositeStorage`

For v0-style payloads. Splits a logical payload into front/back parts along the layer dimension and stores them in local and remote tiers.

### `V1LayeredStorage`

For v1 per-layer safetensors. Remote persists all layers, local optionally caches front layers, and reads may stage remote files back to local.

### `CachingStorage`

General-purpose memory and SSD wrapper used around base backends when `cache_mode` or `enable_ssd_caching` is enabled.

### `V1HashCachedStorage`

Automatically wrapped around the backend returned by `create_v1_storage` when `use_v1 = true`. Its LRU eviction unit is a whole prompt-hash directory, not a single file.

## v1 Storage Layout

The v1 path stores KV as per-layer safetensors:

```text
<dkv_storage_path>/<prompt_hash>/model.layers.<N>.self_attn.attn.safetensors
```

The prompt hash is derived from token ids and optional multimodal hashes. Metadata is written separately under the v1 ETCD prefix.

## Python API

Package-level exports:

- `init_engine`
- `destroy_engine`
- `should_store`
- `store_kv`
- `should_retrieve`
- `retrieve_kv`
- `StoreStatus`
- `RetrieveStatus`

Minimal example:

```python
from distributed_kv_manager import (
    init_engine,
    destroy_engine,
    should_store,
    should_retrieve,
    store_kv,
    retrieve_kv,
)

engine = init_engine()

store_status = should_store(model_input)
if store_status.name == "STORED":
    store_kv(
        model_config,
        parallel_config,
        transfer_config,
        model_executable,
        model_input,
        kv_caches,
        store_status,
    )

retrieve_status = should_retrieve(model_input)
if retrieve_status.name == "HIT":
    hidden, bypass, new_input = retrieve_kv(
        model_executable,
        model_input,
        kv_caches,
        retrieve_status,
    )

destroy_engine()
```

Note: `store_kv(..., hidden_or_intermediate_states=...)` is still accepted for compatibility, but the current v0 implementation treats it as a placeholder argument.

## Testing

Run all tests:

```bash
python -m pytest
```

Focused examples:

```bash
python -m pytest tests/test_kv_engine.py -q
python -m pytest tests/test_v1_engine.py -q
python -m pytest tests/test_idfs_storage.py -q
```

## Extending with a Custom Storage Backend

Implement `AbstractStorage` from `distributed_kv_manager/storage/base.py`:

- `upload(file_path: str, data: bytes) -> bool`
- `download(file_path: str) -> Optional[bytes]`
- `exists(file_path: str) -> bool`
- `pack_kv_data(...) -> bytes`
- `unpack_kv_data(data: bytes)`

Optional methods commonly used by this project:

- `delete`
- `upload_batch`
- `download_batch`
- `stage_remote_to_local`

Register the backend in `distributed_kv_manager/storage/factory.py` either as a dedicated `storage_type` or through `remote_backend_class`.

## Common Pitfalls

- ETCD unavailable: retrieval usually falls back to `MISS`
- Async store path: file or metadata checks immediately after `store_kv` may race with background tasks
- vLLM import path conflicts: do not run the server from a directory that shadows the `vllm` package
- `radix_append_storage`: only effective when the v1 remote backend is local
- `crail_dir`: still supported for compatibility, but `remote_dir` is preferred for new configs

## Related Files

- [config_v0.json](config_v0.json)
- [config_v1.json](config_v1.json)
- [scripts/start_vllm_v0.sh](scripts/start_vllm_v0.sh)
- [scripts/start_vllm_v1.sh](scripts/start_vllm_v1.sh)
- [scripts/clear_kv_store.py](scripts/clear_kv_store.py)
