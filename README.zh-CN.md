> 当前版本和运行配置见 [vLLM 0.26 融合版说明](README-026.md)。

# 分布式 KV 管理器

Distributed KV Manager 用于大模型推理场景下的外部 KV 缓存存储与回填。当前项目同时支持 v0 老路径和 vLLM v1 external cache 路径，具备可插拔存储后端、ETCD 元数据、后台清理、分层本地/远端存储，以及面向 radix 的 v1 存储能力。

英文说明见 [README.md](README.md)。

## 当前能力

- v0 KV 持久化与回填，入口为 `distributed_kv_manager.engine.kv_engine`
- v1 external KV，入口为 `distributed_kv_manager.engine.v1.v1_engine`
- 存储后端：`local`、`crail`、`idfs` / `idfsfs` / `as13000`
- 混合本地/远端存储：`composite`、`v1_layered`
- 可选缓存包装：`cache_mode = none | only_mem | mem_and_ssd`
- ETCD 元数据、过期淘汰、清理与恢复
- `use_v1 = true` 时启用 hash 目录级 DRAM 缓存 `V1HashCachedStorage`
- v1 radix 分块与追加日志存储

## 仓库结构

```text
distributed_kv_manager/
├── distributed_kv_manager/
│   ├── engine/          # v0 / v1 引擎
│   ├── metadata/        # ETCD 元数据、缓存、清理
│   ├── prefetch/        # 预取与 IO 聚合
│   ├── storage/         # 存储后端与包装层
│   └── vllm_adapter/    # vLLM 连接器集成
├── scripts/             # 启动脚本与清理脚本
├── tests/               # pytest 测试
├── config_v0.json       # v0 示例配置
├── config_v1.json       # v1 示例配置
└── config.json          # 默认配置
```

## 依赖与准备

- Python 环境，含 `torch`
- 使用 ETCD 元数据时需要 `etcd3`
- 使用启动脚本时需要 vLLM
- 一个可访问的 ETCD，通常是 `127.0.0.1:2379`
- 可选后端依赖：
  - `CrailStorage` 需要 Crail 运行环境
  - `IdfsStorage` 需要 `libidfsfs`

安装：

```bash
git clone https://github.com/Yan-tx/distributed-kv-manager.git
cd distributed-kv-manager
pip install -e .
```

开发环境可先启动本地 ETCD：

```bash
nohup ./etcd \
  --data-dir /tmp/etcd-data \
  --listen-client-urls http://0.0.0.0:2379 \
  --advertise-client-urls http://127.0.0.1:2379 \
  > /tmp/etcd.log 2>&1 &
```

## 快速开始

### v0 路径

使用老连接器和 `config_v0.json`：

```bash
bash scripts/start_vllm_v0.sh
```

默认启动端口是 `8200`，并启用 chunked prefill。

### v1 路径

使用 v1 连接器和 `config_v1.json`：

```bash
USE_VLLM_V1=1 VLLM_USE_V1=1 bash scripts/start_vllm_v1.sh
```

默认启动端口是 `8100`。脚本会：

- 将 `kv_connector` 设为 `DKVEngineConnectorV1`
- 加载 `config_v1.json`
- 打开 prefix caching
- 可选清理 `/kvcache_v1/*`

### 清理已落盘的 KV

开发时可使用清理脚本：

```bash
python scripts/clear_kv_store.py --dry-run
python scripts/clear_kv_store.py --yes
```

常用参数：

- `--session-prefix PREFIX`
- `--etcd-only`
- `--storage-only`
- `--ssd`

## 配置来源

项目按以下顺序读取配置：

1. `init_engine(config=...)` 显式传入的 Python 配置
2. `init_engine(..., config_path=...)` 传入的配置文件路径
3. 仓库根目录下的 `config.json`
4. 当前工作目录下的 `config.json`

对于 vLLM 连接器，推荐通过 `kv_connector_extra_config.config_path` 指定配置文件。

绝大多数配置项都放在 `kv_transfer_config` 下。

## 核心配置项

### 引擎与元数据

- `etcd_endpoints`：ETCD 地址列表，例如 `["127.0.0.1:2379"]`
- `kv_expire_time`：KV 元数据 TTL，单位秒
- `cleanup_interval`：后台清理周期，单位秒
- `store_after_prefill`：是否在 prefill 后进行存储
- `extra_config.min_store_tokens`：最小落盘 token 阈值

### 存储选择

- `storage_type`
  - `local`
  - `memory` / `mem` / `dram`
  - `crail`
  - `idfs` / `idfsfs` / `as13000`
  - `composite`
  - `v1_layered`
- `storage_dir`：逻辑存储根目录，v0 主要使用，也可作为回退值
- `local_dir`：本地存储目录
- `remote_dir`：分层/复合存储的远端目录
- `remote_backend_type`：`local`、`memory`、`crail`、`idfs`、`noop` 或点式类路径
- `remote_backend_class`：完整类路径，优先级高于 `remote_backend_type`
- `directory_layout`：`flat` 或哈希桶目录布局（`hash`、`hash2`、`hash_bucket`）
- `memory_storage_capacity_bytes` / `memory_storage_capacity_gb`：`memory` 存储的可选容量限制，空间不足时按 key 级 LRU 淘汰旧数据，单条对象大于容量时 upload 返回失败

### 缓存包装

- `cache_mode`
  - `none`
  - `only_mem`
  - `mem_and_ssd`
- `enable_ssd_caching`：旧兼容字段
- `ssd_cache_dir`：SSD 缓存目录
- `mem_cache_capacity_bytes`：内存缓存容量，单位字节
- `mem_cache_capacity_gb`：推荐使用的内存容量配置
- `enable_prefetch`：是否启用预取逻辑

### v1 相关

- `use_v1`：启用 v1 专属行为和 hash 目录级 DRAM 缓存
- `dkv_storage_path`：v1 外部 KV 根目录
- `layer_split_front`：本地层缓存前 N 层
- `layer_pipeline_back_m`：仅让最后 M 层走异步 stage/load/save 流水线；未配置时保持“非前层全部可异步”的现有行为
- `layer_stage_remote_to_local`：远端读取后是否回灌本地
- `remote_write_metrics_log`：是否输出每次远端落盘的文件大小与耗时日志；也可用环境变量 `DKV_REMOTE_WRITE_METRICS=1` 强制开启
- `v1_prefetch_top_k`：按元数据访问顺序的初始预取数量

### Radix 相关

- `radix_enable`：启用 radix 分块
- `radix_chunk_strategy`
- `radix_chunk_tokens`
- `radix_chunk_min_tokens`
- `radix_chunk_max_tokens`
- `radix_append_storage`：启用追加日志远端存储
- `radix_append_layout`：`per_layer` 或 `per_hash`
- `radix_append_async`
- `radix_append_flush`
- `radix_append_fsync`
- `radix_append_dedupe`
- `radix_request_batch_io`

注意：`radix_append_storage` 目前只会在 v1 远端后端是 `LocalStorage` 时生效。

### IDFS 相关

- `idfs_dir`：IDFS 内的 KV 根目录
- `idfs_config_path` / `idfs_conf_path`：传给 `idfs_conf_read_file` 的配置文件
- `idfs_mount_root`：传给 `idfs_mount` 的挂载根
- `idfs_library_path`：显式指定 `libidfsfs` 路径
- `idfs_client_id`：可选客户端标识
- `idfs_options`：通过 `idfs_conf_set` 写入的键值配置

## 配置示例

### 1. 最小 v0 本地存储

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

### 2. v1 分层本地 + 远端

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

### 3. v1 Radix + 追加写存储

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

### 4. v1 + IDFS 远端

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

## 存储后端与包装层

### `LocalStorage`

本地文件系统实现，适合开发和本机调试，也是 radix append 存储的基础后端。

### `MemoryStorage`

进程内 DRAM 后端。它把 payload bytes 保存在 Python 进程内存中，不持久化到 SSD 或远端；服务进程退出后数据会丢失。纯内存后端使用 `storage_type = "memory"`，如果只想把分层/复合存储的远端层放到进程内 DRAM，可使用 `remote_backend_type = "memory"`。配置容量后，清理策略是按 key 级 LRU 淘汰。

### `CrailStorage`

通过 Java 辅助进程访问 Crail 分布式存储。

### `IdfsStorage`

基于 `libidfsfs` 的分布式存储实现，当前已接入本项目需要的高阶接口：

- create / init / mount
- open / read / write / fsync
- mkdirs
- 通过 open 判断 exists
- 在 `idfs_unlink` 可用时执行 delete

### `CompositeStorage`

面向 v0 负载，将逻辑文件按层拆成前段/后段，分别写入本地和远端。

### `V1LayeredStorage`

面向 v1 per-layer safetensors。远端持久化所有层，本地缓存前若干层，并可在读取时把远端数据回灌到本地。

### `CachingStorage`

通用的内存/SSD 缓存包装层，通过 `cache_mode` 或 `enable_ssd_caching` 打开。

### `V1HashCachedStorage`

当 `use_v1 = true` 时，会自动包裹到 v1 后端外层。其 LRU 驱逐单位是“整个 prompt hash 目录”，不是单个文件。

## v1 文件布局

v1 以 per-layer safetensors 形式存储：

```text
<dkv_storage_path>/<prompt_hash>/model.layers.<N>.self_attn.attn.safetensors
```

其中 `prompt_hash` 由 token ids 和可选多模态 hash 组合计算得出；元数据单独写在 v1 的 ETCD 前缀下。

## Python API

包级导出：

- `init_engine`
- `destroy_engine`
- `should_store`
- `store_kv`
- `should_retrieve`
- `retrieve_kv`
- `StoreStatus`
- `RetrieveStatus`

最小示例：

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

说明：`store_kv(..., hidden_or_intermediate_states=...)` 目前仍保留兼容签名，但当前 v0 实现把它当作占位参数，不参与实际写入逻辑。

## 测试

运行全部测试：

```bash
python -m pytest
```

聚焦测试示例：

```bash
python -m pytest tests/test_kv_engine.py -q
python -m pytest tests/test_v1_engine.py -q
python -m pytest tests/test_idfs_storage.py -q
```

## 自定义存储后端扩展

实现 `distributed_kv_manager/storage/base.py` 中的 `AbstractStorage`：

- `upload(file_path: str, data: bytes) -> bool`
- `download(file_path: str) -> Optional[bytes]`
- `exists(file_path: str) -> bool`
- `pack_kv_data(...) -> bytes`
- `unpack_kv_data(data: bytes)`

本项目常见的可选扩展方法：

- `delete`
- `upload_batch`
- `download_batch`
- `stage_remote_to_local`

然后在 `distributed_kv_manager/storage/factory.py` 中注册为新的 `storage_type`，或者通过 `remote_backend_class` 动态导入。

## 常见问题

- ETCD 不可达：检索通常会回退到 `MISS`
- 存储是异步的：`store_kv` 后立刻检查文件或元数据，可能仍在后台写入
- vLLM 包路径冲突：不要在会遮蔽 `vllm` 包的目录下启动服务
- `radix_append_storage`：当前只有 v1 远端是本地后端时才会生效
- `crail_dir`：为了兼容仍可用，但新配置建议优先使用 `remote_dir`

## 相关文件

- [config_v0.json](config_v0.json)
- [config_v1.json](config_v1.json)
- [scripts/start_vllm_v0.sh](scripts/start_vllm_v0.sh)
- [scripts/start_vllm_v1.sh](scripts/start_vllm_v1.sh)
- [scripts/clear_kv_store.py](scripts/clear_kv_store.py)
