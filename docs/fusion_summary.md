# DKV Radix 融合总结

更新时间：2026-05-22

## 背景

本轮对比的外部来源目录是：

- `E:\tiexin\server\tiexin\fix_by_gu\dkv-phase1-prototype`
- `E:\tiexin\server\tiexin\fix_by_gu\dkv-phase2-worktree`

来源说明里把内容分为两段：

- `main` / phase1：对应完整论文版本、研究设计提案、代码设计细节，重点是 prefix identity、adaptive frontier、metadata/readiness、frontier manifest 等研究原型能力。
- `phase2`：面向 AS13000 的高并发优化，重点是 grouped frontier stripe、IDFS 并行/offset 读写、充分利用远端存储带宽。

当前仓库分支：`radix`

当前保留状态：phase1/main 主线已经融合；phase2 做过对比和局部试验，但 engine 热路径接入后出现正确性和性能问题，已回退，不计入当前保留版。

## 已保留融合内容

### 1. Prefix Capsule 前缀身份

新增 typed prefix namespace，用于把“可复用前缀”从单纯 token hash 扩展为更完整的身份：

- 模型 ID
- tokenizer ID
- KV schema version
- cache salt
- adapter / LoRA 标识
- prompt template version
- retrieval corpus version
- multimodal signature

核心文件：

- `distributed_kv_manager/identity/prefix_capsule.py`
- `distributed_kv_manager/identity/__init__.py`
- `unittests/identity/test_prefix_capsule.py`

当前作用：

- 生成稳定的 `capsule_id`
- 作为 radix frontier hash 的额外命名空间
- 避免同 token prefix 但模型、模板、adapter、语料版本不同导致误复用

### 2. Adaptive Probe Frontier 原型

新增 frontier 统计和策略对象，为后续“自演化 sparse probe frontier”提供接口。

核心文件：

- `distributed_kv_manager/engine/v1/frontier_stats.py`
- `distributed_kv_manager/engine/v1/frontier_policy.py`
- `unittests/engine/test_research_frontier_policy.py`

已融合能力：

- `FrontierIntervalStats`：记录 frontier 区间的 hit/miss、fanout、divergence、reuse depth、semantic boundary score、storage cost score。
- `AdaptiveProbeFrontierPolicy`：在 legacy 固定 checkpoint 策略基础上，根据 worth score 做 densify / coarsen。
- 保留 deterministic 行为，便于单测和实验复现。

当前边界：

- 策略对象和接线点已存在。
- 语义边界评分、长期 aging、frontier GC 仍属于后续工作。

### 3. Frontier Readiness 与 Metadata Sideband

v1 metadata 增加了 frontier 状态和 sideband raw metadata 能力。

核心文件：

- `distributed_kv_manager/metadata/v1/metadata.py`
- `tests/test_v1_metadata.py`
- `unittests/engine/test_v1_radix_checkpointing.py`

已融合能力：

- `mark_hash_stored()` 支持写入 `readiness`、`capsule_id`、`frontier_version`。
- 新增 `frontier_state` sideband：
  - `put_frontier_state()`
  - `get_frontier_state()`
  - `get_frontier_state_batch()`
- 新增 prefix capsule sideband：
  - `put_prefix_capsule()`
  - `get_prefix_capsule()`
- 新增 frontier stats sideband：
  - `put_frontier_stats()`
  - `get_frontier_stats()`
- `hash_exists_batch()` 增加批量 metadata 探测和短 TTL cache，减少重复 metadata 查询。

当前作用：

- load 路径可以区分 `FULL_READY`、`PARTIAL_READY`、`META_ONLY` 等状态。
- radix checkpoint 匹配时可以跳过未 ready 的 frontier，降低读到半成品 KV 的风险。

### 4. Frontier Manifest 外壳

当前保留的是 frontier object manifest 的基础外壳，不是 phase2 的 grouped stripe 完整实现。

核心文件：

- `distributed_kv_manager/storage/v1/frontier_manifest.py`
- `distributed_kv_manager/storage/v1/frontier_object_storage.py`
- `distributed_kv_manager/storage/v1/storage.py`
- `unittests/storage/test_frontier_object_storage.py`

已融合能力：

- `FrontierStripeRecord`
- `FrontierObjectManifest`
- manifest JSON encode/decode
- `FrontierObjectStorage.upload_frontier_manifest()`
- `FrontierObjectStorage.download_frontier_manifest()`
- `download_by_offset()` / `download_by_offset_batch()` 的 wrapper 透传能力

当前边界：

- 当前保留版没有 `upload_frontier_segments()` grouped stripe 写路径。
- 当前保留版没有把多个 layer/frontier item 合并成 stripe 大对象。
- 这部分只是为后续 frontier object layout 预留接口。

### 5. V1 Radix Checkpointing 与 Readiness 接线

v1 engine 已经接入 radix checkpoint、frontier readiness 检查、metadata batch probe 等能力。

核心文件：

- `distributed_kv_manager/engine/v1/v1_engine.py`
- `unittests/engine/test_v1_radix_checkpointing.py`

已融合能力：

- radix fixed chunk checkpoint 策略。
- sparse checkpoint 连续匹配检查。
- `frontier_readiness` 参与 match 判断。
- metadata batch probe 减少逐个 frontier 查询。
- store/load request 中保留 radix chunk ranges。

当前配置：

- `radix_enable=true`
- `radix_chunk_strategy=fixed`
- `radix_chunk_tokens=256`
- `radix_store_every_n_chunks=8`
- `radix_request_batch_io=true`

### 6. Radix Append Storage 与 Offset 读

当前分支已经保留 append log 方向的性能优化，这不是 phase2 grouped frontier stripe，但属于当前 radix 路径的重要数据面。

核心文件：

- `distributed_kv_manager/storage/v1/append_storage.py`
- `distributed_kv_manager/storage/v1/layered_storage.py`
- `distributed_kv_manager/storage/v1/hash_cached_storage.py`
- `distributed_kv_manager/storage/v1/storage.py`
- `distributed_kv_manager/storage/factory.py`

已融合能力：

- per-layer append log：`layer.N.kvlog`
- append record index
- `upload_with_info()` 返回 offset/size
- `download_by_offset()` / `download_by_offset_batch()`
- batch append write
- append dedupe
- layered storage 对 batch upload/download、offset read 的支持
- hash cache 对 offset read 的兼容

当前作用：

- 减少大量小文件写入。
- 为按 offset 读取 KV payload 提供基础。
- 当前 DKV hot 路径主要依赖这条 append/offset 数据面，而不是 phase2 grouped frontier stripe。

### 7. 批量上传与分层存储优化

当前分支还保留了多项和 radix 性能相关的通用优化。

相关提交包括：

- `697c1fc75 feat(storage): add batch upload backends`
- `a5cda6e01 feat(v1-storage): batch layered uploads`
- `984fa92d4 feat(v1-engine): shard deferred save flush`
- `69cba171f chore(config): enable v1 batch save options`

已融合能力：

- storage backend batch upload/download
- v1 layered batch upload
- deferred save flush 分片
- pinned CPU save copy
- v1 batch save 配置开关
- local/memory storage 相关 batch 单测

## 已评估但未保留内容

### Phase2 AS13000 grouped frontier stripe

phase2 的目标是把多个 frontier 小对象合并成 stripe 大对象，并通过 manifest 记录 offset/size，从而降低 AS13000 上的小对象请求开销。

phase2 中值得后续重新吸收的能力包括：

- `FrontierUploadSegment`
- `FrontierUploadResult`
- `FrontierStripeRecord.logical_rel_path`
- `FrontierObjectStorage.upload_frontier_segments()`
- engine `_commit_grouped_frontier_items()`
- IDFS `download_by_offset()` / `download_by_offset_batch()`
- `idfs_parallel_clients`
- `idfs_batch_workers`
- AS13000 场景下的 range read / batch read

本轮未保留原因：

- 试接 engine grouped frontier 热路径后，DKV hot 输出出现乱码和重复生成，Exact/F1 接近 0。
- DKV hot TTFT、E2E 明显恶化。
- 当时实际生成物仍主要是 append kvlog，没有形成稳定的 frontier stripe/manifest 闭环。
- phase2 的 engine 接入里存在 metadata/capsule/frontier_version 传播不完整、部分硬编码等风险。

处理结果：

- phase2 engine 和 grouped stripe 接入已回退。
- 保留当前 `radix` 分支稳定状态。
- phase2 不计入当前已融合功能，只作为后续候选方案。

## 验证结果

### 单元测试

回退后相关单测通过：

```text
python -m pytest unittests/engine/test_v1_radix_checkpointing.py unittests/storage/test_frontier_object_storage.py -q
6 passed, 1 warning
```

phase1/main 融合相关测试覆盖：

- prefix capsule 稳定 hash
- adaptive frontier policy
- frontier readiness metadata
- radix checkpoint readiness 判断
- frontier manifest roundtrip
- offset read wrapper

### 性能复测

测试方法：

- 模型：`Qwen3-0.6B`
- 数据：`hotpot_short_answer.jsonl`
- prompts：50
- request rate：4
- max concurrency：8
- max tokens：64
- vLLM prefix cache：关闭

结果目录：

```text
E:\tiexin\workspace\dkv_current_repo_test\rollback_retest_20260521_163015\results
```

确认项：

- DKV 和 native 日志均显示 `enable_prefix_caching=False`
- 运行中 `Prefix cache hit rate: 0.0%`
- 复测时无 `Append batch write failed`
- 无 traceback / fatal error

结果摘要：

| 模式 | TTFT mean | TPOT mean | E2E mean | throughput | Exact | F1 |
|---|---:|---:|---:|---:|---:|---:|
| DKV cold | 1471.3 ms | 143.6 ms | 2099.9 ms | 3.12 rps | 0.42 | 0.498 |
| DKV hot | 163.9 ms | 38.4 ms | 489.5 ms | 3.95 rps | 0.46 | 0.537 |
| native cold | 171.7 ms | 24.0 ms | 246.2 ms | 4.01 rps | 0.46 | 0.546 |
| native hot | 171.0 ms | 24.4 ms | 252.0 ms | 4.01 rps | 0.46 | 0.546 |

结论：

- 当前回退版正确性基本恢复，没有 phase2 试接时的 hot 输出崩坏。
- 这个短 Hotpot + 小模型 workload 下，DKV hot TTFT 接近 native，但 TPOT/E2E 仍更差。
- DKV cold 写入成本明显高，不适合作为收益展示。
- 当前 benchmark 不能证明 DKV 在短上下文小模型场景有收益。

## 当前总体结论

当前 `radix` 分支融合完成的主要是 phase1/main 的研究原型能力：

- typed prefix identity
- adaptive frontier policy 原型
- frontier readiness metadata
- prefix capsule / frontier state / frontier stats sideband
- frontier manifest 外壳
- radix checkpoint readiness 接线

同时当前分支保留了既有 radix 数据面优化：

- append log storage
- offset read
- batch upload/download
- layered storage batch path
- sharded deferred save flush
- pinned CPU save copy

未保留的是 phase2 的 AS13000 grouped frontier stripe engine 接入。

## 后续建议

短期建议：

1. 保持当前回退状态，不重新合入 phase2 engine 整文件。
2. 如果继续吸收 phase2，只按小步能力吸收：
   - 先吸收 IDFS range read / batch read；
   - 再吸收 storage wrapper 透传；
   - 最后单独接 engine grouped write。
3. 每一步都要跑 DKV/native 对照，且必须检查：
   - prefix cache 是否关闭；
   - DKV hot 输出是否仍正确；
   - 是否真的生成 frontier stripe/manifest；
   - 是否实际走 offset/range read；
   - 是否只是 append kvlog 路径。

更适合展示 DKV 优势的实验方向：

- 更长 prompt / 超长上下文；
- 更高并发；
- 更紧 GPU KV cache；
- 更高复用率的共享前缀；
- AS13000 真机远端存储；
- 对比 native 时保持 vLLM prefix cache 关闭；
- 额外对比 LMCache/SGLang 时区分运行时 warmup 和真实外部 KV hit。
