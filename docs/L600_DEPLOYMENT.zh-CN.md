# L600 DKV 原型操作说明

## 1. 目录结构

将交付包解压到 `/root/sjtu`，最终目录如下：

```text
/root/sjtu/l600-dkv-prototype/
├── README.md
├── config/
├── image-scripts/
├── models/
├── packages/
├── results/
└── scripts/
```

`image-scripts/` 保存镜像内服务入口的交付副本，日常操作只需使用 `scripts/run_l600_dkv_prototype.sh`。

镜像压缩包及其校验文件放入 `packages/`。模型目录放入 `models/`，默认模型路径为：

```text
/root/sjtu/l600-dkv-prototype/models/Qwen2.5-7B-Instruct-128K-yarn
```

KV 数据默认持久化到 `/data2/l600-dkv-prototype-cache`，不会写入 Docker 容器层。

## 2. 导入镜像

```bash
cd /root/sjtu/l600-dkv-prototype
chmod +x scripts/run_l600_dkv_prototype.sh
bash scripts/run_l600_dkv_prototype.sh install
```

该命令会先校验压缩包，再执行 `docker load`。

## 3. 启动与检查

首次运行建议清空旧 KV：

```bash
cd /root/sjtu/l600-dkv-prototype
bash scripts/run_l600_dkv_prototype.sh start --clean-cache
```

服务就绪后执行：

```bash
bash scripts/run_l600_dkv_prototype.sh status
bash scripts/run_l600_dkv_prototype.sh smoke
```

查看日志与停止服务：

```bash
bash scripts/run_l600_dkv_prototype.sh logs
bash scripts/run_l600_dkv_prototype.sh stop
```

不带 `--clean-cache` 重新启动时，已写入的外部 KV 会保留，可用于验证跨重启复用。

## 4. 运行压测

下面的例子发送 100 个请求，输入长度 4096、输出长度 128，请求速率和最大并发均为 1：

```bash
bash scripts/run_l600_dkv_prototype.sh benchmark \
  --num-prompts 100 \
  --request-rate 1 \
  --max-concurrency 1 \
  --input-len 4096 \
  --output-len 128
```

压测日志会写入当前服务对应的 `results/run_时间戳/` 目录。

## 5. 自定义启动参数

下面的示例将显存比例改为 0.5、最大并发序列改为 8，并使用 8101 端口：

```bash
bash scripts/run_l600_dkv_prototype.sh start \
  --gpu-memory-utilization 0.50 \
  --max-model-len 131072 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 8 \
  --port 8101
```

常用可调参数如下：

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--gpu-memory-utilization` | `0.40` | vLLM 可使用的 GCU 显存比例 |
| `--max-model-len` | `131072` | 最大模型上下文长度 |
| `--max-num-batched-tokens` | `16384` | 单次调度允许处理的 token 上限 |
| `--max-num-seqs` | `1` | 同时调度的序列数上限 |
| `--port` | `8100` | OpenAI 兼容服务端口 |
| `--visible-gcus` | `0` | 可见 GCU 编号 |
| `--host-cache-root` | `/data2/l600-dkv-prototype-cache` | 外部 KV 与 etcd 持久化目录 |
| `--host-results-root` | `results/` | 服务日志与压测结果目录 |

参数需要在 `start`、`status`、`smoke` 或 `benchmark` 中保持一致时，应在对应命令中重复指定，例如自定义端口后执行 `smoke --port 8101`。

## 6. 固化配置

交付配置为固定 1024-token 分块、稀疏步长 S8、恢复准入阈值 r50。宿主机中的 `config/config_l600_dkv_s8_r50.json` 是配置副本，便于查看；实际运行读取的是镜像内已固化的同名配置。

## 7. 核心名词与参数说明

### 7.1 整体数据路径

模型完成一次 prefill 后，vLLM 会在每个 Transformer 层产生 KV Cache。DKV 将可复用前缀对应的 KV 数据持久化到外部存储，并用 etcd 保存前缀哈希、数据路径和就绪状态等元数据。后续请求到达时，系统先匹配可复用前缀，再决定从外部存储恢复 KV，还是放弃恢复并重新计算。

本交付版本中的“远端存储”是逻辑上的外部 KV 层，实际使用宿主机目录 `/data2/l600-dkv-prototype-cache`。它不是网络远端，也不通过 etcd 传输 KV 数据。etcd 只管理元数据，体积较大的 KV 数据仍保存在挂载的数据盘中。

### 7.2 常用术语

| 名词 | 含义 |
|---|---|
| KV Cache | Transformer 推理过程中每层产生的 Key/Value 张量，用于避免对已有上下文重复计算；它不是模型权重。 |
| Prefix reuse | 新请求与历史请求拥有相同前缀时，复用该前缀对应的 KV Cache。 |
| External load / restore | 从宿主机持久化目录读取历史 KV，并重新注入 vLLM/GCU KV Cache。 |
| Metadata | 描述前缀哈希、token 范围、KV 文件路径和数据就绪状态的小型索引；本版本由 etcd 管理。 |
| Radix | 按 token 前缀组织哈希链和匹配关系的索引结构，用于寻找最长可复用前缀。 |
| Chunk | DKV 用于前缀匹配和持久化的逻辑 token 分段。默认一个 chunk 目标长度为 1024 token。 |
| Block | vLLM PagedAttention 管理显存 KV 的分配单位。一个 DKV chunk 通常跨越多个 vLLM block，两者不是同一概念。 |
| Populate | 首轮请求执行正常计算，并把产生的 KV 和元数据写入外部存储。 |
| Restart / reload | 重启服务但保留宿主机 KV 目录，再次发送可复用请求，用于验证跨重启恢复。 |
| Fallback | 当复用比例过低或外部 KV 不可用时，不执行 restore，回到正常 prefill 重算。 |

### 7.3 Split layer 与 warmup

这两个参数都影响按层恢复过程，但作用不同。

| 配置项 | 含义 | 默认值及效果 |
|---|---|---|
| `layer_split_front` | 指定前 N 个模型层作为同步前层。加载时，这些层同步读取和注入；分层存储中也优先在本地层保存这 N 层。其余层可以由后台线程异步加载。 | `0`：没有层被强制归入同步前层，全部模型层均可进入异步恢复路径。 |
| `v1_load_warmup_layers` | 异步加载任务提交后，在开始继续执行前，主动等待最前面的 N 层加载完成。它是“首批层就绪屏障”，不是模型训练预热，也不是额外发送预热请求。 | `0`：启动阶段不额外等待一批前层；各层按执行需要等待自己的加载结果。 |

实验中使用的 `p0`、`p8`、`p20` 是简写：分别把 `layer_split_front` 和 `v1_load_warmup_layers` 同时设为 `0`、`8`、`20`。当前单卡交付配置采用 `p0`，原因是在本地数据盘和单卡条件下，充分异步的恢复路径延迟更低。若以后使用高抖动网络存储，多等待若干前层可能更稳定，需要重新测试后再调整。

### 7.4 分块、稀疏前沿和恢复准入

| 配置项/简称 | 含义 | 交付值 |
|---|---|---:|
| `radix_chunk_strategy` | token 前缀的分块方式。`fixed` 表示按固定目标长度切分。 | `fixed` |
| `radix_chunk_tokens` | 每个 DKV 逻辑 chunk 的目标 token 数。chunk 越小，匹配更细但元数据更多；chunk 越大，元数据更少但匹配粒度更粗。 | `1024` |
| `radix_store_every_n_chunks` / S8 | 每经过 N 个 chunk 保存一个可匹配的稀疏检查点，最后一个 chunk 始终保留。S8 不是“每 8 个请求保存一次”。 | `8` |
| `v1_restore_admission` | 外部恢复的准入方式。`ratio` 表示根据可复用 token 比例决定 restore 或 fallback。 | `ratio` |
| `v1_restore_min_reuse_ratio` / r50 | 允许 restore 的最低复用比例。`0.5` 表示预计可复用 token 达到请求对齐长度的 50% 时才执行外部恢复，否则重新计算。 | `0.5` |

S 值越大，etcd 中需要维护的稀疏检查点通常越少，但可能错过较短的可复用前缀；S 值越小，匹配更细，元数据和探测成本也更高。交付版本的 S8 是在当前 L600 单卡、Qwen2.5-7B 和既定 workload 下联合测试得到的默认值，不代表所有模型和存储环境的固定最优值。

### 7.5 异步 worker 与存储相关参数

| 配置项 | 含义 | 交付值 |
|---|---|---:|
| `v1_async_load_workers` | 后台读取并注入外部 KV 的并发工作线程数。 | `4` |
| `v1_async_stage_workers` | KV 从远端逻辑层读取后，回灌本地层的并发工作线程数。 | `4` |
| `v1_async_save_workers` | prefill 完成后，后台持久化 KV 的并发工作线程数。 | `4` |
| `layer_stage_remote_to_local` | 外部 KV 命中后，是否把数据回灌本地层，供后续访问复用。 | `true` |
| `cache_mode` | 是否额外启用通用 memory/SSD cache 包装层。`none` 不会关闭 DKV 外部持久化，只表示不再叠加该缓存包装层。 | `none` |

worker 数越大不一定越快。它还会增加 CPU、内存、数据盘并发和任务队列压力，因此不建议在没有重新压测的情况下直接调大。

### 7.6 服务启动参数与 DKV 参数的区别

`--gpu-memory-utilization`、`--max-model-len`、`--max-num-batched-tokens` 和 `--max-num-seqs` 属于 vLLM 服务运行参数，控制显存预算、上下文上限和调度并发。Fixed-1024、S8、p0、r50 等属于 DKV 内部配置，控制前缀索引、外部 KV 恢复和按层流水。

交付脚本允许用户直接覆盖前一类服务参数；后一类 DKV 参数已固化在镜像配置中。宿主机的 `config/config_l600_dkv_s8_r50.json` 用于查看和审计，不建议未经重新验证直接修改交付默认值。
