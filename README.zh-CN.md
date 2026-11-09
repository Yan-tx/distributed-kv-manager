# 面向燧原 L600 的 Distributed KV Manager

本分支保存 Distributed KV Manager（DKV）在燧原 L600 上的完整适配代码。系统通过 vLLM-GCU 0.11 提供的 V1 KV Connector 接口，实现进程外 KV Cache 的持久化、匹配、恢复和失败回退。

英文说明见 [README.md](README.md)。

## 适用范围

- 加速卡：燧原 L600，单卡
- 推理栈：vLLM-GCU 0.11、Python 3.12
- 元数据：etcd
- KV 数据：宿主机本地盘或 NVMe 持久化目录
- 集成方式：第三方 vLLM V1 KV Connector
- 已验证生命周期：Populate、服务重启、元数据匹配、外部 KV Restore 和 Fallback

vLLM-GCU 继续管理 GCU 显存中的物理 KV block 和 PagedAttention 执行。DKV 负责进程外的逻辑分块、Radix 索引、持久化、恢复准入和按层异步搬运。

## 主要能力

- vLLM-GCU 0.11 Connector 接口兼容
- Radix 前缀匹配和稀疏恢复 Frontier
- 固定、启发式、语义和 Semantic-plus 分块
- 本地层与持久化层的分层存储
- Load、Stage、Save 异步 worker
- 基于复用比例的恢复准入和重算回退
- LRU、LFU 和加权 Host Hash Cache 策略
- DKV、元数据、缓存和传输事件的结构化指标
- 本地 etcd 启动及跨容器重启状态保留

## L600 默认配置

经过验证的单卡配置位于 [`configs/l600/config_l600_dkv_s8_r50.json`](configs/l600/config_l600_dkv_s8_r50.json)。

| 配置 | 默认值 | 含义 |
|---|---:|---|
| 分块策略 | `fixed` | 使用稳定的 token 对齐边界 |
| Chunk 长度 | `1024` token | DKV 逻辑匹配和持久化粒度 |
| Sparse Frontier | `S8` | 每 8 个 Chunk 发布一个恢复检查点 |
| Layer Pipeline | `p0` | 不强制同步前层，不设置启动加载屏障 |
| 恢复准入 | `r50` | 对齐后可复用 token 达到 50% 时执行恢复 |
| 异步 worker | `4/4/4` | Load、Stage 和 Save worker 数量 |

这些值是 L600、Qwen2.5-7B、本地 NVMe 和当前测试负载下的默认配置。模型、存储介质或并发发生变化时，可以通过 JSON 重新标定。

## 仓库结构

```text
distributed-kv-manager/
├── distributed_kv_manager/       # DKV 主包和 vLLM Connector
├── configs/l600/                 # L600 交付和实验配置
├── packaging/l600/               # 镜像构建及容器内入口
├── scripts/                      # 宿主机运行、监控和分析工具
├── tests/                        # 集成测试和 L600 兼容测试
├── unittests/                    # 组件单元测试
├── docs/                         # 部署文档
└── pyproject.toml
```

## 环境要求

- 已安装燧原 L600 宿主机驱动和容器运行环境
- 燧原 vLLM-GCU 0.11 基础镜像
- Docker
- 宿主机模型目录，通过只读挂载提供给容器
- 用于保存 KV 数据和 etcd 状态的宿主机持久化目录

仓库不包含模型权重、燧原私有运行包、Docker 镜像压缩包和大型测试数据集。

## 从源码安装

```bash
git clone --branch l600 https://github.com/Yan-tx/distributed-kv-manager.git
cd distributed-kv-manager
python3.12 -m pip install --no-deps --no-build-isolation .
```

运行环境需要预先提供 vLLM-GCU、PyTorch/GCU、`etcd3` 和相应存储依赖。

## 构建 L600 镜像

先导入燧原基础镜像，然后执行：

```bash
docker build \
  -f packaging/l600/Dockerfile \
  --build-arg BASE_IMAGE=qic_ubuntu_2404_gcc13_1.1.2:3.6.20260124 \
  -t l600-gcu-vllm-dkv:0.11.0-s8-r50 \
  .
```

构建过程会安装当前仓库代码，并写入 L600 默认配置和服务入口。如果基础镜像没有 etcd，Dockerfile 会下载 etcd 3.6.4。

## 运行

完整宿主机操作方法见 [docs/L600_DEPLOYMENT.zh-CN.md](docs/L600_DEPLOYMENT.zh-CN.md)。

宿主机脚本支持启动、状态检查、日志、Smoke 和随机数据压测：

```bash
bash scripts/run_l600_dkv.sh start --clean-cache
bash scripts/run_l600_dkv.sh status
bash scripts/run_l600_dkv.sh smoke
```

模型和 KV 数据位于镜像外部。可以通过 `--host-model-dir`、`--host-cache-root` 和 `--host-results-root` 修改宿主机目录。

## 基础验证

```bash
python3 -m compileall -q distributed_kv_manager tests
find configs/l600 -type f -name '*.json' -exec python3 -m json.tool {} /dev/null \;
pytest -q tests/test_l600_cache_policy.py \
  tests/test_l600_gcu_connector_v011.py \
  tests/test_l600_metrics_markers.py
```

L600 运行测试还应确认请求成功，并检查 `radix_match`、`restore_admission`、逐层 `load`、元数据后端和 fallback 事件。

## 概念说明

- `fixed-1024` 是 DKV 逻辑 Chunk 长度，不是 vLLM 的物理 block size。
- `p0` 没有关闭异步 worker，它表示不强制同步前层和启动 Warmup 屏障。
- etcd 只保存前缀 hash、对象位置和 ready 状态等元数据，KV tensor 数据保存在数据后端。
- 当前默认交付面向 L600 单卡。多卡 rank 映射和共享远端存储需要在对应硬件环境继续验证。

