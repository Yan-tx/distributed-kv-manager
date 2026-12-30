[Radix 261226 R10.15 · vLLM 0.26.0 · 启动配置、分层缓存与复现实验](docs/radix261226-r10.15.md)

# Radix 261218 融合版 · vLLM 0.26.0

本次提交将 Radix 261218 的优化合入 `radix_0.26`，对应 2026-12-21 完成的 OSDI 图 5 真实 etcd 复测。引擎基于本地研发分支 `radix_0.26_opt` 的 `5246d00`，包含图 5 实测的独立整层加载缓冲区调整。原始研发提交已合并为单次提交。模型权重、运行中的数据库和 KV 文件需单独准备。

## 版本与入口

- 实际使用的引擎位于 distributed_kv_manager/engine/v1/v1_engine.py。运行时设置 DKV_KV_LAYOUT=flash026 和 DKV_AUTO_INJECT=0，从当前目录加载 Python 包。不要使用 packaging 下的历史镜像副本复现实验。
- 图 5 融合配置见 configs/radix261218-f05-026.json。保留实测参数，把租赁主机的缓存与分词标点路径改为可迁移路径。运行前把六个缓存路径指向独立数据目录，三个标点文件路径解析到本目录 configs。指定配置路径时使用绝对路径。根目录 config.json 保留上游默认配置，不会默认开启全部融合选项。
- 使用独立的 etcd 3.5.15，客户端端口 2379。确认元数据客户端为 Etcd3Client。原始库可能在 etcd 不可用时回退，复测使用 benchmarks/f05_026/dkv_measure_connector.py 中的 MeasuredConnector 拒绝模拟客户端，并将 DKV_MEASUREMENT_FILE 指向独立的事件文件。配置键前缀为 /f05/opt。
- 图 5 使用单保存分片、4 个回填线程、4 个追加写线程和批量发布。每个回填线程独立使用最多 128 MiB 主机页锁定缓冲区与 128 MiB 显存缓冲区。63,488 个 BF16 token 每层为 124 MiB。缓冲不可用时仍有分批回填路径。opt-load-pool.patch 记录已应用的差异。
- benchmarks/f05_026/ 下有运行依赖锁、模型校验表及 CUDA 验证脚本。另需可用的 etcd3 Python 客户端与服务。历史 SCBench 组装工具依赖本地研发分支的原始提交和外部归档，仅克隆本分支无法重建当时的双版本实验包。

## 最小验证

在已安装 PyTorch、vLLM 0.26.0 等依赖的 Linux CUDA 环境中，从本目录运行以下命令。它仅验证合成单层数据的 31 段回填及字节一致性，不启动模型或写入服务。

```bash
echo 'feffca677f3754498758e072196c6f8debd4f71bda8467c626198f854837e553  distributed_kv_manager/engine/v1/v1_engine.py' | sha256sum -c -
PYTHONPATH="$PWD" DKV_AUTO_INJECT=0 DKV_KV_LAYOUT=flash026 python -B benchmarks/f05_026/full_layer.py
```

本地核验过 22 个相关测试。整层测试已按本版独立的回填池检查缓冲占用回退行为。实测引擎 SHA-256 为 feffca677f3754498758e072196c6f8debd4f71bda8467c626198f854837e553。
