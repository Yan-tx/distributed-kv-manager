# SCBench 32K 单轮配对测试

本次保持 vLLM 0.26.0，比较原版 9df5c94 与整层回填融合版 5246d00。原版快照包含 radix_0.26 工作区的四处本地改动。协议依据 ms_lab4 上导师的 8513872、scbench-20261219/main 和 loadfix-20261220/repeat。archive 中的原始标签 radix021 和 radix261218 只标识归档输入与配置来源。运行目录和结果分别标为 base 与 opt。

## 启动

将压缩包和同名校验文件放到上次实例的 /root/autodl-tmp/sc26 空目录。使用单卡 Linux x86_64 环境。默认复用 /root/autodl-tmp/f05/core 虚拟环境和 /root/autodl-tmp/f05/model。包内含 etcd 3.5.15、客户端、两套引擎、原始请求、分词校验清单和依赖版本。模型权重和 CUDA 依赖环境单独保存在实例上，可用 PY 和 MODEL 指定实际路径。

```bash
cd /root/autodl-tmp/sc26
sha256sum -c radix026-scbench.tar.gz.sha256
tar xzf radix026-scbench.tar.gz
bash kit/launch.sh check
bash kit/launch.sh once > run.log 2>&1
```

check 校验包、输入、分词、前缀哈希和真实 etcd 事务，不启动推理。once 另外逐文件检查权重，要求 GPU 0 空闲、输出目录不存在、数据盘剩余超过 61 GiB。默认输出 /root/autodl-tmp/sc26/run。每次使用独立 etcd 数据目录，客户端和同伴端口只监听本机 2379 与 2380。服务端口 18540。任何端口已被占用时停止。没有自动补跑。保留原始文件和 KV，导出的 run.tar.gz 不含模型、KV 文件和 etcd 数据库。smoke 为独立小模型测试，指定 Qwen3-0.6B 后使用，不能纳入正式数据。

## 对照设置

- 每版 12 个 32K 上下文，取 scbench_kv、scbench_prefix_suffix、scbench_repoqa 各 4 条。每批并发 4，三个任务依次执行。首次提问、同进程换题、停服重启后第三问共 9 批，合计 36 条。两个进程各有一次单独短预热。复用阶段每条应命中 30,720 个 token。用导师的消息构造、参数、判分和计时，生成上限为 96。逐条比对原始 HTTP 请求体的 SHA-256。
- Qwen2.5-7B-Instruct，YaRN 4 倍，BF16，单卡，eager，seed 42，温度 0，FlashAttention，最大长度 33,024，每步 16,384 token，最多 16 条序列，物理块 16，分段 2,048。关闭 GPU 前缀缓存、异步调度及 DKV 预取。显存 KV 10 GiB，应用内存缓存 8 GiB，保留系统页缓存和同版本的服务重启前数据。
- 先 base 后 opt，两个缓存目录与 etcd 键前缀隔离。沿用导师两套保存、加载和写盘线程配置，分别为 2/4/1 与 6/4/4。原版按 16 MiB 分批回填，融合版优先使用 64 MiB 固定缓冲区，一次传输 60 MiB 整层数据。复核融合版每批成功次数和 token 数，预热单独扣除。真实 etcd 客户端校验失败或生成 SQLite 文件时停止。
- 租用机器沿用 vLLM 0.26 的启动接口、FlashAttention 布局和 YaRN 参数。优先约束到 12 个允许使用的逻辑 CPU，融合版优先选择 GPU 本地 CPU。记录实际 CPU、GPU 与磁盘挂载。与导师的 A100、vLLM 0.21 和 Docker 资源限制存在差异。此对照衡量两套完整配置的差别，不能把全部变化归因于单个改动。

## 验收和结果

summary.json 按阶段、复用合计及全部请求统计。吞吐用请求总数除以各批完成时间之和。TTFT 同时列出中位数和均值，E2E 按请求取均值。TPOT 对至少生成两个 token 的请求逐条计算后取均值并记录样本数。保留命中、段哈希、28 层缓存内容摘要、etcd 发布事务、抢占计数、显存监测及生成文本核查。COMPLETE 为 72/72 才表示采集完成，存在 REVIEW 时须检查差异。不得以性能提升作为保留样本的条件。

在本机 workspace/radix026-scbench 中运行 python -B ../radix026-opt/benchmarks/scbench026/pack.py 可从已导出的 archive、deps、bin 及上一轮依赖锁重新打包。
