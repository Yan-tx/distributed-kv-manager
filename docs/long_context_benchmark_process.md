# 长上下文 Benchmark 测试过程说明

## 目标

本测试用于验证 DKV 在单卡 active execution boundary 内，对长共享前缀 KV cache 的存储与复用能力。当前测试不证明单卡可以 fresh 运行 1M~5M 全量 prompt，也不测试超过 vLLM `max_model_len` / active KV capacity 的虚拟前缀句柄执行。

本轮目标可以表述为：

- 在当前 GPU 可启动的 `max_model_len` 范围内，构造长 shared-prefix replay 负载。
- 对比 DKV、vLLM native、LMCache 的 `cold-materialize`、`same-instance`、`restart-warm`。
- 判断 DKV 是否能在跨重启场景复用外部 KV，并定位 same-instance 性能是否接近 native prefix cache。

## 测试环境

远程机器：

```text
Host: ms_lab4
User: ms-admin
Port: 14022
Allowed workspace: /home/ms-admin/workspace/tiexin
Large data / KV path: /mnt/data/tiexin
```

主要路径：

```text
Repo copy:
/home/ms-admin/workspace/tiexin/distributed-kv-manager-radix-codex-20260525_0248

Main run:
/mnt/data/tiexin/longctx_runs/longctx_021_20260525_023559

DKV diagnosis run:
/mnt/data/tiexin/longctx_runs/dkv_diag_20260525_053112
```

基础配置：

```text
Model: Qwen2.5-7B-Instruct-1M
Image: vllm/vllm-openai:v0.21.0-cu129
GPU memory utilization: 0.92
max_model_len: 131072
max_num_batched_tokens: 16384
max_num_seqs: 1
target_prefix_tokens: 100000
suffix_count: 8
max_tokens: 8
```

## 测试前检查

先确认 GPU 没有其他计算任务。如果有其他程序在 GPU 上运行，应等待结束后再跑 benchmark。

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits
```

测试过程中，KV 和大文件只写入 `/mnt/data/tiexin` 下的运行目录。代码只使用 `/home/ms-admin/workspace/tiexin` 下的项目副本。

## 最大上下文探测

先验证当前模型和镜像在该 GPU 上能启动的 `max_model_len`。候选值可以按下面顺序探测：

```text
32768
65536
98304
131072
```

本轮远程测试确认 `Qwen2.5-7B-Instruct-1M` 可以在 `max_model_len=131072` 下启动服务，因此 shared prefix 选择约 `100k` tokens，约为 active 上限的 76%，符合 70%~90% 区间。

## 统一 Replay Driver

三类系统使用同一个 replay driver：

```text
scripts/bench_long_prefix_reuse.py
```

该脚本输出三个 phase：

- `cold-materialize`: 首次请求，完整 materialize 长前缀。
- `same-instance`: 同一个服务实例内，发送多个不同 suffix、共享同一长前缀的请求。
- `restart-warm`: 停止服务后重启，再发送同一批 shared-prefix 请求，验证跨重启复用。

重点指标：

- `mean_ttft_s`
- `mean_total_s`
- `max_total_s`
- 每个 phase 的 `ok/requests`

TPOT 可近似按以下方式估算：

```text
TPOT ~= (total_s - ttft_s) / (generated_tokens - 1)
```

本轮请求 `max_tokens=8`，若没有逐 token 记录，通常可用 `/ 7` 做近似估算。

## DKV 主测试流程

启动 DKV 时使用 vLLM 0.21 镜像和 DKV connector：

```bash
python3 -u -m vllm.entrypoints.openai.api_server \
  --model /mnt/data/tiexin/models/Qwen2.5-7B-Instruct-1M \
  --served-model-name Qwen2.5-7B-Instruct-1M \
  --host 0.0.0.0 \
  --port 8106 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 1 \
  --kv-transfer-config '{"kv_connector":"DKVEngineConnectorV1","kv_connector_module_path":"distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1","kv_role":"kv_both","kv_connector_extra_config":{"config_path":"<DKV_CONFIG_PATH>"}}' \
  --no-enable-log-requests
```

然后执行：

```bash
python3 scripts/bench_long_prefix_reuse.py \
  --model Qwen2.5-7B-Instruct-1M \
  --tokenizer /mnt/data/tiexin/models/Qwen2.5-7B-Instruct-1M \
  --health-url http://127.0.0.1:8106/health \
  --completions-url http://127.0.0.1:8106/v1/completions \
  --target-prefix-tokens 100000 \
  --suffix-count 8 \
  --max-tokens 8 \
  --timeout-s 1800 \
  --ready-timeout-s 900 \
  --phase both \
  --start-cmd "<start dkv command>" \
  --stop-cmd "pkill -f 'vllm.entrypoints.openai.api_server' || true" \
  --result-json <result.json>
```

## Native 对照流程

Native 对照保持模型、`max_model_len`、`max_num_batched_tokens`、`max_num_seqs` 完全一致，只移除 DKV connector。

```bash
python3 -u -m vllm.entrypoints.openai.api_server \
  --model /mnt/data/tiexin/models/Qwen2.5-7B-Instruct-1M \
  --served-model-name Qwen2.5-7B-Instruct-1M \
  --host 0.0.0.0 \
  --port 8106 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 1 \
  --no-enable-log-requests
```

Replay driver 参数与 DKV 保持一致。

## LMCache CPU No-Backend 对照流程

LMCache no-backend 使用 vLLM 0.21 镜像内置的 LMCache 0.4.5 和 `LMCacheConnectorV1`。本轮使用 CPU tier，不连接独立 LMCache server。

注意：LMCache IPC 路径过长时会启动失败，因此 `TMPDIR` 应设置为较短路径，例如：

```bash
export TMPDIR=/mnt/data/tiexin/tmp
```

Replay driver 参数同样与 DKV/native 保持一致。
