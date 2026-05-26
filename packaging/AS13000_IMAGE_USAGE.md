# AS13000 镜像使用说明

镜像包：

```text
AS13000_as13000_latest.tar
AS13000_as13000_latest.tar.sha256
as13000_run_example.sh
```

## 1. 拷贝到新服务器

```bash
scp AS13000_as13000_latest.tar AS13000_as13000_latest.tar.sha256 as13000_run_example.sh user@new-server:/path/to/workdir/
```

## 2. 校验并导入镜像

```bash
cd /path/to/workdir
sha256sum -c AS13000_as13000_latest.tar.sha256
docker load -i AS13000_as13000_latest.tar
docker images | grep as13000
```

镜像名是：

```text
as13000:latest
```

Docker repository 名必须小写，所以没有使用大写 `AS13000:latest` tag。

## 3. 运行默认实验

修改下面三个路径：

```bash
export MODEL_HOST_DIR=/path/to/Qwen2.5-7B-Instruct-1M
export AS13000_HOST_DIR=/path/to/as13000/dkv_kv
export OUTPUT_HOST_DIR=/path/to/output
```

启动：

```bash
bash as13000_run_example.sh
```

默认会跑：

```text
native lmcache_cpu dkv_as13000
```

阶段是：

```text
materialize / same-instance / restart-warm
```

关键结果：

```text
$OUTPUT_HOST_DIR/$RUN_ID/results/as13000_summary.md
$OUTPUT_HOST_DIR/$RUN_ID/results/as13000_summary.json
```

## 4. 只跑 DKV + AS13000

```bash
CASES="dkv_as13000" bash as13000_run_example.sh
```

## 5. 跨实例复用测试

先跑 writer，清空并写入 AS13000：

```bash
RUN_ID=shared_dkv CASES="dkv_as13000" DKV_CLEAN=1 bash as13000_run_example.sh
```

再跑 reader，使用同一个 AS13000 目录，不清理：

```bash
RUN_ID=shared_dkv_reader CASES="dkv_as13000" DKV_CLEAN=0 \
AS13000_HOST_DIR=/path/to/as13000/dkv_kv/shared_dkv \
bash as13000_run_example.sh
```

更推荐直接用同一个 `AS13000_DIR` 手动运行，确保 reader 指向 writer 写入的目录。

## 6. 实验意义

这个配置刻意限制 GPU KV 容量：

```text
GPU_UTIL=0.50
MAX_PROMPT_TOKENS=120000
```

预期现象：

- native：同实例快，重启后需要重新 prefill。
- LMCache CPU no-backend：只能作为本地内存对照，不代表共享后端。
- DKV AS13000：cold materialize 可能更慢，因为要写 KV；restart-warm 应明显降低 TTFT，并在日志中看到 `External prefix cache hit rate`。
