"""Run inside a private, single-GPU Docker container with an isolated etcd."""

import json
import os
import sys
from pathlib import Path

tag, chunk, stride, compact = sys.argv[1:]
if os.getenv("DKV_BENCH_FAST") != "1" or not Path("/fast").is_dir():
    raise RuntimeError("Use run_nvme.sh with the dedicated NVMe storage directory")
root = Path("/exp") / tag
restart = os.getenv("DKV_SCBENCH_RESTART") == "1"
root.mkdir(exist_ok=restart)
storage = Path("/fast") / tag
if not storage.is_dir() or storage.is_symlink() or any(storage.iterdir()) != restart:
    raise RuntimeError("Unexpected cache directory state")
if tag == "radix021":
    os.chdir("/original")
    os.environ["PYTHONPATH"] = os.environ["PYTHONPATH"].replace("/repo:", "/original:")
    cfg_path = Path("/original/config.json")
elif tag == "radix261218":
    cfg_path = Path("/repo/configs/radix261218.json")
else:
    cfg_path = Path("/repo/config.json")
cfg = json.loads(cfg_path.read_text())
kv = cfg["kv_transfer_config"]
for key in (
    "storage_dir",
    "local_dir",
    "remote_dir",
    "dkv_storage_path",
    "ssd_cache_dir",
    "crail_dir",
):
    kv[key] = str(storage / key)
kv.update(
    radix_enable=True,
    radix_chunked_storage=True,
    radix_store_intermediate=True,
    radix_meta_prefix="/r1218/" + tag,
    radix_chunk_strategy="fixed",
    radix_chunk_tokens=int(chunk),
    radix_chunk_min_tokens=int(chunk),
    radix_chunk_max_tokens=int(chunk),
    radix_store_every_n_chunks=int(stride),
    radix_compact_store_meta=bool(int(compact)),
    enable_prefetch=False,
)
if tag == "radix261218":
    import pynvml as nv

    if workers := os.getenv("DKV_SCBENCH_LOAD_WORKERS"):
        assert workers in ("1", "4")
        kv.update(v1_async_load_workers=int(workers), v1_async_stage_workers=1)
    nv.nvmlInit()
    pci = nv.nvmlDeviceGetPciInfo(nv.nvmlDeviceGetHandleByIndex(0)).busId
    nv.nvmlShutdown()
    bus = pci.decode() if isinstance(pci, bytes) else pci
    cpulist = Path("/sys/bus/pci/devices") / bus.lower()[-12:] / "local_cpulist"
    local = set()
    for part in cpulist.read_text().strip().split(","):
        limits = part.split("-")
        local.update(range(int(limits[0]), int(limits[-1]) + 1))
    os.sched_setaffinity(0, os.sched_getaffinity(0) & local)
path = root / "config.json"
if restart:
    assert json.loads(path.read_text()) == cfg
else:
    path.write_text(json.dumps(cfg, indent=2))
os.environ["PYTHONPATH"] = "/exp:" + os.environ["PYTHONPATH"]
os.environ["DKV_MEASUREMENT_FILE"] = str(root / "events.jsonl")
os.environ["MOCK_ETCD_DB"] = str(root / "unexpected.sqlite")
transfer = {
    "kv_connector": "MeasuredConnector",
    "kv_connector_module_path": "dkv_measure_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"config_path": str(path)},
}
cmd = [
    sys.executable,
    "-u",
    "-m",
    "vllm.entrypoints.openai.api_server",
    "--model",
    "/model",
    "--served-model-name",
    "qwen",
    "--host",
    "127.0.0.1",
    "--port",
    "8121",
    "--dtype",
    "bfloat16",
    "--enforce-eager",
    "--no-enable-prefix-caching",
    "--no-async-scheduling",
    "--enable-chunked-prefill",
    "--block-size",
    "16",
    "--max-model-len",
    "33024",
    "--max-num-batched-tokens",
    "16384",
    "--max-num-seqs",
    "16",
    "--gpu-memory-utilization",
    "0.50",
    "--kv-cache-memory-bytes",
    "10737418240",
    "--attention-backend",
    "FLASH_ATTN",
    "--generation-config",
    "vllm",
    "--seed",
    "42",
    "--disable-uvicorn-access-log",
    "--kv-transfer-config",
    json.dumps(transfer),
]
(root / "cmd.json").write_text(json.dumps(cmd))
(root / "pid").write_text(str(os.getpid()))
os.execv(cmd[0], cmd)
