#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path


IMAGE = "vllm/vllm-openai:v0.21.0-cu129"
REPO_COPY = Path("/home/ms-admin/workspace/tiexin/distributed-kv-manager-radix-codex-20260525_0248")
BENCH = Path("/mnt/data/tiexin/bench_dkv_lru_sequence.py")
PORT = 8107


def run(cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True, check=check)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755 if path.suffix == ".sh" else 0o644)


def shquote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def du(path: Path) -> str:
    res = run(f"du -sh {shquote(path)} 2>/dev/null | cut -f1 || true", check=False)
    return res.stdout.strip()


def dkv_config(
    run_root: Path,
    case: str,
    *,
    mem_cache_gb: float,
    admission: str,
    layer_split_front: int,
    store_every_n_chunks: int,
    async_load_workers: int,
    warmup_layers: int,
    request_batch_io: bool,
    offset_batch_read: bool,
    cross_layer_preload_raw: bool,
    remote_read_delay_ms: float,
    remote_write_delay_ms: float,
) -> dict:
    kv = run_root / case / "kv"
    return {
        "kv_transfer_config": {
            "use_v1": True,
            "storage_type": "v1_layered",
            "storage_dir": str(kv / "dkv"),
            "etcd_endpoints": ["127.0.0.1:2379"],
            "enable_ssd_caching": False,
            "ssd_cache_dir": str(kv / "ssd_cache"),
            "enable_prefetch": False,
            "v1_prefetch_top_k": 0,
            "cache_mode": "none",
            "mem_cache_capacity_gb": float(mem_cache_gb),
            "v1_dram_cache_admission": admission,
            "v1_dram_cache_max_group_fraction": 1.0,
            "kv_expire_time": 86400,
            "cleanup_interval": 3600,
            "crail_dir": str(kv / "crail_kvcache"),
            "local_dir": str(kv / "local"),
            "dkv_storage_path": str(kv / "dkv/v1"),
            "store_after_prefill": True,
            "remote_dir": str(kv / "remote"),
            "remote_backend_type": "local",
            "layer_split_front": int(layer_split_front),
            "extra_config": {"min_store_tokens": 1},
            "v1_load_warmup_layers": int(warmup_layers),
            "v1_async_load_workers": int(async_load_workers),
            "v1_async_stage_workers": int(async_load_workers),
            "v1_remote_read_delay_ms": float(remote_read_delay_ms),
            "v1_remote_write_delay_ms": float(remote_write_delay_ms),
            "layer_stage_remote_to_local": False,
            "radix_enable": True,
            "radix_chunk_strategy": "fixed",
            "radix_chunk_tokens": 256,
            "radix_chunk_min_tokens": 256,
            "radix_chunk_max_tokens": 256,
            "radix_chunk_boundary_detect": "token_id",
            "radix_store_intermediate": True,
            "radix_store_every_n_chunks": int(store_every_n_chunks),
            "radix_append_storage": True,
            "radix_append_layout": "per_layer",
            "radix_append_async": True,
            "radix_append_flush": False,
            "radix_buffered_writes": True,
            "radix_serialize_format": "raw",
            "radix_offset_meta": True,
            "radix_request_batch_io": bool(request_batch_io),
            "v1_offset_batch_read": bool(offset_batch_read),
            "v1_pinned_cpu_save": True,
            "v1_cross_layer_preload_raw": bool(cross_layer_preload_raw),
        },
        "rank": 0,
        "local_rank": 0,
    }


def write_case_files(args: argparse.Namespace, case: str, mem_cache_gb: float) -> None:
    run_root = Path(args.run_root)
    case_root = run_root / case
    logs = case_root / "logs"
    scripts = case_root / "scripts"
    configs = case_root / "configs"
    runtime = case_root / "runtime"
    for path in (logs, scripts, configs, runtime, case_root / "kv"):
        path.mkdir(parents=True, exist_ok=True)

    cfg = dkv_config(
        run_root,
        case,
        mem_cache_gb=mem_cache_gb,
        admission=args.dkv_dram_cache_admission,
        layer_split_front=args.dkv_layer_split_front,
        store_every_n_chunks=args.dkv_store_every_n_chunks,
        async_load_workers=args.dkv_async_load_workers,
        warmup_layers=args.dkv_warmup_layers,
        request_batch_io=not args.dkv_disable_request_batch_io,
        offset_batch_read=not args.dkv_disable_offset_batch_read,
        cross_layer_preload_raw=args.dkv_cross_layer_preload_raw,
        remote_read_delay_ms=args.dkv_remote_read_delay_ms,
        remote_write_delay_ms=args.dkv_remote_write_delay_ms,
    )
    (configs / "dkv_allowed.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    write(
        scripts / "stop_vllm.sh",
        "#!/usr/bin/env bash\npkill -f 'vllm.entrypoints.openai.api_server' >/dev/null 2>&1 || true\nsleep 3\n",
    )
    write(
        scripts / "clear_dkv.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
rm -rf {case_root}/kv/local/* {case_root}/kv/remote/* {case_root}/kv/dkv/v1/* 2>/dev/null || true
rm -f {case_root}/kv/mock_etcd.sqlite {case_root}/kv/mock_etcd.sqlite-shm {case_root}/kv/mock_etcd.sqlite-wal
""",
    )

    kv_json = {
        "kv_connector": "DKVEngineConnectorV1",
        "kv_connector_module_path": "distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"config_path": str(configs / "dkv_allowed.json")},
    }
    tmpdir = f"/mnt/data/tiexin/t/lru_{case}"
    start_text = f"""#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/mnt/data/tiexin/vllm021_runtime_patch:/workspace/repo:${{PYTHONPATH:-}}
export HOME={runtime}/home
export HF_HOME={runtime}/hf
export XDG_CACHE_HOME={runtime}/xdg
export TRITON_CACHE_DIR={runtime}/triton
export TMPDIR={tmpdir}
export VLLM_NO_USAGE_STATS=1
export VLLM_LOGGING_LEVEL=INFO
export DKV_AUTO_INJECT=0
export PYTHONHASHSEED=0
export MOCK_ETCD_DB={case_root}/kv/mock_etcd.sqlite
export DKV_TTFT_TRACE=1
export DKV_REMOTE_WRITE_METRICS=1
export DKV_V1_DRAM_CACHE_LOG_EVERY={args.dkv_cache_log_every}
mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TMPDIR"
cd /workspace/repo
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model {args.model_dir} \\
  --served-model-name Qwen2.5-7B-Instruct \\
  --host 0.0.0.0 \\
  --port {PORT} \\
  --max-model-len {args.max_model_len} \\
  --gpu-memory-utilization {args.gpu_util} \\
  --max-num-batched-tokens {args.max_batched_tokens} \\
  --max-num-seqs 1 \\
  --no-enable-prefix-caching \\
  --kv-transfer-config {shquote(json.dumps(kv_json, separators=(',', ':')))} \\
  --no-enable-log-requests \\
  >> {logs}/service.log 2>&1
"""
    write(scripts / "start_dkv.sh", start_text)


def sample_resources(container: str, out: Path) -> None:
    stats = run(
        "docker stats --no-stream --format "
        + shquote("{{json .}}")
        + f" {shquote(container)} 2>/dev/null || true",
        check=False,
    )
    smi = run(
        "nvidia-smi --query-gpu=timestamp,index,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory "
        "--format=csv,noheader,nounits 2>/dev/null || true",
        check=False,
    )
    rec = {
        "time": time.time(),
        "docker_stats": stats.stdout.strip(),
        "nvidia_smi": smi.stdout.strip(),
    }
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_case(args: argparse.Namespace, case: str, mem_cache_gb: float) -> int:
    run_root = Path(args.run_root)
    case_root = run_root / case
    write_case_files(args, case, mem_cache_gb)
    result_json = case_root / "result.json"
    stdout_log = case_root / "stdout.log"
    resource_log = case_root / "resource_samples.jsonl"
    name = f"codex-dkv-lru-{case}-{int(time.time())}"
    bench_tmp = Path(f"/mnt/data/tiexin/t/lru_bench_{case}")
    bench_cmd = (
        "set -euo pipefail\n"
        "export PYTHONPATH=/mnt/data/tiexin/vllm021_runtime_patch:/workspace/repo:${PYTHONPATH:-}\n"
        f"export HOME={case_root}/runtime/bench_home\n"
        f"export HF_HOME={case_root}/runtime/bench_hf\n"
        f"export XDG_CACHE_HOME={case_root}/runtime/bench_xdg\n"
        f"export TRITON_CACHE_DIR={case_root}/runtime/bench_triton\n"
        f"export TMPDIR={bench_tmp}\n"
        "export PYTHONHASHSEED=0\n"
        "mkdir -p \"$HOME\" \"$HF_HOME\" \"$XDG_CACHE_HOME\" \"$TRITON_CACHE_DIR\" \"$TMPDIR\"\n"
        "cd /workspace/repo\n"
        f"python3 {case_root}/scripts/bench_dkv_lru_sequence.py "
        "--model Qwen2.5-7B-Instruct "
        f"--tokenizer {args.model_dir} "
        f"--health-url http://127.0.0.1:{PORT}/health "
        f"--chat-url http://127.0.0.1:{PORT}/v1/chat/completions "
        f"--target-prefix-tokens {args.target_prefix_tokens} "
        f"--active-prefixes {args.active_prefixes} "
        f"--pressure-prefixes {args.pressure_prefixes} "
        f"--max-tokens {args.max_tokens} "
        f"--generation-words {args.generation_words} "
        f"--suffix-mode {args.suffix_mode} "
        f"--timeout-s {args.timeout_s} "
        f"--ready-timeout-s {args.ready_timeout_s} "
        f"--clear-cmd {shquote(str(case_root / 'scripts/clear_dkv.sh'))} "
        f"--start-cmd {shquote(str(case_root / 'scripts/start_dkv.sh'))} "
        f"--stop-cmd {shquote(str(case_root / 'scripts/stop_vllm.sh'))} "
        f"--result-json {result_json} "
        f"2>&1 | tee {stdout_log}\n"
    )
    shutil.copy2(BENCH, case_root / "scripts/bench_dkv_lru_sequence.py")
    docker_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--entrypoint",
        "bash",
        "--gpus",
        "all",
        "--ipc=host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "-v",
        f"{Path(args.repo_copy)}:/workspace/repo",
        "-v",
        "/mnt/data/tiexin:/mnt/data/tiexin",
        IMAGE,
        "-lc",
        bench_cmd,
    ]
    (case_root / "docker_cmd.txt").write_text(
        " ".join(map(shquote, docker_cmd)),
        encoding="utf-8",
    )
    created = subprocess.run(docker_cmd, text=True, capture_output=True)
    if created.returncode != 0:
        (case_root / "docker_start_error.log").write_text(
            created.stdout + created.stderr,
            encoding="utf-8",
        )
        return created.returncode

    while True:
        inspect = run(
            f"docker inspect -f '{{{{.State.Running}}}}' {shquote(name)} 2>/dev/null || true",
            check=False,
        )
        running = inspect.stdout.strip() == "true"
        sample_resources(name, resource_log)
        if not running:
            break
        time.sleep(args.resource_sample_interval_s)

    wait = run(f"docker wait {shquote(name)}", check=False)
    logs = run(f"docker logs {shquote(name)}", check=False)
    (case_root / "container.log").write_text(logs.stdout + logs.stderr, encoding="utf-8")
    run(f"docker rm -f {shquote(name)} >/dev/null 2>&1 || true", check=False)
    try:
        return int(wait.stdout.strip().splitlines()[-1])
    except Exception:
        return 1


def parse_cache_stats(log_text: str) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    pattern = re.compile(
        r"\[dkv_dram_cache\] op=(?P<op>\S+) hits=(?P<hits>\d+) misses=(?P<misses>\d+) "
        r"hit_rate=(?P<hit_rate>[0-9.]+) size_bytes=(?P<size_bytes>\d+) "
        r"capacity_bytes=(?P<capacity_bytes>\d+) groups=(?P<groups>\d+) "
        r"admitted=(?P<admitted>\d+) admitted_bytes=(?P<admitted_bytes>\d+) "
        r"write_bypass=(?P<write_bypass>\d+) scan_bypass=(?P<scan_bypass>\d+) "
        r"oversize_bypass=(?P<oversize_bypass>\d+) evicted_groups=(?P<evicted_groups>\d+) "
        r"evicted_bytes=(?P<evicted_bytes>\d+) policy=(?P<policy>\S+)"
    )
    for match in pattern.finditer(log_text):
        row: dict[str, object] = {"op": match.group("op"), "policy": match.group("policy")}
        for key in (
            "hits",
            "misses",
            "size_bytes",
            "capacity_bytes",
            "groups",
            "admitted",
            "admitted_bytes",
            "write_bypass",
            "scan_bypass",
            "oversize_bypass",
            "evicted_groups",
            "evicted_bytes",
        ):
            row[key] = int(match.group(key))
        row["hit_rate"] = float(match.group("hit_rate"))
        rows.append(row)
    external = [float(x) for x in re.findall(r"External prefix cache hit rate: ([0-9.]+)%", log_text)]
    prefix = [float(x) for x in re.findall(r"Prefix cache hit rate: ([0-9.]+)%", log_text)]
    gpu = [float(x) for x in re.findall(r"GPU KV cache usage: ([0-9.]+)%", log_text)]
    return {
        "dram_cache_samples": rows[-200:],
        "final_dram_cache": rows[-1] if rows else None,
        "external_prefix_hit_rates_pct": external,
        "prefix_cache_hit_rates_pct": prefix,
        "gpu_kv_usage_pct": gpu,
        "last_external_prefix_hit_rate_pct": external[-1] if external else None,
        "last_prefix_cache_hit_rate_pct": prefix[-1] if prefix else None,
        "max_gpu_kv_usage_pct": max(gpu) if gpu else None,
    }


def summarize(args: argparse.Namespace, statuses: dict[str, int], capacities: dict[str, float]) -> None:
    run_root = Path(args.run_root)
    summary: dict[str, object] = {
        "run_root": str(run_root),
        "target_prefix_tokens": args.target_prefix_tokens,
        "active_prefixes": args.active_prefixes,
        "pressure_prefixes": args.pressure_prefixes,
        "suffix_mode": args.suffix_mode,
        "statuses": statuses,
        "cases": {},
    }
    lines = [
        "# DKV DRAM LRU Warm-up Experiment",
        "",
        f"run_root: `{run_root}`",
        f"target_prefix_tokens: `{args.target_prefix_tokens}`",
        f"active_prefixes: `{args.active_prefixes}`",
        f"pressure_prefixes: `{args.pressure_prefixes}`",
        f"suffix_mode: `{args.suffix_mode}`",
        f"admission: `{args.dkv_dram_cache_admission}`",
        f"warmup_layers: `{args.dkv_warmup_layers}`",
        f"async_load_workers: `{args.dkv_async_load_workers}`",
        f"layer_split_front: `{args.dkv_layer_split_front}`",
        f"request_batch_io: `{not args.dkv_disable_request_batch_io}`",
        f"offset_batch_read: `{not args.dkv_disable_offset_batch_read}`",
        f"cross_layer_preload_raw: `{args.dkv_cross_layer_preload_raw}`",
        f"remote_read_delay_ms: `{args.dkv_remote_read_delay_ms}`",
        f"remote_write_delay_ms: `{args.dkv_remote_write_delay_ms}`",
        "",
        "| case | capacity(GB) | phase | ok/req | expected | mean TTFT(s) | mean TPOT(ms) | mean total(s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for case, cap in capacities.items():
        case_root = run_root / case
        result_path = case_root / "result.json"
        service_log = case_root / "logs/service.log"
        case_obj: dict[str, object] = {
            "capacity_gb": cap,
            "result_path": str(result_path),
            "storage": {"kv": du(case_root / "kv"), "runtime": du(case_root / "runtime")},
        }
        if result_path.exists():
            obj = json.loads(result_path.read_text(encoding="utf-8"))
            case_obj["result"] = obj
            for phase, metrics in obj.get("phases", {}).items():
                tpot = metrics.get("mean_tpot_s")
                tpot_ms = None if tpot is None else float(tpot) * 1000
                lines.append(
                    "| {case} | {cap:.2f} | {phase} | {ok}/{req} | {expected} | {ttft} | {tpot} | {total} |".format(
                        case=case,
                        cap=cap,
                        phase=phase,
                        ok=metrics.get("ok"),
                        req=metrics.get("requests"),
                        expected=metrics.get("expected_rate"),
                        ttft=metrics.get("mean_ttft_s"),
                        tpot=tpot_ms,
                        total=metrics.get("mean_total_s"),
                    )
                )
        if service_log.exists():
            case_obj["cache_log"] = parse_cache_stats(service_log.read_text(errors="ignore"))
        summary["cases"][case] = case_obj  # type: ignore[index]

    lines.extend(["", "## Final Cache Stats", ""])
    for case, obj in summary["cases"].items():  # type: ignore[union-attr]
        cache_log = obj.get("cache_log", {}) if isinstance(obj, dict) else {}
        final = cache_log.get("final_dram_cache") if isinstance(cache_log, dict) else None
        lines.append(f"- {case}: {final}")

    (run_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_case_capacities(args: argparse.Namespace) -> dict[str, float]:
    defaults = {
        "lru_off": 0.0,
        "lru_small": args.lru_small_gb,
        "lru_on": args.lru_on_gb,
    }
    return {case: defaults[case] for case in args.cases.split(",") if case in defaults}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--repo-copy", default=str(REPO_COPY))
    parser.add_argument("--model-dir", default="/mnt/data/tiexin/models/Qwen2.5-7B-Instruct-128K-yarn")
    parser.add_argument("--cases", default="lru_off,lru_on")
    parser.add_argument("--target-prefix-tokens", type=int, default=48000)
    parser.add_argument("--active-prefixes", type=int, default=4)
    parser.add_argument("--pressure-prefixes", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--generation-words", type=int, default=12)
    parser.add_argument("--suffix-mode", choices=["exact", "phase"], default="exact")
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-util", type=float, default=0.45)
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--ready-timeout-s", type=int, default=900)
    parser.add_argument("--resource-sample-interval-s", type=int, default=15)
    parser.add_argument("--lru-small-gb", type=float, default=2.0)
    parser.add_argument("--lru-on-gb", type=float, default=12.0)
    parser.add_argument("--dkv-dram-cache-admission", default="read_only")
    parser.add_argument("--dkv-store-every-n-chunks", type=int, default=8)
    parser.add_argument("--dkv-layer-split-front", type=int, default=0)
    parser.add_argument("--dkv-async-load-workers", type=int, default=2)
    parser.add_argument("--dkv-warmup-layers", type=int, default=28)
    parser.add_argument("--dkv-disable-request-batch-io", action="store_true")
    parser.add_argument("--dkv-disable-offset-batch-read", action="store_true")
    parser.add_argument("--dkv-cross-layer-preload-raw", action="store_true")
    parser.add_argument("--dkv-remote-read-delay-ms", type=float, default=0.0)
    parser.add_argument("--dkv-remote-write-delay-ms", type=float, default=0.0)
    parser.add_argument("--dkv-cache-log-every", type=int, default=10)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    capacities = parse_case_capacities(args)
    statuses: dict[str, int] = {}
    for case, cap in capacities.items():
        print(f"START {case} cap_gb={cap}", flush=True)
        statuses[case] = run_case(args, case, cap)
        print(f"END {case} rc={statuses[case]}", flush=True)
    summarize(args, statuses, capacities)
    (run_root / "status.json").write_text(
        json.dumps(statuses, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0 if all(value == 0 for value in statuses.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
