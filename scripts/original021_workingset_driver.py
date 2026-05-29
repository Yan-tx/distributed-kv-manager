#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


IMAGE = "vllm/vllm-openai:v0.21.0-cu129"
REPO_COPY = Path("/home/ms-admin/workspace/tiexin/distributed-kv-manager-radix-codex-20260525_0248")
BENCH = Path("/mnt/data/tiexin/bench_multi_prefix_quality.py")
PORT = 8106


def run(cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True, check=check)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755 if path.suffix == ".sh" else 0o644)


def shquote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def dkv_config(
    run_root: Path,
    *,
    layer_split_front: int,
    warmup_layers: int,
    async_load_workers: int,
    async_stage_workers: int,
    radix_append: bool,
    request_batch_io: bool,
    offset_batch_read: bool,
    layer_stage_remote_to_local: bool,
    cross_layer_preload_raw: bool,
    serialize_format: str,
    dram_cache_admission: str,
    dram_cache_max_group_fraction: float,
    radix_store_intermediate: bool,
    radix_store_every_n_chunks: int,
) -> dict:
    kv = run_root / "kv"
    serialize_format = str(serialize_format or "raw").lower()
    if serialize_format not in ("raw", "safetensors"):
        serialize_format = "raw"
    return {
        "kv_transfer_config": {
            "use_v1": True,
            "storage_type": "v1_layered",
            "storage_dir": str(kv / "dkv"),
            "etcd_endpoints": ["127.0.0.1:2379"],
            "enable_ssd_caching": False,
            "ssd_cache_dir": str(kv / "ssd_cache"),
            "enable_prefetch": True,
            "v1_prefetch_top_k": 10,
            "cache_mode": "none",
            "mem_cache_capacity_gb": 8,
            "v1_dram_cache_admission": str(dram_cache_admission),
            "v1_dram_cache_max_group_fraction": float(dram_cache_max_group_fraction),
            "kv_expire_time": 86400,
            "cleanup_interval": 3600,
            "crail_dir": str(kv / "crail_kvcache"),
            "local_dir": str(kv / "local"),
            "dkv_storage_path": str(kv / "dkv/v1"),
            "store_after_prefill": True,
            "remote_dir": str(kv / "remote"),
            "remote_backend_type": "local",
            "layer_split_front": layer_split_front,
            "extra_config": {"min_store_tokens": 1},
            "v1_load_warmup_layers": warmup_layers,
            "v1_async_load_workers": int(async_load_workers),
            "v1_async_stage_workers": int(async_stage_workers),
            "layer_stage_remote_to_local": bool(layer_stage_remote_to_local),
            "radix_enable": bool(radix_append),
            "radix_chunk_strategy": "fixed",
            "radix_chunk_tokens": 256,
            "radix_chunk_min_tokens": 256,
            "radix_chunk_max_tokens": 256,
            "radix_chunk_boundary_detect": "token_id",
            "radix_store_intermediate": bool(radix_store_intermediate),
            "radix_store_every_n_chunks": int(radix_store_every_n_chunks),
            "radix_append_storage": bool(radix_append),
            "radix_append_layout": "per_layer",
            "radix_append_async": True,
            "radix_append_flush": False,
            "radix_buffered_writes": True,
            "radix_serialize_format": serialize_format,
            "radix_offset_meta": True,
            "radix_request_batch_io": bool(request_batch_io),
            "v1_offset_batch_read": bool(offset_batch_read),
            "v1_pinned_cpu_save": True,
            "v1_cross_layer_preload_raw": bool(cross_layer_preload_raw),
        },
        "rank": 0,
        "local_rank": 0,
    }


def write_configs(args: argparse.Namespace) -> None:
    run_root = Path(args.run_root)
    cfg_dir = run_root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "dkv_allowed.json").write_text(
        json.dumps(
            dkv_config(
                run_root,
                layer_split_front=args.dkv_layer_split_front,
                warmup_layers=args.dkv_warmup_layers,
                async_load_workers=args.dkv_async_load_workers,
                async_stage_workers=args.dkv_async_stage_workers,
                radix_append=not args.no_dkv_radix_append,
                request_batch_io=not args.no_dkv_request_batch_io,
                offset_batch_read=args.dkv_offset_batch_read,
                layer_stage_remote_to_local=args.dkv_layer_stage_remote_to_local,
                cross_layer_preload_raw=args.dkv_cross_layer_preload_raw,
                serialize_format=args.dkv_serialize_format,
                dram_cache_admission=args.dkv_dram_cache_admission,
                dram_cache_max_group_fraction=args.dkv_dram_cache_max_group_fraction,
                radix_store_intermediate=not args.no_dkv_radix_store_intermediate,
                radix_store_every_n_chunks=args.dkv_radix_store_every_n_chunks,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (cfg_dir / "lmcache_cpu.yaml").write_text(
        "chunk_size: 256\n"
        "local_cpu: true\n"
        f"max_local_cpu_size: {args.lmcache_cpu_gb}\n"
        "local_disk: null\n"
        "max_local_disk_size: 0\n"
        "remote_url: null\n"
        "remote_serde: naive\n"
        "save_unfull_chunk: true\n",
        encoding="utf-8",
    )
    (cfg_dir / "lmcache_disk.yaml").write_text(
        "chunk_size: 256\n"
        "local_cpu: true\n"
        f"max_local_cpu_size: {args.lmcache_disk_cpu_gb}\n"
        f"local_disk: \"{run_root}/lmcache_disk\"\n"
        f"max_local_disk_size: {args.lmcache_disk_gb}\n"
        "remote_url: null\n"
        "remote_serde: naive\n"
        "save_unfull_chunk: true\n",
        encoding="utf-8",
    )
    write(
        run_root / "scripts/stop_vllm.sh",
        "#!/usr/bin/env bash\npkill -f 'vllm.entrypoints.openai.api_server' >/dev/null 2>&1 || true\nsleep 3\n",
    )
    write(
        run_root / "scripts/clear_dkv.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
rm -rf {run_root}/kv/local/* {run_root}/kv/remote/* {run_root}/kv/dkv/v1/* 2>/dev/null || true
rm -f {run_root}/kv/mock_etcd.sqlite {run_root}/kv/mock_etcd.sqlite-shm {run_root}/kv/mock_etcd.sqlite-wal
""",
    )
    write(
        run_root / "scripts/clear_lmcache_disk.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
rm -rf {run_root}/lmcache_disk/* 2>/dev/null || true
""",
    )


def start_script(args: argparse.Namespace, case: str) -> Path:
    run_root = Path(args.run_root)
    logs = run_root / "logs"
    runtime = run_root / "runtime" / case
    short_names = {
        "native": "nat",
        "lmcache_cpu": "lmc",
        "lmcache_disk": "lmd",
        "dkv": "dkv",
    }
    short_tmp = Path(f"/mnt/data/tiexin/t/ws_{short_names.get(case, case[:3])}")
    common_env = f"""#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/mnt/data/tiexin/vllm021_runtime_patch:/workspace/repo:${{PYTHONPATH:-}}
export HOME={runtime}/home
export HF_HOME={runtime}/hf
export XDG_CACHE_HOME={runtime}/xdg
export TRITON_CACHE_DIR={runtime}/triton
export TMPDIR={short_tmp}
export VLLM_NO_USAGE_STATS=1
export VLLM_LOGGING_LEVEL=INFO
export DKV_AUTO_INJECT=0
export PYTHONHASHSEED=0
mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TMPDIR"
cd /workspace/repo
"""
    base_args = (
        f"  --model {args.model_dir} \\\n"
        "  --served-model-name Qwen2.5-7B-Instruct \\\n"
        "  --host 0.0.0.0 \\\n"
        f"  --port {PORT} \\\n"
        f"  --max-model-len {args.max_model_len} \\\n"
        f"  --gpu-memory-utilization {args.gpu_util} \\\n"
        f"  --max-num-batched-tokens {args.max_batched_tokens} \\\n"
        "  --max-num-seqs 1 \\\n"
    )
    if args.disable_vllm_prefix_cache:
        base_args += "  --no-enable-prefix-caching \\\n"
    extra_env = ""
    kv_arg = ""
    if case == "dkv":
        extra_env = (
            f"export MOCK_ETCD_DB={run_root}/kv/mock_etcd.sqlite\n"
            "export DKV_TTFT_TRACE=1\n"
            "export DKV_REMOTE_WRITE_METRICS=1\n"
        )
        cfg = run_root / "configs/dkv_allowed.json"
        kv_json = {
            "kv_connector": "DKVEngineConnectorV1",
            "kv_connector_module_path": "distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"config_path": str(cfg)},
        }
        kv_arg = f"  --kv-transfer-config {shquote(json.dumps(kv_json, separators=(',', ':')))} \\\n"
    elif case == "lmcache_cpu":
        extra_env = (
            f"export LMCACHE_CONFIG_FILE={run_root}/configs/lmcache_cpu.yaml\n"
            "export LMCACHE_TRACK_USAGE=true\n"
        )
        kv_arg = "  --kv-transfer-config '{\"kv_connector\":\"LMCacheConnectorV1\",\"kv_role\":\"kv_both\"}' \\\n"
    elif case == "lmcache_disk":
        extra_env = (
            f"export LMCACHE_CONFIG_FILE={run_root}/configs/lmcache_disk.yaml\n"
            "export LMCACHE_TRACK_USAGE=true\n"
        )
        kv_arg = "  --kv-transfer-config '{\"kv_connector\":\"LMCacheConnectorV1\",\"kv_role\":\"kv_both\"}' \\\n"
    elif case != "native":
        raise ValueError(case)

    text = (
        common_env
        + extra_env
        + "exec python3 -u -m vllm.entrypoints.openai.api_server \\\n"
        + base_args
        + kv_arg
        + "  --no-enable-log-requests \\\n"
        + f"  >> {logs}/{case}_service.log 2>&1\n"
    )
    path = run_root / f"scripts/start_{case}.sh"
    write(path, text)
    return path


def case_dir_name(case: str, target_tokens: int, num_prefixes: int) -> str:
    return f"bench_{case}_{num_prefixes}x{target_tokens}"


def sample_resources(container: str, out: Path) -> None:
    stats = run(
        "docker stats --no-stream --format "
        + shquote(
            "{{json .}}"
        )
        + f" {shquote(container)} 2>/dev/null || true",
        check=False,
    )
    smi = run(
        "nvidia-smi --query-gpu=timestamp,index,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory "
        "--format=csv,noheader,nounits 2>/dev/null || true",
        check=False,
    )
    app = run(
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true",
        check=False,
    )
    rec = {
        "time": time.time(),
        "docker_stats": stats.stdout.strip(),
        "nvidia_smi": smi.stdout.strip(),
        "nvidia_apps": app.stdout.strip(),
    }
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_case(args: argparse.Namespace, case: str) -> int:
    run_root = Path(args.run_root)
    out_dir = run_root / case_dir_name(case, args.target_prefix_tokens, args.num_prefixes)
    out_dir.mkdir(parents=True, exist_ok=True)
    (run_root / "logs" / f"{case}_service.log").write_text("", encoding="utf-8")
    result_json = out_dir / "result.json"
    stdout_log = out_dir / "stdout.log"
    resource_log = out_dir / "resource_samples.jsonl"
    name = f"codex-ws021-{case}-{int(time.time())}"
    start = run_root / f"scripts/start_{case}.sh"
    clear_parts: list[str] = []
    if case == "dkv":
        clear_parts.append(f"{run_root}/scripts/clear_dkv.sh")
    if case == "lmcache_disk":
        clear_parts.append(f"{run_root}/scripts/clear_lmcache_disk.sh")
    clear_cmd = " && ".join(clear_parts)
    bench_tmp = Path("/mnt/data/tiexin/t/ws_ben")
    bench_cmd = (
        "set -euo pipefail\n"
        "export PYTHONPATH=/mnt/data/tiexin/vllm021_runtime_patch:/workspace/repo:${PYTHONPATH:-}\n"
        f"export HOME={run_root}/runtime/bench_home\n"
        f"export HF_HOME={run_root}/runtime/bench_hf\n"
        f"export XDG_CACHE_HOME={run_root}/runtime/bench_xdg\n"
        f"export TRITON_CACHE_DIR={run_root}/runtime/bench_triton\n"
        f"export TMPDIR={bench_tmp}\n"
        "export PYTHONHASHSEED=0\n"
        "mkdir -p \"$HOME\" \"$HF_HOME\" \"$XDG_CACHE_HOME\" \"$TRITON_CACHE_DIR\" \"$TMPDIR\"\n"
        "cd /workspace/repo\n"
        f"python3 {run_root}/scripts/bench_multi_prefix_quality.py "
        "--model Qwen2.5-7B-Instruct "
        f"--tokenizer {args.model_dir} "
        f"--health-url http://127.0.0.1:{PORT}/health "
        f"--chat-url http://127.0.0.1:{PORT}/v1/chat/completions "
        f"--target-prefix-tokens {args.target_prefix_tokens} "
        f"--num-prefixes {args.num_prefixes} "
        f"--max-tokens {args.max_tokens} "
        f"--generation-words {args.generation_words} "
        f"--suffix-mode {args.suffix_mode} "
        f"--timeout-s {args.timeout_s} "
        f"--ready-timeout-s {args.ready_timeout_s} "
        f"--replay-order {args.replay_order} "
        f"--phase {args.phase} "
        + (f"--clear-cmd {shquote(clear_cmd)} " if clear_cmd else "")
        + f"--start-cmd {shquote(str(start))} "
        f"--stop-cmd {run_root}/scripts/stop_vllm.sh "
        f"--result-json {result_json} "
        f"2>&1 | tee {stdout_log}\n"
    )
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
    (out_dir / "docker_cmd.txt").write_text(" ".join(map(shquote, docker_cmd)), encoding="utf-8")
    created = subprocess.run(docker_cmd, text=True, capture_output=True)
    if created.returncode != 0:
        (out_dir / "docker_start_error.log").write_text(
            created.stdout + created.stderr, encoding="utf-8"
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
    (out_dir / "container.log").write_text(logs.stdout + logs.stderr, encoding="utf-8")
    run(f"docker rm -f {shquote(name)} >/dev/null 2>&1 || true", check=False)
    try:
        return int(wait.stdout.strip().splitlines()[-1])
    except Exception:
        return 1


def parse_rates(log_text: str) -> dict[str, object]:
    prefix = [float(x) for x in re.findall(r"Prefix cache hit rate: ([0-9.]+)%", log_text)]
    external = [float(x) for x in re.findall(r"External prefix cache hit rate: ([0-9.]+)%", log_text)]
    gpu_usage = [float(x) for x in re.findall(r"GPU KV cache usage: ([0-9.]+)%", log_text)]
    return {
        "prefix_cache_hit_rates_pct": prefix,
        "external_prefix_cache_hit_rates_pct": external,
        "gpu_kv_usage_pct": gpu_usage,
        "last_prefix_cache_hit_rate_pct": prefix[-1] if prefix else None,
        "last_external_prefix_cache_hit_rate_pct": external[-1] if external else None,
        "max_gpu_kv_usage_pct": max(gpu_usage) if gpu_usage else None,
        "dkv_local_hit_events": len(re.findall(r"result=local_hit|local_hits=[1-9]", log_text)),
        "dkv_remote_hit_events": len(re.findall(r"result=remote_hit|remote_hits=[1-9]", log_text)),
        "lmcache_hit_lines": len(re.findall(r"(?i)cache hit|hit rate|lookup hit", log_text)),
    }


def du(path: Path) -> str:
    res = run(f"du -sh {shquote(path)} 2>/dev/null | cut -f1 || true", check=False)
    return res.stdout.strip()


def summarize(run_root: Path, cases: list[str], target_tokens: int, num_prefixes: int) -> None:
    data: dict[str, object] = {
        "run_root": str(run_root),
        "target_prefix_tokens": target_tokens,
        "num_prefixes": num_prefixes,
        "cases": {},
        "storage": {
            "kv": du(run_root / "kv"),
            "kv_local": du(run_root / "kv/local"),
            "kv_remote": du(run_root / "kv/remote"),
            "lmcache_disk": du(run_root / "lmcache_disk"),
            "runtime": du(run_root / "runtime"),
        },
    }
    lines = [
        "# Working-Set KV Cache Experiment",
        "",
        f"run_root: `{run_root}`",
        f"target_prefix_tokens: `{target_tokens}`",
        f"num_prefixes: `{num_prefixes}`",
        "",
        "| case | phase | ok/req | expected | mean TTFT(s) | p50 TTFT(s) | p95 TTFT(s) | mean TPOT(s) | mean total(s) | out tok | garbled | repeated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        out_dir = run_root / case_dir_name(case, target_tokens, num_prefixes)
        result = out_dir / "result.json"
        service_log = run_root / "logs" / f"{case}_service.log"
        case_data: dict[str, object] = {"result_path": str(result)}
        if result.exists():
            obj = json.loads(result.read_text(encoding="utf-8"))
            case_data["result"] = obj
            for phase, metrics in obj.get("phases", {}).items():
                lines.append(
                    "| {case} | {phase} | {ok}/{req} | {expected} | {ttft} | {p50} | {p95} | {tpot} | {total} | {outtok} | {garbled} | {repeated} |".format(
                        case=case,
                        phase=phase,
                        ok=metrics.get("ok"),
                        req=metrics.get("requests"),
                        expected=metrics.get("expected_rate"),
                        ttft=metrics.get("mean_ttft_s"),
                        p50=metrics.get("p50_ttft_s"),
                        p95=metrics.get("p95_ttft_s"),
                        tpot=metrics.get("mean_tpot_s"),
                        total=metrics.get("mean_total_s"),
                        outtok=metrics.get("mean_output_tokens"),
                        garbled=metrics.get("garbled_count"),
                        repeated=metrics.get("repeated_count"),
                    )
                )
        else:
            lines.append(f"| {case} | missing | 0/0 | None | None | None | None | None | None | None | None | None |")
        if service_log.exists():
            case_data["log_rates"] = parse_rates(service_log.read_text(errors="ignore"))
        case_data["storage"] = {
            "case_dir": du(out_dir),
            "lmcache_disk": du(run_root / "lmcache_disk") if case == "lmcache_disk" else "",
            "kv": du(run_root / "kv") if case == "dkv" else "",
        }
        data["cases"][case] = case_data

    lines.extend(
        [
            "",
            "## Storage",
            "",
            f"- DKV total: `{data['storage']['kv']}`",
            f"- DKV local: `{data['storage']['kv_local']}`",
            f"- DKV remote: `{data['storage']['kv_remote']}`",
            f"- LMCache disk: `{data['storage']['lmcache_disk']}`",
            f"- runtime/cache: `{data['storage']['runtime']}`",
            "",
            "## Hit Rate Logs",
            "",
        ]
    )
    for case, obj in data["cases"].items():  # type: ignore[union-attr]
        rates = obj.get("log_rates", {}) if isinstance(obj, dict) else {}
        lines.append(
            f"- {case}: prefix_last={rates.get('last_prefix_cache_hit_rate_pct')}, "
            f"external_last={rates.get('last_external_prefix_cache_hit_rate_pct')}, "
            f"gpu_kv_max={rates.get('max_gpu_kv_usage_pct')}, "
            f"dkv_local_events={rates.get('dkv_local_hit_events')}, "
            f"dkv_remote_events={rates.get('dkv_remote_hit_events')}, "
            f"lmcache_hit_lines={rates.get('lmcache_hit_lines')}"
        )

    (run_root / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--model-dir", default="/mnt/data/tiexin/models/Qwen2.5-7B-Instruct-128K-yarn")
    parser.add_argument("--repo-copy", default=str(REPO_COPY))
    parser.add_argument("--cases", default="native,lmcache_cpu,lmcache_disk,dkv")
    parser.add_argument("--target-prefix-tokens", type=int, default=96000)
    parser.add_argument("--num-prefixes", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--generation-words", type=int, default=48)
    parser.add_argument("--suffix-mode", choices=["exact", "phase"], default="exact")
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-util", type=float, default=0.45)
    parser.add_argument("--lmcache-cpu-gb", type=float, default=20.0)
    parser.add_argument("--lmcache-disk-cpu-gb", type=float, default=8.0)
    parser.add_argument("--lmcache-disk-gb", type=float, default=80.0)
    parser.add_argument("--phase", choices=["same-instance", "restart-warm", "both"], default="both")
    parser.add_argument("--replay-order", choices=["same", "reverse"], default="same")
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--ready-timeout-s", type=int, default=900)
    parser.add_argument("--resource-sample-interval-s", type=int, default=15)
    parser.add_argument("--dkv-layer-split-front", type=int, default=0)
    parser.add_argument("--dkv-warmup-layers", type=int, default=28)
    parser.add_argument("--dkv-async-load-workers", type=int, default=2)
    parser.add_argument("--dkv-async-stage-workers", type=int, default=None)
    parser.add_argument("--no-dkv-radix-append", action="store_true")
    parser.add_argument("--no-dkv-request-batch-io", action="store_true")
    parser.add_argument("--dkv-offset-batch-read", action="store_true")
    parser.add_argument("--dkv-layer-stage-remote-to-local", action="store_true")
    parser.add_argument("--dkv-cross-layer-preload-raw", action="store_true")
    parser.add_argument("--dkv-serialize-format", choices=["raw", "safetensors"], default="raw")
    parser.add_argument(
        "--dkv-dram-cache-admission",
        choices=["always", "read_only", "scan_protect", "read_only_scan_protect"],
        default="always",
    )
    parser.add_argument("--dkv-dram-cache-max-group-fraction", type=float, default=1.0)
    parser.add_argument("--no-dkv-radix-store-intermediate", action="store_true")
    parser.add_argument("--dkv-radix-store-every-n-chunks", type=int, default=8)
    parser.add_argument("--disable-vllm-prefix-cache", action="store_true")
    args = parser.parse_args()
    if args.dkv_async_stage_workers is None:
        args.dkv_async_stage_workers = args.dkv_async_load_workers

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    for sub in ("logs", "scripts", "configs", "kv", "runtime", "lmcache_disk"):
        (run_root / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(BENCH, run_root / "scripts/bench_multi_prefix_quality.py")
    write_configs(args)

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    for case in cases:
        start_script(args, case)

    statuses: dict[str, int] = {}
    for case in cases:
        print(f"START {case}", flush=True)
        statuses[case] = run_case(args, case)
        print(f"END {case} rc={statuses[case]}", flush=True)
    summarize(run_root, cases, args.target_prefix_tokens, args.num_prefixes)
    (run_root / "status.json").write_text(
        json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0 if all(v == 0 for v in statuses.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
