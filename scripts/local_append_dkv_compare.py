#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from statistics import mean


IMAGE = "kvcache-built"
PORT = 8100


def _run(cmd: list[str], *, timeout: int = 1200, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=check)


def _docker_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def _shquote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _write_config(
    path: Path,
    *,
    preload_raw: bool,
    offset_batch_read: bool,
    async_load_workers: int,
    async_stage_workers: int,
) -> None:
    cfg = {
        "kv_transfer_config": {
            "use_v1": True,
            "storage_type": "v1_layered",
            "storage_dir": "/dkvtest/kvcache",
            "etcd_endpoints": ["127.0.0.1:2379"],
            "enable_ssd_caching": False,
            "ssd_cache_dir": "/dkvtest/ssd_cache",
            "enable_prefetch": True,
            "v1_prefetch_top_k": 10,
            "cache_mode": "none",
            "mem_cache_capacity_gb": 2,
            "kv_expire_time": 86400,
            "cleanup_interval": 3600,
            "local_dir": "/dkvtest/kvcache_v1/local",
            "dkv_storage_path": "/dkvtest/kvcache/v1",
            "store_after_prefill": True,
            "remote_dir": "/dkvtest/kvcache_v1/remote",
            "remote_backend_type": "local",
            "layer_split_front": 0,
            "layer_stage_remote_to_local": False,
            "extra_config": {"min_store_tokens": 1},
            "v1_load_warmup_layers": 16,
            "radix_enable": True,
            "radix_chunk_strategy": "fixed",
            "radix_chunk_tokens": 256,
            "radix_chunk_min_tokens": 256,
            "radix_chunk_max_tokens": 256,
            "radix_chunk_boundary_detect": "token_id",
            "radix_append_storage": True,
            "radix_append_layout": "per_layer",
            "radix_append_async": True,
            "radix_append_flush": False,
            "radix_buffered_writes": True,
            "radix_serialize_format": "raw",
            "radix_offset_meta": True,
            "radix_request_batch_io": True,
            "v1_offset_batch_read": offset_batch_read,
            "v1_pinned_cpu_save": True,
            "v1_cross_layer_preload_raw": preload_raw,
            "v1_async_load_workers": int(async_load_workers),
            "v1_async_stage_workers": int(async_stage_workers),
            "v1_async_save_workers": 2,
        },
        "rank": 0,
        "local_rank": 0,
    }
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _start_container(name: str, repo: Path, model_root: Path, out_dir: Path) -> None:
    _run(["docker", "rm", "-f", name], check=False, timeout=60)
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--gpus",
        "all",
        "--ipc=host",
        "-p",
        f"{PORT}:{PORT}",
        "-v",
        f"{_docker_path(repo)}:/workspace/repo",
        "-v",
        f"{_docker_path(model_root)}:/tmp/ckpt",
        "-v",
        f"{_docker_path(out_dir)}:/dkvtest",
        IMAGE,
        "bash",
        "-lc",
        "sleep infinity",
    ]
    proc = _run(cmd, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout + proc.stderr)


def _exec(name: str, command: str, *, detach: bool = False, timeout: int = 1200, check: bool = True):
    cmd = ["docker", "exec"]
    if detach:
        cmd.append("-d")
    cmd.extend([name, "bash", "-lc", command])
    return _run(cmd, timeout=timeout, check=check)


def _start_server(
    name: str,
    service_log: str,
    *,
    max_model_len: int,
    max_batched_tokens: int,
    gpu_util: float,
    append_offset_read_workers: int,
) -> None:
    _exec(name, "pkill -f 'vllm.entrypoints.openai.api_server' || true", timeout=60, check=False)
    kv = {
        "kv_connector": "DKVEngineConnectorV1",
        "kv_connector_module_path": "distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"config_path": "/dkvtest/config.json"},
    }
    cmd = f"""
set -euo pipefail
cd /workspace/repo
export PYTHONPATH=/workspace/repo:${{PYTHONPATH:-}}
export USE_VLLM_V1=1
export VLLM_USE_V1=1
export DKV_AUTO_INJECT=0
export DKV_TTFT_TRACE=1
export DKV_RADIX_PROFILE=1
export DKV_APPEND_OFFSET_READ_WORKERS={int(append_offset_read_workers)}
export VLLM_NO_USAGE_STATS=1
export VLLM_LOG_LEVEL=INFO
export VLLM_LOGGING_LEVEL=INFO
export PYTHONHASHSEED=0
export MOCK_ETCD_DB=/dkvtest/mock_etcd.sqlite
python3 -u -m vllm.entrypoints.openai.api_server \\
  --model /tmp/ckpt/Qwen3-0.6B \\
  --served-model-name local-model \\
  --host 0.0.0.0 \\
  --port {PORT} \\
  --max-model-len {max_model_len} \\
  --gpu-memory-utilization {gpu_util} \\
  --max-num-batched-tokens {max_batched_tokens} \\
  --max-num-seqs 1 \\
  --no-enable-prefix-caching \\
  --kv-transfer-config {_shquote(json.dumps(kv, separators=(",", ":")))} \\
  --disable-log-requests \\
  >> {service_log} 2>&1
"""
    _exec(name, cmd, detach=True, timeout=60)


def _wait_ready(name: str, timeout_s: int) -> None:
    code = f"""
import sys
import time
import urllib.request

deadline = time.time() + {int(timeout_s)}
last = None
while time.time() < deadline:
    try:
        with urllib.request.urlopen("http://127.0.0.1:{PORT}/health", timeout=2) as resp:
            resp.read()
            if resp.status == 200:
                sys.exit(0)
    except Exception as exc:
        last = exc
    time.sleep(1)
print(last, file=sys.stderr)
sys.exit(1)
"""
    proc = _exec(name, "python3 - <<'PY'\n" + code + "\nPY", timeout=timeout_s + 30, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"server not ready:\n{proc.stdout}\n{proc.stderr}")


def _stop_server(name: str) -> None:
    _exec(name, "pkill -f 'vllm.entrypoints.openai.api_server' || true", timeout=60, check=False)
    time.sleep(3)


def _stream_request(name: str, prompt: str, *, max_tokens: int, timeout_s: int) -> dict[str, float | int | str]:
    payload = {
        "model": "local-model",
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    payload_literal = repr(json.dumps(payload))
    code = f"""
import json
import time
import urllib.request

payload = json.loads({payload_literal})
data = json.dumps(payload).encode()
req = urllib.request.Request(
    "http://127.0.0.1:{PORT}/v1/completions",
    data=data,
    headers={{"Content-Type": "application/json"}},
)
t0 = time.perf_counter()
first = None
text_parts = []
with urllib.request.urlopen(req, timeout={int(timeout_s)}) as resp:
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line.startswith("data: "):
            continue
        body = line[6:]
        if body == "[DONE]":
            break
        obj = json.loads(body)
        txt = obj.get("choices", [{{}}])[0].get("text", "")
        if txt and first is None:
            first = time.perf_counter()
        text_parts.append(txt)
total = time.perf_counter() - t0
ttft = (first - t0) if first is not None else total
text = "".join(text_parts)
out_tokens = max(1, len(text_parts))
print(json.dumps({{
    "ttft_s": round(ttft, 4),
    "total_s": round(total, 4),
    "tpot_s": round((total - ttft) / max(1, out_tokens - 1), 4),
    "chunks": out_tokens,
    "text": text[:120],
}}))
"""
    proc = _exec(
        name,
        "python3 - <<'PY'\n" + code + "\nPY",
        timeout=timeout_s + 30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"request failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _prompt(prefix_idx: int, repeat: int) -> str:
    seed = f"Prefix {prefix_idx}. The cacheable context contains stable facts. "
    body = (
        f"Section {prefix_idx}: alpha beta gamma delta epsilon. "
        "Keep this paragraph unchanged for KV reuse. "
    )
    return seed + (body * repeat) + "\nAnswer with one short word:"


def _summarize_phase(rows: list[dict]) -> dict:
    return {
        "requests": len(rows),
        "mean_ttft_s": round(mean(float(r["ttft_s"]) for r in rows), 4),
        "mean_tpot_s": round(mean(float(r["tpot_s"]) for r in rows), 4),
        "mean_total_s": round(mean(float(r["total_s"]) for r in rows), 4),
    }


def _parse_log(log: str) -> dict:
    text = Path(log).read_text(encoding="utf-8", errors="ignore")
    out = {
        "external_hit_last_pct": None,
        "prefix_hit_last_pct": None,
        "load_ok": len(re.findall(r"event=load_and_inject .*result=ok", text)),
        "load_chunked_ok": len(re.findall(r"event=load_and_inject .*result=ok_chunked", text)),
        "preload_full": len(re.findall(r"event=cross_layer_preload_full", text)),
        "preload_chunked": len(re.findall(r"event=cross_layer_preload ", text)),
        "offset_batch": len(re.findall(r"event=v1_layered_download_offset_batch", text)),
        "download_batch": len(re.findall(r"event=v1_layered_download_batch", text)),
        "remote_hit_events": len(re.findall(r"remote_hits=[1-9]|result=remote_hit", text)),
        "local_hit_events": len(re.findall(r"local_hits=[1-9]|result=local_hit", text)),
    }
    ext = re.findall(r"External prefix cache hit rate: ([0-9.]+)%", text)
    pref = re.findall(r"Prefix cache hit rate: ([0-9.]+)%", text)
    if ext:
        out["external_hit_last_pct"] = float(ext[-1])
    if pref:
        out["prefix_hit_last_pct"] = float(pref[-1])
    load_ms = [float(x) for x in re.findall(r"load_ms=([0-9.]+)", text)]
    inject_ms = [float(x) for x in re.findall(r"inject_ms=([0-9.]+)", text)]
    batch_download_ms = [float(x) for x in re.findall(r"batch_download_ms=([0-9.]+)", text)]
    if load_ms:
        out["mean_load_ms"] = round(mean(load_ms), 3)
    if inject_ms:
        out["mean_inject_ms"] = round(mean(inject_ms), 3)
    if batch_download_ms:
        out["mean_batch_download_ms"] = round(mean(batch_download_ms), 3)
    return out


def run_variant(
    args: argparse.Namespace,
    label: str,
    repo: Path,
    preload_raw: bool,
    offset_batch_read: bool = False,
) -> dict:
    out_dir = Path(args.out_dir) / label
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    _write_config(
        out_dir / "config.json",
        preload_raw=preload_raw,
        offset_batch_read=offset_batch_read,
        async_load_workers=args.dkv_async_load_workers,
        async_stage_workers=args.dkv_async_stage_workers,
    )
    service_log = "/dkvtest/service.log"
    host_service_log = out_dir / "service.log"
    container = f"dkv-local-{label}-{int(time.time())}"
    prompts = [_prompt(i, args.prompt_repeat) for i in range(args.num_prefixes)]
    rows: dict[str, list[dict]] = {"cold": [], "same": [], "restart": []}
    try:
        _start_container(container, repo, Path(args.model_root), out_dir)
        _exec(container, "rm -rf /dkvtest/kvcache_v1 /dkvtest/kvcache /dkvtest/ssd_cache; rm -f /dkvtest/mock_etcd.sqlite /dkvtest/service.log", timeout=120)
        _start_server(
            container,
            service_log,
            max_model_len=args.max_model_len,
            max_batched_tokens=args.max_batched_tokens,
            gpu_util=args.gpu_util,
            append_offset_read_workers=args.dkv_append_offset_read_workers,
        )
        _wait_ready(container, args.ready_timeout_s)
        for prompt in prompts:
            rows["cold"].append(_stream_request(container, prompt, max_tokens=args.max_tokens, timeout_s=args.request_timeout_s))
        for prompt in prompts:
            rows["same"].append(_stream_request(container, prompt, max_tokens=args.max_tokens, timeout_s=args.request_timeout_s))
        _stop_server(container)
        _start_server(
            container,
            service_log,
            max_model_len=args.max_model_len,
            max_batched_tokens=args.max_batched_tokens,
            gpu_util=args.gpu_util,
            append_offset_read_workers=args.dkv_append_offset_read_workers,
        )
        _wait_ready(container, args.ready_timeout_s)
        for prompt in prompts:
            rows["restart"].append(_stream_request(container, prompt, max_tokens=args.max_tokens, timeout_s=args.request_timeout_s))
        _stop_server(container)
        _exec(container, "cp /dkvtest/service.log /dkvtest/service.log.copy || true", timeout=60, check=False)
    finally:
        logs = _run(["docker", "logs", container], check=False, timeout=120)
        (out_dir / "container.log").write_text(logs.stdout + logs.stderr, encoding="utf-8", errors="ignore")
        _run(["docker", "rm", "-f", container], check=False, timeout=60)

    if (out_dir / "service.log.copy").exists() and not host_service_log.exists():
        shutil.copy2(out_dir / "service.log.copy", host_service_log)
    summary = {
        "label": label,
        "repo": str(repo),
        "preload_raw": preload_raw,
        "offset_batch_read": offset_batch_read,
        "async_load_workers": args.dkv_async_load_workers,
        "async_stage_workers": args.dkv_async_stage_workers,
        "phases": {phase: _summarize_phase(items) for phase, items in rows.items()},
        "requests": rows,
        "log_metrics": _parse_log(str(host_service_log)) if host_service_log.exists() else {},
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-repo", default="E:/tiexin/workspace/distributed-kv-manager")
    parser.add_argument("--opt-repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--model-root", default="E:/tiexin/workspace/ckpt")
    parser.add_argument("--out-dir", default="E:/tiexin/server/local_dkv_append_compare_0529")
    parser.add_argument("--num-prefixes", type=int, default=2)
    parser.add_argument("--prompt-repeat", type=int, default=90)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-batched-tokens", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--gpu-util", type=float, default=0.65)
    parser.add_argument("--ready-timeout-s", type=int, default=420)
    parser.add_argument("--request-timeout-s", type=int, default=240)
    parser.add_argument("--variants", default="base,opt")
    parser.add_argument("--dkv-async-load-workers", type=int, default=2)
    parser.add_argument("--dkv-async-stage-workers", type=int, default=None)
    parser.add_argument("--dkv-append-offset-read-workers", type=int, default=8)
    args = parser.parse_args()
    if args.dkv_async_stage_workers is None:
        args.dkv_async_stage_workers = args.dkv_async_load_workers

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    results = []
    if "base" in variants:
        results.append(run_variant(args, "base", Path(args.base_repo), preload_raw=False))
    if "base_preload" in variants:
        results.append(run_variant(args, "base_preload", Path(args.base_repo), preload_raw=True))
    if "opt_nopreload" in variants:
        results.append(run_variant(args, "opt_nopreload", Path(args.opt_repo), preload_raw=False))
    if "opt" in variants:
        results.append(run_variant(args, "opt", Path(args.opt_repo), preload_raw=True))
    if "opt_batch" in variants:
        results.append(
            run_variant(
                args,
                "opt_batch",
                Path(args.opt_repo),
                preload_raw=True,
                offset_batch_read=True,
            )
        )

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Local DKV Append Comparison",
        "",
        "| variant | phase | mean TTFT(s) | mean TPOT(s) | mean total(s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        for phase, metrics in result["phases"].items():
            lines.append(
                f"| {result['label']} | {phase} | {metrics['mean_ttft_s']} | {metrics['mean_tpot_s']} | {metrics['mean_total_s']} |"
            )
    lines.extend(["", "## Log Metrics", ""])
    for result in results:
        lines.append(f"- {result['label']}: `{json.dumps(result['log_metrics'], ensure_ascii=False)}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_dir / "summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
