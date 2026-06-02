#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


IMAGE = "vllm/vllm-openai:v0.21.0-cu129"
PORT = 8106


CLIENT_SCRIPT = r'''#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


SYSTEM_PROMPT = "You are a deterministic benchmark assistant."


@dataclass
class Result:
    phase: str
    prefix_index: int
    prompt_tokens: int
    expected: str
    output: str
    output_tokens: int
    ttft_s: float
    total_s: float
    tpot_s: float | None
    ok: bool
    contains_expected: bool
    garbled: bool
    repeated: bool
    error: str = ""


def wait_ready(health_url: str, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_error = str(exc)
        time.sleep(1)
    raise RuntimeError(f"server did not become ready: {last_error}")


def stream_chat(api_url: str, model: str, messages: list[dict[str, str]], max_tokens: int, timeout_s: int):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(api_url, data=data, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    ttft_s = None
    pieces: list[str] = []
    completion_tokens = None
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if not body:
                continue
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                if text:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - start
                    pieces.append(text)
    total_s = time.perf_counter() - start
    if ttft_s is None:
        ttft_s = total_s
    return "".join(pieces), completion_tokens, ttft_s, total_s


def build_prefix_text(tokenizer: Any, prefix_index: int, target_tokens: int) -> tuple[str, int]:
    block = (
        f"\n[Corpus {prefix_index:03d} | Section {{section:06d}}]\n"
        f"This is dual-instance prefix {prefix_index:03d}. "
        "The content is intentionally stable inside this prefix and distinct "
        "across prefixes so cross-instance KV reuse can be measured. "
        "Keywords: distributed-kv, radix-cache, external-storage, restart-warm, "
        "multi-instance, shared-prefix, storage-tier, LMCache, native-vLLM. "
        "Facts: alpha beta gamma delta epsilon zeta eta theta iota kappa. "
        "Summary: this repeated passage creates a deterministic long prompt "
        "while retaining a unique prefix identity.\n"
    )
    block_tokens = len(tokenizer.encode(block.format(section=0), add_special_tokens=False))
    repeats = max(1, (target_tokens + block_tokens - 1) // block_tokens)
    text = "".join(block.format(section=i) for i in range(repeats))
    return text, len(tokenizer.encode(text, add_special_tokens=False))


def chat_prompt_tokens(tokenizer: Any, user_content: str) -> int:
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    return len(tokenizer.encode(rendered, add_special_tokens=False))


def make_suffix(phase: str, prefix_index: int, generation_words: int) -> tuple[str, str]:
    marker = f"OK_{phase.upper().replace('-', '_')}_{prefix_index:04d}"
    suffix = (
        "\n\n[Benchmark question]\n"
        f"First output exactly this marker: {marker}\n"
        f"Then output the word latency exactly {generation_words} times, separated by spaces. "
        "Do not add explanations."
    )
    return marker, suffix


def is_garbled(text: str) -> bool:
    if "\ufffd" in text:
        return True
    if not text:
        return False
    printable = sum(1 for ch in text if ch.isprintable() or ch.isspace())
    return printable / max(len(text), 1) < 0.95


def is_repeated(text: str) -> bool:
    words = text.strip().split()
    return len(words) >= 24 and len(set(words[-24:])) <= 3


def summarize(results: list[Result]) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    return {
        "requests": len(results),
        "ok": len(ok),
        "mean_ttft_s": statistics.mean([r.ttft_s for r in ok]) if ok else None,
        "mean_tpot_s": statistics.mean([r.tpot_s for r in ok if r.tpot_s is not None]) if ok else None,
        "mean_total_s": statistics.mean([r.total_s for r in ok]) if ok else None,
        "contains_expected_rate": statistics.mean([1.0 if r.contains_expected else 0.0 for r in ok]) if ok else None,
        "garbled_rate": statistics.mean([1.0 if r.garbled else 0.0 for r in ok]) if ok else None,
        "repeated_rate": statistics.mean([1.0 if r.repeated else 0.0 for r in ok]) if ok else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--health-url", required=True)
    parser.add_argument("--target-prefix-tokens", type=int, required=True)
    parser.add_argument("--num-prefixes", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--generation-words", type=int, default=48)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--ready-timeout-s", type=int, default=900)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args()

    wait_ready(args.health_url, args.ready_timeout_s)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    prefixes = [
        build_prefix_text(tokenizer, idx, args.target_prefix_tokens)[0]
        for idx in range(args.num_prefixes)
    ]
    results: list[Result] = []
    for idx, prefix in enumerate(prefixes):
        expected, suffix = make_suffix(args.phase, idx, args.generation_words)
        content = prefix + suffix
        prompt_tokens = chat_prompt_tokens(tokenizer, content)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        try:
            output, output_tokens, ttft_s, total_s = stream_chat(
                args.api_url, args.model, messages, args.max_tokens, args.timeout_s
            )
            if output_tokens is None:
                output_tokens = len(tokenizer.encode(output, add_special_tokens=False))
            tpot_s = max(0.0, total_s - ttft_s) / max(output_tokens - 1, 1)
            contains_expected = expected in output
            result = Result(
                phase=args.phase,
                prefix_index=idx,
                prompt_tokens=prompt_tokens,
                expected=expected,
                output=output,
                output_tokens=int(output_tokens),
                ttft_s=ttft_s,
                total_s=total_s,
                tpot_s=tpot_s,
                ok=True,
                contains_expected=contains_expected,
                garbled=is_garbled(output),
                repeated=False if contains_expected else is_repeated(output),
            )
        except Exception as exc:
            result = Result(
                phase=args.phase,
                prefix_index=idx,
                prompt_tokens=prompt_tokens,
                expected=expected,
                output="",
                output_tokens=0,
                ttft_s=0.0,
                total_s=0.0,
                tpot_s=None,
                ok=False,
                contains_expected=False,
                garbled=False,
                repeated=False,
                error=str(exc),
            )
        results.append(result)
        print(json.dumps(asdict(result), ensure_ascii=False), flush=True)

    summary = {
        "phase": args.phase,
        "target_prefix_tokens": args.target_prefix_tokens,
        "num_prefixes": args.num_prefixes,
        "summary": summarize(results),
        "results": [asdict(r) for r in results],
    }
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if all(r.ok for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
'''


def run(cmd: list[str] | str, *, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    if isinstance(cmd, str):
        cmd = ["bash", "-lc", cmd]
    return subprocess.run(cmd, text=True, capture_output=True, check=check, timeout=timeout)


def shquote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)


def wait_ready(port: int, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    last = ""
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(1)
    raise RuntimeError(f"server on port {port} did not become ready: {last}")


def du_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
        except OSError:
            pass
    return total


def mean(values: list[float]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return statistics.mean(vals) if vals else None


def write_common_configs(args: argparse.Namespace) -> None:
    root = Path(args.run_root)
    work = Path(args.work_root)
    cfg = root / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "lmcache_cpu.yaml").write_text(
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
    (cfg / "lmcache_disk.yaml").write_text(
        "chunk_size: 256\n"
        "local_cpu: true\n"
        f"max_local_cpu_size: {args.lmcache_cpu_gb}\n"
        f"local_disk: \"{work / 'lmcache_disk'}\"\n"
        f"max_local_disk_size: {args.lmcache_disk_gb}\n"
        "remote_url: null\n"
        "remote_serde: naive\n"
        "save_unfull_chunk: true\n",
        encoding="utf-8",
    )
    write(root / "scripts" / "bench_dual_phase.py", CLIENT_SCRIPT, executable=True)


def dkv_config(args: argparse.Namespace, instance: str) -> dict[str, Any]:
    work = Path(args.work_root)
    return {
        "kv_transfer_config": {
            "use_v1": True,
            "storage_type": "v1_layered",
            "storage_dir": str(work / "dkv" / "namespace"),
            "etcd_endpoints": ["127.0.0.1:2379"],
            "enable_ssd_caching": False,
            "ssd_cache_dir": str(work / "dkv" / f"ssd_cache_{instance}"),
            "enable_prefetch": False,
            "cache_mode": "none",
            "mem_cache_capacity_gb": args.dkv_mem_cache_gb,
            "kv_expire_time": 86400,
            "cleanup_interval": 3600,
            "local_dir": str(work / "dkv" / f"local_{instance}"),
            "dkv_storage_path": str(work / "dkv" / "namespace"),
            "remote_dir": str(work / "dkv" / "remote"),
            "remote_backend_type": "local",
            "store_after_prefill": True,
            "layer_split_front": 0,
            "layer_stage_remote_to_local": False,
            "extra_config": {"min_store_tokens": 1},
            "v1_load_warmup_layers": 28,
            "v1_async_load_workers": 2,
            "v1_async_stage_workers": 2,
            "v1_async_save_workers": 2,
            "v1_save_flush_shards": 2,
            "v1_save_flush_workers": 2,
            "v1_async_store_publish": True,
            "radix_enable": True,
            "radix_chunk_strategy": "fixed",
            "radix_chunk_tokens": 256,
            "radix_chunk_min_tokens": 256,
            "radix_chunk_max_tokens": 256,
            "radix_store_intermediate": True,
            "radix_store_every_n_chunks": args.dkv_store_every_n_chunks,
            "radix_append_storage": True,
            "radix_append_layout": "per_layer",
            "radix_append_async": True,
            "radix_append_flush": False,
            "radix_buffered_writes": True,
            "radix_serialize_format": "raw",
            "radix_offset_meta": True,
            "radix_request_batch_io": True,
            "v1_offset_batch_read": False,
            "v1_pinned_cpu_save": True,
            "v1_cross_layer_preload_raw": False,
        },
        "rank": 0,
        "local_rank": 0,
    }


def write_dkv_instance_configs(args: argparse.Namespace) -> None:
    root = Path(args.run_root)
    for instance in ("a", "b"):
        path = root / "configs" / f"dkv_{instance}.json"
        path.write_text(json.dumps(dkv_config(args, instance), ensure_ascii=False, indent=2), encoding="utf-8")


def case_env(args: argparse.Namespace, case: str, instance: str) -> tuple[str, str]:
    root = Path(args.run_root)
    work = Path(args.work_root)
    runtime = root / "runtime" / f"{case}_{instance}"
    short_case = {
        "native": "n",
        "lmcache_cpu": "c",
        "lmcache_disk": "d",
        "dkv": "k",
    }.get(case, case[:1])
    tmp = Path(f"/mnt/data/tiexin/t/di_{short_case}{instance}")
    env = [
        "export PYTHONPATH=/mnt/data/tiexin/vllm021_runtime_patch:/workspace/repo:${PYTHONPATH:-}",
        f"export HOME={runtime}/home",
        f"export HF_HOME={runtime}/hf",
        f"export XDG_CACHE_HOME={runtime}/xdg",
        f"export TRITON_CACHE_DIR={runtime}/triton",
        f"export TMPDIR={tmp}",
        "export VLLM_NO_USAGE_STATS=1",
        "export VLLM_LOGGING_LEVEL=INFO",
        "export PYTHONHASHSEED=0",
        "export DKV_AUTO_INJECT=0",
        'mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TMPDIR"',
        "cd /workspace/repo",
    ]
    kv_arg = ""
    if case == "lmcache_cpu":
        env.extend([
            f"export LMCACHE_CONFIG_FILE={root}/configs/lmcache_cpu.yaml",
            "export LMCACHE_TRACK_USAGE=true",
        ])
        kv_arg = "--kv-transfer-config '{\"kv_connector\":\"LMCacheConnectorV1\",\"kv_role\":\"kv_both\"}'"
    elif case == "lmcache_disk":
        env.extend([
            f"export LMCACHE_CONFIG_FILE={root}/configs/lmcache_disk.yaml",
            "export LMCACHE_TRACK_USAGE=true",
        ])
        kv_arg = "--kv-transfer-config '{\"kv_connector\":\"LMCacheConnectorV1\",\"kv_role\":\"kv_both\"}'"
    elif case == "dkv":
        cfg = root / "configs" / f"dkv_{instance}.json"
        payload = {
            "kv_connector": "DKVEngineConnectorV1",
            "kv_connector_module_path": "distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"config_path": str(cfg)},
        }
        env.extend([
            f"export MOCK_ETCD_DB={work}/dkv/mock_etcd.sqlite",
            "export DKV_TTFT_TRACE=1",
            "export DKV_REMOTE_WRITE_METRICS=1",
            "export DKV_V1_METADATA_BATCH_PROBE=1",
            "export DKV_V1_CROSS_LAYER_BATCH_LOAD=1",
        ])
        kv_arg = "--kv-transfer-config " + shquote(json.dumps(payload, separators=(",", ":")))
    elif case != "native":
        raise ValueError(case)
    return "\n".join(env), kv_arg


def start_server(args: argparse.Namespace, case: str, instance: str, port: int, gpu_util: float | None = None) -> str:
    root = Path(args.run_root)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    name = f"codex-dual-{case}-{instance}-{int(time.time())}"
    env, kv_arg = case_env(args, case, instance)
    service_log = logs / f"{case}_{instance}_service.log"
    util = args.gpu_util if gpu_util is None else gpu_util
    cmd = f"""
set -euo pipefail
{env}
exec python3 -u -m vllm.entrypoints.openai.api_server \\
  --model {args.model_dir} \\
  --served-model-name {args.model_name} \\
  --host 0.0.0.0 \\
  --port {port} \\
  --max-model-len {args.max_model_len} \\
  --gpu-memory-utilization {util} \\
  --max-num-batched-tokens {args.max_batched_tokens} \\
  --max-num-seqs 1 \\
  --no-enable-prefix-caching \\
  {kv_arg} \\
  --generation-config vllm \\
  --no-enable-log-requests \\
  >> {service_log} 2>&1
"""
    docker_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--gpus",
        "all",
        "--ipc=host",
        "--network=host",
        "--entrypoint",
        "bash",
        "-v",
        "/mnt/data/tiexin:/mnt/data/tiexin",
        "-v",
        f"{args.repo_copy}:/workspace/repo",
        args.image,
        "-lc",
        cmd,
    ]
    result = run(docker_cmd, check=True)
    container_id = result.stdout.strip()
    deadline = time.time() + args.ready_timeout_s
    last_error = ""
    while time.time() < deadline:
        status = run(["docker", "inspect", "-f", "{{.State.Running}}", name], check=False)
        if status.stdout.strip() == "false":
            logs_tail = run(["docker", "logs", "--tail", "200", name], check=False).stdout
            (logs / f"{case}_{instance}_docker_tail.log").write_text(
                logs_tail, encoding="utf-8", errors="ignore"
            )
            stop_container(name)
            raise RuntimeError(f"server exited before ready: {case}/{instance}")
        try:
            wait_ready(port, 2)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(1)
    else:
        logs_tail = run(["docker", "logs", "--tail", "200", name], check=False).stdout
        (logs / f"{case}_{instance}_docker_tail.log").write_text(
            logs_tail, encoding="utf-8", errors="ignore"
        )
        stop_container(name)
        raise RuntimeError(f"server did not become ready: {case}/{instance}: {last_error}")
    print(f"started {name} {container_id[:12]} port={port}", flush=True)
    return name


def stop_container(name: str) -> None:
    run(["docker", "rm", "-f", name], check=False)


def wait_cache_ready(args: argparse.Namespace, case: str, instance: str) -> dict[str, Any]:
    if case != "dkv":
        return {"waited_s": 0.0, "ready": True}
    root = Path(args.run_root)
    service_log = root / "logs" / f"{case}_{instance}_service.log"
    deadline = time.time() + float(args.cache_ready_timeout_s)
    start = time.perf_counter()
    last_size = 0
    while time.time() < deadline:
        try:
            text = service_log.read_text(encoding="utf-8", errors="ignore")
            last_size = len(text)
            if "event=async_store_ready" in text:
                return {
                    "waited_s": time.perf_counter() - start,
                    "ready": True,
                    "log_bytes": last_size,
                }
        except Exception:
            pass
        time.sleep(0.5)
    return {
        "waited_s": time.perf_counter() - start,
        "ready": False,
        "log_bytes": last_size,
    }


def run_client(args: argparse.Namespace, phase: str, case: str, instance: str, port: int) -> Path:
    root = Path(args.run_root)
    out = root / "results" / case / f"{phase}.json"
    log = root / "logs" / f"{case}_{phase}_client.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        out.parent.chmod(0o777)
    except Exception:
        pass
    cmd = (
        "set -euo pipefail\n"
        "export PYTHONDONTWRITEBYTECODE=1\n"
        f"python3 -B {root}/scripts/bench_dual_phase.py "
        f"--phase {phase} "
        f"--model {args.model_name} "
        f"--model-dir {args.model_dir} "
        f"--api-url http://127.0.0.1:{port}/v1/chat/completions "
        f"--health-url http://127.0.0.1:{port}/health "
        f"--target-prefix-tokens {args.target_prefix_tokens} "
        f"--num-prefixes {args.num_prefixes} "
        f"--max-tokens {args.max_tokens} "
        f"--generation-words {args.generation_words} "
        f"--timeout-s {args.timeout_s} "
        f"--ready-timeout-s {args.ready_timeout_s} "
        f"--result-json {out}\n"
    )
    docker_cmd = [
        "docker",
        "run",
        "--rm",
        "--network=host",
        "--ipc=host",
        "--entrypoint",
        "bash",
        "-v",
        "/mnt/data/tiexin:/mnt/data/tiexin",
        "-v",
        f"{args.repo_copy}:/workspace/repo",
        args.image,
        "-lc",
        cmd,
    ]
    result = run(docker_cmd, check=False, timeout=args.timeout_s * max(args.num_prefixes, 1) + 600)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8", errors="ignore")
    if result.returncode != 0:
        raise RuntimeError(f"client failed case={case} phase={phase} rc={result.returncode}, see {log}")
    return out


def clean_case(args: argparse.Namespace, case: str) -> None:
    work = Path(args.work_root)
    if case == "dkv":
        shutil.rmtree(work / "dkv", ignore_errors=True)
        (work / "dkv").mkdir(parents=True, exist_ok=True)
    elif case == "lmcache_disk":
        shutil.rmtree(work / "lmcache_disk", ignore_errors=True)
        (work / "lmcache_disk").mkdir(parents=True, exist_ok=True)
    elif case == "lmcache_cpu":
        shutil.rmtree(work / "lmcache_cpu", ignore_errors=True)
        (work / "lmcache_cpu").mkdir(parents=True, exist_ok=True)


def parse_rates(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    prefix = [float(x) for x in re.findall(r"Prefix cache hit rate: ([0-9.]+)%", text)]
    external = [float(x) for x in re.findall(r"External prefix cache hit rate: ([0-9.]+)%", text)]
    retrieved = [tuple(map(int, m)) for m in re.findall(r"retrieved\s+(\d+)/(\d+)\s+tokens", text)]
    stored = [int(x) for x in re.findall(r"stored\s+(\d+)/\d+\s+tokens", text)]
    dkv_radix_hits = [
        tuple(map(int, m))
        for m in re.findall(
            r"event=get_num_new_matched_tokens.*?result=hit.*?chunks=(\d+).*?matched=(\d+)",
            text,
        )
    ]
    return {
        "prefix_cache_hit_rates_pct": prefix,
        "external_prefix_cache_hit_rates_pct": external,
        "mean_prefix_cache_hit_pct": mean(prefix),
        "mean_external_prefix_cache_hit_pct": mean(external),
        "lmcache_retrieved_tokens": sum(x for x, _ in retrieved),
        "lmcache_retrieve_total_tokens": sum(y for _, y in retrieved),
        "lmcache_stored_tokens": sum(stored),
        "dkv_radix_hit_requests": len(dkv_radix_hits),
        "dkv_radix_matched_tokens": sum(matched for _, matched in dkv_radix_hits),
        "mean_dkv_radix_matched_tokens": mean([matched for _, matched in dkv_radix_hits]),
    }


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.run_root)
    work = Path(args.work_root)
    summary: dict[str, Any] = {
        "run_root": str(root),
        "work_root": str(work),
        "model_dir": args.model_dir,
        "target_prefix_tokens": args.target_prefix_tokens,
        "num_prefixes": args.num_prefixes,
        "cases": {},
        "storage_bytes": {
            "dkv": du_bytes(work / "dkv"),
            "lmcache_disk": du_bytes(work / "lmcache_disk"),
        },
    }
    for case_dir in sorted((root / "results").glob("*")):
        if not case_dir.is_dir():
            continue
        case = case_dir.name
        phases = {}
        cache_ready = None
        for phase_json in sorted(case_dir.glob("*.json")):
            data = json.loads(phase_json.read_text(encoding="utf-8"))
            if phase_json.name.endswith("-cache-ready.json"):
                cache_ready = data
                continue
            phases[data.get("phase", phase_json.stem)] = data.get("summary", {})
        logs = {
            "a": parse_rates(root / "logs" / f"{case}_a_service.log"),
            "b": parse_rates(root / "logs" / f"{case}_b_service.log"),
        }
        summary["cases"][case] = {"phases": phases, "logs": logs, "cache_ready": cache_ready}

    root.joinpath("summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Dual-Instance Shared KV Benchmark",
        "",
        f"- Model: `{args.model_dir}`",
        f"- Prefixes: `{args.num_prefixes} x ~{args.target_prefix_tokens}` tokens",
        f"- vLLM image: `{args.image}`",
        f"- Run root: `{root}`",
        f"- Work root: `{work}`",
        "",
        "| case | phase | mean TTFT s | mean TPOT s | mean total s | ok | expected rate |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for case, cdata in summary["cases"].items():
        for phase, pdata in cdata["phases"].items():
            lines.append(
                f"| {case} | {phase} | {pdata.get('mean_ttft_s')} | {pdata.get('mean_tpot_s')} | "
                f"{pdata.get('mean_total_s')} | {pdata.get('ok')} | {pdata.get('contains_expected_rate')} |"
            )
    lines.extend(
        [
            "",
            "## Cache Readiness",
            "",
            "| case | ready | waited s | log bytes |",
            "|---|---:|---:|---:|",
        ]
    )
    for case, cdata in summary["cases"].items():
        ready = cdata.get("cache_ready") or {}
        lines.append(
            f"| {case} | {ready.get('ready')} | {ready.get('waited_s')} | {ready.get('log_bytes')} |"
        )
    lines.extend(
        [
            "",
            "## Cache Hit Logs",
            "",
            "| case | instance | mean internal prefix hit % | mean external prefix hit % | DKV radix hits | mean DKV matched tokens | LMCache retrieved tokens | LMCache total tokens |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case, cdata in summary["cases"].items():
        for inst, rates in cdata["logs"].items():
            lines.append(
                f"| {case} | {inst} | {rates.get('mean_prefix_cache_hit_pct')} | "
                f"{rates.get('mean_external_prefix_cache_hit_pct')} | "
                f"{rates.get('dkv_radix_hit_requests')} | {rates.get('mean_dkv_radix_matched_tokens')} | "
                f"{rates.get('lmcache_retrieved_tokens')} | {rates.get('lmcache_retrieve_total_tokens')} |"
            )
    lines.extend(
        [
            "",
            "## Storage",
            "",
            f"- DKV backend bytes: `{summary['storage_bytes']['dkv']}`",
            f"- LMCache disk bytes: `{summary['storage_bytes']['lmcache_disk']}`",
        ]
    )
    root.joinpath("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_case(args: argparse.Namespace, case: str) -> None:
    print(f"=== case {case} ===", flush=True)
    clean_case(args, case)
    if case == "dkv":
        write_dkv_instance_configs(args)
    a_name = start_server(args, case, "a", PORT)
    try:
        run_client(args, "materialize-a", case, "a", PORT)
        ready = wait_cache_ready(args, case, "a")
        ready_path = Path(args.run_root) / "results" / case / "materialize-a-cache-ready.json"
        ready_path.parent.mkdir(parents=True, exist_ok=True)
        ready_path.write_text(json.dumps(ready, ensure_ascii=False, indent=2), encoding="utf-8")
        if case == "dkv" and not ready.get("ready"):
            raise RuntimeError(f"DKV cache did not become READY after materialize-a: {ready}")
    finally:
        stop_container(a_name)
    b_name = start_server(args, case, "b", PORT)
    try:
        run_client(args, "cross-instance-b", case, "b", PORT)
    finally:
        stop_container(b_name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dual-instance shared KV benchmark.")
    parser.add_argument("--run-root", default=f"/mnt/data/tiexin/dual_instance_runs/run_{time.strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--work-root", default="")
    parser.add_argument("--repo-copy", default="/home/ms-admin/workspace/tiexin/distributed-kv-manager-radix-codex-20260525_0248")
    parser.add_argument("--model-dir", default="/mnt/data/tiexin/models/Qwen2.5-7B-Instruct-128K-yarn")
    parser.add_argument("--model-name", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--cases", default="native,lmcache_cpu,lmcache_disk,dkv")
    parser.add_argument("--target-prefix-tokens", type=int, default=64000)
    parser.add_argument("--num-prefixes", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=81920)
    parser.add_argument("--max-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-util", type=float, default=0.70)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--generation-words", type=int, default=48)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--ready-timeout-s", type=int, default=900)
    parser.add_argument("--cache-ready-timeout-s", type=int, default=300)
    parser.add_argument("--lmcache-cpu-gb", type=float, default=8.0)
    parser.add_argument("--lmcache-disk-gb", type=float, default=80.0)
    parser.add_argument("--dkv-mem-cache-gb", type=int, default=8)
    parser.add_argument("--dkv-store-every-n-chunks", type=int, default=8)
    args = parser.parse_args()

    args.run_root = str(Path(args.run_root))
    if not args.work_root:
        args.work_root = str(Path(args.run_root) / "work")
    root = Path(args.run_root)
    root.mkdir(parents=True, exist_ok=True)
    Path(args.work_root).mkdir(parents=True, exist_ok=True)
    write_common_configs(args)
    (root / "command.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    active: list[str] = []
    try:
        for case in [c.strip() for c in args.cases.split(",") if c.strip()]:
            run_case(args, case)
        summary = summarize(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    finally:
        for name in active:
            stop_container(name)
        run("docker ps -a --format '{{.Names}}' | grep '^codex-dual-' | xargs -r docker rm -f", check=False)


if __name__ == "__main__":
    sys.exit(main())
