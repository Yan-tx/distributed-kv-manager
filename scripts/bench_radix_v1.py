#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass


DEFAULT_CONTAINER = "kvwarm"
DEFAULT_REPO_PATH = "/workspace/distributed_kv_manager"
DEFAULT_HEALTH_URL = "http://127.0.0.1:8100/health"
DEFAULT_COMPLETIONS_URL = "http://127.0.0.1:8100/v1/completions"
DEFAULT_MODEL = "/tmp/ckpt/Qwen3-0.6B"


@dataclass
class BenchResult:
    rep: int
    store_s: float
    load_s: float


def _run(cmd: list[str], timeout: int = 1200, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def _docker_exec(
    container: str,
    command: str,
    *,
    detach: bool = False,
    timeout: int = 1200,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    args = ["docker", "exec"]
    if detach:
        args.append("-d")
    args.extend([container, "bash", "-lc", command])
    return _run(args, timeout=timeout, check=check)


def _shell_exports(env_items: list[str]) -> str:
    exports: list[str] = []
    for item in env_items:
        if "=" not in item:
            raise ValueError(f"invalid env item: {item!r}")
        key, value = item.split("=", 1)
        exports.append(f"export {key}={shlex.quote(value)}")
    return "; ".join(exports)


def _wait_ready(container: str, health_url: str, timeout_s: int) -> None:
    code = (
        "import sys,time,urllib.request;"
        f"url={health_url!r};"
        f"deadline=time.time()+{int(timeout_s)};"
        "\nwhile time.time() < deadline:\n"
        "  try:\n"
        "    with urllib.request.urlopen(url, timeout=2) as r:\n"
        "      r.read()\n"
        "      if r.status == 200:\n"
        "        sys.exit(0)\n"
        "  except Exception:\n"
        "    pass\n"
        "  time.sleep(1)\n"
        "sys.exit(1)\n"
    )
    proc = _run(["docker", "exec", container, "python", "-c", code], timeout=timeout_s + 30, check=False)
    if proc.returncode != 0:
        log = _docker_exec(container, "tail -n 120 /tmp/vllm_bench.log", timeout=60, check=False)
        raise RuntimeError(
            "server did not become ready\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}\n"
            f"log:\n{log.stdout}\n{log.stderr}"
        )


def _measure_completion(
    container: str,
    completions_url: str,
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int,
) -> float:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
    )
    code = (
        "import json,time,urllib.request\n"
        f"payload=json.loads({payload!r})\n"
        "data=json.dumps(payload).encode()\n"
        f"url={completions_url!r}\n"
        "req=urllib.request.Request(url, data=data, headers={'Content-Type':'application/json'})\n"
        "t0=time.perf_counter()\n"
        f"with urllib.request.urlopen(req, timeout={int(timeout_s)}) as resp:\n"
        "    resp.read()\n"
        "print(f'{time.perf_counter()-t0:.4f}')\n"
    )
    proc = _run(["docker", "exec", container, "python", "-c", code], timeout=timeout_s + 30, check=False)
    if proc.returncode != 0:
        log = _docker_exec(container, "tail -n 120 /tmp/vllm_bench.log", timeout=60, check=False)
        raise RuntimeError(
            "completion request failed\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}\n"
            f"log:\n{log.stdout}\n{log.stderr}"
        )
    return float(proc.stdout.strip())


def _start_server(container: str, repo_path: str, env_items: list[str]) -> None:
    _docker_exec(container, "pkill -f 'vllm.entrypoints.openai.api_server' || true", timeout=60, check=False)
    base_env = [
        "USE_VLLM_V1=1",
        "VLLM_USE_V1=1",
        "KV_CLEAN_BEFORE_START=0",
        "VLLM_LOG_LEVEL=WARNING",
    ]
    exports = _shell_exports(base_env + env_items)
    command = (
        f"cd {shlex.quote(repo_path)}; "
        "rm -f /tmp/vllm_bench.log; "
        f"{exports}; "
        "bash scripts/start_vllm_v1.sh >/tmp/vllm_bench.log 2>&1"
    )
    _docker_exec(container, command, detach=True, timeout=60)


def _stop_server(container: str) -> None:
    _docker_exec(container, "pkill -f 'vllm.entrypoints.openai.api_server' || true", timeout=60, check=False)


def _clear_state(container: str) -> None:
    _docker_exec(
        container,
        "rm -rf /kvcache_v1/* /kvcache/v1/* || true; rm -f /tmp/mock_etcd.sqlite /tmp/vllm_bench.log",
        timeout=120,
        check=False,
    )


def _bench_once(
    container: str,
    repo_path: str,
    env_items: list[str],
    prompt: str,
    *,
    model: str,
    max_tokens: int,
    health_url: str,
    completions_url: str,
    ready_timeout_s: int,
    request_timeout_s: int,
) -> tuple[float, float]:
    _clear_state(container)
    _start_server(container, repo_path, env_items)
    _wait_ready(container, health_url, ready_timeout_s)
    store_s = _measure_completion(
        container,
        completions_url,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        timeout_s=request_timeout_s,
    )
    _stop_server(container)

    _start_server(container, repo_path, env_items)
    _wait_ready(container, health_url, ready_timeout_s)
    load_s = _measure_completion(
        container,
        completions_url,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        timeout_s=request_timeout_s,
    )
    _stop_server(container)
    return store_s, load_s


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark radix v1 store/load latency in the docker test container.")
    parser.add_argument("--container", default=DEFAULT_CONTAINER)
    parser.add_argument("--repo-path", default=DEFAULT_REPO_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-repeat", type=int, default=420)
    parser.add_argument("--prompt-piece", default="hello ")
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--health-url", default=DEFAULT_HEALTH_URL)
    parser.add_argument("--completions-url", default=DEFAULT_COMPLETIONS_URL)
    parser.add_argument("--ready-timeout-s", type=int, default=240)
    parser.add_argument("--request-timeout-s", type=int, default=180)
    parser.add_argument("--label", default="radix")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="Extra environment variable for server startup, e.g. --env DKV_FOO=1",
    )
    args = parser.parse_args()

    prompt = args.prompt_piece * args.prompt_repeat
    results: list[BenchResult] = []

    for rep in range(1, args.reps + 1):
        store_s, load_s = _bench_once(
            args.container,
            args.repo_path,
            args.env,
            prompt,
            model=args.model,
            max_tokens=args.max_tokens,
            health_url=args.health_url,
            completions_url=args.completions_url,
            ready_timeout_s=args.ready_timeout_s,
            request_timeout_s=args.request_timeout_s,
        )
        result = BenchResult(rep=rep, store_s=store_s, load_s=load_s)
        results.append(result)
        print(
            json.dumps(
                {
                    "label": args.label,
                    "rep": rep,
                    "store_s": store_s,
                    "load_s": load_s,
                    "combined_s": store_s + load_s,
                },
                ensure_ascii=False,
            )
        )
        sys.stdout.flush()

    store_avg = statistics.mean(r.store_s for r in results)
    load_avg = statistics.mean(r.load_s for r in results)
    summary = {
        "label": args.label,
        "reps": args.reps,
        "store_avg_s": round(store_avg, 4),
        "load_avg_s": round(load_avg, 4),
        "combined_avg_s": round(store_avg + load_avg, 4),
        "env": args.env,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
