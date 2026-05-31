#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


SYSTEM_PROMPT = "You are a deterministic benchmark assistant."


@dataclass
class RequestResult:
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
    error: str = ""


def run_shell(command: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-lc", command],
        text=True,
        capture_output=True,
        check=check,
    )


def start_shell_background(command: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        ["bash", "-lc", command],
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def wait_ready(health_url: str, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(1)
    raise RuntimeError(f"server did not become ready: {last_error}")


def stream_chat(
    chat_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout_s: int,
) -> tuple[float, float, str, int | None]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        chat_url,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    ttft_s: float | None = None
    pieces: list[str] = []
    completion_tokens: int | None = None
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
    return ttft_s, total_s, "".join(pieces), completion_tokens


def build_prefix_text(
    tokenizer: Any,
    prefix_index: int,
    target_tokens: int,
) -> tuple[str, int]:
    block = (
        f"\n[LRU Corpus {prefix_index:03d} | Section {{section:06d}}]\n"
        f"This is DKV LRU prefix {prefix_index:03d}. "
        "The repeated content is stable within one prefix and distinct across "
        "prefixes. It is designed to create a long shared prefix for DRAM LRU "
        "warm-up and eviction tests. Keywords: distributed-kv, radix, append, "
        "dram-cache, lru, restore, pressure, restart, external-prefix-cache. "
        "Facts: alpha beta gamma delta epsilon zeta eta theta iota kappa.\n"
    )
    block_tokens = len(
        tokenizer.encode(block.format(section=0), add_special_tokens=False)
    )
    repeats = max(1, (target_tokens + block_tokens - 1) // block_tokens)
    text = "".join(block.format(section=i) for i in range(repeats))
    token_count = len(tokenizer.encode(text, add_special_tokens=False))
    return text, token_count


def chat_prompt_tokens(tokenizer: Any, user_content: str) -> int:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return len(tokenizer.encode(rendered, add_special_tokens=False))


def make_suffix(
    phase: str,
    prefix_index: int,
    generation_words: int,
    suffix_mode: str,
) -> tuple[str, str]:
    marker_phase = "REPLAY" if suffix_mode == "exact" else phase.upper()
    marker = f"OK_{marker_phase}_{prefix_index:04d}".replace("-", "_")
    suffix = (
        "\n\n[Benchmark question]\n"
        f"First output exactly this marker: {marker}\n"
        f"Then output the word latency exactly {generation_words} times, "
        "separated by spaces. Do not add explanations."
    )
    return marker, suffix


def one_request(
    tokenizer: Any,
    phase: str,
    prefix_index: int,
    chat_url: str,
    model: str,
    prefix_text: str,
    max_tokens: int,
    generation_words: int,
    suffix_mode: str,
    timeout_s: int,
) -> RequestResult:
    expected, suffix = make_suffix(
        phase,
        prefix_index,
        generation_words,
        suffix_mode,
    )
    user_content = prefix_text + suffix
    prompt_tokens = chat_prompt_tokens(tokenizer, user_content)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    try:
        ttft_s, total_s, output, usage_output_tokens = stream_chat(
            chat_url=chat_url,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        output_tokens = usage_output_tokens
        if output_tokens is None:
            output_tokens = len(tokenizer.encode(output, add_special_tokens=False))
        tpot_s = None
        if output_tokens > 1:
            tpot_s = max(0.0, total_s - ttft_s) / (output_tokens - 1)
        contains_expected = expected in output
        return RequestResult(
            phase=phase,
            prefix_index=prefix_index,
            prompt_tokens=prompt_tokens,
            expected=expected,
            output=output,
            output_tokens=output_tokens,
            ttft_s=ttft_s,
            total_s=total_s,
            tpot_s=tpot_s,
            ok=True,
            contains_expected=contains_expected,
        )
    except Exception as exc:  # noqa: BLE001
        return RequestResult(
            phase=phase,
            prefix_index=prefix_index,
            prompt_tokens=prompt_tokens,
            expected=expected,
            output="",
            output_tokens=0,
            ttft_s=0.0,
            total_s=0.0,
            tpot_s=None,
            ok=False,
            contains_expected=False,
            error=str(exc),
        )


def summarize(results: list[RequestResult]) -> dict[str, Any]:
    ok_results = [r for r in results if r.ok]
    if not ok_results:
        return {
            "requests": len(results),
            "ok": 0,
            "mean_ttft_s": None,
            "p50_ttft_s": None,
            "mean_tpot_s": None,
            "mean_total_s": None,
            "expected_rate": 0.0,
        }
    ttfts = [r.ttft_s for r in ok_results]
    tpots = [r.tpot_s for r in ok_results if r.tpot_s is not None]
    return {
        "requests": len(results),
        "ok": len(ok_results),
        "mean_ttft_s": statistics.mean(ttfts),
        "p50_ttft_s": statistics.median(ttfts),
        "min_ttft_s": min(ttfts),
        "max_ttft_s": max(ttfts),
        "mean_tpot_s": statistics.mean(tpots) if tpots else None,
        "mean_total_s": statistics.mean(r.total_s for r in ok_results),
        "mean_output_tokens": statistics.mean(r.output_tokens for r in ok_results),
        "expected_rate": (
            sum(1 for r in ok_results if r.contains_expected) / len(ok_results)
        ),
    }


def run_phase(
    results: list[RequestResult],
    tokenizer: Any,
    phase: str,
    indices: list[int],
    prefixes: list[tuple[str, int]],
    args: argparse.Namespace,
) -> None:
    for prefix_index in indices:
        result = one_request(
            tokenizer=tokenizer,
            phase=phase,
            prefix_index=prefix_index,
            chat_url=args.chat_url,
            model=args.model,
            prefix_text=prefixes[prefix_index][0],
            max_tokens=args.max_tokens,
            generation_words=args.generation_words,
            suffix_mode=args.suffix_mode,
            timeout_s=args.timeout_s,
        )
        results.append(result)
        print(json.dumps(asdict(result), ensure_ascii=False), flush=True)
        if not result.ok:
            break


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DKV DRAM LRU warm-up and eviction sequence benchmark."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--health-url", default="http://127.0.0.1:8107/health")
    parser.add_argument(
        "--chat-url",
        default="http://127.0.0.1:8107/v1/chat/completions",
    )
    parser.add_argument("--target-prefix-tokens", type=int, default=48000)
    parser.add_argument("--active-prefixes", type=int, default=4)
    parser.add_argument("--pressure-prefixes", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--generation-words", type=int, default=12)
    parser.add_argument("--suffix-mode", choices=["exact", "phase"], default="exact")
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--ready-timeout-s", type=int, default=900)
    parser.add_argument("--clear-cmd", default="")
    parser.add_argument("--start-cmd", required=True)
    parser.add_argument("--stop-cmd", required=True)
    parser.add_argument("--result-json", type=Path, default=None)
    args = parser.parse_args()

    tokenizer_name = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    total_prefixes = args.active_prefixes + args.pressure_prefixes
    prefixes = [
        build_prefix_text(tokenizer, idx, args.target_prefix_tokens)
        for idx in range(total_prefixes)
    ]

    if args.clear_cmd:
        run_shell(args.clear_cmd, check=True)

    start_shell_background(args.start_cmd)
    wait_ready(args.health_url, args.ready_timeout_s)

    results: list[RequestResult] = []
    all_indices = list(range(total_prefixes))
    active = list(range(args.active_prefixes))
    pressure = list(range(args.active_prefixes, total_prefixes))

    run_phase(results, tokenizer, "build", all_indices, prefixes, args)
    if not all(r.ok for r in results):
        run_shell(args.stop_cmd, check=False)
    else:
        run_shell(args.stop_cmd, check=False)
        time.sleep(3)
        start_shell_background(args.start_cmd)
        wait_ready(args.health_url, args.ready_timeout_s)
        run_phase(results, tokenizer, "warm-up", active, prefixes, args)
        run_phase(results, tokenizer, "hot", active, prefixes, args)
        run_phase(results, tokenizer, "pressure", pressure, prefixes, args)
        run_phase(results, tokenizer, "after-evict", active, prefixes, args)
        run_phase(results, tokenizer, "re-hot", active, prefixes, args)
        run_shell(args.stop_cmd, check=False)

    phase_names = [
        "build",
        "warm-up",
        "hot",
        "pressure",
        "after-evict",
        "re-hot",
    ]
    summary = {
        "model": args.model,
        "tokenizer": tokenizer_name,
        "target_prefix_tokens": args.target_prefix_tokens,
        "active_prefixes": args.active_prefixes,
        "pressure_prefixes": args.pressure_prefixes,
        "suffix_mode": args.suffix_mode,
        "prefix_token_counts": [count for _, count in prefixes],
        "phases": {
            phase: summarize([r for r in results if r.phase == phase])
            for phase in phase_names
        },
        "results": [asdict(r) for r in results],
    }

    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if all(r.ok for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
