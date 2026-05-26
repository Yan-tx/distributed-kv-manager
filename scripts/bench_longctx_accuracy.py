#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from transformers import AutoTokenizer


@dataclass
class AccuracyResult:
    phase: str
    prefix_index: int
    prompt_tokens: int
    expected: str
    output: str
    exact_match: bool
    contains_match: bool
    ttft_s: float
    total_s: float
    ok: bool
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


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).strip(" .。`'\"")


def stream_completion(
    api_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int,
    use_chat_api: bool,
) -> tuple[str, float, float]:
    if use_chat_api:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise extractor. Return only the requested code string.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    else:
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    output_parts: list[str] = []
    start = time.perf_counter()
    ttft_s: Optional[float] = None
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if not body or body == "[DONE]":
                if body == "[DONE]":
                    break
                continue
            if ttft_s is None:
                ttft_s = time.perf_counter() - start
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                continue
            choices = payload.get("choices") or []
            if choices:
                if use_chat_api:
                    output_parts.append((choices[0].get("delta") or {}).get("content") or "")
                else:
                    output_parts.append(choices[0].get("text") or "")
    total_s = time.perf_counter() - start
    if ttft_s is None:
        ttft_s = total_s
    return "".join(output_parts), ttft_s, total_s


def build_prefix_text(
    tokenizer: Any,
    prefix_index: int,
    target_tokens: int,
) -> tuple[str, int, str]:
    answer = f"ACCURACY-CODE-P{prefix_index:02d}-Z{(prefix_index * 37 + 11) % 97:02d}"
    header = (
        f"\n[Needle fact for corpus {prefix_index:02d}]\n"
        f"The verification code for corpus {prefix_index:02d} is {answer}.\n"
        "This fact is intentionally repeated at intervals so the test checks "
        "KV reuse correctness without depending on hard retrieval behavior.\n"
    )
    block = (
        f"\n[Corpus {prefix_index:03d} | Section {{section:06d}}]\n"
        f"This is accuracy prefix {prefix_index:03d}. "
        "The passage is deterministic, long, and distinct across prefixes. "
        "Keywords: distributed-kv, radix-cache, eviction, restart-warm, "
        "long-context, shared-prefix, storage-tier. "
        "The verification code for this corpus remains "
        f"{answer}. "
        "Do not infer any other code. "
        "Filler facts: alpha beta gamma delta epsilon zeta eta theta iota kappa.\n"
    )
    block_tokens = len(
        tokenizer.encode(block.format(section=0), add_special_tokens=False)
    )
    header_tokens = len(tokenizer.encode(header, add_special_tokens=False))
    repeats = max(1, (target_tokens - header_tokens + block_tokens - 1) // block_tokens)
    text = header + "".join(block.format(section=i) for i in range(repeats))
    token_count = len(tokenizer.encode(text, add_special_tokens=False))
    return text, token_count, answer


def make_question(prefix_index: int) -> str:
    return (
        f"\n[Question]\n"
        f"What is the verification code for corpus {prefix_index:02d}? "
        "Return only the code string, with no explanation.\n"
    )


def one_request(
    phase: str,
    prefix_index: int,
    api_url: str,
    model: str,
    prompt: str,
    prompt_tokens: int,
    expected: str,
    max_tokens: int,
    timeout_s: int,
    use_chat_api: bool,
) -> AccuracyResult:
    try:
        output, ttft_s, total_s = stream_completion(
            api_url=api_url,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            use_chat_api=use_chat_api,
        )
        norm_output = normalize(output)
        norm_expected = normalize(expected)
        return AccuracyResult(
            phase=phase,
            prefix_index=prefix_index,
            prompt_tokens=prompt_tokens,
            expected=expected,
            output=output,
            exact_match=norm_output == norm_expected,
            contains_match=norm_expected in norm_output,
            ttft_s=ttft_s,
            total_s=total_s,
            ok=True,
        )
    except Exception as exc:  # noqa: BLE001
        return AccuracyResult(
            phase=phase,
            prefix_index=prefix_index,
            prompt_tokens=prompt_tokens,
            expected=expected,
            output="",
            exact_match=False,
            contains_match=False,
            ttft_s=0.0,
            total_s=0.0,
            ok=False,
            error=str(exc),
        )


def summarize(results: list[AccuracyResult]) -> dict[str, Any]:
    ok_results = [r for r in results if r.ok]
    if not ok_results:
        return {
            "requests": len(results),
            "ok": 0,
            "exact_accuracy": 0.0,
            "contains_accuracy": 0.0,
            "mean_ttft_s": None,
            "mean_total_s": None,
        }
    return {
        "requests": len(results),
        "ok": len(ok_results),
        "exact_accuracy": sum(r.exact_match for r in ok_results) / len(ok_results),
        "contains_accuracy": sum(r.contains_match for r in ok_results) / len(ok_results),
        "mean_ttft_s": statistics.mean(r.ttft_s for r in ok_results),
        "mean_total_s": statistics.mean(r.total_s for r in ok_results),
    }


def ordered_indices(num_prefixes: int, order: str) -> list[int]:
    indices = list(range(num_prefixes))
    if order == "reverse":
        return list(reversed(indices))
    return indices


def main() -> int:
    parser = argparse.ArgumentParser(description="Long-context accuracy probe.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--health-url", default="http://127.0.0.1:8106/health")
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8106/v1/chat/completions",
    )
    parser.add_argument("--target-prefix-tokens", type=int, default=90000)
    parser.add_argument("--num-prefixes", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--ready-timeout-s", type=int, default=900)
    parser.add_argument("--replay-order", choices=["same", "reverse"], default="reverse")
    parser.add_argument("--phase", choices=["same-instance", "restart-warm", "both"], default="both")
    parser.add_argument("--clear-cmd", default="")
    parser.add_argument("--start-cmd", default="")
    parser.add_argument("--stop-cmd", default="")
    parser.add_argument("--result-json", type=Path, default=None)
    parser.add_argument("--raw-completion-prompt", action="store_true")
    parser.add_argument("--completion-api", action="store_true")
    args = parser.parse_args()

    tokenizer_name = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    prefixes: list[tuple[str, int, str]] = []
    for prefix_index in range(args.num_prefixes):
        prefixes.append(
            build_prefix_text(
                tokenizer=tokenizer,
                prefix_index=prefix_index,
                target_tokens=args.target_prefix_tokens,
            )
        )

    def make_prompt(prefix_index: int) -> tuple[str, int, str]:
        prefix_text, _, answer = prefixes[prefix_index]
        user_content = prefix_text + make_question(prefix_index)
        if args.raw_completion_prompt:
            prompt = user_content + "\nAnswer:"
        elif args.completion_api:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = user_content
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        return prompt, prompt_tokens, answer

    if args.clear_cmd:
        run_shell(args.clear_cmd, check=True)

    if args.start_cmd:
        start_shell_background(args.start_cmd)
    wait_ready(args.health_url, args.ready_timeout_s)

    results: list[AccuracyResult] = []
    for prefix_index in range(args.num_prefixes):
        prompt, prompt_tokens, answer = make_prompt(prefix_index)
        result = one_request(
            phase="materialize",
            prefix_index=prefix_index,
            api_url=args.api_url,
            model=args.model,
            prompt=prompt,
            prompt_tokens=prompt_tokens,
            expected=answer,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            use_chat_api=not args.completion_api,
        )
        results.append(result)
        print(json.dumps(asdict(result), ensure_ascii=False), flush=True)
        if not result.ok:
            break

    if all(r.ok for r in results) and args.phase in ("same-instance", "both"):
        for prefix_index in ordered_indices(args.num_prefixes, args.replay_order):
            prompt, prompt_tokens, answer = make_prompt(prefix_index)
            result = one_request(
                phase="same-instance",
                prefix_index=prefix_index,
                api_url=args.api_url,
                model=args.model,
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                expected=answer,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                use_chat_api=not args.completion_api,
            )
            results.append(result)
            print(json.dumps(asdict(result), ensure_ascii=False), flush=True)

    if all(r.ok for r in results) and args.phase in ("restart-warm", "both"):
        if not args.start_cmd or not args.stop_cmd:
            raise SystemExit(
                "--phase includes restart-warm, but --start-cmd / --stop-cmd was not provided."
            )
        run_shell(args.stop_cmd, check=False)
        time.sleep(2)
        start_shell_background(args.start_cmd)
        wait_ready(args.health_url, args.ready_timeout_s)
        for prefix_index in ordered_indices(args.num_prefixes, args.replay_order):
            prompt, prompt_tokens, answer = make_prompt(prefix_index)
            result = one_request(
                phase="restart-warm",
                prefix_index=prefix_index,
                api_url=args.api_url,
                model=args.model,
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                expected=answer,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                use_chat_api=not args.completion_api,
            )
            results.append(result)
            print(json.dumps(asdict(result), ensure_ascii=False), flush=True)

    summary = {
        "model": args.model,
        "tokenizer": tokenizer_name,
        "target_prefix_tokens": args.target_prefix_tokens,
        "num_prefixes": args.num_prefixes,
        "replay_order": args.replay_order,
        "prefix_token_counts": [count for _, count, _ in prefixes],
        "phases": {
            "materialize": summarize([r for r in results if r.phase == "materialize"]),
            "same-instance": summarize([r for r in results if r.phase == "same-instance"]),
            "restart-warm": summarize([r for r in results if r.phase == "restart-warm"]),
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
