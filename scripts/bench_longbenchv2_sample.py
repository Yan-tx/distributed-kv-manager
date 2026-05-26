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
from typing import Optional

from transformers import AutoTokenizer


@dataclass
class Result:
    phase: str
    index: int
    item_id: str
    length: str
    domain: str
    sub_domain: str
    prompt_tokens: int
    answer: str
    output: str
    output_tokens: int
    pred: Optional[str]
    judge: bool
    ttft_s: float
    tpot_s: float
    total_s: float
    ok: bool
    error: str = ""


def run_shell(command: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", "-lc", command], text=True, capture_output=True, check=check)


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


def extract_answer(response: str) -> Optional[str]:
    response = response.replace("*", "")
    patterns = [
        r"The correct answer is \(([A-D])\)",
        r"The correct answer is ([A-D])",
        r"\(([A-D])\)",
        r"\b([A-D])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            return match.group(1)
    return None


def stream_chat(
    api_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int,
) -> tuple[str, float, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "stream": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(api_url, data=data, headers={"Content-Type": "application/json"})
    chunks: list[str] = []
    start = time.perf_counter()
    ttft_s: Optional[float] = None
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
            if ttft_s is None:
                ttft_s = time.perf_counter() - start
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                continue
            choices = payload.get("choices") or []
            if choices:
                chunks.append((choices[0].get("delta") or {}).get("content") or "")
    total_s = time.perf_counter() - start
    if ttft_s is None:
        ttft_s = total_s
    return "".join(chunks), ttft_s, total_s


def truncate_prompt(tokenizer, prompt: str, max_len: int) -> tuple[str, int]:
    input_ids = tokenizer.encode(prompt)
    if len(input_ids) > max_len:
        input_ids = input_ids[: max_len // 2] + input_ids[-max_len // 2 :]
        prompt = tokenizer.decode(input_ids, skip_special_tokens=True)
    return prompt, len(input_ids)


def make_prompt(template: str, item: dict) -> str:
    return (
        template.replace("$DOC$", item["context"].strip())
        .replace("$Q$", item["question"].strip())
        .replace("$C_A$", item["choice_A"].strip())
        .replace("$C_B$", item["choice_B"].strip())
        .replace("$C_C$", item["choice_C"].strip())
        .replace("$C_D$", item["choice_D"].strip())
    )


def summarize(results: list[Result]) -> dict:
    ok = [r for r in results if r.ok]
    if not ok:
        return {"requests": len(results), "ok": 0, "accuracy": 0.0}
    return {
        "requests": len(results),
        "ok": len(ok),
        "accuracy": sum(r.judge for r in ok) / len(ok),
        "parse_rate": sum(r.pred is not None for r in ok) / len(ok),
        "mean_ttft_s": statistics.mean(r.ttft_s for r in ok),
        "mean_tpot_s": statistics.mean(r.tpot_s for r in ok),
        "mean_total_s": statistics.mean(r.total_s for r in ok),
    }


def run_phase(
    phase: str,
    items: list[dict],
    prompts: list[tuple[str, int]],
    tokenizer,
    api_url: str,
    model: str,
    max_tokens: int,
    timeout_s: int,
) -> list[Result]:
    results: list[Result] = []
    for index, (item, (prompt, prompt_tokens)) in enumerate(zip(items, prompts)):
        try:
            output, ttft_s, total_s = stream_chat(api_url, model, prompt, max_tokens, timeout_s)
            output_tokens = len(tokenizer.encode(output))
            tpot_s = (total_s - ttft_s) / max(output_tokens - 1, 1)
            pred = extract_answer(output)
            result = Result(
                phase=phase,
                index=index,
                item_id=item["_id"],
                length=item["length"],
                domain=item["domain"],
                sub_domain=item["sub_domain"],
                prompt_tokens=prompt_tokens,
                answer=item["answer"],
                output=output,
                output_tokens=output_tokens,
                pred=pred,
                judge=pred == item["answer"],
                ttft_s=ttft_s,
                tpot_s=tpot_s,
                total_s=total_s,
                ok=True,
            )
        except Exception as exc:  # noqa: BLE001
            result = Result(
                phase=phase,
                index=index,
                item_id=item.get("_id", ""),
                length=item.get("length", ""),
                domain=item.get("domain", ""),
                sub_domain=item.get("sub_domain", ""),
                prompt_tokens=prompts[index][1],
                answer=item.get("answer", ""),
                output="",
                output_tokens=0,
                pred=None,
                judge=False,
                ttft_s=0.0,
                tpot_s=0.0,
                total_s=0.0,
                ok=False,
                error=str(exc),
            )
        results.append(result)
        print(json.dumps(asdict(result), ensure_ascii=False), flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--template-file", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-url", default="http://127.0.0.1:8106/v1/chat/completions")
    parser.add_argument("--health-url", default="http://127.0.0.1:8106/health")
    parser.add_argument("--max-prompt-tokens", type=int, default=120000)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--ready-timeout-s", type=int, default=900)
    parser.add_argument("--phase", choices=["once", "same-instance", "restart-warm", "both"], default="once")
    parser.add_argument("--start-cmd", default="")
    parser.add_argument("--stop-cmd", default="")
    parser.add_argument("--result-json", type=Path, default=None)
    args = parser.parse_args()

    items = json.load(open(args.data_file, encoding="utf-8"))
    template = args.template_file.read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    prompts = [truncate_prompt(tokenizer, make_prompt(template, item), args.max_prompt_tokens) for item in items]

    if args.start_cmd:
        start_shell_background(args.start_cmd)
        wait_ready(args.health_url, args.ready_timeout_s)

    results: list[Result] = []
    results.extend(
        run_phase(
            "materialize",
            items,
            prompts,
            tokenizer,
            args.api_url,
            args.model,
            args.max_output_tokens,
            args.timeout_s,
        )
    )
    if args.phase in ("same-instance", "both"):
        results.extend(
            run_phase(
                "same-instance",
                items,
                prompts,
                tokenizer,
                args.api_url,
                args.model,
                args.max_output_tokens,
                args.timeout_s,
            )
        )
    if args.phase in ("restart-warm", "both"):
        if not args.start_cmd or not args.stop_cmd:
            raise SystemExit("restart-warm requires --start-cmd and --stop-cmd")
        run_shell(args.stop_cmd, check=False)
        time.sleep(2)
        start_shell_background(args.start_cmd)
        wait_ready(args.health_url, args.ready_timeout_s)
        results.extend(
            run_phase(
                "restart-warm",
                items,
                prompts,
                tokenizer,
                args.api_url,
                args.model,
                args.max_output_tokens,
                args.timeout_s,
            )
        )

    summary = {
        "model": args.model,
        "data_file": str(args.data_file),
        "num_items": len(items),
        "max_prompt_tokens": args.max_prompt_tokens,
        "phases": {
            "materialize": summarize([r for r in results if r.phase == "materialize"]),
            "same-instance": summarize([r for r in results if r.phase == "same-instance"]),
            "restart-warm": summarize([r for r in results if r.phase == "restart-warm"]),
        },
        "results": [asdict(r) for r in results],
    }
    if args.result_json:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if all(r.ok for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
