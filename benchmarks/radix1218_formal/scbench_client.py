"""Replay the archived 32K subset with the original message builder and scorer."""

import asyncio
import hashlib
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import aiohttp
import original_scbench as archived
import pynvml as nv

root = Path("/exp")
tag, mode = sys.argv[1:]
out = root / tag
events = out / "events.jsonl"
items = json.loads((root / "inputs.json").read_text())
old = json.loads((root / "reference.json").read_text())["results"]
tasks = ("scbench_kv", "scbench_prefix_suffix", "scbench_repoqa")
mapping = {
    "materialize": "materialize",
    "same-instance": "same",
    "restart-warm": "restart",
}
nv.nvmlInit()
device = nv.nvmlDeviceGetHandleByIndex(0)


async def guard():
    ready_after = 0
    for i in range(900):
        available = nv.nvmlDeviceGetMemoryInfo(device).free // (1 << 20)
        count = len(nv.nvmlDeviceGetComputeRunningProcesses(device))
        if count == 1 and available > 16384:
            # Allow the one-second monitor and its 1.2 s margin to catch up
            # when an unrelated process has just released the device.
            if time.monotonic() < ready_after:
                await asyncio.sleep(1)
                continue
            if shutil.disk_usage("/fast").free < 18000 * (1 << 20):
                raise RuntimeError("Insufficient NVMe space")
            return available
        ready_after = time.monotonic() + 3.5
        if i % 60 == 0:
            print("Waiting for GPU", count, available, flush=True)
        await asyncio.sleep(1)
    raise RuntimeError("GPU busy")


def make(item, phase):
    q = mapping[phase]
    prompt = archived.prompt_content(item["context"], item[q + "_input"])
    (ref,) = [
        x
        for x in old
        if x["phase"] == phase
        and all(x[k] == item[k] for k in ("sample_id", "task", "length_label"))
    ]
    assert ref["answer"] == item[q + "_answer"]
    return {
        "sample_id": item["sample_id"],
        "task": item["task"],
        "content": prompt,
        "answer": ref["answer"],
        "expected": ref["prompt_tokens"],
    }


def payload(row):
    return json.dumps(
        {
            "model": "qwen",
            "messages": [
                {"role": "system", "content": archived.SYSTEM_MESSAGE},
                {"role": "user", "content": row["content"]},
            ],
            "temperature": 0,
            "top_p": 1,
            "max_tokens": 96,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


async def request(session, row, body):
    start = time.perf_counter()
    first = None
    output = []
    usage = None
    done = False
    reason = None
    async with session.post(
        "http://127.0.0.1:8121/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    ) as res:
        if res.status != 200:
            raise RuntimeError((res.status, (await res.text())[:300]))
        async for line in res.content:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            obj = json.loads(line[6:])
            if "error" in obj:
                raise ValueError(str(obj["error"])[:200])
            rid = obj["id"]
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj["choices"]:
                reason = choice.get("finish_reason") or reason
                text = choice["delta"].get("content") or ""
                if text:
                    if first is None:
                        first = time.perf_counter()
                    output.append(text)
    end = time.perf_counter()
    assert first and done and usage and reason in ("stop", "length"), (
        first,
        done,
        usage,
        reason,
    )
    assert 0 < usage["completion_tokens"] <= 96
    answer = "".join(output)
    return {
        "id": rid,
        "sample_id": row["sample_id"],
        "first_ms": (first - start) * 1000,
        "total_ms": (end - start) * 1000,
        "output": answer,
        "finish": reason,
        "prompt_tokens": usage["prompt_tokens"],
        "expected": row["expected"],
        "generated": usage["completion_tokens"],
        "input_sha": hashlib.sha256(body).hexdigest(),
        "correct": archived.exact_or_contains(answer, row["answer"], row["task"]),
    }


async def batch(session, task, phase, rows):
    bodies = [payload(x) for x in rows]
    available = await guard()
    pos = events.stat().st_size
    begin = time.time()
    start = time.perf_counter()
    result = await asyncio.gather(
        *(request(session, x, y) for x, y in zip(rows, bodies, strict=True))
    )
    elapsed = (time.perf_counter() - start) * 1000
    end = time.time()
    with events.open() as f:
        f.seek(pos)
        log = [json.loads(s) for s in f]
    matches = [e for e in log if e["event"] == "match"]
    for rec in result:
        own = [
            m
            for m in matches
            if m["req"].startswith(rec["id"] + "-") or m["req"] == rec["id"]
        ]
        rec["hits"] = [m["hit"] for m in own]
    record = {
        "tag": tag,
        "task": task,
        "phase": phase,
        "mode": mode,
        "started_at": begin,
        "ended_at": end,
        "elapsed_ms": elapsed,
        "free_mib": available,
        "rows": result,
        "events_start": pos,
        "events_end": events.stat().st_size,
    }
    with (out / "batches.jsonl").open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        tag,
        task,
        phase,
        "batch_s",
        round(elapsed / 1000, 3),
        "ttft_s",
        round(statistics.median(x["first_ms"] for x in result) / 1000, 3),
        "hits",
        [r["hits"] for r in result],
        "correct",
        sum(r["correct"] for r in result),
        "tokens",
        [(x["prompt_tokens"], x["generated"]) for x in result],
        flush=True,
    )


async def main():
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True),
        timeout=aiohttp.ClientTimeout(total=420),
        read_bufsize=1 << 20,
    ) as session:
        warm = {
            "content": "Reply with OK.",
            "task": "warmup",
            "sample_id": "warm",
            "expected": None,
            "answer": "OK",
        }
        await batch(session, "warmup", "warmup", [warm])
        for phase in (
            ["materialize", "same-instance"] if mode == "initial" else ["restart-warm"]
        ):
            for task in tasks:
                rows = [
                    make(x, phase)
                    for x in items
                    if x["length_label"] == "32K" and x["task"] == task
                ]
                assert len(rows) == 4
                await batch(session, task, phase, rows)


if __name__ == "__main__":
    asyncio.run(main())
