"""Streaming, closed batches against a private vLLM 0.21 OpenAI-compatible endpoint."""

import asyncio
import json
import shutil
import statistics as st
import sys
import time
from pathlib import Path

import aiohttp
import pynvml as nv

ROOT = Path("/exp")
tag = sys.argv[1]
out = ROOT / tag
events = out / "events.jsonl"
config = json.loads((out / "config.json").read_text())["kv_transfer_config"]
chunk = config["radix_chunk_tokens"]
step = chunk * config["radix_store_every_n_chunks"]
compact = config["radix_compact_store_meta"]
work = json.loads((ROOT / "inputs.json").read_text())
# Disjoint prefix following the discarded client line-limit probe.
for sample in work:
    if sample["label"] == "long":
        for variant in ("source", "fork"):
            sample[variant][3] = 1000 + sample["idx"]
nv.nvmlInit()
dev = nv.nvmlDeviceGetHandleByIndex(0)
url = "http://127.0.0.1:8121"
mib = 1 << 20


def guard():
    if tag in ("radix021", "radix261218"):
        # Avoid a fresh timed batch when another job shares this GPU.
        # Our server is the sole GPU process in this container.
        for i in range(600):
            procs = nv.nvmlDeviceGetComputeRunningProcesses(dev)
            if len(procs) == 1 and nv.nvmlDeviceGetMemoryInfo(dev).free / mib > 16384:
                break
            if i % 60 == 0:
                print("Waiting for exclusive measurement before next batch", flush=True)
            time.sleep(1)
        else:
            raise RuntimeError("GPU busy between batches")
    free = nv.nvmlDeviceGetMemoryInfo(dev).free / mib
    disk = shutil.disk_usage(Path(config["remote_dir"]).parent).free / mib
    if free < 16384 or disk < 18000:
        raise RuntimeError(
            f"Guard stopped before next batch: free GPU {free} MiB, disk {disk} MiB"
        )
    return round(free), round(disk)


async def one(session, case, phase, body):
    begin = time.perf_counter()
    first = None
    ids, done = [], False
    async with session.post(
        url + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    ) as res:
        if res.status != 200:
            raise RuntimeError((res.status, (await res.text())[:400]))
        async for line in res.content:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            packet = json.loads(line[6:])
            if "error" in packet:
                raise RuntimeError(str(packet["error"])[:330])
            token = packet["choices"][0]
            delta = token.get("token_ids") or []
            if delta and first is None:
                first = time.perf_counter()
            ids.extend(delta)
            req_id = packet["id"]
    finish = time.perf_counter()
    assert done and len(ids) == 8 and first is not None, (done, len(ids))
    return {
        "idx": case["idx"],
        "id": req_id,
        "phase": phase,
        "ttft_ms": round((first - begin) * 1000, 3),
        "elapsed_ms": round((finish - begin) * 1000, 3),
        "generated": ids,
    }


async def batch(session, cases, phase, *, output="batches.jsonl"):
    first = cases[0]
    label, n, r, c = [first[x] for x in ("label", "n", "r", "c")]
    expected = {"cold": 0, "full": n, "fork": (4608 // step) * step}[phase]
    payloads = [
        json.dumps(
            {
                "model": "qwen",
                "prompt": x["fork" if phase == "fork" else "source"],
                "temperature": 0,
                "seed": 42,
                "max_tokens": 8,
                "ignore_eos": True,
                "stream": True,
                "add_special_tokens": False,
                "return_token_ids": True,
            },
            separators=(",", ":"),
        ).encode()
        for x in cases
    ]
    pos = events.stat().st_size
    gpu_free, disk_free = guard()
    started_at = time.time()
    start = time.perf_counter()
    rows = await asyncio.gather(
        *(one(session, x, phase, body) for x, body in zip(cases, payloads))
    )
    elapsed = time.perf_counter() - start
    ended_at = time.time()
    with events.open() as f:
        f.seek(pos)
        ev = [json.loads(line) for line in f]
    matches = [e for e in ev if e["event"] == "match"]
    metas = [e for e in ev if e["event"] == "meta"]
    items = [it for e in metas for it in e["items"]]
    stores = [it for it in items if it[1]]
    loads = [it for it in items if not it[1]]
    for row in rows:
        own = [e for e in matches if e["req"].startswith(row["id"] + "-")]
        if len(own) != 1:
            raise RuntimeError((row["id"], own, len(matches)))
        row["hit"] = own[0]["hit"]
        row["match_ms"] = round(own[0]["ms"], 4)
    meta_ms = sum(e["ms"] for e in metas)
    expected_elements = c * (
        n - expected if compact else sum(range(expected + step, n + 1, step))
    )
    stats = {
        "tag": tag,
        "label": label,
        "n": n,
        "c": c,
        "r": r,
        "phase": phase,
        "hit": expected,
        "elapsed_ms": round(1000 * elapsed, 3),
        "started_at": started_at,
        "ended_at": ended_at,
        "ttft_ms": round(st.median(x["ttft_ms"] for x in rows), 3),
        "rps": round(c / elapsed, 4),
        "build_ms": round(meta_ms, 4),
        "loads": len(loads),
        "stores": len(stores),
        "elements": sum(it[3] for it in stores),
        "gpu_free_mib": gpu_free,
        "disk_free_mib": disk_free,
    }
    with (out / output).open("a") as f:
        f.write(json.dumps(dict(stats, rows=rows)) + "\n")
    print(
        label,
        r,
        phase,
        "c",
        c,
        "hits",
        sorted({x["hit"] for x in rows}),
        "median",
        stats["ttft_ms"],
        "ms",
        "stores",
        len(stores),
        "build",
        stats["build_ms"],
        flush=True,
    )
    assert len(matches) == c and all(x["hit"] == expected for x in rows), (
        len(matches),
        expected,
    )
    assert len(loads) == (c if expected else 0), (len(loads), c)
    assert all(it[3] == it[4] == expected and not it[2] for it in loads)
    assert len(stores) == c * ((n - expected) // step), (
        len(stores),
        n,
        expected,
        step,
        c,
    )
    assert all(it[2] == compact and it[3] == it[4] for it in stores)
    assert stats["elements"] == expected_elements, (
        stats["elements"],
        expected_elements,
    )
    return rows


async def main():
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout, read_bufsize=1 << 20) as session:
        for selector in sys.argv[2:]:
            if selector == "repeat":
                for ix in (51, 91):
                    x = next(x for x in work if x["idx"] == ix)
                    cases = [
                        s for s in work if s["label"] == "c16" and s["r"] == x["r"]
                    ]
                    solo = [dict(x, c=1, label="solo")]
                    for selection in [solo, cases, solo]:
                        repeat = await batch(
                            session, selection, "full", output="repeat.jsonl"
                        )
                        print(
                            "sample",
                            ix,
                            next(s for s in repeat if s["idx"] == ix)["generated"],
                        )
                continue
            label, lo, hi = selector.split(":")
            for r in range(int(lo), int(hi)):
                cases = [x for x in work if x["label"] == label and x["r"] == r]
                assert cases and len(cases) == cases[0]["c"]
                cold = await batch(session, cases, "cold")
                hot = await batch(session, cases, "full")
                print(
                    "cold vs full",
                    sum(a["generated"] == b["generated"] for a, b in zip(cold, hot)),
                    len(cold),
                )
                if tag in ("radix021", "radix261218") or label in ("warmup", "short"):
                    await batch(session, cases, "fork")
                await asyncio.sleep(0.1)
    guard()


if __name__ == "__main__":
    asyncio.run(main())
