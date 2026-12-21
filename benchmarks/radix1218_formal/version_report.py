"""Audit real radix021 and 261218 runs. Recompute every rate from wall times."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from analyze import audit, compare, read_lines

TAGS = ("radix021", "radix261218")
PHASES = ("cold", "full", "fork")


def summary(batches):
    rows = [row for b in batches for row in b["rows"]]
    total = sum(b["elapsed_ms"] for b in batches)
    return {
        "requests": len(rows),
        "elapsed_ms": round(total, 3),
        "first_ms": round(median(r["ttft_ms"] for r in rows), 4),
        "rps": round(1000 * len(rows) / total, 6),
    }


def paired(a, b):
    assert len(a) == len(b) > 0
    for x, y in zip(a, b, strict=True):
        assert all(
            x[k] == y[k] for k in ("phase", "c", "r", "hit", "stores", "loads", "n")
        )
        assert sorted(z["idx"] for z in x["rows"]) == sorted(
            z["idx"] for z in y["rows"]
        )
    left, right = summary(a), summary(b)
    return {
        TAGS[0]: left,
        TAGS[1]: right,
        "faster_batches": sum(
            x["elapsed_ms"] > y["elapsed_ms"] for x, y in zip(a, b, strict=True)
        ),
        "batches": len(a),
        "rps_gain_pct": round(100 * (left["elapsed_ms"] / right["elapsed_ms"] - 1), 4),
        "first_drop_pct": round(100 * (1 - right["first_ms"] / left["first_ms"]), 4),
    }


def verify(root, tag, work):
    folder = root / tag
    assert not (folder / "unexpected.sqlite").exists()
    assert f"removed /fast/{tag}," in (root / "versions.log").read_text()
    assert "Traceback" not in (root / (tag + ".log")).read_text()
    events = read_lines(folder / "events.jsonl")
    env = [e for e in events if e["event"] == "version"]
    candidate = tag == TAGS[1]
    cfg = json.loads((folder / "config.json").read_text())["kv_transfer_config"]
    loaders = 4 if cfg.get("v1_pinned_layer_load") else 1
    engine = (root / "engines.sha256").read_text().splitlines()[int(candidate)]
    assert {e["role"] for e in env} == {"WORKER", "SCHEDULER"}
    for e in env:
        assert e["source_sha256"] == engine and e["path"].startswith(
            "/repo/" if candidate else "/original/"
        )
        assert (e["save"], e["load"], e["writers"], e["batch_publish"]) == (
            (6, loaders, 4, True) if candidate else (2, 4, 1, False)
        )
    assert cfg["mem_cache_capacity_gb"] == 8 and not cfg["enable_prefetch"]
    assert cfg.get("radix_reuse_mode", "off") == "off" and not cfg.get(
        "radix_partial_read"
    )
    assert cfg["radix_compact_store_meta"] == candidate
    check = audit(root, tag, work)
    data = check[0]
    all_rows = read_lines(folder / "batches.jsonl")
    batches = [b for b in all_rows if b["label"] != "warmup"]
    mode = root / "verify_loads"
    diagnostic = mode.exists() and mode.read_text().strip() == "1"
    assert all(
        e["batch_invariant"] == diagnostic for e in events if e["event"] == "init"
    )
    if candidate and diagnostic:
        checks = Counter(
            (e["req"].rsplit("-", 2)[0], e["segments"])
            for e in events
            if e["event"] == "verified_load"
        )
        expected = {
            (r["id"], b["hit"] // 2048): 28
            for b in all_rows
            if b["hit"]
            for r in b["rows"]
        }
        assert checks == expected
        data["verified_loaded_segments_with_warmup"] = sum(
            n * rep for (_, n), rep in checks.items()
        )
    rounds = int((root / "rounds").read_text())
    assert 1 <= rounds <= 3
    n = 28 * rounds + 1
    assert len(all_rows) == 9 * rounds + 3 and len(batches) == 9 * rounds
    assert (
        data["requests"] == 84 * rounds
        and data["stores"] == 168 * rounds
        and data["layers"] == 4704 * rounds
    )
    assert len(json.loads((root / (tag + ".digest.json")).read_text())) == 6 * n * 28
    assert all(e["batches"] == rounds for e in data["groups"])
    metrics = (folder / "metrics.txt").read_text().splitlines()
    actual = {}
    for name, expected in {
        "request_prompt_tokens_sum": 3 * n * 8193,
        "request_generation_tokens_sum": 3 * n * 8,
        "request_prefill_kv_computed_tokens_sum": 3 * n * 8193 - n * (8192 + 4096),
        "prompt_tokens_cached_total": n * (8192 + 4096),
        "num_preemptions_total": 0,
    }.items():
        (value,) = [
            float(s.split()[-1]) for s in metrics if s.startswith("vllm:" + name + "{")
        ]
        assert value == expected, (name, value, expected)
        actual[name] = int(value)
    data["with_warmup"] = actual
    data["cache_with_warmup"] = [e["stats"] for e in events if e["event"] == "cache"][
        -1
    ]
    data["version"] = [
        {k: v for k, v in e.items() if k not in ("event", "t")} for e in env
    ]
    if candidate:
        info = json.loads((folder / "publication.json").read_text())
        assert (
            info["prefixes"] == 6 * n
            and info["layers"] == 6 * n * 28
            and info["transactions"] > 0
        )
        data["publication"] = info
    data["batches"] = [{k: v for k, v in b.items() if k != "rows"} for b in batches]
    return check, batches


def busy_intervals(values):
    """NVML samples every second. Pad transitions for the sampling interval."""
    events = []
    for line in values:
        when, serialized = line.split(" other_compute_pids=")
        events.append((float(when), json.loads(serialized)))
    if not events or events != sorted(events):
        raise ValueError("Missing or out-of-order GPU monitoring records")
    return [
        (start - 1.2, events[i + 1][0] + 1.2 if i + 1 < len(events) else float("inf"))
        for i, (start, pids) in enumerate(events)
        if pids
    ]


def overlaps(batch, intervals):
    start, end = batch["started_at"], batch["ended_at"]
    assert end > start and abs(1000 * (end - start) - batch["elapsed_ms"]) < 5
    return any(a <= end and start <= b for a, b in intervals)


def select_pairs(measurements, intervals):
    # Keep an entire cold/full/fork sequence together, including the reads
    # following a contested cold batch. Never select using observed speed.
    dropped = set()
    for batches in measurements.values():
        for b in batches:
            if overlaps(b, intervals):
                dropped.add((b["c"], b["r"]))
    return sorted(dropped), {
        tag: [b for b in batches if (b["c"], b["r"]) not in dropped]
        for tag, batches in measurements.items()
    }


def report(root, tags):
    assert __debug__
    values = (root / "priority.log").read_text().splitlines()
    intervals = busy_intervals(values)
    assert (root / "monitor.stop").exists() and not (root / "guard.stop").exists()
    first = float(values[0].split()[0])
    last = float((root / "gpu.csv").read_text().splitlines()[-1].split(",")[0])
    inputs = dict(
        line.split() for line in (root / "inputs.sha256").read_text().splitlines()
    )
    assert (
        inputs["inputs.json"]
        == hashlib.sha256((root / "inputs.json").read_bytes()).hexdigest()
    )
    rounds = int((root / "rounds").read_text())
    work = [
        x
        for x in json.loads((root / "inputs.json").read_text())
        if x["r"] < rounds and x["label"] in ("warmup", "c4", "c8", "c16")
    ]
    assert len(work) == 28 * rounds + 1
    resources = {
        k: int(v)
        for k, v in (
            s.split() for s in (root / "memory.events").read_text().splitlines()
        )
    }
    assert resources["oom"] == resources["oom_kill"] == 0
    result = {
        "baseline": (root / "baseline.commit").read_text().strip(),
        "inputs": inputs,
        "memory": resources,
        "gpu": values,
        "runs": {},
    }
    snapshots = {}
    measurements = {}
    for tag in tags:
        snapshots[tag], measurements[tag] = verify(root, tag, work)
        result["runs"][tag] = snapshots[tag][0]
        assert all(
            first <= b["started_at"] < b["ended_at"] <= last for b in measurements[tag]
        )
        # Values in runs are diagnostics including every batch. Only comparison
        # is suitable for estimating a speed change.
        for b in result["runs"][tag]["batches"]:
            b["other_gpu_process"] = overlaps(b, intervals)
    if set(tags) == set(TAGS):
        comp = compare(*(snapshots[t] for t in TAGS))
        result["checks"] = comp
        result["different_first_tokens"] = sum(
            x[0] != y[0] for x, y in comp["output_diff"].values()
        )
        if "verified_loaded_segments_with_warmup" in result["runs"][TAGS[1]]:
            result["diagnostic_only"] = True
            return result
        dropped, measurements = select_pairs(measurements, intervals)
        result["excluded_concurrency_rounds"] = dropped
        result["comparison"] = {}
        for c in (4, 8, 16, None):
            for phase in (*PHASES, None):
                selected = [
                    [
                        b
                        for b in measurements[t]
                        if (not c or b["c"] == c) and (not phase or b["phase"] == phase)
                    ]
                    for t in TAGS
                ]
                if not selected[0]:
                    continue
                result["comparison"][f"{c or 'all'}_{phase or 'all'}"] = paired(
                    *selected
                )
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), sys.argv[2:]), indent=2))
