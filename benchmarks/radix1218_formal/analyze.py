"""Audit the formal runs against request IDs, prefix hashes and bytes read back from the logs."""

import argparse
import hashlib
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dkv_refine_replay import Replay, chain

TAGS = ("off1", "on1", "on2", "off2", "coarse", "dense", "off_fixed", "on_fixed")
BPT = 28 * 2 * 4 * 128 * 2


def read_lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def stats(batches):
    result = []
    for label in ("short", "long", "c4", "c8", "c16"):
        for phase in ("cold", "full", "fork"):
            group = [b for b in batches if (b["label"], b["phase"]) == (label, phase)]
            if not group:
                continue
            rows = [r for b in group for r in b["rows"]]
            times = sorted(r["ttft_ms"] for r in rows)
            elapsed = sum(b["elapsed_ms"] for b in group)
            assert len({b["elements"] for b in group}) == 1
            result.append(
                {
                    "label": label,
                    "phase": phase,
                    "requests": len(rows),
                    "batches": len(group),
                    "hit": rows[0]["hit"],
                    "segments": group[0]["stores"],
                    "elements": group[0]["elements"],
                    "build_ms": round(st.median(b["build_ms"] for b in group), 4),
                    "match_ms": round(st.median(r["match_ms"] for r in rows), 4),
                    "first_ms": round(st.median(times), 3),
                    "p95_ms": times[math.ceil(len(times) * 0.95) - 1],
                    "p99_ms": times[math.ceil(len(times) * 0.99) - 1],
                    "rps": round(1000 * len(rows) / elapsed, 5),
                    "output_tokens_s": round(8000 * len(rows) / elapsed, 4),
                }
            )
    return result


def audit(root, tag, work):
    here = root / tag
    log = read_lines(here / "events.jsonl")
    init = [e for e in log if e["event"] == "init"]
    assert {e["role"] for e in init} == {"SCHEDULER", "WORKER"}
    registered = next(e for e in log if e["event"] == "registered")
    assert registered["layers"] == 28 and registered["staging"]
    chunk = 2048 if tag == "coarse" else 256
    step = 256 if tag == "dense" else 2048
    compact = tag.startswith(("on", "perf_")) or tag == "radix261218"
    assert all(
        e["chunk"] == chunk
        and e["stride"] * chunk == step
        and e["block"] == 16
        and e["compact"] == compact
        and e["backend"] == "Etcd3Client"
        for e in init
    )
    batches = [b for b in read_lines(here / "batches.jsonl") if b["label"] != "warmup"]
    cases = {
        x["idx"]: x
        for x in work
        if x["idx"] and (tag not in ("dense", "coarse") or x["label"] == "short")
    }
    if tag.endswith("_fixed"):
        cases = {i: x for i, x in cases.items() if x["c"] > 1}
        assert all(e["batch_invariant"] for e in init)
    outputs = {}
    ids = {}
    expected = {}
    reqs = {}
    for b in batches:
        assert len(b["rows"]) == b["c"]
        for r in b["rows"]:
            ix = r["idx"]
            phase = r["phase"]
            assert ix in cases and phase == b["phase"] and len(r["generated"]) == 8
            case = cases[ix]
            assert all(case[k] == b[k] for k in ("label", "n", "r", "c"))
            hit = {
                "cold": 0,
                "full": case["n"],
                "fork_full": case["n"],
                "fork": 4608 // step * step,
            }[phase]
            assert r["hit"] == hit
            key = f"{ix}.{phase}"
            assert key not in outputs and r["id"] not in ids
            outputs[key] = r["generated"]
            ids[r["id"]] = key
            tokens = case["fork" if phase.startswith("fork") else "source"][:-1]
            hashes = chain(tokens, chunk)
            expected[key] = [
                (end - step, end, hashes[end])
                for end in range(hit + step, len(tokens) + 1, step)
            ]
            reqs[key] = [
                (end - step, end, hashes[end]) for end in range(step, hit + 1, step)
            ]
    assert set(outputs) == {
        f"{ix}.{p}"
        for ix, x in cases.items()
        for p in (
            ["cold", "full", "fork", "fork_full"]
            if x["label"] == "short" and tag == "strict"
            else ["cold", "full", "fork"]
            if x["label"] == "short" or tag in ("radix021", "radix261218")
            else ["cold", "full"]
        )
    }
    stores = defaultdict(list)
    loads = defaultdict(list)
    emissions = defaultdict(list)
    steps = Counter()
    matches = Counter()
    for e in log:
        if e["event"] == "match":
            key = ids.get(e["req"].rsplit("-", 2)[0])
            if key is not None:
                assert e["local"] == 0 and e["hit"] == len(reqs[key]) * step
                matches[key] += 1
        if e["event"] != "meta":
            continue
        count = 0
        emitted = Counter()
        for rid, is_store, local, tokens, slots, ranges in e["items"]:
            key = ids.get(rid.rsplit("-", 2)[0])
            if key is None:
                continue
            assert tokens == slots
            if is_store:
                assert len(ranges) == 1 and local == compact
                assert tokens == (step if compact else ranges[0][1])
                stores[key].append(tuple(ranges[0]))
                count += 1
                emitted[key] += 1
            else:
                assert not local and tokens == len(ranges) * step
                loads[key].extend(map(tuple, ranges))
        if count:
            steps[count] += 1
            for key, segments in emitted.items():
                emissions[key].append(segments)
    assert matches == Counter(outputs.keys())
    compared = Counter()
    for e in log:
        if e["event"] == "compared":
            key = ids.get(e["req"].rsplit("-", 2)[0])
            if key is not None:
                compared[key] += e["segments"]
    if tag.endswith("_fixed") or tag == "strict":
        assert compared == Counter({k: len(v) for k, v in expected.items() if v})
    index = {}
    payloads = {}
    digestfile = root / (tag + ".digest.json")
    digests = json.loads(digestfile.read_text()) if digestfile.exists() else None
    for key, ranges in expected.items():
        assert sorted(stores[key]) == ranges and loads[key] == reqs[key], (tag, key)
        for start, end, h in ranges:
            assert h not in index
            index[h] = [key, start, end]
            if digests is not None:
                for layer in range(28):
                    path = f"{h}/model.layers.{layer}.self_attn.attn.kvbin"
                    size, sha = digests[path]
                    assert size == 19 + 2048 * (end - start)
                    payloads[path] = sha
    repeat = []
    diag = here / "repeat.jsonl"
    if diag.exists():
        for b in read_lines(diag):
            assert all(r["hit"] == 8192 for r in b["rows"]) and b["stores"] == 0
            for r in b["rows"]:
                if r["idx"] in (51, 91):
                    repeat.append([r["idx"], b["c"], r["generated"]])
    metrics = (here / "metrics.txt").read_text().splitlines()
    for name in ("prefix_cache_hits_total", "num_preemptions_total"):
        values = [
            float(l.split()[-1]) for l in metrics if l.startswith("vllm:" + name + "{")
        ]
        assert values == [0.0], name
    summary = {
        "same_step_comparisons": sum(compared.values()),
        "requests": len(outputs),
        "steps": steps,
        "stores": len(index),
        "hits": sum(len(v) * step for v in reqs.values()),
        "min_free_mib": min(b["gpu_free_mib"] for b in batches),
        "min_free_storage_mib_before_batch": min(b["disk_free_mib"] for b in batches),
        "cold_full_diff": [
            i for i in cases if outputs[f"{i}.cold"] != outputs[f"{i}.full"]
        ],
        "repeats": repeat,
        "layers": len(payloads) if digests is not None else None,
        "payload_sha256": signature(payloads) if digests is not None else None,
        "bytes": sum(digests[p][0] for p in payloads) if digests is not None else None,
        "index_sha256": signature(index),
        "groups": stats(batches),
    }
    return summary, outputs, index, payloads, emissions


def compare(a, b):
    _, out_a, index_a, sha_a, group_a = a
    _, out_b, index_b, sha_b, group_b = b
    assert index_a == index_b and out_a.keys() == out_b.keys()
    diff = {k: [out_a[k], out_b[k]] for k in out_a if out_a[k] != out_b[k]}
    changed_steps = {
        k: [group_a[k], group_b[k]] for k in group_a if group_a[k] != group_b[k]
    }
    result = {"output_diff": diff, "different_groups": changed_steps}
    if sha_a and sha_b:
        assert sha_a.keys() == sha_b.keys()
        changed = Counter(
            index_a[p.split("/")[0]][0] for p in sha_a if sha_a[p] != sha_b[p]
        )
        result.update(layer_diff=sum(changed.values()), by_request=changed)
        ends = Counter(
            index_a[p.split("/")[0]][2] for p in sha_a if sha_a[p] != sha_b[p]
        )
        result["changed_endpoints"] = ends
        result["differences_with_same_grouping"] = sum(
            n for k, n in changed.items() if k not in changed_steps
        )
        result["same_grouping"] = sum(
            1 for p in sha_a if index_a[p.split("/")[0]][0] not in changed_steps
        )
    return result


def replay(work):
    sim = Replay(capacity=131072, bytes_per_token=BPT)
    for case in work:
        if case["label"] != "short":
            continue
        base = case["idx"] * 4
        common = {"id": str(base), "namespace": "qwen"}
        sim.process(
            dict(common, event="query", tokens=case["source"][:-1], local=0, time=base)
        )
        sim.process(dict(common, event="publish", time=base + 1, generation=1))
        for offset, name in enumerate(("source", "fork"), start=2):
            sim.process(
                dict(
                    common,
                    event="query",
                    id=str(base + offset),
                    tokens=case[name][:-1],
                    local=0,
                    time=base + offset,
                )
            )
    return sim.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS[2:])
    parser.add_argument("--allow-pending", action="store_true")
    args = parser.parse_args()
    root = args.root
    if (root / "inputs.sha256").exists():
        reference = dict(
            line.split() for line in (root / "inputs.sha256").read_text().splitlines()
        )
        assert (
            hashlib.sha256((root / "inputs.json").read_bytes()).hexdigest()
            == reference["inputs.json"]
        )
    work = json.loads((root / "inputs.json").read_text())
    for case in work:
        if case["label"] == "long":
            for v in ("source", "fork"):
                case[v][3] = 1000 + case["idx"]
    data = {tag: audit(root, tag, work) for tag in args.tags}
    if not args.allow_pending and any(not v[3] for v in data.values()):
        raise ValueError("Run digest.py before comparing payloads.")
    pairs = {}
    for x, y in (
        ("off1", "on1"),
        ("off2", "on2"),
        ("off1", "off2"),
        ("on1", "on2"),
        ("off_fixed", "on_fixed"),
    ):
        if x in data and y in data:
            pairs[x + "_" + y] = compare(data[x], data[y])
            delta_path = root / f"{x}_delta.json"
            if (x, y) in (
                ("off2", "on2"),
                ("off_fixed", "on_fixed"),
            ) and delta_path.exists():
                pairs[x + "_" + y]["numeric"] = json.loads(delta_path.read_text())
    for tag in ("coarse", "dense"):
        if tag in data and "off2" in data:
            pairs["off2_" + tag] = {
                "output_diff": [
                    k for k, o in data[tag][1].items() if o != data["off2"][1][k]
                ]
            }
    slow = Counter()
    for filename in ("etcd.log", "etcd.fast.log"):
        if not (root / filename).exists():
            continue
        for line in read_lines(root / filename):
            if line.get("msg") == "apply request took too long" and "put:<" in line.get(
                "request", ""
            ):
                for tag in args.tags:
                    if "/r1218/" + tag + "/" in line["request"]:
                        slow[tag] += 1
    resources = {}
    if (root / "gpu.csv").exists():
        samples = [
            line.split(",") for line in (root / "gpu.csv").read_text().splitlines()
        ]
        resources["samples"] = len(samples)
        resources["min_free_gpu_mib"] = min(float(s[1]) for s in samples)
        start = (
            next(
                (
                    e["t"]
                    for e in read_lines(root / "on2" / "events.jsonl")
                    if e["event"] == "init"
                ),
                None,
            )
            if "on2" in data
            else None
        )
        if start is not None:
            resources["min_free_gpu_mib_nvme"] = min(
                (float(s[1]) for s in samples if float(s[0]) >= start), default=None
            )
    if (root / "memory.events").exists():
        resources["container"] = {
            k: int(v)
            for k, v in (
                line.split()
                for line in (root / "memory.events").read_text().splitlines()
            )
        }
    print(
        json.dumps(
            {
                "input_sha256": hashlib.sha256(
                    (root / "inputs.json").read_bytes()
                ).hexdigest(),
                "resources": resources,
                "runs": {k: v[0] for k, v in data.items()},
                "pairs": pairs,
                "slow_apply_puts": {k: slow[k] for k in data},
                "offline": replay(work),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
