"""Validate SCBench input, hit, store, output and elapsed time for each version."""

import hashlib
import json
import statistics as st
import sys
from pathlib import Path

from analyze import chain, read_lines
from version_report import TAGS, busy_intervals, overlaps

TASKS = ("scbench_kv", "scbench_prefix_suffix", "scbench_repoqa")
PHASES = ("materialize", "same-instance", "restart-warm")
TOKENIZER = Path("/mnt/data/tiexin/models/Qwen2.5-7B-Instruct/tokenizer.json")
ARCHIVE = "9e3d23201e55b12fbb50b05a7316ddf890832fb66281f61ec09e32cdc4e9bf21"
DRIVER = "4ec7b07724a7c939c979a2e2740a8dc36f51b766682d523b0316c67cb750ddd4"
REFERENCE = "24d723d351846a3987d46abe7003c3ebee0c8ed4d19ec70aaf9cfc36557f3aee"


def verify_inputs(root):
    hashes = {}
    for line in (root / "inputs.sha256").read_text().splitlines():
        value, name = line.split()
        assert name in ("inputs.json", "original_scbench.py", "reference.json")
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == value
        hashes[name] = value
    assert hashes == {
        "inputs.json": ARCHIVE,
        "original_scbench.py": DRIVER,
        "reference.json": REFERENCE,
    }
    return hashes


def expected(root):
    from importlib.util import module_from_spec, spec_from_file_location

    from tokenizers import Tokenizer

    hashes = verify_inputs(root)
    spec = spec_from_file_location("original_scbench", root / "original_scbench.py")
    archived = module_from_spec(spec)
    sys.modules[spec.name] = archived
    spec.loader.exec_module(archived)
    items = json.loads((root / "inputs.json").read_text())
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    refs = json.loads((root / "reference.json").read_text())["results"]
    targets = {}
    for phase in PHASES:
        for item in items:
            if item["length_label"] != "32K" or item["task"] not in TASKS:
                continue
            key = (item["task"], phase, item["sample_id"])
            assert item["actual_context_tokens"] == 32000 and key not in targets
            content, answer = archived.prompt_for(archived.SelectedItem(**item), phase)
            (ref,) = [
                r
                for r in refs
                if r["length_label"] == "32K"
                and (r["task"], r["phase"], r["sample_id"]) == key
            ]
            assert answer == ref["answer"]
            text = (
                "<|im_start|>system\n"
                + archived.SYSTEM_MESSAGE
                + "<|im_end|>\n<|im_start|>user\n"
                + content
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            assert len(ids) == ref["prompt_tokens"]
            n = (len(ids) - 1) // 16 * 16
            hs = chain(ids[:n], 256)
            segments = [
                (i, min(i + 2048, n), hs[min(i + 2048, n)]) for i in range(0, n, 2048)
            ]
            targets[key] = (len(ids), segments, answer)
    assert len(targets) == 36
    return targets, archived, hashes


def validate(root, tag, targets, archived):
    folder = root / tag
    candidate = tag == TAGS[1]
    cfg = json.loads((folder / "config.json").read_text())["kv_transfer_config"]
    workers = cfg.get("v1_async_load_workers", 4)
    assert workers in (1, 4)
    if candidate:
        assert cfg.get("v1_async_stage_workers", workers) == 1
    events = read_lines(folder / "events.jsonl")
    versions = [e for e in events if e["event"] == "version"]
    hashes = (root / "engines.sha256").read_text().splitlines()
    assert [e["role"] for e in versions].count("SCHEDULER") == 2
    assert [e["role"] for e in versions].count("WORKER") == 2
    assert len(versions) == 4 and all(
        e["source_sha256"] == hashes[int(candidate)] for e in versions
    )
    assert all(
        (e["save"], e["load"], e["writers"], e["batch_publish"])
        == ((6, workers, 4, True) if candidate else (2, 4, 1, False))
        for e in versions
    )
    assert not (folder / "unexpected.sqlite").exists()
    initialization = [e for e in events if e["event"] == "init"]
    assert len(initialization) == 4 and all(
        e["backend"] == "Etcd3Client"
        and (e["chunk"], e["stride"], e["block"], e["compact"])
        == (256, 8, 16, candidate)
        for e in initialization
    )
    assert cfg["mem_cache_capacity_gb"] == 8 and not cfg["enable_prefetch"]
    batches = read_lines(folder / "batches.jsonl")
    assert len(batches) == 11
    assert [(b["task"], b["phase"]) for b in batches if b["task"] != "warmup"] == [
        (t, p) for p in PHASES for t in TASKS
    ]
    assert f"removed /fast/{tag}," in (root / "versions.log").read_text()
    digest = json.loads((root / f"{tag}.digest.json").read_text())
    all_stored = {}
    seen = set()
    all_bytes = 0
    for b in batches:
        assert b["tag"] == tag
        assert len(b["rows"]) == (1 if b["task"] == "warmup" else 4)
        cache = [
            e["stats"]
            for e in events
            if e["event"] == "cache" and b["started_at"] <= e["t"] <= b["ended_at"]
        ]
        b["memory_cache_cumulative"] = {k: cache[-1][k] for k in ("hits", "misses")}
        if b["task"] != "warmup":
            assert b["mode"] == (
                "restart" if b["phase"] == "restart-warm" else "initial"
            )
        for row in b["rows"]:
            rid = row["id"] + "-"
            (match,) = [
                e for e in events if e["event"] == "match" and e["req"].startswith(rid)
            ]
            assert match["local"] == 0 and [match["hit"]] == row["hits"]
            stores = []
            loads = []
            for e in events:
                if e["event"] != "meta":
                    continue
                for req, store, compact, tokens, slots, ranges in e["items"]:
                    if not req.startswith(rid):
                        continue
                    assert tokens == slots
                    if store:
                        (segment,) = ranges
                        start, end, h = segment
                        assert compact == candidate and tokens == (
                            end - start if compact else end
                        )
                        assert h not in all_stored
                        all_stored[h] = end - start
                        stores.append(tuple(segment))
                    else:
                        assert not compact and tokens == match["hit"]
                        loads.extend(map(tuple, ranges))
            if b["task"] == "warmup":
                continue
            key = (b["task"], b["phase"], row["sample_id"])
            assert key not in seen
            seen.add(key)
            length, segments, answer = targets[key]
            assert row["prompt_tokens"] == row["expected"] == length
            assert row["hits"] == ([0] if b["phase"] == "materialize" else [30720]), (
                key,
                row["hits"],
            )
            split = row["hits"][0] // 2048
            assert (
                sorted(stores) == segments[split:] and sorted(loads) == segments[:split]
            ), (key, stores[:1], segments[split : split + 1])
            assert (
                archived.exact_or_contains(row["output"], answer, b["task"])
                == row["correct"]
            )
            assert 0 < row["generated"] <= 96
    assert seen == set(targets)
    for h, length in all_stored.items():
        for layer in range(28):
            size, _ = digest[f"{h}/model.layers.{layer}.self_attn.attn.kvbin"]
            assert size == 19 + length * 2048
            all_bytes += size
    assert len(digest) == len(all_stored) * 28
    publication = None
    if candidate:
        publication = json.loads((folder / "publication.json").read_text())
        assert (
            publication["prefixes"] == len(all_stored)
            and publication["transactions"] > 0
        )
    metrics = {}
    for mode in ("initial", "restart"):
        mode_rows = [r for b in batches if b["mode"] == mode for r in b["rows"]]
        lines = (folder / f"{mode}.metrics.txt").read_text().splitlines()
        metrics[mode] = {}
        for key, value in {
            "num_preemptions_total": 0,
            "prefix_cache_hits_total": 0,
            "request_prompt_tokens_sum": sum(r["prompt_tokens"] for r in mode_rows),
            "request_generation_tokens_sum": sum(r["generated"] for r in mode_rows),
            "prompt_tokens_cached_total": sum(r["hits"][0] for r in mode_rows),
        }.items():
            (actual,) = [
                float(x.split()[-1]) for x in lines if x.startswith("vllm:" + key + "{")
            ]
            assert actual == value, (mode, key, actual, value)
            metrics[mode][key] = int(actual)
    return {
        "engine": hashes[int(candidate)],
        "digest_sha256": hashlib.sha256(
            (root / f"{tag}.digest.json").read_bytes()
        ).hexdigest(),
        "load_workers": workers,
        "metrics": metrics,
        "records": len(digest),
        "bytes": all_bytes,
        "publication": publication,
        "batches": [b for b in batches if b["task"] != "warmup"],
    }, digest


def stats(batches):
    rows = [r for b in batches for r in b["rows"]]
    seconds = sum(b["elapsed_ms"] for b in batches) / 1000
    times = [r["first_ms"] / 1000 for r in rows]
    return {
        "n": len(rows),
        "seconds": seconds,
        "rps": len(rows) / seconds,
        "first_median_s": st.median(times),
        "first_mean_s": st.mean(times),
        "correct": sum(r["correct"] for r in rows),
        "generated": sum(r["generated"] for r in rows),
        "length_limit": sum(r["finish"] == "length" for r in rows),
    }


def summarize(a, b):
    assert len(a) == len(b) > 0
    before, after = stats(a), stats(b)
    return {
        "radix021": before,
        "radix261218": after,
        "rps_pct": 100 * (after["rps"] / before["rps"] - 1),
        "first_drop_pct": 100
        * (1 - after["first_median_s"] / before["first_median_s"]),
        "faster_batches": sum(
            x["elapsed_ms"] > y["elapsed_ms"] for x, y in zip(a, b, strict=True)
        ),
    }


def report(root, tags):
    assert __debug__
    targets, archived, hashes = expected(root)
    intervals = busy_intervals((root / "priority.log").read_text().splitlines())
    assert (root / "monitor.stop").exists() and not (root / "guard.stop").exists()
    mem = dict(s.split() for s in (root / "memory.events").read_text().splitlines())
    assert int(mem["oom"]) == int(mem["oom_kill"]) == 0
    times = [
        (float(line.split(",")[0]), float(line.split(",")[1]))
        for line in (root / "gpu.csv").read_text().splitlines()
    ]
    result = {
        "inputs": hashes,
        "baseline": (root / "baseline.commit").read_text().strip(),
        "min_free_mib": min(v for _, v in times),
        "runs": {},
    }
    runs = result["runs"]
    digests = {}
    for tag in tags:
        runs[tag], digests[tag] = validate(root, tag, targets, archived)
        assert all(
            times[0][0] <= b["started_at"] < b["ended_at"] <= times[-1][0]
            for b in runs[tag]["batches"]
        )
    if len(tags) == 1:
        result["excluded"] = [
            [b["task"], b["phase"]]
            for b in runs[tags[0]]["batches"]
            if overlaps(b, intervals)
        ]
        return result
    old, new = TAGS
    cfg = json.loads((root / new / "config.json").read_text())["kv_transfer_config"]
    assert runs[new]["load_workers"] == (4 if cfg.get("v1_pinned_layer_load") else 1)
    assert digests[old].keys() == digests[new].keys()
    result["record_diff"] = sum(
        digests[old][k] != digests[new][k] for k in digests[old]
    )
    result.update(compare(runs[old]["batches"], runs[new]["batches"], intervals))
    return result


def compare(left, right, intervals):
    result = {}
    result["different_outputs"] = []
    result["different_grades"] = []
    result["excluded"] = []
    pairs = []
    for a, b in zip(left, right, strict=True):
        assert (a["task"], a["phase"]) == (b["task"], b["phase"])
        for x, y in zip(a["rows"], b["rows"], strict=True):
            assert all(
                x[k] == y[k]
                for k in ("input_sha", "sample_id", "prompt_tokens", "hits")
            )
            label = [a["task"], a["phase"], x["sample_id"]]
            if x["output"] != y["output"]:
                result["different_outputs"].append(label)
            if x["correct"] != y["correct"]:
                result["different_grades"].append(label)
        if overlaps(a, intervals) or overlaps(b, intervals):
            result["excluded"].append([a["task"], a["phase"]])
        else:
            pairs.append((a, b))
    groups = result["comparison"] = {}
    for task in (*TASKS, "all"):
        for phase in (*PHASES, "all"):
            selected = [
                (a, b)
                for a, b in pairs
                if (task == "all" or a["task"] == task)
                and (phase == "all" or a["phase"] == phase)
            ]
            if selected:
                groups[f"{task}/{phase}"] = summarize(*zip(*selected, strict=True))
    return result


def combine(main, extra):
    """Compare the four-loader run against the same reference, excluding no data."""
    old, new = TAGS
    result = report(main, TAGS)
    diagnostic = report(extra, [new])
    assert not result["excluded"] and not diagnostic["excluded"]
    assert result["inputs"] == diagnostic["inputs"]
    assert result["baseline"] == diagnostic["baseline"]
    one = result["runs"][new]
    four = diagnostic["runs"][new]
    assert one["engine"] == four["engine"] and (
        one["load_workers"],
        four["load_workers"],
    ) == (1, 4)
    assert (main / new / "cmd.json").read_bytes() == (
        extra / new / "cmd.json"
    ).read_bytes()
    cfg = json.loads((main / new / "config.json").read_text())
    cfg["kv_transfer_config"].update(v1_async_load_workers=4, v1_async_stage_workers=1)
    assert cfg == json.loads((extra / new / "config.json").read_text())
    diagnostic.update(compare(result["runs"][old]["batches"], four["batches"], []))
    a, b = [
        json.loads((path / f"{new}.digest.json").read_text()) for path in (main, extra)
    ]
    assert a.keys() == b.keys()
    diagnostic["record_diff"] = sum(a[k] != b[k] for k in a)
    for group in (result, diagnostic):
        for run in group["runs"].values():
            for batch in run["batches"]:
                for row in batch["rows"]:
                    row["output_sha256"] = hashlib.sha256(
                        row.pop("output").encode()
                    ).hexdigest()
    return {"main": result, "load4_vs_radix021": diagnostic}


if __name__ == "__main__":
    if sys.argv[1] == "--verify-inputs":
        verify_inputs(Path(sys.argv[2]))
    elif sys.argv[1] == "--combine":
        print(json.dumps(combine(Path(sys.argv[2]), Path(sys.argv[3])), indent=2))
    else:
        print(
            json.dumps(
                report(Path(sys.argv[1]), sys.argv[2:]), indent=2, ensure_ascii=False
            )
        )
