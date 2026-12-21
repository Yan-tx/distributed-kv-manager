"""Audit two separately launched SCBench jobs. Keep all three tasks paired."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from scbench_report import PHASES, TAGS, TASKS, compare, read_lines, report, summarize


def verify_settings(left, right):
    """Compare the server flags and all settings except the known version deltas."""
    before, after = TAGS
    for name in ("cmd.json", "config.json"):
        old = (left / before / name).read_text().replace(before, after)
        expected = json.loads(old)
        if name == "config.json":
            expected["kv_transfer_config"].update(
                radix_append_write_workers=4,
                radix_compact_store_meta=True,
                v1_batch_publish=True,
                v1_async_save_workers=6,
                v1_async_load_workers=4,
                v1_async_stage_workers=1,
                v1_pinned_layer_load=True,
            )
        assert expected == json.loads((right / after / name).read_text()), name
    assert (left / "engines.sha256").read_text().splitlines()[0] == (
        right / "engines.sha256"
    ).read_text().splitlines()[0]


def reuse_passed(result):
    """Do not let a cold-start win or a faster task mask a regression."""
    if (
        result["different_outputs"]
        or result["different_grades"]
        or not result["identical_cache"]
    ):
        return False
    for phase in PHASES[1:]:
        group = result["comparison"].get(phase)
        if not group or group["faster_batches"] != len(TASKS):
            return False
        if group["rps_pct"] <= 0 or group["first_drop_pct"] <= 0:
            return False
    return True


def layer_times(folder, batches):
    """Wall time blocked in attention and sums of overlapping worker times."""
    path = folder / "loads.jsonl"
    if not path.is_file():
        return []
    trace = read_lines(path)
    out = []
    for b in batches:
        if b["phase"] == PHASES[0]:
            continue
        records = [e for e in trace if b["started_at"] <= e["t"] <= b["ended_at"]]
        loads = [e for e in records if e["event"] == "load_and_inject"]
        waits = [e for e in records if e["event"] == "wait_for_layer_load"]
        assert len(loads) == 112 and sum(e["futures"] for e in waits) == 112
        assert all(
            e["result"] in ("ok_chunked", "ok_packed") and e["chunks"] == 15
            for e in loads
        )
        assert all(e["tokens"] == 30720 for e in loads)
        for row in b["rows"]:
            subset = [e for e in loads if e["req"].startswith(row["id"] + "-")]
            assert len({e["layer"] for e in subset}) == 28
        sums = {
            key: sum(float(e.get(key, 0)) for e in loads)
            for key in (
                "batch_meta_ms",
                "batch_download_ms",
                "batch_deser_ms",
                "inject_ms",
                "elapsed_ms",
            )
        }
        out.append(
            {
                "task": b["task"],
                "phase": b["phase"],
                "results": dict(Counter(e["result"] for e in loads)),
                "worker_sums": sums,
                "wait_ms": sum(float(e["elapsed_ms"]) for e in waits),
                "layer0_wait_ms": sum(
                    float(e["elapsed_ms"]) for e in waits if ".layers.0." in e["layer"]
                ),
            }
        )
    return out


def audit_pair(left, right):
    verify_settings(left, right)
    before, after = TAGS
    source = report(left, [before])
    target = report(right, [after])
    assert (
        source["baseline"] == target["baseline"]
        and source["inputs"] == target["inputs"]
    )
    a = source["runs"][before]
    b = target["runs"][after]
    assert a["load_workers"] == b["load_workers"] == 4
    # Timings from different runs can have different contention windows.
    excluded = set(map(tuple, source["excluded"] + target["excluded"]))
    batches = [run["batches"] for run in (a, b)]
    result = compare(*batches, [])
    groups = result.pop("comparison")
    result["by_task"] = {
        f"{task}/{phase}": groups[f"{task}/{phase}"]
        for task in TASKS
        for phase in PHASES
        if (task, phase) not in excluded
    }
    result["excluded"] = sorted(excluded)
    keys = [
        set(json.loads((root / f"{tag}.digest.json").read_text()))
        for root, tag in zip((left, right), TAGS)
    ]
    assert keys[0] == keys[1]
    result["identical_cache"] = a["digest_sha256"] == b["digest_sha256"]
    result["inputs"] = source["inputs"]
    result["baseline"] = source["baseline"]
    result["runs"] = {before: a, after: b}
    result["min_free_mib"] = min(source["min_free_mib"], target["min_free_mib"])
    for run, path, name in zip((a, b), (left, right), TAGS, strict=True):
        run["trace"] = layer_times(path / name, run["batches"])
        for batch in run["batches"]:
            for row in batch["rows"]:
                row["output_sha256"] = hashlib.sha256(
                    row.pop("output").encode()
                ).hexdigest()
    result["comparison"] = {}
    for phase in (*PHASES, "reuse", "all"):

        def include(batch, phase=phase):
            if phase == "reuse":
                return batch["phase"] != PHASES[0]
            return phase == "all" or batch["phase"] == phase

        pair = [[entry for entry in rows if include(entry)] for rows in batches]
        if any((entry["task"], entry["phase"]) in excluded for entry in pair[0]):
            continue
        result["comparison"][phase] = summarize(*pair)
    result["reuse_passed"] = reuse_passed(result)
    return result


if __name__ == "__main__":
    result = audit_pair(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(result, indent=2))
    if "--require-gain" in sys.argv[3:] and not result["reuse_passed"]:
        raise SystemExit("Reuse speedup was not established for both phases.")
