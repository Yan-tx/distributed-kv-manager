"""Use the archived request and scoring rules, validating the two vLLM 0.26 engines."""

import contextlib, hashlib, json, os, statistics, subprocess, threading, time
import pynvml as nv
import scbench_report as old
from runner import ARCH, KIT, G, save, lines, sha, SRC


def targets(model):
    old.TOKENIZER = model / "tokenizer.json"
    return old.expected(ARCH)


def requests(tag, batches):
    original = lines(ARCH / SRC[tag] / "batches.jsonl")
    assert len(original) == len(batches) == 11
    for ref, run in zip(original, batches, strict=True):
        for key in ("task", "phase", "mode"):
            assert ref[key] == run[key]
        for a, b in zip(ref["rows"], run["rows"], strict=True):
            for k in ("sample_id", "input_sha", "expected"):
                assert a[k] == b[k], (k, a[k], b[k])


def preflight(model, mode):
    import scbench_client as client
    from transformers import AutoTokenizer

    for line in (KIT / "base-model-fingerprints.txt").read_text().splitlines():
        digest, name = line.split()
        if mode == "once" or name.startswith("tokenizer"):
            assert sha(model / name) == digest, name
    checks, _, _ = targets(model)
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    for tag in SRC:
        original = lines(ARCH / SRC[tag] / "batches.jsonl")
        assert len(original) == 11
        for b in original:
            if b["task"] == "warmup":
                continue
            selected = [
                x for x in client.items if x["length_label"] == "32K" and x["task"] == b["task"]
            ]
            assert len(selected) == 4
            for row, r in zip(selected, b["rows"], strict=True):
                key = (b["task"], b["phase"], row["sample_id"])
                assert r["sample_id"] == row["sample_id"]
                body = client.payload(client.make(row, b["phase"]))
                assert hashlib.sha256(body).hexdigest() == r["input_sha"], key
                if tag == "base":
                    tokens = tok.apply_chat_template(
                        json.loads(body)["messages"], tokenize=True, add_generation_prompt=True
                    )
                    ids = tokens["input_ids"] if hasattr(tokens, "keys") else tokens
                    assert len(ids) == r["prompt_tokens"] == checks[key][0]
                    hashes = old.chain(ids[: (len(ids) - 1) // 16 * 16], 256)
                    assert all(hashes[end] == h for _, end, h in checks[key][1])
    print(
        "Verified original driver, 36 request bytes per version, token counts and segment hashes",
        flush=True,
    )
    if mode == "once":
        nv.nvmlInit()
        idle()


def card():
    return nv.nvmlDeviceGetHandleByIndex(0)


def idle():
    for _ in range(90):
        if nv.nvmlDeviceGetMemoryInfo(
            card()
        ).free > 65 * G and not nv.nvmlDeviceGetComputeRunningProcesses(card()):
            return
        time.sleep(1)
    raise RuntimeError("Expected an idle 80 GB GPU")


@contextlib.contextmanager
def monitor(out):
    gpu = card()
    info = nv.nvmlDeviceGetMemoryInfo(gpu)
    assert info.total >= 78 * G
    details = dict(
        gpu=str(nv.nvmlDeviceGetName(gpu)),
        uuid=str(nv.nvmlDeviceGetUUID(gpu)),
        driver=str(nv.nvmlSystemGetDriverVersion()),
        memory=info.total,
        cpus=sorted(os.sched_getaffinity(0)),
        mount=subprocess.check_output(
            ["findmnt", "-no", "SOURCE,FSTYPE,TARGET", "-T", str(out)], text=True
        ).strip(),
    )
    save(out / "machine.json", details)
    stop = threading.Event()
    errors = []

    def watch():
        try:
            with (out / "gpu.jsonl").open("x") as f:
                while True:
                    pids = [x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(gpu)]
                    f.write(
                        json.dumps(
                            dict(
                                time=time.time(),
                                pids=pids,
                                free=nv.nvmlDeviceGetMemoryInfo(gpu).free,
                            )
                        )
                        + "\n"
                    )
                    f.flush()
                    if stop.wait(1):
                        return
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=watch)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
    assert not errors, errors
    idle()


def validate_tag(out, tag, model):
    path = out / tag
    batches = lines(path / "batches.jsonl")
    requests(tag, batches)
    t, archived, _ = targets(model)
    result, digest = old.validate(out, tag, t, archived)
    events = lines(path / "events.jsonl")
    counts = []
    for b in batches:
        if b["phase"] == "warmup":
            continue
        if b["mode"] == "initial" and b["phase"] == "materialize":
            continue
        stats = [
            e
            for e in events
            if e["event"] == "cache" and b["started_at"] <= e["t"] <= b["ended_at"]
        ]
        counts.append((b["mode"], stats[-1]["whole_layers"], stats[-1]["whole_tokens"]))
    if tag == "opt":
        for mode in ["initial", "restart"]:
            warm = next(b for b in batches if b["mode"] == mode and b["task"] == "warmup")
            before = [
                e
                for e in events
                if e["event"] == "cache" and warm["started_at"] <= e["t"] <= warm["ended_at"]
            ][-1]
            for i, (_, count, tokens) in enumerate((x for x in counts if x[0] == mode), 1):
                expected = 4 * 28 * i
                assert count - before["whole_layers"] == expected, (mode, count, expected)
                assert tokens - before["whole_tokens"] == expected * 30720, (mode, tokens, expected)
    else:
        assert all(count == tokens == 0 for _, count, tokens in counts)
    print(tag, "validated 36 requests", counts, flush=True)
    save(
        path / "verified.json",
        dict(whole=counts, metrics=result["metrics"], digest=result["digest_sha256"]),
    )
    return result, digest


def summarize(a, b):
    out = old.summarize(a, b)
    for tag, bs in zip(SRC, (a, b), strict=True):
        rs = [r for batch in bs for r in batch["rows"]]
        assert all(0 < r["first_ms"] < r["total_ms"] for r in rs)
        tpot = [
            (r["total_ms"] - r["first_ms"]) / (r["generated"] - 1) for r in rs if r["generated"] > 1
        ]
        out[tag].update(
            e2e_ms=statistics.mean(r["total_ms"] for r in rs),
            ttft_ms=statistics.mean(r["first_ms"] for r in rs),
            tpot_ms=statistics.mean(tpot) if tpot else None,
            tpot_n=len(tpot),
        )
    return out


def finish(out, model):
    pairs = [validate_tag(out, tag, model) for tag in SRC]
    a, b = [p[0]["batches"] for p in pairs]
    da, db = [p[1] for p in pairs]
    traces = lines(out / "gpu.jsonl")
    assert traces[0]["time"] < a[0]["started_at"] < b[-1]["ended_at"] < traces[-1]["time"]
    intervals = [[x["time"] - 1.2, x["time"] + 1.2] for x in traces if len(x["pids"]) > 1]
    result = old.compare(a, b, intervals)
    result["kv_diff"] = sum(da.get(k) != db.get(k) for k in da.keys() | db.keys())
    result["summary"] = {}
    for phase in (*old.PHASES, "reuse", "all"):

        def take(rows):
            return [
                x
                for x in rows
                if phase == "all"
                or x["phase"] == phase
                or (phase == "reuse" and x["phase"] != "materialize")
            ]

        result["summary"][phase] = summarize(take(a), take(b))
    save(out / "summary.json", result)
    assert not result["excluded"], "GPU interference during a batch"
    if result["different_grades"] or result["different_outputs"] or result["kv_diff"]:
        (out / "REVIEW").write_text(
            "Inspect output or KV differences before interpreting performance.\n"
        )
    (out / "COMPLETE").write_text("72/72\n")
    print("Complete", result["summary"]["reuse"], flush=True)
