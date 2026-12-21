"""One paired SCBench round, or a disjoint four-request CUDA wiring check."""

import os, sys, json, time, signal, shutil, subprocess as sp, socket, hashlib, urllib.request, fcntl
from pathlib import Path
from contextlib import contextmanager
from importlib.metadata import version

KIT = Path(__file__).resolve().parent
ARCH = KIT / "archive"
SRC = {"base": "radix021", "opt": "radix261218"}
URL = "http://127.0.0.1:18540"
G = 1 << 30
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(url):
    if url.startswith(URL) and os.getenv("SC_SMOKE_UDS"):
        return local_http(url[len(URL) :])
    with OPENER.open(url, timeout=5) as c:
        return c.read()


def local_http(path, data=None):
    """The laptop's WSL loopback may reject connections to uvicorn's TCP socket."""
    from http.client import HTTPConnection

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(180 if data else 5)
        sock.connect(os.environ["SC_SMOKE_UDS"])
        client = HTTPConnection("localhost")
        client.sock = sock
        client.request("POST" if data else "GET", path, data, {"Content-Type": "application/json"})
        res = client.getresponse()
        body = res.read()
        if res.status != 200:
            raise RuntimeError(body[:512])
        return body


def wait(p, url, seconds, log):
    for _ in range(seconds * 2):
        if p.poll() is not None:
            raise RuntimeError(f"Service exited, see {log}")
        try:
            if get(url) is not None:
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(log)


@contextmanager
def process(cmd, log, env=None):
    with log.open("xb") as f:
        p = sp.Popen(
            cmd, env=env, cwd=log.parent, stdout=f, stderr=sp.STDOUT, start_new_session=True
        )
        try:
            yield p
            if p.poll() is not None:
                raise RuntimeError(f"Service exited, see {log}")
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=120)
                except sp.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGTERM)
                    try:
                        p.wait(timeout=12)
                    except sp.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait(timeout=15)
                    raise RuntimeError(f"Shutdown timeout {log}")


@contextmanager
def etcd(out):
    for port in [2379, 2380, 18540]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    client = "http://127.0.0.1:2379"
    peer = "http://127.0.0.1:2380"
    log = out / "etcd.log"
    with process(
        [
            str(KIT / "bin/etcd"),
            "--data-dir",
            str(out / "etcd.data"),
            "--log-level",
            "warn",
            "--listen-client-urls",
            client,
            "--advertise-client-urls",
            client,
            "--listen-peer-urls",
            peer,
            "--initial-advertise-peer-urls",
            peer,
            "--initial-cluster",
            "default=" + peer,
        ],
        log,
    ) as p:
        wait(p, client + "/health", 30, log)
        assert json.loads(get(client + "/version"))["etcdserver"] == "3.5.15"
        import etcd3

        conn = etcd3.client()
        assert conn.status().version == "3.5.15"
        assert not list(conn.get_prefix("/r1218/"))
        assert conn.transaction([], [conn.transactions.put("/sc026/ready", b"yes")], [])[0]
        assert conn.get("/sc026/ready")[0] == b"yes"
        conn.close()
        print("Live etcd 3.5.15 transaction OK", flush=True)
        yield


def config(tag, folder):
    repo = KIT / tag
    cfg = read(ARCH / SRC[tag] / "config.json")
    kv = cfg["kv_transfer_config"]
    assert kv["etcd_endpoints"] == ["127.0.0.1:2379"] and not kv["enable_prefetch"]
    for key in [
        "storage_dir",
        "local_dir",
        "ssd_cache_dir",
        "crail_dir",
        "remote_dir",
        "dkv_storage_path",
    ]:
        path = folder / ("kv" if key == "dkv_storage_path" else key)
        path.mkdir(exist_ok=True)
        kv[key] = str(path)
    assert (
        len((kv["dkv_storage_path"] + "/" + "a" * 64).encode()) <= 128
    ), "Use a shorter output path"
    for k, path in kv["radix_chunk_punct_token_ids"].items():
        assert (repo / path).is_file()
        kv["radix_chunk_punct_token_ids"][k] = str(repo / path)
    kv["v1_packed_load_mib"] = 16
    return cfg


def launch(tag, folder, model, mini):
    repo = KIT / tag
    cmd = read(ARCH / SRC[tag] / "cmd.json")
    cmd = [sys.executable, "-u", "-m", "vllm.entrypoints.cli.main", "serve", str(model)] + cmd[
        cmd.index("--served-model-name") :
    ]
    cmd[cmd.index("--port") + 1] = "18540"
    transfer = json.loads(cmd[-1])
    transfer["kv_connector_extra_config"]["config_path"] = str(folder / "config.json")
    cmd[-1] = json.dumps(transfer)
    cmd += ["--disable-hybrid-kv-cache-manager", "--shutdown-timeout", "20"]
    if mini:
        if os.getenv("SC_SMOKE_UDS"):
            cmd += ["--uds", os.environ["SC_SMOKE_UDS"]]
        for k, val in [
            ("max-model-len", 8192),
            ("max-num-batched-tokens", 2048),
            ("kv-cache-memory-bytes", 2 * G),
            ("gpu-memory-utilization", 0.75),
        ]:
            cmd[cmd.index("--" + k) + 1] = str(val)
    else:
        cmd += [
            "--hf-overrides",
            json.dumps(
                dict(
                    rope_parameters=dict(
                        rope_type="yarn",
                        factor=4.0,
                        original_max_position_embeddings=32768,
                        rope_theta=1000000,
                    )
                )
            ),
        ]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("VLLM_", "DKV_", "KV_", "MOCK_ETCD", "DISTRIBUTED_KV", "ETCD_", "PYTHONPATH")
        )
    }
    env.update(
        PYTHONPATH=f"{KIT}:{repo}:{KIT}/deps:{ARCH}",
        DKV_AUTO_INJECT="0",
        DKV_KV_LAYOUT="flash026",
        DKV_MEASUREMENT_FILE=str(folder / "events.jsonl"),
        MOCK_ETCD_DB=str(folder / "unexpected.sqlite"),
        DKV_META_ACCESS_UPDATE_INTERVAL_SEC="0",
        DKV_META_HASH_EXISTS_TTL_MISS_SEC="0",
        DKV_PROBE_TRACE="0",
        DKV_TTFT_TRACE="0",
        DKV_BENCH_VERIFY_LOADS="1" if mini else "0",
        HF_HUB_OFFLINE="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_BATCH_INVARIANT="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        SC_OUT=str(folder.parent),
    )
    return cmd, env


def tiny(phase):
    import concurrent.futures as cf

    def req(i):
        ids = [198 + i, 421, 497, 315, 264, 446, 814, 198] * 256 + [421 + phase, 1234, 400]
        obj = dict(model="qwen", prompt=ids, max_tokens=5, ignore_eos=True, temperature=0)
        r = urllib.request.Request(
            URL + "/v1/completions",
            data=json.dumps(obj).encode(),
            headers={"Content-Type": "application/json"},
        )
        if os.getenv("SC_SMOKE_UDS"):
            x = json.loads(local_http("/v1/completions", r.data))
        else:
            with OPENER.open(r, timeout=180) as resp:
                x = json.load(resp)
        assert x["usage"]["prompt_tokens"] == 2051 and x["usage"]["completion_tokens"] == 5, x
        return x["choices"][0]["text"]

    with cf.ThreadPoolExecutor(4) as pool:
        return list(pool.map(req, range(4)))


def smoke_check(folder, tag):
    ev = lines(folder / "events.jsonl")
    matches = [e["hit"] for e in ev if e["event"] == "match"]
    print(tag, "hits", matches, flush=True)
    assert matches == [0] * 4 + [2048] * 8
    if tag == "opt":
        assert len([e for e in ev if e["event"] == "verified_load"]) == 8 * 28
        print(tag, "224 CUDA layer reads byte-verified", flush=True)


def check_init(folder, tag, epoch):
    assert not (folder / "unexpected.sqlite").exists()
    ev = lines(folder / "events.jsonl")
    init = [e for e in ev if e["event"] == "init"]
    copies = 1 if epoch == "initial" else 2
    assert len(init) == 2 * copies and all(e["backend"] == "Etcd3Client" for e in init), init
    regs = [e for e in ev if e["event"] == "registered"]
    assert len(regs) == copies and all(e["layers"] == 28 and e["staging"] for e in regs), regs
    versions = [e for e in ev if e["event"] == "version"]
    expected = (2, 4, 1, False) if tag == "base" else (6, 4, 4, True)
    assert len(versions) == 2 * copies and all(
        (e["save"], e["load"], e["writers"], e["batch_publish"]) == expected for e in versions
    ), versions
    assert all(
        e["source_sha256"]
        == (folder.parent / "engines.sha256").read_text().splitlines()[int(tag == "opt")]
        for e in versions
    )


def run_tag(tag, out, model, mini):
    d = out / tag
    d.mkdir()
    cfg = config(tag, d)
    save(d / "config.json", cfg)
    cmd, env = launch(tag, d, model, mini)
    save(d / "cmd.json", cmd)
    for epoch in ["initial", "restart"]:
        assert read(d / "config.json") == cfg
        log = d / f"{epoch}.log"
        if mini and "--uds" in cmd:
            uds = str(d / (epoch + ".sock"))
            os.environ["SC_SMOKE_UDS"] = env["SC_SMOKE_UDS"] = uds
            cmd[cmd.index("--uds") + 1] = uds
            save(d / f"{epoch}.cmd.json", cmd)
        if not mini:
            from audit026 import idle

            idle()
        print(tag, epoch, "starting", time.ctime(), flush=True)
        with process(cmd, log, env) as p:
            wait(p, URL + "/health", 600, log)
            check_init(d, tag, epoch)
            if mini:
                if epoch == "initial":
                    save(d / "cold.json", tiny(0))
                    time.sleep(2)
                    save(d / "same.json", tiny(1))
                else:
                    save(d / "restart.json", tiny(2))
            else:
                sp.run(
                    [sys.executable, "-Bu", str(KIT / "scbench_client.py"), tag, epoch],
                    env=env,
                    check=True,
                    cwd=d,
                )
            (d / f"{epoch}.metrics.txt").write_bytes(get(URL + "/metrics"))
        check_init(d, tag, epoch)
        text = log.read_text(errors="replace")
        for issue in [
            "DKV incomplete",
            "Could not stage a KV write",
            "Could not confirm append",
            "CUDA out of memory",
            "Append batch write failed",
            "Could not preallocate pinned",
        ]:
            assert issue not in text, (issue, log)
    if mini:
        smoke_check(d, tag)
    else:
        if tag == "opt":
            sp.run(
                [sys.executable, "-B", str(KIT / "verify_publication.py"), str(d)],
                env=env,
                check=True,
            )
        sp.run(
            [sys.executable, "-B", str(KIT / "digest.py"), str(d), "--fast"], env=env, check=True
        )
        from audit026 import validate_tag

        validate_tag(out, tag, model)


@contextmanager
def cpu_set(tag, out):
    """Respect the instance cpuset. Pin the candidate to GPU-local CPUs if available."""
    import pynvml as nv

    allowed = os.sched_getaffinity(0)
    pci = nv.nvmlDeviceGetPciInfo(nv.nvmlDeviceGetHandleByIndex(0)).busId
    bus = pci.decode() if isinstance(pci, bytes) else pci
    path = Path("/sys/bus/pci/devices") / bus.lower()[-12:] / "local_cpulist"
    local = set()
    if path.is_file():
        for part in path.read_text().strip().split(","):
            bounds = list(map(int, part.split("-")))
            local.update(range(bounds[0], bounds[-1] + 1))
    usable = allowed & local
    chosen = sorted(usable if tag == "opt" and len(usable) >= min(len(allowed), 12) else allowed)[
        :12
    ]
    save(
        out / (tag + ".affinity.json"),
        dict(local=sorted(local), allowed=sorted(allowed), chosen=chosen),
    )
    try:
        os.sched_setaffinity(0, chosen)
        yield
    finally:
        os.sched_setaffinity(0, allowed)


def main(mode, model, out):
    assert __debug__ and mode in ("smoke", "once", "check")
    assert version("torch").split("+")[0] == "2.11.0" and version("vllm") == "0.26.0"
    mini = mode == "smoke"
    if mini and "microsoft" in os.uname().release.lower():
        os.environ["SC_SMOKE_UDS"] = str(out / "vllm.sock")
    else:
        os.environ.pop("SC_SMOKE_UDS", None)
    with open("/tmp/radix026-scbench.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not mini:
            from audit026 import preflight, monitor, finish

            preflight(model, mode)
        out.mkdir()
        shutil.copyfile(KIT / "SHA256SUMS", out / "SHA256SUMS")
        shutil.copyfile(KIT / "revisions.json", out / "revisions.json")
        (out / "engines.sha256").write_text(
            "".join(
                sha(KIT / tag / "distributed_kv_manager/engine/v1/v1_engine.py") + "\n"
                for tag in SRC
            )
        )
        with etcd(out):
            if mode == "check":
                return
            if mini:
                for tag in sys.argv[4:] or ["opt", "base"]:
                    run_tag(tag, out, model, True)
                return
            assert shutil.disk_usage(out).free > 61 * G
            with monitor(out):
                for tag in SRC:
                    with cpu_set(tag, out):
                        run_tag(tag, out, model, False)
            finish(out, model)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
