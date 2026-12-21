"""Sequentially run one layout per fresh vLLM server in a private container."""

import os
import shutil
import subprocess as sp
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("/exp")
FAST = Path("/fast")
SUITE = "warmup:0:1 short:0:5 c4:0:1 long:0:3 c4:1:3 c8:0:3 c16:0:3"
SMALL = "warmup:0:1 short:0:5"
DIAG = "warmup:0:1 c4:0:3 c8:0:3 c16:0:3"
VERSIONS = (
    "warmup:0:1 c4:0:1 c8:0:1 c16:0:1 c16:1:2 c8:1:2 c4:1:2 c4:2:3 c8:2:3 c16:2:3"
)
CASES = {
    "radix021": (256, 8, 0, VERSIONS),
    "radix261218": (256, 8, 1, VERSIONS),
    "on2": (256, 8, 1, SUITE),
    "off2": (256, 8, 0, SUITE),
    "coarse": (2048, 1, 0, SMALL),
    "dense": (256, 1, 0, SMALL),
    "off_fixed": (256, 8, 0, DIAG),
    "on_fixed": (256, 8, 1, DIAG),
}
URL = "http://127.0.0.1:8121/"


@contextmanager
def cache_directory(tag):
    """Only remove the storage tree exclusively created here, never the result tree."""
    if tag not in CASES:
        raise ValueError(tag)
    path = FAST / tag
    path.mkdir()
    try:
        yield
    finally:
        try:
            allocated = sum(
                f.stat().st_blocks * 512
                for f in path.rglob("*.kvlog")
                if not f.is_symlink()
            )
        finally:
            shutil.rmtree(path)
        print(f"removed {path}, KV logs occupied {allocated} bytes", flush=True)


def run(tag, nv, gpu):
    chunk, stride, flag, suite = CASES[tag]
    assert os.getenv("DKV_BENCH_FAST") == "1"
    verify_loads = os.getenv("DKV_BENCH_VERIFY_LOADS") == "1"
    if verify_loads:
        assert suite == VERSIONS
    assert (suite == DIAG or verify_loads) == (
        os.getenv("VLLM_BATCH_INVARIANT") == "1"
    )
    assert not (ROOT / tag).exists()
    if suite == VERSIONS:
        rounds = int(os.environ["DKV_VERSION_ROUNDS"])
        assert 1 <= rounds <= 3
        suite = " ".join(suite.split()[: 1 + 3 * rounds])
    for i in range(600 if tag in ("radix021", "radix261218") else 60):
        if nv.nvmlDeviceGetMemoryInfo(gpu).free > (65 << 30):
            break
        time.sleep(1)
    else:
        raise RuntimeError("GPU busy")
    print("starting", tag, time.ctime(), flush=True)
    with (ROOT / (tag + ".log")).open("w") as log:
        p = sp.Popen(
            [sys.executable, "/exp/launch.py", tag, str(chunk), str(stride), str(flag)],
            stdout=log,
            stderr=sp.STDOUT,
        )
        try:
            for i in range(150):
                if p.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    with urlopen(URL + "health", timeout=3) as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("server timeout")
            sp.run(
                [sys.executable, "-u", "/exp/client.py", tag, *suite.split()],
                check=True,
            )
            if suite in (SUITE, DIAG):
                sp.run(
                    [sys.executable, "-u", "/exp/client.py", tag, "repeat"], check=True
                )
            with urlopen(URL + "metrics", timeout=15) as resp:
                (ROOT / tag / "metrics.txt").write_bytes(resp.read())
        finally:
            p.terminate()
            p.wait(timeout=120)
    print("verifying", tag, time.ctime(), flush=True)
    if tag == "radix261218":
        sp.run(
            [sys.executable, "/exp/verify_publication.py", str(ROOT / tag)], check=True
        )
    sp.run(
        [sys.executable, "/exp/digest.py", str(ROOT / tag), "--fast"],
        check=True,
    )


def sequence(tags, run_case, *, compare_values=False):
    if compare_values and tuple(tags) not in (
        ("on2", "off2"),
        ("off_fixed", "on_fixed"),
    ):
        raise ValueError("Numeric comparison requires one matching pair")
    with ExitStack() as caches:
        for tag in tags:
            caches.enter_context(cache_directory(tag))
            run_case(tag)
            if not compare_values:
                caches.close()
        if compare_values:
            off, on = sorted(tags)
            result = sp.check_output([sys.executable, "/exp/delta.py", off, on])
            (ROOT / f"{off}_delta.json").write_bytes(result)


if __name__ == "__main__":
    import argparse

    import pynvml as nv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-values", action="store_true")
    parser.add_argument("tags", nargs="+", choices=CASES)
    args = parser.parse_args()
    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        sequence(
            args.tags, lambda tag: run(tag, nv, gpu), compare_values=args.compare_values
        )
    finally:
        nv.nvmlShutdown()
