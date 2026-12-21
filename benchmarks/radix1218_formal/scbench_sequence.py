"""SCBench32 archived questions in four-request batches with an actual restart."""

import os
import subprocess as sp
import sys
import time
from urllib.request import urlopen

import pynvml as nv
from sequence import CASES, ROOT, URL, cache_directory


def serve(tag, restart, gpu):
    for _ in range(600):
        if nv.nvmlDeviceGetMemoryInfo(gpu).free > (
            65 << 30
        ) and not nv.nvmlDeviceGetComputeRunningProcesses(gpu):
            break
        time.sleep(1)
    else:
        raise RuntimeError("No idle GPU before server start")
    name = "restart" if restart else "initial"
    print(tag, name, "launch", time.time(), flush=True)
    with (ROOT / f"{tag}.{name}.log").open("w") as log:
        p = sp.Popen(
            [sys.executable, "/exp/launch.py", tag, *map(str, CASES[tag][:3])],
            stdout=log,
            stderr=sp.STDOUT,
            env=dict(os.environ, DKV_SCBENCH_RESTART=str(int(restart))),
        )
        try:
            for _ in range(180):
                if p.poll() is not None:
                    raise RuntimeError(f"{tag} exited")
                try:
                    with urlopen(URL + "health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("Server startup timeout")
            sp.run(
                [sys.executable, "-u", "/exp/scbench_client.py", tag, name], check=True
            )
            with urlopen(URL + "metrics", timeout=20) as response:
                (ROOT / tag / f"{name}.metrics.txt").write_bytes(response.read())
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=120)


if __name__ == "__main__":
    assert os.environ["DKV_BENCH_FAST"] == "1"
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    try:
        for tag in sys.argv[1:]:
            assert tag in ("radix021", "radix261218")
            with cache_directory(tag):
                serve(tag, False, gpu)
                serve(tag, True, gpu)
                print("Checking logs", tag, flush=True)
                if tag == "radix261218":
                    sp.run(
                        [sys.executable, "/exp/verify_publication.py", str(ROOT / tag)],
                        check=True,
                    )
                sp.run(
                    [sys.executable, "/exp/digest.py", str(ROOT / tag), "--fast"],
                    check=True,
                )
    finally:
        nv.nvmlShutdown()
