"""Reserve cooperative GPU locks and detect overlap without signaling peers."""

import ctypes as ct
import fcntl
import os
import re
import stat
import subprocess
import time
from pathlib import Path

# Existing user-owned coordination files on ms-lab4. Never create a lock
# claiming to provide exclusivity on machines that do not use these paths.
LOCKS = ("ftsa-a100.lock", "sparse-abft-a100-gpu.lock", "sparse-abft-local-gpu0.lock")


def reserve(directory, command):
    """Hand locks to the runner. Process exit, including interruption, releases them."""
    handles = []
    try:
        for name in LOCKS:
            path = directory / name
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                continue
            handles.append(fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                raise ValueError(f"Unexpected GPU lock file {path}")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.set_inheritable(fd, True)
            print(f"Reserved {path}", flush=True)
        if not handles:
            print("No cooperative GPU locks found. Monitoring only.", flush=True)
        os.execvpe(command[0], command, dict(os.environ, DKV_GPU_PRIORITY="1"))
    finally:
        for fd in handles:
            os.close(fd)


class Process(ct.Structure):
    _fields_ = [
        ("pid", ct.c_uint),
        ("used", ct.c_uint64),
        ("instance", ct.c_uint),
        ("compute_instance", ct.c_uint),
    ]


def foreign_pids(lib, device, container):
    procs = (Process * 128)()
    count = ct.c_uint(len(procs))
    code = lib.nvmlDeviceGetComputeRunningProcesses_v3(device, ct.byref(count), procs)
    if code:
        raise RuntimeError(f"Could not enumerate GPU processes ({code})")
    for process in procs[: count.value]:
        try:
            group = Path(f"/proc/{process.pid}/cgroup").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if container not in group:
            yield process.pid


def guard(lib, device, container, *, priority=False):
    if not re.fullmatch("[a-f0-9]{64}", container):
        raise ValueError("Expected the full ID of the experiment container")
    previous = None
    while not Path("monitor.stop").exists():
        try:
            other = sorted(foreign_pids(lib, device, container))
            if priority and other != previous:
                with Path("priority.log").open("a") as log:
                    print(f"{time.time():.3f} other_compute_pids={other}", file=log)
                previous = other
            if priority or not other:
                time.sleep(1)
                continue
            reason = f"Another GPU task started: {other}"
        except (OSError, RuntimeError) as error:
            reason = str(error)
        Path("guard.stop").write_text(reason)
        if not Path("monitor.stop").exists():
            # Never signal any of the competing processes.
            subprocess.run(["docker", "stop", "-t", "2", container], check=False)
        raise RuntimeError(reason)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "--reserve":
        reserve(Path("/tmp"), sys.argv[2:])
    lib = ct.CDLL("libnvidia-ml.so.1")
    assert lib.nvmlInit_v2() == 0
    device = ct.c_void_p()
    assert lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)) == 0
    try:
        guard(lib, device, sys.argv[1], priority=os.getenv("DKV_GPU_PRIORITY") == "1")
    finally:
        lib.nvmlShutdown()
