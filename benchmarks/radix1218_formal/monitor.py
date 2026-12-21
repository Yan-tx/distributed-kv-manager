"""Sample GPU memory and the log filesystem. The client checks the cache disk separately."""

import ctypes
import shutil
import time
from pathlib import Path


class Mem(ctypes.Structure):
    _fields_ = [(k, ctypes.c_uint64) for k in ("total", "free", "used")]


lib = ctypes.CDLL("libnvidia-ml.so.1")
assert lib.nvmlInit_v2() == 0
device = ctypes.c_void_p()
assert lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)) == 0
m = Mem()
with Path("gpu.csv").open("a", buffering=1) as f:
    while not Path("monitor.stop").exists():
        assert lib.nvmlDeviceGetMemoryInfo(device, ctypes.byref(m)) == 0
        f.write(
            f"{time.time():.3f},{m.free / 2**20:.2f},{shutil.disk_usage('.').free / 2**20:.1f}\n"
        )
        time.sleep(0.25)
lib.nvmlShutdown()
