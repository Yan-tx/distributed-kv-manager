"""Measure scheduler metadata construction in one isolated source tree per process."""

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]).resolve()
compact = bool(int(sys.argv[2]))
bench = Path(__file__).resolve().parents[1]
os.environ["DKV_BENCH_SOURCE"] = str(root)
sys.path.insert(1, str(bench))
import dkv_store_meta as meta

logging.disable(logging.WARNING)
assert Path(meta.v1_engine.__file__).resolve().is_relative_to(root)
meta.ROOT = root
for length in (8192, 32768, 131072):
    with meta.isolated(16, 256, 8, compact) as core:
        timings = []
        for i in range(10):
            (row,) = meta.measure(core, length, length, "cold", True)
            assert row["stores"] == length // 2048
            assert row["ranges"] == [(p, p + 2048) for p in range(0, length, 2048)]
            assert (
                row["slot_elements"]
                == row["token_elements"]
                == (length if compact else sum(range(2048, length + 1, 2048)))
            )
            if i >= 2:
                timings.append(round(row["build_ms"], 5))
        print(
            json.dumps(
                {
                    "tokens": length,
                    "compact": compact,
                    "engine_sha256": hashlib.sha256(
                        Path(meta.v1_engine.__file__).read_bytes()
                    ).hexdigest(),
                    "elements": row["slot_elements"],
                    "ms": timings,
                    "median_ms": median(timings),
                }
            ),
            flush=True,
        )
