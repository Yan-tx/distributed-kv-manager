"""Compare the archived CPU samples and check that both runs used the same workload."""

import json
import sys
from pathlib import Path
from statistics import median


def compare(paths):
    engines = {}
    for filename, field, values in zip(
        paths, ["tokens", "c"], [(8192, 32768, 131072), (4, 8, 16)], strict=True
    ):
        rows = list(map(json.loads, Path(filename).read_text().splitlines()))
        for row in rows:
            engine = engines.setdefault(row["compact"], row["engine_sha256"])
            assert engine == row["engine_sha256"]
        assert len(engines) == len(set(engines.values())) == 2
        assert {r[field] for r in rows} == set(values)
        for value in values:
            a, b = [
                [r for r in rows if r[field] == value and r["compact"] == enabled]
                for enabled in (False, True)
            ]
            if field == "c":
                assert len(a) == len(b) == 6
                for x, y in zip(a, b, strict=True):
                    assert all(
                        x[k] == y[k]
                        for k in ("round", "steps", "ranges_sha256", "vllm")
                    )
                    assert sum(x["steps"]) == value * 8193
                before, after = [[r["ms"] for r in group] for group in (a, b)]
            else:
                assert len(a) == len(b) == 2
                before, after = [
                    [ms for r in group for ms in r["ms"]] for group in (a, b)
                ]
                assert len(before) == len(after) == 16
            left, right = median(before), median(after)
            print(
                f"{field}={value} radix021={left:.4f}ms radix261218={right:.4f}ms reduction={100 * (1 - right / left):.2f}%"
            )
    return engines


if __name__ == "__main__":
    assert __debug__
    compare(sys.argv[1:])
