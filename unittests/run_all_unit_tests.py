from __future__ import annotations

import argparse
import sys
import time
import unittest
from pathlib import Path


class Tee:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run all DKV unit tests under unittests/."
    )
    parser.add_argument(
        "--pattern",
        default="test_*.py",
        help="unittest discovery pattern. Default: test_*.py",
    )
    parser.add_argument(
        "--start-dir",
        default="unittests",
        help="test discovery root. Default: unittests",
    )
    parser.add_argument(
        "--verbosity",
        type=int,
        default=2,
        help="unittest verbosity. Default: 2",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"all_unit_tests_{time.strftime('%Y%m%d_%H%M%S')}.log"

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with log_path.open("w", encoding="utf-8") as log_file:
        tee = Tee(original_stdout, log_file)
        sys.stdout = tee
        sys.stderr = tee
        try:
            print(f"DKV_UNIT_TEST_RUN repo={repo_root}")
            print(f"DKV_UNIT_TEST_RUN start_dir={args.start_dir}")
            print(f"DKV_UNIT_TEST_RUN pattern={args.pattern}")
            print(f"DKV_UNIT_TEST_RUN log={log_path}")
            print("=" * 88)

            suite = unittest.defaultTestLoader.discover(
                start_dir=str(repo_root / args.start_dir),
                pattern=args.pattern,
                top_level_dir=str(repo_root),
            )
            result = unittest.TextTestRunner(
                stream=tee,
                verbosity=args.verbosity,
            ).run(suite)
            print("=" * 88)
            print(
                "DKV_UNIT_TEST_SUMMARY "
                f"tests={result.testsRun} failures={len(result.failures)} "
                f"errors={len(result.errors)} skipped={len(result.skipped)}"
            )
            print(f"DKV_UNIT_TEST_LOG {log_path}")
            return 0 if result.wasSuccessful() else 1
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    raise SystemExit(main())
