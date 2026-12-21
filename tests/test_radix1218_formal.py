"""Fast checks for the formal results reader. No GPU, service or model required."""

import hashlib
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "radix1218_formal"))
import sequence
from analyze import compare, stats
from digest import HEADER, REF, verify
from scbench_report import stats as scbench_stats
from scbench_reuse import reuse_passed
from strict_log import Log
from version_report import busy_intervals, paired, select_pairs


class LogTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "layer.0.kvlog"
        data = b"KVBN" + b"123" * 10
        self.size = len(data)
        self.sha = hashlib.sha256(data).hexdigest()
        self.crc = zlib.crc32(data)
        self.offset = HEADER.size + 1
        self.record = HEADER.pack(b"APND", 1, 1, len(data), self.crc) + b"a" + data

    def alias(self, offset):
        ref = REF.pack(b"AREF", offset, self.size, self.crc)
        return HEADER.pack(b"APND", 1, 1, len(ref), 0) + b"b" + ref

    def test_backreference(self):
        self.path.write_bytes(self.record + self.alias(self.offset))
        self.assertEqual(
            list(verify(self.path)), [(k, [self.size, self.sha]) for k in ("a", "b")]
        )

    def test_partial_segment_and_alias_sizes(self):
        self.path.write_bytes(self.record + self.alias(self.offset))
        keys = {"a", "b"}
        log = Log(self.path)
        log.scan(keys, sizes=dict.fromkeys(keys, self.size))
        self.assertEqual(log.entries["a"], log.entries["b"])
        with self.assertRaises(AssertionError):
            Log(self.path).scan(keys)
        for bad in keys:
            sizes = dict.fromkeys(keys, self.size)
            sizes[bad] += 1
            with self.assertRaises(AssertionError):
                Log(self.path).scan(keys, sizes=sizes)

    def test_corruption_truncation_and_unknown_target(self):
        for invalid in (
            self.record[:-1],
            self.record[:-1] + b"X",
            self.record + self.alias(self.offset + 1),
        ):
            with self.subTest(size=len(invalid)):
                self.path.write_bytes(invalid)
                with self.assertRaises((AssertionError, KeyError)):
                    list(verify(self.path))


class SCBenchTest(unittest.TestCase):
    def test_reuse_requires_both_phases_and_all_tasks(self):
        good = {"faster_batches": 3, "rps_pct": 5, "first_drop_pct": 2}
        groups = {"same-instance": good, "restart-warm": good}
        result = {
            "comparison": groups,
            "identical_cache": True,
            "different_outputs": [],
            "different_grades": [],
        }
        self.assertTrue(reuse_passed(result))
        self.assertFalse(reuse_passed(dict(result, identical_cache=False)))
        self.assertFalse(reuse_passed(dict(result, different_outputs=["one"])))
        for phase in ("same-instance", "restart-warm"):
            groups.pop(phase)
            self.assertFalse(reuse_passed(result))
            for change in (
                {"faster_batches": 2},
                {"rps_pct": 0},
                {"first_drop_pct": -1},
            ):
                groups[phase] = dict(good, **change)
                self.assertFalse(reuse_passed(result))
            groups[phase] = good

    def test_measured_throughput_and_first_response(self):
        def row(ms, finish="stop"):
            return {"first_ms": ms, "finish": finish, "correct": True, "generated": 1}

        metrics = scbench_stats(
            [
                {"elapsed_ms": 1000, "rows": [row(100), row(300)]},
                {"elapsed_ms": 3000, "rows": [row(200), row(2000, "length")]},
            ]
        )
        self.assertEqual(metrics["rps"], 1)
        self.assertEqual(metrics["first_median_s"], 0.25)
        self.assertEqual(metrics["length_limit"], 1)


class CacheCleanupTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.fast = self.root / "fast"
        self.fast.mkdir()
        override = patch.multiple(sequence, FAST=self.fast, ROOT=self.root)
        override.start()
        self.addCleanup(override.stop)

    def write_cache(self, tag):
        remote = self.fast / tag / "remote_dir"
        remote.mkdir()
        (remote / "layer.27.kvlog").write_bytes(b"KVBN")
        (self.root / f"{tag}.digest.json").write_bytes(b"{}")

    def test_delete_before_next_run_and_keep_digests(self):
        def run(tag):
            self.assertEqual(list(self.fast.iterdir()), [self.fast / tag])
            self.write_cache(tag)

        sequence.sequence(["on2", "off2"], run)
        self.assertFalse(list(self.fast.iterdir()))
        self.assertEqual(len(list(self.root.glob("*.digest.json"))), 2)

    def test_preserve_unrelated_and_preexisting_storage(self):
        keep = self.fast / "dense"
        keep.mkdir()
        sentinel = keep / "layer.0.kvlog"
        sentinel.write_bytes(b"other run")
        with self.assertRaises(FileExistsError):
            sequence.sequence(["dense"], self.write_cache)
        with self.assertRaises(ValueError):
            sequence.sequence(["../dense"], self.write_cache)

        def interrupted(tag):
            self.write_cache(tag)
            (self.fast / tag / "linked").symlink_to(keep, target_is_directory=True)
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            sequence.sequence(["coarse"], interrupted)
        self.assertFalse((self.fast / "coarse").exists())
        self.assertEqual(sentinel.read_bytes(), b"other run")

    def test_pair_deleted_after_comparison_or_failure(self):
        def compare_pair(command):
            for tag in ("on2", "off2"):
                self.assertTrue(
                    (self.fast / tag / "remote_dir/layer.27.kvlog").is_file()
                )
            self.assertEqual(command[-2:], ["off2", "on2"])
            return b"{}"

        with patch.object(sequence.sp, "check_output", side_effect=compare_pair):
            sequence.sequence(["on2", "off2"], self.write_cache, compare_values=True)
        self.assertEqual((self.root / "off2_delta.json").read_bytes(), b"{}")
        self.assertFalse(list(self.fast.iterdir()))
        with (
            patch.object(sequence.sp, "check_output", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            sequence.sequence(
                ["off_fixed", "on_fixed"], self.write_cache, compare_values=True
            )
        self.assertFalse(list(self.fast.iterdir()))


class VersionComparisonTest(unittest.TestCase):
    @staticmethod
    def batch(c, elapsed, phase="cold"):
        return {
            "phase": phase, "c": c, "r": 0, "hit": 0, "stores": 4 * c,
            "loads": 0, "n": 8192, "elapsed_ms": elapsed,
            "rows": [{"idx": i, "ttft_ms": elapsed / 2} for i in range(c)],
        }

    def test_aggregate_by_elapsed_time_and_per_request_wait(self):
        a = [self.batch(4, 1000), self.batch(8, 3000)]
        b = [self.batch(4, 1200), self.batch(8, 2000)]
        b[0]["rows"].reverse()
        result = paired(a, b)
        self.assertEqual(result["radix021"]["rps"], 3)
        self.assertEqual(result["radix261218"]["rps"], 3.75)
        self.assertEqual(result["radix261218"]["first_ms"], 1000)
        self.assertEqual(result["rps_gain_pct"], 25)
        self.assertEqual(result["faster_batches"], 1)

    def test_refuse_mismatched_batches(self):
        source = self.batch(4, 1000)
        other = self.batch(4, 500)
        with self.assertRaises(AssertionError):
            paired([source], [dict(other, hit=8192)])
        with self.assertRaises(AssertionError):
            paired([source], [dict(other, phase="fork")])
        other["rows"][0]["idx"] = 99
        with self.assertRaises(AssertionError):
            paired([source], [other])

    def test_drop_whole_round_of_both_versions_if_any_batch_overlaps(self):
        intervals = busy_intervals([
            "0 other_compute_pids=[]",
            "10 other_compute_pids=[90]",
            "12 other_compute_pids=[]",
        ])
        rows = {}
        for offset, version in enumerate(("old", "new")):
            rows[version] = []
            for r in range(2):
                for i, phase in enumerate(("cold", "full", "fork")):
                    start = 1 + 7 * r + i + 20 * offset
                    rows[version].append(dict(self.batch(4, 1000, phase), r=r,
                                              started_at=start, ended_at=start + 1))
        removed, included = select_pairs(rows, intervals)
        self.assertEqual(removed, [(4, 1)])
        for subset in included.values():
            self.assertEqual([x["r"] for x in subset], [0, 0, 0])
        with self.assertRaises(ValueError):
            busy_intervals([])

    def test_schedule_covers_each_concurrency_three_times(self):
        self.assertEqual(sequence.CASES["radix021"][:3], (256, 8, 0))
        self.assertEqual(sequence.CASES["radix261218"][:3], (256, 8, 1))
        for tag in ("radix021", "radix261218"):
            selectors = sequence.CASES[tag][-1].split()
            self.assertEqual(selectors.pop(0), "warmup:0:1")
            self.assertEqual(sorted(selectors), [
                f"c{c}:{r}:{r+1}" for c in (16, 4, 8) for r in range(3)
            ])


class ComparisonTest(unittest.TestCase):
    def test_scheduling_and_output_are_independent(self):
        index = {"a": ["1.cold", 0, 2048], "b": ["2.cold", 0, 2048]}
        a = (
            {},
            {"1.full": [1]},
            index,
            {"a/L": "p", "b/L": "q"},
            {"1.cold": [4], "2.cold": [4]},
        )
        b = (
            {},
            {"1.full": [2]},
            index,
            {"a/L": "p", "b/L": "r"},
            {"1.cold": [4], "2.cold": [3, 1]},
        )
        diff = compare(a, b)
        self.assertEqual(diff["output_diff"], {"1.full": [[1], [2]]})
        self.assertEqual(diff["by_request"], {"2.cold": 1})
        self.assertEqual(diff["same_grouping"], 1)
        self.assertEqual(diff["differences_with_same_grouping"], 0)
        b[3]["a/L"] = "s"
        self.assertEqual(compare(a, b)["differences_with_same_grouping"], 1)
        with self.assertRaises(AssertionError):
            compare(a, ({}, b[1], {}, b[3], b[4]))

    def test_first_token_distribution_and_throughput(self):
        def batch(times, elapsed):
            return {
                "label": "c4",
                "phase": "cold",
                "elapsed_ms": elapsed,
                "build_ms": 1,
                "stores": 16,
                "elements": 32768,
                "rows": [{"hit": 0, "ttft_ms": t, "match_ms": 1} for t in times],
            }

        (result,) = stats([batch([1, 1, 2, 4], 1000), batch([3, 3, 5, 100], 3000)])
        self.assertEqual(result["first_ms"], 3)
        self.assertEqual(result["p95_ms"], 100)
        self.assertEqual(result["rps"], 2)
        self.assertEqual(result["output_tokens_s"], 16)


if __name__ == "__main__":
    unittest.main()
