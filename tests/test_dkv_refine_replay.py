"""Pure Python checks for availability, strict-prefix bounds and replay costs."""

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from dkv_refine_replay import Replay, chain, read_events, synthetic


def query(req="A", tokens=None, now=0, ns="domain", local=0):
    return dict(event="query", namespace=ns, time=now, id=req, local=local,
                tokens=list(range(8192)) if tokens is None else tokens)


def publish(req="A", generation=1, now=1, **changes):
    event = dict(event="publish", namespace="domain", time=now, id=req, generation=generation)
    return {**event, **changes}


def fork(shared, length=8192, value=99999):
    return list(range(shared)) + [value] * (length - shared)


class OfflineReplayTests(unittest.TestCase):
    def test_against_original_engine_and_prefix_lengths(self):
        # Captured from V1 before the compact metadata change.
        golden = json.loads((ROOT / "tests/radix1218_payloads.json").read_text())
        for layout, rows in golden.items():
            n = int(layout.split("x")[0])
            digests = chain(list(range(8192)), n)
            for _, end, path, *_ in rows:
                self.assertEqual(digests[end], path.split("/")[0])
        sim = Replay()
        for event in synthetic(17):
            sim.process(event)
        for name, expected in {
            "256x8": [0, 4096, 4096, 4096, 4096, 6144, 8192, 4096, 4096],
            "2048x1": [0, 4096, 4096, 4096, 4096, 6144, 8192, 4096, 4096],
            "256x1": [0, 4096, 4352, 4608, 5888, 6144, 8192, 4608, 4608],
        }.items():
            self.assertEqual([r["ends"][name] for r in sim.rows[1:]], expected)
        self.assertEqual(sim.rows[-1]["gain"], 256)
        self.assertEqual(sim.rows[-2]["ends"]["candidate"], 4608)
        self.assertEqual(sim.report()["extra_tokens"], 3328)
        self.assertEqual(sim.report()["requests_with_gain"], 0.5)
        self.assertEqual(sim.report()["extra_read_bytes_prefix"], 3328 * 131072)
        self.assertEqual(sim.report()["extra_read_bytes_full"], 5 * 2048 * 131072)

    def test_token_oracle_independent_of_hashes(self):
        rng = random.Random(17)
        sim = Replay()
        original = list(range(8192))
        sim.process(query(tokens=original))
        sim.process(publish())
        for i in range(150):
            size = rng.randrange(513) * 16
            tokens = fork(rng.randrange(size + 1), size)
            local = rng.randrange(size + 1)
            row = sim.process(query(str(i), tokens, i + 2, local=local))
            common = next((j for j, (a, b) in enumerate(zip(original, tokens)) if a != b), size)
            p = common // 2048 * 2048
            q = common // 256 * 256
            self.assertEqual(row["ends"]["256x8"], p)
            self.assertEqual(row["ends"]["candidate"], q)
            self.assertEqual(row["ends"]["oracle"], q)
            self.assertEqual(row["gain"], max(0, q - local) - max(0, p - local))
            self.assertLessEqual(row["comparisons"], 8)
            self.assertLessEqual(row["lookups"], 1)

    def test_no_future_visibility_or_namespace_leak(self):
        sim = Replay()
        sim.process(query())
        self.assertEqual(sim.process(query("before", now=1))["ends"]["oracle"], 0)
        self.assertIsNone(sim.report()["fraction_of_ideal"])
        sim.process(publish(now=2))
        self.assertEqual(sim.process(query("A", now=2, ns="other"))["ends"]["oracle"], 0)
        with self.assertRaises(ValueError):
            sim.process(query("late", now=1))
        with self.assertRaises(ValueError):
            sim.process(publish("missing", now=3))

    def test_overwritten_candidate_and_aggregate_ratio(self):
        sim = Replay()
        sim.process(query())
        sim.process(publish())
        sim.process(query("branch", fork(4352), 2))
        sim.process(publish("branch", 2, 3, start=4096))
        row = sim.process(query("check", fork(5888, value=88888), 4))
        self.assertEqual(row["ends"]["candidate"], 4352)
        self.assertEqual(row["ends"]["oracle"], 5888)
        self.assertAlmostEqual(sim.report()["fraction_of_ideal"], 512 / 2048)
        sim.process(publish("branch", 2, 5, event="evict", start=4096))
        row = sim.process(query("after", fork(5888, value=88888), 6))
        self.assertEqual(row["ends"]["candidate"], 4096)
        self.assertEqual(row["ends"]["oracle"], 5888)

    def test_no_stale_resurrection_and_ignore_late_eviction(self):
        sim = Replay()
        sim.process(query())
        sim.process(publish(generation=2))
        sim.process(publish(generation=1, now=2, event="evict"))
        self.assertEqual(sim.process(query("valid", now=3))["ends"]["candidate"], 8192)
        sim.process(publish(generation=2, now=4, event="evict", start=2048, end=4096))
        sim.process(publish(generation=2, now=5))
        row = sim.process(query("hole", now=6))
        self.assertEqual(row["ends"]["oracle"], 2048)
        sim.process(publish(generation=3, now=7, start=2048, end=4096))
        self.assertEqual(sim.process(query("fixed", now=8))["ends"]["oracle"], 8192)

    def test_invalid_sources_and_expiration(self):
        for change in (dict(readable=False), dict(complete=False), dict(all_layers=False),
                       dict(valid=False), dict(state="WRITING"), dict(expires=2)):
            with self.subTest(change=change):
                sim = Replay()
                sim.process(query())
                sim.process(publish(**change))
                row = sim.process(query("absent", fork(4608), 2))
                self.assertEqual(row["ends"]["oracle"], 0)
                self.assertEqual(row["ends"]["candidate"], 0)

    def test_strict_prefix_of_shorter_source(self):
        sim = Replay()
        sim.process(query(tokens=list(range(4608))))
        sim.process(publish())
        row = sim.process(query("longer", now=2))
        self.assertEqual(row["ends"]["256x8"], 4096)
        self.assertEqual(row["ends"]["candidate"], 4352)
        self.assertEqual(row["ends"]["oracle"], 4352)

    def test_capacity_is_per_layout_and_chain_is_required(self):
        sim = Replay(capacity=2048)
        sim.process(query(tokens=list(range(2304))))
        sim.process(publish())
        self.assertEqual(sim.layouts["256x8"].occupied, 256)
        self.assertEqual(sim.layouts["256x1"].occupied, 2048)
        self.assertEqual(sim.process(query("hole", now=2))["ends"]["oracle"], 0)

    def test_anonymous_json_lines(self):
        events = list(synthetic(17))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for event in events:
                    if event["event"] == "query":
                        tokens = event.pop("tokens")
                        event["length"] = len(tokens)
                        event["hashes"] = {str(n): list(chain(tokens, n).values())
                                           for n in (256, 2048)}
                    stream.write(json.dumps(event) + "\n")
            sim = Replay()
            for event in read_events(path):
                sim.process(event)
            self.assertEqual(sim.report()["extra_tokens"], 3328)
            events[0]["hashes"]["256"].pop()
            with self.assertRaises(ValueError):
                Replay().process(events[0])


if __name__ == "__main__":
    unittest.main()
