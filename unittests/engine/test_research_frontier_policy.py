import unittest

from distributed_kv_manager.engine.v1.frontier_policy import (
    AdaptiveProbeFrontierPolicy,
)
from distributed_kv_manager.engine.v1.frontier_stats import FrontierIntervalStats


class ResearchFrontierPolicyTests(unittest.TestCase):
    def test_policy_densifies_high_value_intervals(self):
        policy = AdaptiveProbeFrontierPolicy(
            store_every_n=2,
            densify_threshold=2.0,
            coarsen_threshold=0.1,
        )
        chunk_ends = [64, 128, 192, 256]
        stats = [
            FrontierIntervalStats(
                interval_start=0,
                interval_end=64,
                fanout_count=3,
                divergence_count=1,
                avg_reuse_depth=64.0,
            ),
            FrontierIntervalStats(interval_start=64, interval_end=128),
            FrontierIntervalStats(interval_start=128, interval_end=192),
            FrontierIntervalStats(interval_start=192, interval_end=256),
        ]

        chosen = policy.compute_probe_indices(
            chunk_ends, stats, store_intermediate=True
        )

        self.assertEqual(chosen, [0, 1, 3])

    def test_policy_coarsens_low_value_nonterminal_intervals(self):
        policy = AdaptiveProbeFrontierPolicy(
            store_every_n=2,
            densify_threshold=100.0,
            coarsen_threshold=0.1,
            alpha=0.0,
            beta=0.0,
            gamma=0.0,
            delta=0.0,
            epsilon=1.0,
        )
        chunk_ends = [64, 128, 192, 256]
        stats = [
            FrontierIntervalStats(interval_start=0, interval_end=64),
            FrontierIntervalStats(
                interval_start=64, interval_end=128, storage_cost_score=1.0
            ),
            FrontierIntervalStats(interval_start=128, interval_end=192),
            FrontierIntervalStats(interval_start=192, interval_end=256),
        ]

        chosen = policy.compute_probe_indices(
            chunk_ends, stats, store_intermediate=True
        )

        self.assertEqual(chosen, [3])

    def test_stats_roundtrip(self):
        stat = FrontierIntervalStats(
            interval_start=10,
            interval_end=20,
            hit_count=1,
            miss_count=2,
            fanout_count=3,
            divergence_count=4,
            avg_reuse_depth=5.0,
            semantic_boundary_score=0.7,
            storage_cost_score=0.3,
            last_refined_at=100,
        )

        restored = FrontierIntervalStats.from_dict(stat.to_dict())

        self.assertEqual(restored, stat)


if __name__ == "__main__":
    unittest.main()
