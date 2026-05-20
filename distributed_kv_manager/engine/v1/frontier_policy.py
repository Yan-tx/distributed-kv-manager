from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .frontier_stats import FrontierIntervalStats


@dataclass
class AdaptiveProbeFrontierPolicy:
    """Deterministic policy for future self-evolving probe frontiers."""

    store_every_n: int = 1
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    delta: float = 1.0
    epsilon: float = 1.0
    densify_threshold: float = 3.0
    coarsen_threshold: float = 0.25

    def legacy_indices(self, chunk_count: int, store_intermediate: bool) -> list[int]:
        if chunk_count <= 0:
            return []
        if not store_intermediate:
            return [chunk_count - 1]
        out: list[int] = []
        for i in range(chunk_count):
            is_last = i == chunk_count - 1
            if not is_last and self.store_every_n > 1:
                if ((i + 1) % self.store_every_n) != 0:
                    continue
            out.append(i)
        return out

    def compute_probe_indices(
        self,
        chunk_ends: Sequence[int],
        stats: Sequence[FrontierIntervalStats],
        store_intermediate: bool,
    ) -> list[int]:
        base = self.legacy_indices(len(chunk_ends), store_intermediate)
        if not stats:
            return base
        chosen = set(base)
        densified: set[int] = set()
        for idx, stat in enumerate(stats):
            worth = stat.worth(
                self.alpha, self.beta, self.gamma, self.delta, self.epsilon
            )
            if worth >= self.densify_threshold:
                densified.add(max(0, min(idx, len(chunk_ends) - 1)))
                densified.add(max(0, min(idx + 1, len(chunk_ends) - 1)))
        chosen.update(densified)
        for idx, stat in enumerate(stats):
            worth = stat.worth(
                self.alpha, self.beta, self.gamma, self.delta, self.epsilon
            )
            if (
                worth <= self.coarsen_threshold
                and idx in chosen
                and idx not in densified
                and idx != len(chunk_ends) - 1
            ):
                chosen.discard(idx)
        return sorted(chosen)
