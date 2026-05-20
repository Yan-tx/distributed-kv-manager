from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass
class FrontierIntervalStats:
    interval_start: int
    interval_end: int
    hit_count: int = 0
    miss_count: int = 0
    fanout_count: int = 0
    divergence_count: int = 0
    avg_reuse_depth: float = 0.0
    semantic_boundary_score: float = 0.0
    storage_cost_score: float = 0.0
    last_refined_at: int = 0

    def worth(
        self,
        alpha: float,
        beta: float,
        gamma: float,
        delta: float,
        epsilon: float,
    ) -> float:
        return (
            alpha * float(self.fanout_count)
            + beta * float(self.divergence_count)
            + gamma * float(self.semantic_boundary_score)
            + delta * float(self.avg_reuse_depth)
            - epsilon * float(self.storage_cost_score)
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: Optional[dict[str, Any]]) -> "FrontierIntervalStats":
        if not isinstance(data, dict):
            return FrontierIntervalStats(interval_start=0, interval_end=0)
        return FrontierIntervalStats(
            interval_start=int(data.get("interval_start", 0)),
            interval_end=int(data.get("interval_end", 0)),
            hit_count=int(data.get("hit_count", 0)),
            miss_count=int(data.get("miss_count", 0)),
            fanout_count=int(data.get("fanout_count", 0)),
            divergence_count=int(data.get("divergence_count", 0)),
            avg_reuse_depth=float(data.get("avg_reuse_depth", 0.0)),
            semantic_boundary_score=float(data.get("semantic_boundary_score", 0.0)),
            storage_cost_score=float(data.get("storage_cost_score", 0.0)),
            last_refined_at=int(data.get("last_refined_at", 0)),
        )
