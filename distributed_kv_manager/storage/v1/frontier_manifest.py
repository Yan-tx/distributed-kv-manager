from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class FrontierStripeRecord:
    stripe_id: int
    layer_name: str
    rel_path: str
    byte_offset: Optional[int]
    byte_size: int
    fmt: str = "safetensors"
    readiness: str = "FULL_READY"


@dataclass
class FrontierObjectManifest:
    capsule_id: str
    frontier_hash: str
    frontier_version: int
    stripe_count: int
    records: list[FrontierStripeRecord] = field(default_factory=list)

    def to_json_bytes(self) -> bytes:
        payload = {
            "capsule_id": self.capsule_id,
            "frontier_hash": self.frontier_hash,
            "frontier_version": int(self.frontier_version),
            "stripe_count": int(self.stripe_count),
            "records": [asdict(record) for record in self.records],
        }
        return json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    @staticmethod
    def from_json_bytes(raw: bytes) -> "FrontierObjectManifest":
        data = json.loads((raw or b"{}").decode("utf-8"))
        records = [
            FrontierStripeRecord(
                stripe_id=int(item.get("stripe_id", 0)),
                layer_name=str(item.get("layer_name", "")),
                rel_path=str(item.get("rel_path", "")),
                byte_offset=(
                    None
                    if item.get("byte_offset", None) is None
                    else int(item.get("byte_offset"))
                ),
                byte_size=int(item.get("byte_size", 0)),
                fmt=str(item.get("fmt", "safetensors")),
                readiness=str(item.get("readiness", "FULL_READY")),
            )
            for item in data.get("records", [])
            if isinstance(item, dict)
        ]
        return FrontierObjectManifest(
            capsule_id=str(data.get("capsule_id", "")),
            frontier_hash=str(data.get("frontier_hash", "")),
            frontier_version=int(data.get("frontier_version", 0)),
            stripe_count=int(data.get("stripe_count", 0)),
            records=records,
        )
