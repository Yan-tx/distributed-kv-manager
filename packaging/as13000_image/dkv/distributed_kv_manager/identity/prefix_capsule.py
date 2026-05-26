from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


def _normalize_optional(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


@dataclass(frozen=True)
class PrefixCapsuleSnapshot:
    capsule_id: str
    schema_version: int
    model_id: Optional[str]
    tokenizer_id: Optional[str]
    kv_schema_version: Optional[str]
    cache_salt: Optional[str]
    adapter_id: Optional[str]
    prompt_template_version: Optional[str]
    retrieval_corpus_version: Optional[str]
    multimodal_signature: tuple[str, ...]

    def to_metadata_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["multimodal_signature"] = list(self.multimodal_signature)
        return out


@dataclass
class PrefixCapsule:
    """Typed namespace envelope for an externally reusable prefix."""

    model_id: Optional[str] = None
    tokenizer_id: Optional[str] = None
    kv_schema_version: Optional[str] = None
    cache_salt: Optional[str] = None
    adapter_id: Optional[str] = None
    prompt_template_version: Optional[str] = None
    retrieval_corpus_version: Optional[str] = None
    multimodal_signature: list[str] = field(default_factory=list)
    schema_version: int = 1

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "model_id": _normalize_optional(self.model_id),
            "tokenizer_id": _normalize_optional(self.tokenizer_id),
            "kv_schema_version": _normalize_optional(self.kv_schema_version),
            "cache_salt": _normalize_optional(self.cache_salt),
            "adapter_id": _normalize_optional(self.adapter_id),
            "prompt_template_version": _normalize_optional(
                self.prompt_template_version
            ),
            "retrieval_corpus_version": _normalize_optional(
                self.retrieval_corpus_version
            ),
            "multimodal_signature": [
                str(item) for item in self.multimodal_signature if item is not None
            ],
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_dict(),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )

    def capsule_id(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def anchor_components(self) -> list[str]:
        parts = [self.capsule_id()]
        parts.extend(self.canonical_dict()["multimodal_signature"])
        return parts

    def snapshot(self) -> PrefixCapsuleSnapshot:
        return PrefixCapsuleSnapshot(
            capsule_id=self.capsule_id(),
            schema_version=int(self.schema_version),
            model_id=_normalize_optional(self.model_id),
            tokenizer_id=_normalize_optional(self.tokenizer_id),
            kv_schema_version=_normalize_optional(self.kv_schema_version),
            cache_salt=_normalize_optional(self.cache_salt),
            adapter_id=_normalize_optional(self.adapter_id),
            prompt_template_version=_normalize_optional(
                self.prompt_template_version
            ),
            retrieval_corpus_version=_normalize_optional(
                self.retrieval_corpus_version
            ),
            multimodal_signature=tuple(
                str(item) for item in self.multimodal_signature if item is not None
            ),
        )
