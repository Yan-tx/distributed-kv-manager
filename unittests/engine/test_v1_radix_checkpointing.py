import os
import sys
import types
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VLLM_ROOT = os.path.join(ROOT_DIR, "vllm")
if VLLM_ROOT not in sys.path:
    sys.path.insert(0, VLLM_ROOT)

try:
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl, _RadixMatch
except ImportError:  # pragma: no cover
    V1KVEngineImpl = None
    _RadixMatch = None


class _DummyMetaClient:
    def __init__(
        self,
        present_hashes: set[str],
        states: dict[str, dict] | None = None,
    ):
        self._present_hashes = set(present_hashes)
        self._states = states or {}

    def hash_exists(self, folder_abs: str) -> bool:
        return os.path.basename(folder_abs) in self._present_hashes

    def hash_exists_batch(self, folder_paths: list[str]) -> list[bool]:
        return [os.path.basename(path) in self._present_hashes for path in folder_paths]

    def get_frontier_state(self, folder_abs: str):
        return self._states.get(folder_abs)

    def get_frontier_state_batch(self, folder_paths: list[str]):
        return [self._states.get(path) for path in folder_paths]


@unittest.skipIf(V1KVEngineImpl is None or _RadixMatch is None, "v1 engine dependencies unavailable")
class V1RadixCheckpointingTests(unittest.TestCase):
    def _make_engine(self):
        engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        engine._block_size = 16
        engine._storage_path = "/kvcache/v1"
        engine._radix_enable = True
        engine._radix_chunked_storage = True
        engine._radix_store_intermediate = True
        engine._radix_store_every_n = 4
        engine._v1_meta_batch_probe = True
        engine._allow_partial_ready_match = False
        engine._requests_need_load = {}
        engine._radix_matches = {}
        engine._request_block_ids = {}
        engine._request_store_emitted_tokens = {}
        return engine

    def test_radix_match_prefix_requires_contiguous_sparse_checkpoints(self):
        engine = self._make_engine()
        engine._v1_meta = _DummyMetaClient({"h8"})
        engine._radix_build_chain = lambda token_ids, mm_hashes: (  # type: ignore[method-assign]
            [16, 32, 48, 64, 80, 96, 112, 128, 144, 160],
            ["h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"],
        )

        match = engine._radix_match_prefix(list(range(80)), [])

        self.assertEqual(match.matched_tokens, 0)
        self.assertEqual(match.matched_index, -1)
        self.assertIsNone(match.matched_hash)

        engine._v1_meta = _DummyMetaClient({"h4", "h8"})
        match = engine._radix_match_prefix(list(range(80)), [])

        self.assertEqual(match.matched_tokens, 128)
        self.assertEqual(match.matched_index, 7)
        self.assertEqual(match.matched_hash, "h8")

    def test_build_connector_meta_loads_incremental_checkpoint_chain(self):
        engine = self._make_engine()
        engine._v1_meta = object()
        engine._radix_match_prefix = lambda token_ids, mm_hashes: _RadixMatch(  # type: ignore[method-assign]
            128,
            7,
            "h8",
            [16, 32, 48, 64, 80, 96, 112, 128, 144, 160],
            ["h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"],
        )

        req = types.SimpleNamespace(
            request_id="req-1",
            req_id="req-1",
            prompt_token_ids=list(range(161)),
            block_ids=list(range(10)),
            mm_hashes=[],
        )
        engine._requests_need_load["req-1"] = req
        scheduler_output = types.SimpleNamespace(
            scheduled_new_reqs=[req],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"req-1": 160},
        )

        meta = engine.build_connector_meta(scheduler_output)
        load_reqs = [item for item in meta.requests if not item.is_store]

        self.assertEqual(len(load_reqs), 1)
        self.assertEqual(
            load_reqs[0].radix_chunk_ranges,
            [(0, 64, "h4"), (64, 128, "h8")],
        )

    def test_build_connector_meta_stores_incremental_checkpoint_segments(self):
        engine = self._make_engine()
        engine._v1_meta = object()
        engine._radix_match_prefix = lambda token_ids, mm_hashes: _RadixMatch(  # type: ignore[method-assign]
            0,
            -1,
            None,
            [16, 32, 48, 64, 80, 96, 112, 128, 144, 160],
            ["h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"],
        )

        req = types.SimpleNamespace(
            request_id="req-2",
            req_id="req-2",
            prompt_token_ids=list(range(161)),
            block_ids=list(range(10)),
            mm_hashes=[],
        )
        scheduler_output = types.SimpleNamespace(
            scheduled_new_reqs=[req],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"req-2": 160},
        )

        meta = engine.build_connector_meta(scheduler_output)
        store_reqs = [item for item in meta.requests if item.is_store]

        self.assertEqual(
            [item.radix_chunk_ranges for item in store_reqs],
            [[(0, 64, "h4")], [(64, 128, "h8")], [(128, 160, "h10")]],
        )

    def test_radix_match_prefix_respects_frontier_readiness(self):
        engine = self._make_engine()
        engine._radix_store_every_n = 2
        engine._radix_build_chain = lambda token_ids, mm_hashes: (  # type: ignore[method-assign]
            [16, 32, 48, 64],
            ["h1", "h2", "h3", "h4"],
        )
        engine._v1_meta = _DummyMetaClient(
            {"h2", "h4"},
            {
                os.path.join("/kvcache/v1", "h2"): {"readiness": "FULL_READY"},
                os.path.join("/kvcache/v1", "h4"): {"readiness": "PARTIAL_READY"},
            },
        )

        match = engine._radix_match_prefix(list(range(64)), [])

        self.assertEqual(match.matched_tokens, 32)
        self.assertEqual(match.matched_hash, "h2")

        engine._allow_partial_ready_match = True
        match = engine._radix_match_prefix(list(range(64)), [])

        self.assertEqual(match.matched_tokens, 64)
        self.assertEqual(match.matched_hash, "h4")


if __name__ == "__main__":
    unittest.main()
