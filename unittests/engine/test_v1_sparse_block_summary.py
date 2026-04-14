import os
import sys
import unittest

import safetensors.torch
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VLLM_ROOT = os.path.join(ROOT_DIR, "vllm")
if VLLM_ROOT not in sys.path:
    sys.path.insert(0, VLLM_ROOT)

try:
    from distributed_kv_manager.engine.v1.v1_engine import (
        V1KVEngineImpl,
        _LayerWritePlan,
        _ReqMeta,
        _build_sparse_block_summary_tensors,
    )
except ImportError:  # pragma: no cover
    V1KVEngineImpl = None


@unittest.skipIf(V1KVEngineImpl is None, "v1 engine dependencies unavailable")
class V1SparseBlockSummaryTests(unittest.TestCase):
    def test_build_sparse_block_summary_tensors_uses_k_view(self):
        kv_cache = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4)

        tensors = _build_sparse_block_summary_tensors(
            kv_cache,
            block_size=2,
            summary_dim=2,
        )

        self.assertIsNotNone(tensors)
        self.assertEqual(tuple(tensors["block_summary"].shape), (2, 2))
        self.assertEqual(tensors["block_starts"].tolist(), [0, 2])
        self.assertEqual(tensors["block_lengths"].tolist(), [2, 2])
        self.assertEqual(tensors["token_count"].tolist(), [4])
        self.assertEqual(tensors["block_size"].tolist(), [2])

    def test_build_layer_write_task_emits_summary_sidecar_when_enabled(self):
        engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        engine._radix_chunked_storage = False
        engine._radix_enable = False
        engine._block_size = 2
        engine._sparse_block_summary_enable = True
        engine._sparse_block_summary_dim = 3
        engine._release_write_progress = lambda *args, **kwargs: None

        req = _ReqMeta(
            req_id="req",
            token_ids=torch.tensor([1, 2, 3, 4]),
            slot_mapping=torch.tensor([0, 1, 2, 3]),
            is_store=True,
            mm_hashes=[],
            folder_abs="/tmp/hash",
        )
        plan = _LayerWritePlan(
            rel_path="hash/model.layers.3.self_attn.safetensors",
            folder_abs="/tmp/hash",
            num_tokens=4,
            layer_name="model.layers.3.self_attn",
            kv_layer=torch.arange(2 * 2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 2, 4),
            attn_metadata=object(),
            req=req,
        )

        task = engine._build_layer_write_task_from_plan(plan)

        self.assertIsNotNone(task)
        self.assertEqual(
            task.summary_rel_path,
            "hash/model.layers.3.self_attn.summary.safetensors",
        )
        self.assertIsNotNone(task.summary_data)
        summary = safetensors.torch.load(task.summary_data)
        self.assertEqual(tuple(summary["block_summary"].shape), (2, 3))
        self.assertEqual(summary["block_starts"].tolist(), [0, 2])

    def test_build_layer_write_task_skips_summary_when_disabled(self):
        engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        engine._radix_chunked_storage = False
        engine._radix_enable = False
        engine._block_size = 2
        engine._sparse_block_summary_enable = False
        engine._sparse_block_summary_dim = 3
        engine._release_write_progress = lambda *args, **kwargs: None

        req = _ReqMeta(
            req_id="req",
            token_ids=torch.tensor([1, 2, 3, 4]),
            slot_mapping=torch.tensor([0, 1, 2, 3]),
            is_store=True,
            mm_hashes=[],
            folder_abs="/tmp/hash",
        )
        plan = _LayerWritePlan(
            rel_path="hash/model.layers.3.self_attn.safetensors",
            folder_abs="/tmp/hash",
            num_tokens=4,
            layer_name="model.layers.3.self_attn",
            kv_layer=torch.arange(2 * 2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 2, 4),
            attn_metadata=object(),
            req=req,
        )

        task = engine._build_layer_write_task_from_plan(plan)

        self.assertIsNotNone(task)
        self.assertIsNone(task.summary_rel_path)
        self.assertIsNone(task.summary_data)


if __name__ == "__main__":
    unittest.main()
