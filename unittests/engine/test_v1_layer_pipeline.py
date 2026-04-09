import os
import sys
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VLLM_ROOT = os.path.join(ROOT_DIR, "vllm")
if VLLM_ROOT not in sys.path:
    sys.path.insert(0, VLLM_ROOT)

try:
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl
except ImportError:  # pragma: no cover
    V1KVEngineImpl = None


@unittest.skipIf(V1KVEngineImpl is None, "v1 engine dependencies unavailable")
class V1LayerPipelineTests(unittest.TestCase):
    def _make_engine(
        self,
        front_n=None,
        back_m=None,
        observed_num_layers=None,
    ):
        engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        engine._layer_split_front = front_n
        engine._layer_pipeline_back_m = back_m
        engine._observed_num_layers = observed_num_layers
        return engine

    def test_default_front_window_behavior_is_preserved(self):
        engine = self._make_engine(front_n=2, back_m=None, observed_num_layers=8)

        self.assertTrue(engine._should_sync_layer("model.layers.0.self_attn"))
        self.assertTrue(engine._should_sync_layer("model.layers.1.self_attn"))
        self.assertFalse(engine._should_sync_layer("model.layers.2.self_attn"))
        self.assertFalse(engine._should_sync_layer("model.layers.7.self_attn"))

    def test_tail_pipeline_only_applies_to_last_m_layers(self):
        engine = self._make_engine(front_n=2, back_m=2, observed_num_layers=8)

        self.assertTrue(engine._should_sync_layer("model.layers.0.self_attn"))
        self.assertTrue(engine._should_sync_layer("model.layers.5.self_attn"))
        self.assertFalse(engine._should_sync_layer("model.layers.6.self_attn"))
        self.assertFalse(engine._should_sync_layer("model.layers.7.self_attn"))

    def test_front_window_wins_when_front_and_tail_overlap(self):
        engine = self._make_engine(front_n=7, back_m=2, observed_num_layers=8)

        self.assertTrue(engine._should_sync_layer("model.layers.6.self_attn"))
        self.assertFalse(engine._should_sync_layer("model.layers.7.self_attn"))

    def test_zero_tail_window_disables_async_tail_pipeline(self):
        engine = self._make_engine(front_n=2, back_m=0, observed_num_layers=8)

        self.assertTrue(engine._should_sync_layer("model.layers.0.self_attn"))
        self.assertTrue(engine._should_sync_layer("model.layers.4.self_attn"))
        self.assertTrue(engine._should_sync_layer("model.layers.7.self_attn"))

    def test_observed_num_layers_tracks_max_layer_index(self):
        engine = self._make_engine()

        engine._update_observed_num_layers([
            "model.layers.1.self_attn",
            "model.layers.7.self_attn",
            "model.layers.3.self_attn",
        ])
        self.assertEqual(engine._observed_num_layers, 8)

        engine._update_observed_num_layers(["model.layers.2.self_attn"])
        self.assertEqual(engine._observed_num_layers, 8)


if __name__ == "__main__":
    unittest.main()
