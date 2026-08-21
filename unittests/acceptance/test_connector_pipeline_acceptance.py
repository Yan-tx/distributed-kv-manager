from __future__ import annotations

import sys
import threading
import types
import unittest
from pathlib import Path

import torch
from unittests.acceptance.helpers import print_case_report

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
VLLM_ROOT = REPO_ROOT / "vllm"
if str(VLLM_ROOT) not in sys.path:
    sys.path.insert(0, str(VLLM_ROOT))


def _install_vllm_import_stubs() -> None:
    import logging

    modules = {
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.core": types.ModuleType("vllm.v1.core"),
        "vllm.v1.core.sched": types.ModuleType("vllm.v1.core.sched"),
        "vllm.v1.core.sched.output": types.ModuleType("vllm.v1.core.sched.output"),
    }
    modules["vllm.logger"].init_logger = lambda name: logging.getLogger(name)
    modules["vllm.v1.core.sched.output"].SchedulerOutput = type(
        "SchedulerOutput", (), {}
    )
    for name, module in modules.items():
        sys.modules.setdefault(name, module)


_install_vllm_import_stubs()

try:
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl
except Exception:  # pragma: no cover
    V1KVEngineImpl = None


@unittest.skipIf(V1KVEngineImpl is None, "V1 engine dependencies unavailable")
class ConnectorPipelineAcceptanceTests(unittest.TestCase):
    def _engine(self):
        engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        engine._layer_split_front = 4
        engine._layer_sync_front = 1
        engine._layer_pipeline_back_m = 2
        engine._observed_num_layers = 8
        return engine

    def test_layer_pipeline_separates_front_sync_middle_async_and_tail_async(self):
        engine = self._engine()
        self.assertTrue(engine._should_sync_layer("model.layers.0.self_attn"))
        self.assertTrue(engine._should_sync_layer("model.layers.1.self_attn"))
        self.assertTrue(engine._should_sync_layer("model.layers.5.self_attn"))
        self.assertFalse(engine._should_sync_layer("model.layers.6.self_attn"))
        self.assertFalse(engine._should_sync_layer("model.layers.7.self_attn"))
        decisions = {
            layer: engine._should_sync_layer(f"model.layers.{layer}.self_attn")
            for layer in range(8)
        }
        print_case_report(
            case_id="CONN-01",
            feature_name="Layer Pipeline 配置",
            title="Layer Pipeline 同步窗口与异步 Tail 判断验证",
            objective=(
                "验证 layer_sync_front、layer_split_front、layer_pipeline_back_m "
                "共同作用时，engine 能正确区分同步层和异步 tail 层。"
            ),
            setup=[
                "observed_num_layers=8。",
                "layer_split_front=4，用于描述前层本地/后层远端切分边界。",
                "layer_sync_front=1，显式同步前 1 层。",
                "layer_pipeline_back_m=2，最后 2 层作为异步 tail pipeline。",
            ],
            steps=[
                "构造未初始化的 V1KVEngineImpl 轻量对象，仅设置 layer pipeline 相关字段。",
                "依次调用 _should_sync_layer 检查 model.layers.0 到 model.layers.7。",
                "断言 0--5 层需要同步就绪，6--7 层可异步加载。",
            ],
            observations=[
                f"layer sync decision={decisions}",
                "同步层范围=0--5；异步 tail 层范围=6--7。",
            ],
            verdict="通过。layer pipeline 判断与当前 radix_0.21 实现一致。",
        )

    def test_async_store_publish_requires_started_state(self):
        engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        engine._async_store_publish = True
        engine._async_store_lock = threading.Lock()
        engine._futures_lock = threading.Lock()
        engine._save_futures = []
        engine._async_store_pending_req_ids = set()
        engine._async_store_started_req_ids = set()
        engine._async_store_finished_req_ids = set()
        engine._async_store_cleanup_req_ids = set()
        engine._flush_pending_write_tasks = lambda: None
        engine._flush_storage_writes = lambda: None
        engine._finalize_pending_meta = lambda: None

        engine._mark_async_store_pending({"req-a"})
        self.assertFalse(engine._poll_async_store_completion(block=False))
        self.assertEqual(engine._async_store_pending_req_ids, {"req-a"})
        engine._mark_async_store_started({"req-a"})
        self.assertTrue(engine._poll_async_store_completion(block=False))
        self.assertEqual(engine._async_store_finished_req_ids, {"req-a"})
        print_case_report(
            case_id="CONN-02",
            feature_name="Async Store 状态控制",
            title="Async Store 状态发布顺序验证",
            objective=(
                "验证异步 store 请求在真正 started 之前不会发布 ready，"
                "started 后且无待完成 save future 时才进入 finished 集合。"
            ),
            setup=[
                "async_store_publish=True。",
                "初始 pending_req_ids、started_req_ids、finished_req_ids 均为空。",
                "通过 lambda stub 屏蔽真实存储 flush，仅验证状态机逻辑。",
            ],
            steps=[
                "调用 _mark_async_store_pending({'req-a'})。",
                "调用 _poll_async_store_completion(block=False)，检查不能完成发布。",
                "调用 _mark_async_store_started({'req-a'})。",
                "再次调用 _poll_async_store_completion(block=False)，检查请求进入 finished 集合。",
            ],
            observations=[
                "pending 后首次 poll 返回 False，pending_req_ids 保持 {'req-a'}。",
                f"started 后第二次 poll 返回 True，finished_req_ids={engine._async_store_finished_req_ids}。",
                "该顺序保证 metadata ready 不会早于写入开始发布。",
            ],
            verdict="通过。异步写入状态发布顺序符合 metadata-gated visibility 需求。",
        )

    def test_partial_external_load_uses_loaded_suffix_only(self):
        engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        loaded = torch.arange(2 * 12 * 4, dtype=torch.float32).reshape(2, 12, 4)
        dst = torch.empty(2, 5, 4, dtype=torch.float32)
        out = engine._finalize_loaded_kv(loaded, dst, expected_tokens=5)
        self.assertTrue(torch.equal(out, loaded[:, -5:, :]))
        print_case_report(
            case_id="CONN-03",
            feature_name="Partial External Load",
            title="Partial External Load Suffix 截取验证",
            objective=(
                "验证部分前缀命中时，外部加载的 KV 会按 expected_tokens 截取 suffix，"
                "避免把多余 token 注入当前请求。"
            ),
            setup=[
                "loaded KV shape=(2, 12, 4)，表示已加载 12 个 token 的 K/V。",
                "目标 dst shape=(2, 5, 4)，当前请求只需要 5 个 external tokens。",
                "expected_tokens=5。",
            ],
            steps=[
                "调用 engine._finalize_loaded_kv(loaded, dst, expected_tokens=5)。",
                "断言输出等于 loaded[:, -5:, :]。",
                "检查输出 token 维度为 5。",
            ],
            observations=[
                f"loaded_tokens={loaded.shape[1]}，expected_tokens={out.shape[1]}。",
                "输出内容与 loaded 最后 5 个 token 完全一致。",
            ],
            verdict="通过。partial external load 只注入当前请求需要的 KV suffix。",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

