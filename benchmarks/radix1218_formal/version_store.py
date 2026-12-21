"""CPU tensors through real workers, isolated etcd and per-layer NVMe append files."""

import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS

import torch

source = Path(sys.argv[1]).resolve()
candidate = source.name == "repo"
assert candidate or source.name == "original"
sys.path.insert(0, str(source))
sys.path.insert(1, "/repo/tests")
from test_v1_scheduler_fastpath import _install_vllm_stubs


class Stubs:
    setitem = staticmethod(dict.__setitem__)


_install_vllm_stubs(Stubs())
from distributed_kv_manager.engine.v1 import v1_engine as engine
from distributed_kv_manager.metadata.mock_etcd import MockEtcd3Client

logging.disable(logging.WARNING)
path = Path(engine.__file__).resolve()
assert path.is_relative_to(source)
digest = hashlib.sha256(path.read_bytes()).hexdigest()
config = json.loads(
    (source / ("configs/radix261218.json" if candidate else "config.json")).read_text()
)
kv = config["kv_transfer_config"]
assert os.environ.get("DKV_BENCH_FAST") == "1"
assert not torch.cuda.is_available()
# A 28-layer Qwen2.5-7B layout. Uniquely tagged synthetic BF16, no model.
torch.manual_seed(42)
layers = {
    f"model.layers.{i}.self_attn.attn": torch.randint(
        0, 256, (2, 512, 16, 4, 128), dtype=torch.int16
    ).to(torch.bfloat16)
    for i in range(28)
}
step = 2048
length = 8192
tokens = list(range(length + 1))
blocks = list(range(length // 16))


def run(round_id):
    with tempfile.TemporaryDirectory(dir="/fast") as s:
        root = Path(s)
        for key in (
            "storage_dir",
            "local_dir",
            "remote_dir",
            "dkv_storage_path",
            "ssd_cache_dir",
            "crail_dir",
        ):
            kv[key] = str(root / key)
        kv.update(
            radix_meta_prefix=f"/io/{source.name}/{os.getpid()}/{round_id}",
            enable_prefetch=False,
            radix_chunked_storage=True,
            radix_store_intermediate=True,
        )
        (root / "config.json").write_text(json.dumps(config))
        cfg = NS(
            cache_config=NS(block_size=16),
            kv_transfer_config=NS(config_path=str(root / "config.json")),
        )
        writer = engine.V1KVEngineImpl(cfg, engine.KVConnectorRole.WORKER)
        client = writer._v1_meta._manager.connection_pool.get_connection()
        assert not isinstance(client, MockEtcd3Client)
        assert getattr(writer, "_batch_publish", False) == candidate
        writer.register_kv_caches(layers)
        storage = writer._v1_storage._backend._backend._remote
        req = NS(req_id="cold", prompt_token_ids=tokens, block_ids=blocks)
        writer.update_state_after_alloc(req, None, 0)
        meta = writer.build_connector_meta(
            NS(scheduled_new_reqs=[req], num_scheduled_tokens={"cold": 8193})
        )
        assert len(meta.requests) == 4
        start = perf_counter()
        writer.bind_connector_metadata(meta)
        for name, tensor in layers.items():
            writer.save_kv_layer(name, tensor, None)
        writer.wait_for_save()
        writer.request_finished(req, blocks)
        save_ms = 1000 * (perf_counter() - start)
        keys = [
            f"{item.radix_chunk_ranges[0][2]}/{name}.kvbin"
            for item in meta.requests
            for name in layers
        ]
        pos = storage.get_record_info_batch(keys)
        assert all(pos) and len(pos) == 112
        total = sum(p[1] for p in pos)
        assert total == 112 * (4 * 1024 * 1024 + 19)
        close(writer)
        reader = engine.V1KVEngineImpl(cfg, engine.KVConnectorRole.WORKER)
        req = NS(req_id="load", prompt_token_ids=tokens, block_ids=blocks[::-1])
        hit, _ = reader.get_num_new_matched_tokens(req, 0)
        assert hit == length, hit
        reader.update_state_after_alloc(req, None, hit)
        (load,) = reader.build_connector_meta(
            NS(scheduled_new_reqs=[req], num_scheduled_tokens={"load": 1})
        ).requests
        assert not load.is_store
        dst = {name: torch.full_like(x, -1) for name, x in layers.items()}
        start = perf_counter()
        for name, tensor in dst.items():
            reader._load_and_inject(name, tensor, load, None)
        load_ms = 1000 * (perf_counter() - start)
        stats = reader._v1_storage._backend.cache_stats()
        for name, tensor in dst.items():
            assert torch.equal(tensor, layers[name].flip(1)), name
        close(reader)
        return {
            "engine_sha256": digest,
            "candidate": candidate,
            "round": round_id,
            "save_ms": round(save_ms, 4),
            "load_ms": round(load_ms, 4),
            "bytes": total,
            "records": len(keys),
            "hit_tokens": hit,
            "reader_hits": stats["hits"],
            "reader_misses": stats["misses"],
        }


def close(core):
    if candidate:
        core.close()
    else:
        layered = core._v1_storage._backend._backend
        for pool in (
            core._save_executor,
            core._load_executor,
            core._stage_executor,
            layered._async_stage_executor,
        ):
            if pool is not None:
                pool.shutdown(wait=True)
        layered._remote.close()
        layered._local.close()
    core._v1_meta._access_update_executor.shutdown(wait=True)
    core._v1_meta._manager.thread_pool.shutdown(wait=True)


for i in range(-1, 3):
    result = run(i)
    if i >= 0:
        print(json.dumps(result), flush=True)
