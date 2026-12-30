"""Python entry point for the single-A100 tiered KV profile."""
import hashlib
import os
from pathlib import Path

MODULE = "distributed_kv_manager.engine.v1.pressure"
PAGE_BYTES = 28 * 32768


def configure_reproducible(env=None):
    """Set before importing vLLM or pass the mapping to the service subprocess.

    Preserve concurrent admission and full-page caching. Let the vLLM
    batch-invariant kernels own both prefill and decode in this profile.
    """
    target = os.environ if env is None else env
    mode = target.get("DKV_REPRODUCIBLE", "0")
    if mode not in ("0", "1"):
        raise ValueError("DKV_REPRODUCIBLE must be 0 or 1")
    if mode == "0":
        return False
    target.update(VLLM_BATCH_INVARIANT="1", DKV_PREFILL="off", DKV_SHARED_KV="0",
                  DKV_DECODE_GRAPH="0", DKV_PROMPT_TAIL="0", DKV_PROMPT_PACK="0",
                  DKV_PACK_INPUTS="0", DKV_PAGE_DRAFT="0", DKV_MULTI_VERIFY="0",
                  DKV_DRAFT_TOKENS="0", DKV_LONG_DECODE="0")
    return True


def model_id(model_dir):
    """Hash the exact local configuration, weight index and every weight shard."""
    model = Path(model_dir)
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise ValueError("local safetensors model required")
    digest = hashlib.sha256()
    for path in [model / "config.json", *sorted(model.glob("*.safetensors.index.json")), *weights]:
        with path.open("rb") as f:
            digest.update(path.name.encode() + b"\0" + hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def profile(arena, identity, ssd_root, gpu_bytes, ram_bytes, ssd_bytes, max_len,
            *, checkpoint_on_close=False, chunk=16384, max_seqs=4, draft_tokens=0):
    """Call once per engine process, before importing vllm or initializing CUDA."""
    if not os.getenv("PYTHONHASHSEED", "").isdecimal():
        raise ValueError("set PYTHONHASHSEED=0 before launching the interpreter")
    if min(ram_bytes, ssd_bytes) < 0 or gpu_bytes < (1 + (max_len + 15)//16) * PAGE_BYTES:
        raise ValueError("invalid budgets or insufficient HBM for one full request")
    os.environ.update(DKV_ARENA=str(arena), DKV_ARENA_ID=identity, DKV_DIRECT_PREFIX="1",
                      DKV_KV_LAYOUT="flash026", DKV_AUTO_INJECT="0", DKV_REUSE_HASHES="1",
                      VLLM_USE_V2_MODEL_RUNNER="0", VLLM_USE_FLASHINFER_SAMPLER="0")
    if configure_reproducible():
        draft_tokens = 0
    from boot_cache import configure
    configure()
    from vllm.config import KVTransferConfig
    config = KVTransferConfig(kv_connector="PressureConnector", kv_role="kv_both",
                              kv_connector_module_path=MODULE,
                              kv_connector_extra_config=dict(
                                  ssd_root=str(Path(ssd_root).resolve()),
                                  ram_bytes=ram_bytes, ssd_bytes=ssd_bytes,
                                  checkpoint_on_close=checkpoint_on_close))
    result = dict(kv_transfer_config=config, worker_cls=MODULE+".PressureWorker",
                scheduler_cls=MODULE+".PressureScheduler", tensor_parallel_size=1,
                distributed_executor_backend="uni", kv_cache_memory_bytes=gpu_bytes,
                max_model_len=max_len, block_size=16, max_num_batched_tokens=chunk,
                max_num_seqs=max_seqs, enable_chunked_prefill=True, async_scheduling=False,
                enable_prefix_caching=True, prefix_caching_hash_algo="sha256",
                disable_hybrid_kv_cache_manager=True, disable_cascade_attn=True,
                attention_backend="FLASH_ATTN", dtype="bfloat16", enforce_eager=True)
    if draft_tokens:
        from distributed_kv_manager.engine.v1.continuation import options
        result["speculative_config"] = options(draft_tokens, max_seqs)
    return result
