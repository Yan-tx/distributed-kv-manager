"""Opt-in vLLM 0.26 worker. Fails closed outside the supported execution path."""
import os
from vllm.v1.worker.gpu_worker import Worker
from . import live_prefix
from .arena import Lease

active = None


class ArenaWorker(Worker):
    context_draft = False
    _pending_sm80 = None

    def init_device(self):
        # Prepare only host code in the background. The worker thread owns CUDA.
        model = self.vllm_config.model_config
        if (os.getenv('DKV_PREFILL') in ('both', 'dense')
                and os.getenv('DKV_DENSE_SM80', 'auto') in ('auto', 'require')
                and os.getenv('DKV_TEST_HEADS') != '4'
                and os.getenv('DKV_SM80_OVERLAP', '1') == '1'
                and getattr(model.hf_config, 'model_type', None) == 'qwen2'
                and str(model.dtype) == 'torch.bfloat16'):
            from . import sm80_artifact
            self._pending_sm80 = sm80_artifact.start()
        return super().init_device()


    def initialize_from_config(self, kv_cache_config):
        global active
        cfg = self.vllm_config
        model = cfg.model_config
        if (not live_prefix.supported(cfg, direct=os.getenv('DKV_DIRECT_PREFIX') == '1',
                                      context_draft=self.context_draft)
                or not model.enforce_eager
                or getattr(kv_cache_config, 'needs_kv_cache_zeroing', False)
                or getattr(model, 'enable_sleep_mode', False)
                or cfg.cache_config.block_size != 16 or active is not None):
            raise ValueError('incompatible vLLM cache configuration')
        identity = [os.environ['DKV_ARENA_ID'], model.max_model_len,
                    str(model.dtype), cfg.cache_config.cache_dtype,
                    str(model.hf_config.to_dict().get('rope_parameters'))]
        active = Lease(os.environ['DKV_ARENA'])
        original = self.model_runner._allocate_kv_cache_tensors
        self.model_runner._allocate_kv_cache_tensors = lambda config: active.allocate(config, identity)
        try:
            super().initialize_from_config(kv_cache_config)
            if not active.base.value:
                raise RuntimeError('unexpected vLLM allocation path')
        finally:
            self.model_runner._allocate_kv_cache_tensors = original

        bypass_at = 0
        route = None
        if os.getenv('DKV_PREFILL', 'off') != 'off':
            from .prefill import Prefill, LONG_QUERY
            mode = os.environ['DKV_PREFILL']
            multi = self.context_draft and os.getenv('DKV_MULTI_VERIFY') == '1'
            if multi and mode in ('both', 'paged') and os.getenv('DKV_LONG_DECODE') == '1':
                bypass_at = LONG_QUERY
            route = Prefill(cfg, active, mode, self.model_runner if multi else None,
                            artifact=self._pending_sm80, output_runner=self.model_runner, long_decode=bool(bypass_at),
                            test_heads=self.context_draft and os.getenv('DKV_TEST_HEADS')=='4')
            self._pending_sm80 = None
            self.model_runner._model_forward = route.bind(self.model_runner._model_forward)

        if os.getenv('DKV_DECODE_GRAPH')=='1':
            if getattr(model.hf_config, 'model_type', None)!='qwen2':
                raise ValueError('unsupported graph model')
            from .decode import Decode
            self.model_runner._model_forward = Decode(
                self.model_runner._model_forward, active, model.max_model_len, bypass_at=bypass_at, route=route)

    def shutdown(self):
        global active
        try:
            super().shutdown()
        finally:
            if active is not None:
                active.release()
                active = None
