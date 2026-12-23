from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from test_dkv_radix_baseline import engine


@pytest.mark.parametrize("mode", ["contiguous", "sliced"])
def test_owned_bytes(engine, mode):
    with engine(v1_parallel_pack=True) as (core, _):
        from distributed_kv_manager.engine.v1 import v1_engine
        actual_flag = v1_engine._parallel_join is not None
        assert core._parallel_pack == actual_flag
        cache = torch.arange(2*1024*128, dtype=torch.int32).reshape(2,1024,128)
        if mode == "sliced":
            cache = cache[:,100:900]
        core._parallel_pack = False
        expected = core._serialize_kv_raw(cache)
        assert isinstance(expected,bytes)
        core._parallel_pack = actual_flag
        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(core._serialize_kv_raw, [cache]*30))
        cache.zero_()
        assert all(isinstance(result,bytes) and result == expected for result in results)


def test_native_short_joins(engine):
    with engine() as (core, _):
        from distributed_kv_manager.engine.v1.v1_engine import _parallel_join
        assert not core._parallel_pack
        if _parallel_join is None:
            assert core._pack_raw_record(b"head", b"k", b"v") == b"headkv"
            return
        assert _parallel_join(b"head", b"") == b"head"
        assert _parallel_join(b"", b"data", b"") == b"data"
        assert _parallel_join(b"", b"\x00", b"v") == b"\x00v"
        with pytest.raises((BufferError,TypeError)):
            _parallel_join(b"", memoryview(b"abcdef")[::2])
