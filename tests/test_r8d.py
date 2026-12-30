"""Multi-reader scatter uses CPU tensors with the production maps and append logs."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from test_dkv_radix_baseline import LAYER, engine  # noqa: F401
from test_file_windows import CpuLayer, OPTIONS
from test_radix261218_load import slot
from test_radix261222_share import request


def test_single_repeat(engine):  # noqa: F811
    from distributed_kv_manager.storage.v1.layer_read import LayerRead
    with engine(**OPTIONS, v1_admit_repeat_reads=True, v1_admit_per_record=True) as (e,app):
        store=e._v1_storage
        def row(i):
            return LayerRead(f'{i}/{LAYER}',b'h',memoryview(bytearray(4)),memoryview(bytearray(4)))
        for i in range(32):
            assert app.upload(row(i).path,b'h'+bytes([i])*8)
        assert store.read_layer_into([row(i) for i in range(16)])==16
        batch=[row(7)]+[row(i) for i in range(16,31)]
        assert store.read_layer_into(batch)==16
        assert store._backend.cache_stats()['admitted']==1
        batch[0].key[:]=b'XXXX'
        again=row(7)
        assert store.read_layer_into([again])==0
        assert bytes(again.key)==bytes([7])*4
        assert store.read_layer_into([row(31),row(32)]) is None
        assert store.read_layer_into([row(31)])==1
        assert store._backend.cache_stats()['admitted']==1


@pytest.mark.parametrize('case',['long','invalid','fault','disabled','donor','indices','unequal'])
def test_shared_windows(engine,monkeypatch,case):  # noqa: F811
    monkeypatch.setenv('DKV_KV_LAYOUT','flash026')
    monkeypatch.setattr(torch.cuda,'stream',lambda x:nullcontext())
    from distributed_kv_manager.engine.v1 import branch,packed_kv
    from distributed_kv_manager.engine.v1.v1_engine import _DirectLayer
    n=130944
    with engine(**OPTIONS,v1_share_prefix_load=True,v1_window_shared_prefix=case!='disabled') as (e,app):
        e._save_staging_enabled=True
        spans=[(i,min(i+2048,n),str(i)) for i in range(0,n,2048)]
        group=tuple(request(i,n) for i in range(3))
        for q in group:
            q.radix_chunk_ranges=spans
            if case in ('donor','unequal'):
                q.donor=branch.Slice(spans[-1][0],n,spans[-1][2],131072)
        if case=='unequal':
            group[1].donor=None
        jobs=e._coalesce_prefix_jobs([(q,None) for q in group])
        if case in ('disabled','unequal'):
            assert len(jobs)==3
            return
        assert len(jobs)==1 and jobs[0][0]==group
        width=4
        count=32768
        trace=[]
        for _ in range(2):
            buf=slot(2*width*count*4,3*16384 if case=='indices' else 131072)
            buf.copied=NS(record=lambda:trace.append('submit'),synchronize=lambda:trace.append('wait'))
            buf.stream=None
            e._save_staging_pool.append(buf)
        expected=torch.arange(2*131072*width,dtype=torch.float32).reshape(2,131072,width)
        paths=[]
        for i,(a,b,k) in enumerate(spans):
            path=f'{k}/{LAYER}.kvbin'
            paths.append(path)
            stop=131072 if case=='donor' and b==n else b
            if case!='fault' or i!=38:
                assert app.upload(path,e._serialize_kv_raw(expected[:,a:stop]))
        layer=CpuLayer(torch.zeros((3*n//16,1,16,8)))
        records=_DirectLayer(paths,followers=group[1:])
        def restore():
            return e._inject_raw_layer(layer,group[0],spans,records,None)
        if case=='invalid':
            group[-1].slot_mapping[-1]=3*n
            with pytest.raises(IndexError):
                restore()
            assert not trace
        elif case=='fault':
            with pytest.raises(RuntimeError,match='failed to stage KV window'):
                restore()
            assert trace==['submit','wait']*2
        else:
            assert restore()
            assert records.from_file==64
            assert trace==['submit','wait']*(8 if case=='indices' else 4)
            assert e._v1_storage._backend.cache_stats()['misses']==64
            for r in group:
                assert torch.equal(packed_kv.gather(layer.data,r.slot_mapping),expected[:,:n])
        assert len(e._save_staging_pool)==2
