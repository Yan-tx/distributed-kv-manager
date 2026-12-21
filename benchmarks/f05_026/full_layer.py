"""Synthetic CUDA layout check only. No vLLM service, user requests or timings."""
import os, torch, struct
from collections import deque
from types import SimpleNamespace
from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl
from distributed_kv_manager.engine.v1 import packed_kv

@torch.inference_mode()
def check():
    assert packed_kv.enabled()
    n=63488
    e=object.__new__(V1KVEngineImpl)
    e._block_size=16
    e._pinned_cpu_save=e._radix_request_batch_io=e._defer_save_commit=e._pinned_layer_load=True
    e._save_executor=object()
    e._save_flush_shards=1
    e._async_load_workers=4
    e._save_staging_pool=deque()
    e._load_staging_pool=deque()
    layer=torch.zeros(4096,16,4,256,device='cuda',dtype=torch.bfloat16).transpose(1,2)
    e.register_kv_caches({'test':layer})
    assert len(e._save_staging_pool)==1 and e._save_staging_bytes==64<<20
    assert len(e._load_staging_pool)==4 and all(slot.host.nbytes==128<<20 for slot in e._load_staging_pool)
    torch.manual_seed(42)
    slots=torch.randperm(65536)[:n]
    req=SimpleNamespace(slot_mapping=slots)
    data=torch.randint(-120,121,(2,n,512),dtype=torch.int8).to(torch.bfloat16)
    ranges=[(i,i+2048,str(i)) for i in range(0,n,2048)]
    header=struct.pack('<4sBBBIII',b'KVBN',1,2,3,2,2048,512)
    records=[header+data[:,a:b].contiguous().view(torch.uint8).numpy().tobytes() for a,b,_ in ranges]
    torch.cuda.synchronize()
    assert e._inject_raw_layer(layer,req,ranges,records,None)
    actual=packed_kv.gather(layer,slots).cpu()
    assert torch.equal(data.view(torch.uint8),actual.view(torch.uint8))
    assert len(e._load_staging_pool)==4
    print('CUDA full layer PASS',n,'tokens, 31 ranges,',data.nbytes,'bytes bitwise equal')
if __name__=='__main__':check()
