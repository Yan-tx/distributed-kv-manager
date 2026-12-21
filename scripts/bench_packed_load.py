"""Isolated BF16 reload test. No vLLM or model. Run from the repository or kit."""
import argparse, concurrent.futures, importlib.util, statistics, time
from pathlib import Path
import torch

def module():
    for root in (Path(__file__).resolve().parent.parent,Path(__file__).resolve().parent / "runtime"):
        path=root/"distributed_kv_manager/engine/v1/packed_kv.py"
        if path.exists():
            spec=importlib.util.spec_from_file_location("packed_kv",path)
            mod=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("packed_kv.py")

kv=module()

def run(workers,repeats):
    torch.set_num_threads(1)
    n=94208
    slots=(torch.randperm(n//16)[:,None]*16+torch.arange(16)).flatten()
    layers=[torch.empty((n//16,16,4,256),dtype=torch.bfloat16,device="cuda").transpose(1,2) for _ in range(workers)]
    def payload(i):
        # Mirror raw header alignment. Each segment owns distinct host storage.
        raw=bytearray(19)+bytearray([i%251+1])*(4<<20)
        return torch.frombuffer(raw,dtype=torch.bfloat16,offset=19).view(2,2048,512)
    segments=[[(i*2048,(i+1)*2048,payload(i+j)) for i in range(46)] for j in range(workers)]
    def reload(j,budget):
        layer=layers[j]
        if budget:
            return kv.inject_chunks(layer,segments[j],slots,budget<<20)
        for a,b,x in segments[j]:
            kv.inject(layer,x.to(layer.device),slots[a:b])
        return 46
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        stats={k:[] for k in (0,16,64,192)}
        for rep in range(repeats+1):
            order=list(stats)
            for k in order[rep%4:]+order[:rep%4]:
                for layer in layers:layer.zero_()
                torch.cuda.synchronize()
                start=time.perf_counter()
                counts=list(pool.map(lambda j:reload(j,k),range(workers)))
                torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000
                if rep:stats[k].append(elapsed)
                else:
                    for j,x in enumerate(layers):
                        out=kv.gather(x,slots).cpu()
                        for a,b,v in segments[j]:
                            assert torch.equal(out[:,a:b].view(torch.uint8),v.view(torch.uint8))
                    print(workers,k,counts,"bitwise ok",flush=True)
        for k,v in stats.items():print("workers",workers,"MiB",k,"median ms",round(statistics.median(v),2),"runs",[round(t,2) for t in v],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--repeats",type=int,default=7)
    args=ap.parse_args()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    for w in (1,4):run(w,args.repeats)
