"""Exercise the static graph with fresh queries, remapped pages and ragged tails."""
from collections import Counter

import pytest
import torch

from distributed_kv_manager.engine.v1.shared_decode import SharedDecode


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_replans_before_every_replay():
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(302938)
    ws = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    graph_path = SharedDecode(ws, 128**-.5, Counter(), graph_pages=2304)
    eager = SharedDecode(ws, 128**-.5, Counter())
    kv = torch.randn(2128, 16, 4, 256, device=device, dtype=torch.bfloat16, generator=rng)
    q = torch.randn(4, 36, 128, device=device, dtype=kv.dtype, generator=rng)[:, :28]
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    ref = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    distinct = []
    for i, tail in enumerate(([1, 1, 1, 1], [1, 1, 1, 1], [2, 4, 3, 1], [1, 1, 1, 1])):
        pages = torch.randperm(len(kv), device=device, dtype=torch.int32, generator=rng)
        table = torch.cat([pages[:2048].repeat(4, 1), pages[2048:].view(4, -1)], dim=1)
        q.normal_(generator=rng)
        last = [1 + (i*9 + k*5) % 16 for k in range(4)]
        ids = [0]
        for n in tail:
            ids.append(ids[-1] + 2048 + n)
        plan = [0, 1, 2, 3, 4], ids, last
        assert graph_path.plan(table, plan)
        assert eager.plan(table, plan)
        eager.run(q, kv, ref)
        if not i:
            key = graph_path.graph_key()
            assert key is not None
            for _ in range(3):
                graph_path.run(q, kv, out)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                graph_path.run(q, kv, out)
        if graph_path.graph_key() == key:
            out.fill_(float('nan'))
            graph.replay()
            distinct.append(i)
        else:
            graph_path.run(q, kv, out)
        assert torch.equal(ref, out)
    assert {0, 1, 3}.issubset(distinct)
    assert not graph_path.plan(table, ([0, 1, 2, 3, 5], ids, last))
    assert not graph_path.plan(table[:3], ([0, 1, 2, 3], ids[:4], last[:3]))
    assert not graph_path.plan(table, ([0, 1, 2, 3, 4], [2305*i for i in range(5)], last))
