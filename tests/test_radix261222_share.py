"""Shared prefix transfer must never alias the destination pages of a sibling."""

import dataclasses

import pytest
import torch
from test_dkv_radix_baseline import engine  # noqa: F401
from test_radix261218_load import slot


def request(i, n=48):
    from distributed_kv_manager.engine.v1.v1_engine import _ReqMeta

    return _ReqMeta(
        req_id=str(i),
        token_ids=torch.arange(n),
        slot_mapping=torch.arange(i * n, (i + 1) * n),
        is_store=False,
        mm_hashes=[],
        folder_abs="/base/b",
        radix_chunk_ranges=[(0, 32, "a"), (32, n, "b")],
    )


def test_group_exact_prefix_only(engine):  # noqa: F811
    with engine(
        v1_direct_layer_read=True, v1_pinned_layer_load=True, v1_share_prefix_load=True
    ) as (e, _):
        assert e._share_prefix_load
        a, b, c, d = [request(i) for i in range(4)]
        d.token_ids[-1] = -1
        d.radix_chunk_ranges = [(0, 32, "a"), (32, 48, "c")]
        jobs = e._coalesce_prefix_jobs([(x, None) for x in (a, b, c, d)])
        assert len(jobs) == 2 and jobs[0][0] == (a, b, c) and jobs[1][0] is d
        other = torch.arange(48, 96)
        other[1] = other[0]
        for z in [
            dataclasses.replace(b, token_ids=b.token_ids + 1),
            dataclasses.replace(b, mm_hashes=["other"]),
            dataclasses.replace(b, folder_abs="other"),
            dataclasses.replace(b, slot_mapping=a.slot_mapping),
            dataclasses.replace(b, slot_mapping=other),
            dataclasses.replace(b, slot_mapping=b.slot_mapping - 48 * 3),
            dataclasses.replace(b, slot_mapping=b.slot_mapping[:-1]),
            dataclasses.replace(b, slot_mapping=b.slot_mapping + 1),
            dataclasses.replace(b, is_store=True),
        ]:
            assert len(e._coalesce_prefix_jobs([(a, None), (z, None)])) == 2
        assert len(e._coalesce_prefix_jobs([(a, None), (b, object())])) == 2
        e._offset_batch_read = True
        assert len(e._coalesce_prefix_jobs([(a, None), (b, None)])) == 2


@pytest.mark.parametrize("kind", ["ok", "format", "missing", "retry", "capacity"])
def test_group_has_one_read_or_falls_back(engine, monkeypatch, kind):  # noqa: F811
    with engine(
        v1_direct_layer_read=True, v1_pinned_layer_load=True, v1_share_prefix_load=True
    ) as (e, _):
        import distributed_kv_manager.engine.v1.v1_engine as module

        reqs = tuple(request(i) for i in range(3))
        events = []

        def candidates(h, layer):
            if h == "b" and kind == "missing":
                return []
            return [(h, "raw" if kind != "format" else "safetensors", None)]

        def transfer(v, a, spans, records, attn):
            events.append("one")
            assert a is reqs[0] and records.followers == reqs[1:]
            assert records.paths == ["a", "b"]
            s = slot(4096, 100 if kind == "capacity" else 160)
            indices = s.host_slots[:48]
            indices.copy_(a.slot_mapping)
            all_slots = e._shared_indices(records, indices, s, 144)
            if kind == "capacity":
                assert all_slots is None
                return False
            assert torch.equal(all_slots, torch.arange(144))
            with pytest.raises(IndexError):
                e._shared_indices(records, indices, s, 143)
            records.from_file = 2
            return kind != "retry"

        monkeypatch.setattr(e, "_get_kv_load_candidates", candidates)
        monkeypatch.setattr(e, "_inject_raw_layer", transfer)
        monkeypatch.setattr(
            e, "_load_and_inject", lambda *args: events.append(args[2].req_id)
        )
        monkeypatch.setattr(
            module,
            "_ttft_log",
            lambda name, **fields: (
                events.append(fields) if name == "load_and_inject" else None
            ),
        )
        e._load_shared_layer("layer", None, reqs, None)
        if kind == "ok":
            assert events[0] == "one"
            assert [
                (x["req"], x["file_segments"], x["shared_segments"]) for x in events[1:]
            ] == [("0", 2, 0), ("1", 0, 2), ("2", 0, 2)]
        else:
            assert events[-3:] == ["0", "1", "2"]
