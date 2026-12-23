"""Only the final incomplete group can gain a boundary. Real scheduler and metadata."""

import pytest
from test_dkv_radix_baseline import engine, request, schedule  # noqa: F401


def write(core, req):
    items = schedule(core, req, len(req.prompt_token_ids)).requests
    spans = []
    for r in items:
        assert r.is_store
        start, end, h = r.radix_chunk_ranges[0]
        spans.append((start, end, h))
        core._v1_meta.mark_hash_stored(r.folder_abs, end, file_size=1)
    return spans


def fork(size, common):
    q = request(f"fork-{size}-{common}", size)
    q.prompt_token_ids[common:] = [-1] * (size + 1 - common)
    return q


def test_tail_checkpoint_reuses_branch_and_stops_at_first_hole(engine):  # noqa: F811
    with engine(radix_tail_checkpoint=True) as (core, _):
        assert core._radix_tail_checkpoint
        spans = write(core, request("first", 32080, range(2005)))
        assert [(i, j) for i, j, h in spans][-2:] == [(30720, 32000), (32000, 32080)]
        assert len(spans) == 17 and sum(j - i for i, j, _ in spans) == 32080
        for n, share, expected in [
            (32080, 32080, 32080),
            (32093, 32046, 32000),
            (32064, 31999, 30720),
            (32272, 32055, 30720),
            (32256, 32046, 30720),
            (32000, 32000, 32000),
        ]:
            assert core.get_num_new_matched_tokens(fork(n, share), 0) == (
                expected,
                False,
            )
        for i, j, h in spans:
            if j == 30720:
                core._v1_meta._manager.delete_metadata(f"{core._storage_path}/{h}")
    with engine(radix_tail_checkpoint=True) as (core, _):
        assert core.get_num_new_matched_tokens(fork(32080, 32080), 0) == (28672, False)


def test_old_full_tail_cannot_be_mistaken_for_short_suffix(engine):  # noqa: F811
    with engine() as (core, _):
        old = write(core, request("old", 3408, range(213)))
        assert [(a, b) for a, b, _ in old] == [(0, 2048), (2048, 3408)]
    with engine(radix_tail_checkpoint=True) as (core, _):
        assert core.get_num_new_matched_tokens(request("new", 3408), 0) == (2048, False)
        match = core._radix_match_prefix(list(range(3408)), [])
        ranges = core._radix_build_aligned_ranges(match)
        assert ranges[0][1:] == old[0]
        assert ranges[-1][3] != old[-1][2]
        root, end, key = ranges[-2][1:]
        assert (root, end) == (2048, 3328)
        core._v1_meta.mark_hash_stored(f"{core._storage_path}/{key}", end, file_size=1)
    with engine(radix_tail_checkpoint=True) as (core, _):
        assert core.get_num_new_matched_tokens(request("new2", 3408), 0) == (
            3328,
            False,
        )


@pytest.mark.parametrize(
    "chunk,stride", [(256, 8), (128, 4), (16, 2), (256, 1), (20, 8)]
)
def test_partition_contiguous_and_bounded(engine, chunk, stride):  # noqa: F811
    with engine(chunk, stride, radix_tail_checkpoint=True) as (core, _):
        assert core._radix_tail_checkpoint == (stride > 1 and chunk % 16 == 0)
        names = {}
        for n in range(0, 4200, 13):
            tokens = list(range(n))
            ends, keys = core._radix_build_chain(tokens, [])
            idx = core._radix_checkpoint_indices(len(ends), ends)
            normal = core._radix_checkpoint_indices(len(ends))
            assert 0 <= len(idx) - len(normal) <= 1
            assert set(normal).issubset(idx)
            cursor = 0
            for i in idx:
                interval = (cursor, ends[i])
                assert names.setdefault(keys[i], interval) == interval
                assert cursor < ends[i] and ends[i] % 16 == 0
                cursor = ends[i]
            assert cursor == n // 16 * 16


def test_store_only_when_complete_and_no_duplicate_emission(engine):  # noqa: F811
    with engine(radix_tail_checkpoint=True, radix_compact_store_meta=True) as (core, _):
        q = request("cached", 3408, range(213))
        seen = []
        for n in (2048, 3327, 3328, 3328, 3408):
            seen.extend(
                x.radix_chunk_ranges[0][:2] for x in schedule(core, q, n).requests
            )
        assert seen == [(0, 2048), (2048, 3328), (3328, 3408)]
