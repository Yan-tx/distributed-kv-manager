"""Planner regression cases for a 64 MiB SM80 staging slot."""
import pytest
from test_dkv_radix_baseline import engine  # noqa: F401


@pytest.mark.parametrize("n", [1, 32768, 33024, 63488, 94208, 129024, 131072])
def test_restore_windows(engine, n):
    with engine() as (core, _):
        spans = [(a, min(n, a + 2048), str(a)) for a in range(0, n, 2048)]
        windows = core._load_windows(spans, n, 32768)
        assert [(a, b) for _, _, a, b in windows] == [
            (a, min(n, a + 32768)) for a in range(0, n, 32768)
        ]
        assert [r for i, j, _, _ in windows for r in spans[i:j]] == spans


def test_validate_before_first_transfer(engine):
    with engine() as (core, _):
        for spans in ([], [(0, 16, "a")], [(0, 48, "a")],
                      [(0, 16, "a"), (15, 32, "b")],
                      [(0, 16, "a"), (17, 32, "b")]):
            assert core._load_windows(spans, 32, 16) is None
        spans = [(0, 8, "a"), (8, 20, "b"), (20, 32, "c")]
        assert core._load_windows(spans, 32, 16) == [
            (0, 1, 0, 8), (1, 2, 8, 20), (2, 3, 20, 32)
        ]
