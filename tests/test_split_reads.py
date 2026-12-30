"""Two readers must release their shared index pin together on every exit."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
import threading

import pytest
import torch

from test_dkv_radix_baseline import engine  # noqa: F401
from test_concurrent_reads import target, data
from test_radix261222_load import prepare


OPTS = dict(
    radix_parallel_layer_reads=True,
    radix_layer_read_helpers=2,
    v1_pinned_layer_load=True,
    v1_direct_layer_read=True,
    layer_split_front=0,
    layer_stage_remote_to_local=False,
)


def seed(app):
    app.SPLIT_READ_MIN_BYTES = 1
    app._validate_crc = True
    rows = [replace(target(str(i)), disjoint=True) for i in range(5)]
    for i, t in enumerate(rows):
        assert app.upload(t.path, b"h" + bytes([i]) * 8)
    return rows


def test_real_staging_uses_both_readers(engine):  # noqa: F811
    with engine(**OPTS) as (core, app):
        app.SPLIT_READ_MIN_BYTES = 1
        assert app.layer_read_helpers == 2
        src, dst, slots, spans, _, buf, direct = prepare(core, app)
        _, host, mapping = core._stage_raw_layer(dst, slots, spans, direct, buf)
        assert torch.equal(host, src) and torch.equal(mapping, slots)
        assert app.split_reads == 1
    assert all(not t.is_alive() for t in app._read_pool._threads)


@pytest.mark.parametrize("case", ["disabled", "untrusted", "small", "single", "odd"])
def test_read_guards(engine, case):  # noqa: F811
    with engine(**(OPTS | dict(radix_parallel_layer_reads=case != "disabled"))) as (
        _,
        app,
    ):
        rows = seed(app)
        if case == "untrusted":
            rows[1] = replace(rows[1], disjoint=False)
        if case == "small":
            app.SPLIT_READ_MIN_BYTES = 16 << 20
        if case == "single":
            rows = rows[:1]
        assert app.read_layer_into(rows) == len(rows)
        assert all(data(t) == bytes([i]) * 8 for i, t in enumerate(rows))
        assert app.split_reads == int(case == "odd")


@pytest.mark.parametrize("side", ["primary", "helper"])
@pytest.mark.parametrize("fault", ["short", "header", "crc", "exception"])
def test_faults_on_either_half(engine, monkeypatch, side, fault):  # noqa: F811
    with engine(**OPTS) as (_, app):
        rows = seed(app)
        preadv = os.preadv

        def broken(fd, bufs, offset):
            size = preadv(fd, bufs, offset)
            if threading.current_thread().name.startswith("dkv-pread") == (
                side == "helper"
            ):
                if fault == "short":
                    return size - 1
                if fault == "exception":
                    raise OSError("injected preadv failure")
                bufs[0 if fault == "header" else 1][0] ^= 1
            return size

        monkeypatch.setattr(os, "preadv", broken)
        if fault == "exception":
            with pytest.raises(OSError, match="injected"):
                app.read_layer_into(rows)
        else:
            assert app.read_layer_into(rows) is None
        assert not any(s.users for s in app._states.values())
        monkeypatch.setattr(os, "preadv", preadv)
        assert app.read_layer_into(rows) == len(rows)
        assert all(data(t) == bytes([i]) * 8 for i, t in enumerate(rows))


@pytest.mark.parametrize("error", [False, True])
def test_snapshot_and_close_wait_for_slow_half(engine, monkeypatch, error):  # noqa: F811
    with engine(**OPTS) as (_, app):
        rows = seed(app)
        real = app._read_at
        ready, release, started = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )

        def paused(fd, targets, positions):
            if targets[0] is rows[0]:
                started.set()
                assert release.wait(8)
            else:
                assert started.wait(5)
                ready.set()
                if error:
                    raise OSError("injected primary failure")
            return real(fd, targets, positions)

        monkeypatch.setattr(app, "_read_at", paused)
        with ThreadPoolExecutor(2) as executor:
            task = executor.submit(app.read_layer_into, rows)
            try:
                assert ready.wait(5)
                assert app.upload(rows[0].path, b"hABCDEFGH")
                assert app.delete(rows[1].path)
                closing = executor.submit(app.close)
                with app._states_cv:
                    assert app._states_cv.wait_for(lambda: app._closed, timeout=4)
                assert not task.done() and not closing.done()
            finally:
                release.set()
            if error:
                with pytest.raises(OSError, match="primary"):
                    task.result(5)
            else:
                assert task.result(5) == len(rows)
                assert all(data(t) == bytes([i]) * 8 for i, t in enumerate(rows))
            closing.result(5)
