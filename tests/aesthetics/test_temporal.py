"""Reference measurements for aligned source and output changes."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from syncsummoner.aesthetics.temporal import frame_change, multiscale_changes, temporal_changes


@pytest.mark.parametrize("span", [1, 3, 8, 12])
def test_block_boundaries_do_not_change_results(span):
    x, y = np.random.default_rng(42).integers(256, size=(2, 10, 3, 5, 7), dtype=np.uint8)
    got = temporal_changes(x, y, span=span, batch=3)
    assert np.isnan(got[:span]).all()
    for index, signal in enumerate((x.astype(float), y.astype(float), y.astype(float) - x)):
        delta = np.abs(signal[span:] - signal[:-span])
        np.testing.assert_array_equal(got[span:, index], delta.mean(axis=(2, 3)))
    np.testing.assert_allclose(frame_change(x, span, batch=2)[span:], got[span:, 0].mean(axis=1))


def test_source_cut_cancels_but_opposing_chroma_is_visible():
    x = np.zeros((2, 3, 1, 1), np.uint8)
    x[0, 1] = x[1, 0] = 255
    y = x.copy()
    y[:, 1] = y[::-1, 1]
    np.testing.assert_array_equal(temporal_changes(x, y)[1, 2], [0, 510, 0])


def test_bad_inputs():
    x = np.zeros((2, 3, 1, 1), np.uint8)
    for a, b in [(x, x[:1]), (x, x.astype(float))]:
        with pytest.raises(ValueError):
            temporal_changes(a, b)
    with pytest.raises(ValueError):
        temporal_changes(x, x, backend="unknown")
    with pytest.raises(ValueError):
        frame_change(x, 0)


@pytest.mark.parametrize("backend", ["cpu", "auto", "cuda"])
@pytest.mark.parametrize("batch", [1, 5, 32])
def test_multiscale_respects_entire_interval_and_reset_side(backend, batch):
    if backend == "cuda":
        xp = pytest.importorskip("cupy")
        if not xp.is_available():
            pytest.skip("no CUDA device")
    x, y = np.random.default_rng(12).integers(256, size=(2, 23, 2, 7, 10), dtype=np.uint8)
    x, y = x[..., ::-1], y[..., ::-1]
    spans = (4, 1, 11, 4, 23)
    valid, breaks = np.ones(len(x), bool), np.zeros(len(x), bool)
    valid[5] = False
    breaks[[0, 9]] = True
    result = multiscale_changes(x, y, spans=spans, valid=valid, breaks=breaks, batch=batch, backend=backend)
    assert result.dtype == np.float64
    expected = np.full((len(x), len(spans), 3, 2), np.nan)
    for col, span in enumerate(spans):
        for i in range(span, len(x)):
            j = i - span
            if valid[j : i + 1].all() and not breaks[j + 1 : i + 1].any():
                dx = x[i].astype(float) - x[j]
                dy = y[i].astype(float) - y[j]
                expected[i, col] = np.abs([dx, dy, dy - dx]).mean(axis=(2, 3))
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "kwargs", [{"spans": ()}, {"spans": (0,)}, {"batch": 0}, {"valid": [True]}, {"breaks": [[False]]}]
)
def test_invalid_history_arguments(kwargs):
    x = np.zeros((3, 1, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        multiscale_changes(x, x, **kwargs)


def test_empty_recording_has_correct_axes():
    x = np.empty((0, 3, 2, 1), dtype=np.uint8)
    assert multiscale_changes(x, x).shape == (0, 6, 3, 3)


@pytest.mark.parametrize("start", [2, 100])
def test_upload_plan_never_transfers_an_unused_frame_or_a_duplicate(start):
    from syncsummoner.aesthetics.temporal import _batch_pairs

    spans = (1, 2, 100)
    frames = np.arange(start + 4)
    rows, cols, take, pairs = _batch_pairs(start, len(frames), spans)
    required = [(i, i - s) for i in range(start, len(frames)) for s in spans if s <= i]
    np.testing.assert_array_equal(frames[take], np.unique(required))
    np.testing.assert_array_equal(frames[take][pairs], required)
    np.testing.assert_array_equal(rows + start, np.asarray(required)[:, 0])
    np.testing.assert_array_equal(np.asarray(spans)[cols], np.subtract(*np.asarray(required).T))


def test_explicit_cuda_request_needs_the_extra(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "cupy", None)
    x = np.zeros((2, 1, 2, 2), np.uint8)
    with pytest.raises(RuntimeError, match="gpu extra"):
        multiscale_changes(x, x, backend="cuda")


def test_partition_splitting_matches_fixed_batches():
    import gateburner as gb

    x, y = np.random.default_rng(42).integers(256, size=(2, 19, 2, 7, 10), dtype=np.uint8)
    direct = multiscale_changes(x, y, batch=4)
    split = multiscale_changes(x, y, backend="auto", budget=gb.Cost(host=4096))
    np.testing.assert_array_equal(split, direct)
    with pytest.raises(MemoryError):
        multiscale_changes(x, y, budget=gb.Cost(host=1))


def test_sparse_endpoint_gather_fits_reserved_input_space():
    import gateburner as gb
    from syncsummoner.aesthetics.temporal import _gather, _gpu_workspace

    x, y = np.random.default_rng(18).integers(256, size=(2, 40, 3, 4, 8), dtype=np.uint8)
    spans = (1, 9, 30)
    part = gb.Part((x, y, spans), (30, 32), (30, 32))
    rows, cols, pairs, src, dst = _gather(part)
    expected = np.column_stack((rows, rows - np.asarray(spans)[cols]))
    assert len(src) == len(np.unique(expected))
    np.testing.assert_array_equal(src[pairs], x[expected])
    np.testing.assert_array_equal(dst[pairs], y[expected])
    workspace = _gpu_workspace(part)
    assert workspace.gpu >= src.nbytes + dst.nbytes + pairs.nbytes + len(rows) * 3 * x.shape[1] * 8
