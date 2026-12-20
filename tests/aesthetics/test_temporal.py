"""Reference measurements for aligned source and output changes."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from syncsummoner.aesthetics.temporal import frame_change, temporal_changes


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
