"""Frozen suffix predictions, covariate conditioning and split isolation."""

# pylint: disable=missing-function-docstring

from itertools import product

import numpy as np
import pytest

from syncsummoner.aesthetics.prediction import heldout_bits, mixture_bits, switching_bits


def test_suffix_counts_back_off_to_kt_and_never_learn_the_test():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    train = np.arange(8) < 4
    bits = heldout_bits(y, y, None, train, ~train, bins=2, order=2)
    assert set(bits) == {"history", "source", "marginal"}
    for values in bits.values():
        assert np.isnan(values[train]).all()
    np.testing.assert_allclose(bits["marginal"][~train], 1)
    np.testing.assert_allclose(2 ** -bits["history"][~train], [0.5, 2.5 / 3, 0.75, 0.75])
    assert 2 ** -bits["source"][4] == pytest.approx(2.5 / 3)


def test_control_carries_information_beyond_source_even_with_large_codes():
    source = np.tile([0, 0, 1, 1], 4)
    event = np.tile(np.array([2**64 - 1, 2**64 - 2], dtype=np.uint64), 8)
    y = source ^ (event == event[0])
    train = np.arange(y.size) < 12
    bits = heldout_bits(y, source, event, train, ~train, bins=2, order=0)
    np.testing.assert_allclose(bits["source"][~train], 1)
    np.testing.assert_allclose(2 ** -bits["control"][~train], 3.5 / 4)
    constant = heldout_bits(y, source, source, train, ~train)
    np.testing.assert_equal(constant["control"], constant["source"])


def test_reset_at_gap_break_split_and_nonfinite_data():
    y = np.tile([0.0, 1.0], 10)
    train = np.arange(20) < 8
    test = ~train
    test[10] = False
    x, events = y.copy(), y.copy()
    x[13], events[15], y[17] = np.inf, np.nan, np.nan
    bits = heldout_bits(y, x, events, train, test, breaks=np.arange(20) == 12)
    starts = [8, 11, 12, 14, 16, 18]
    np.testing.assert_equal(bits["history"][starts], bits["marginal"][starts])
    assert bits["history"][9] < bits["marginal"][9]
    for values in bits.values():
        assert np.isnan(values[[10, 13, 15, 17]]).all()


def test_future_extremes_do_not_change_test_prefix():
    y = np.arange(30, dtype=float)
    train = y < 10
    prefix = heldout_bits(y, y, y, train, ~train)
    y[20:] = 1e90
    changed = heldout_bits(y, y, y, train, ~train)
    for key, value in prefix.items():
        np.testing.assert_equal(value[:20], changed[key][:20])


def test_long_histories_do_not_wrap_and_unseen_symbols_keep_prior_mass():
    y = np.r_[np.zeros(120), np.ones(55)]
    train = np.arange(y.size) < 100
    bits = heldout_bits(y, np.zeros_like(y), None, train, ~train, order=64)
    assert np.isfinite(bits["history"][~train]).all()
    assert bits["marginal"][120] == pytest.approx(np.log2(208))
    assert bits["history"][120] == pytest.approx(np.log2(168))
    assert bits["history"][121] == bits["marginal"][121]
    np.testing.assert_equal(bits["source"], bits["history"])


def test_missing_split_produces_no_predictions():
    missing = heldout_bits([1], [1], [1], [False], [True])
    assert all(np.isnan(values).all() for values in missing.values())


@pytest.mark.parametrize(
    "override",
    [
        {"test": [True, True]},
        {"source": [0]},
        {"order": -1},
        {"past": [0, 1]},
        {"bins": 1.5},
        {"controls": [1]},
        {"controls": [0, 1.5]},
        {"output": [-1, 1]},
    ],
)
def test_invalid_inputs(override):
    args = {
        "output": [0, 1],
        "source": [0, 1],
        "controls": None,
        "train": [True, False],
        "test": [False, True],
    }
    with pytest.raises(ValueError):
        heldout_bits(**{**args, **override})


@pytest.mark.parametrize("events", [None, np.tile([0, 0, 1, 1], 10)])
def test_multiscale_uses_only_available_past_and_resets(events):
    y = np.tile([0.0, 1.0], 20)
    train = np.arange(40) < 24
    past = np.column_stack((np.roll(y, 1), np.full(y.size, np.nan)))
    past[[0, 24, 27], 0] = np.nan
    bits = heldout_bits(
        y, np.zeros_like(y), events, train, ~train, order=0, past=past, breaks=np.arange(40) == 32
    )
    base = bits["control" if events is not None else "source"]
    scales = bits["multiscale"]
    assert np.isnan(scales[train]).all()
    available = np.isfinite(past[:, 0]) & ~train & (np.arange(40) != 32)
    assert np.all(scales[available] < base[available])
    np.testing.assert_equal(scales[~available], base[~available])
    past[-1, 0] = 1e100
    changed = heldout_bits(
        y, np.zeros_like(y), events, train, ~train, order=0, past=past, breaks=np.arange(40) == 32
    )
    np.testing.assert_equal(scales[:-1], changed["multiscale"][:-1])


def test_bayesian_mixture_scores_before_observation_and_resets():
    models = {"a": -np.log2([0.25, 0.75, np.nan, 0.25]), "b": -np.log2([0.75, 0.25, np.nan, 0.75])}
    bits = mixture_bits(models)
    np.testing.assert_allclose(2**-bits, [0.5, 0.375, np.nan, 0.5])
    assert bits[:2].sum() <= min(x[:2].sum() for x in models.values()) + 1


def test_switching_prefix_likelihood_sums_over_all_expert_paths():
    likelihood = np.array([[0.1, 0.8, 0.2], [0.7, 0.3, 0.5], [0.4, 0.1, 0.9], [0.2, 0.6, 0.3]])
    models = {str(i): -np.log2(column) for i, column in enumerate(likelihood.T)}
    experts = len(models)
    evidence = []
    for length in range(1, len(likelihood) + 1):
        total = 0.0
        for path in product(range(experts), repeat=length):
            prior = 1 / experts
            for t in range(1, length):
                prior *= (t * (path[t] == path[t - 1]) + 1 / experts) / (t + 1)
            total += prior * np.prod(likelihood[np.arange(length), path])
        evidence.append(total)
    np.testing.assert_allclose(np.cumsum(switching_bits(models)), -np.log2(evidence))


def test_switching_resets_both_prior_and_age_when_one_expert_is_missing():
    models = {"a": -np.log2([0.9, 0.9, np.nan, 0.9, 0.9]), "b": -np.log2(np.full(5, 0.1))}
    bits = switching_bits(models)
    np.testing.assert_allclose(2**-bits, [0.5, 0.66, np.nan, 0.5, 0.66])


def test_switching_tracks_a_regime_change_before_the_fixed_mixture_recovers():
    first = np.repeat([0.9, 0.1], 16)
    models = {"a": -np.log2(first), "b": -np.log2(1 - first)}
    adaptive = switching_bits(models)
    fixed = mixture_bits(models)
    assert adaptive[16] > adaptive[15]
    assert adaptive[-1] < fixed[-1]
    assert adaptive.sum() < fixed.sum()
