"""Frozen, train-only predictors of frame change with known source and action covariates."""

from __future__ import annotations

import numpy as np


def _symbols(values: np.ndarray, train: np.ndarray, bins: int) -> np.ndarray:
    """Training quantiles with equal observations kept in the same bin."""
    sample = np.sort(values[train])
    midpoint = np.searchsorted(sample, values) + np.searchsorted(sample, values, side="right")
    return np.minimum((midpoint * (bins / (2 * sample.size))).astype(np.int64), bins - 1)


def _pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dense IDs for pairs without radix powers or allocations indexed by event codes."""
    keys = np.column_stack((a, b))
    pairs = keys.view(np.dtype((np.void, 2 * keys.itemsize))).ravel()
    return np.unique(pairs, return_inverse=True)[1]


def _conditional(
    prior: np.ndarray,
    symbols: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    age: np.ndarray,
    order: int,
    bins: int,
    known: np.ndarray | None = None,
) -> np.ndarray:
    """Use the longest supported suffix with a fresh KT distribution, falling back on unseen contexts."""
    prob = prior.copy()
    if known is not None and np.ptp(known[train]) == 0:
        return prob
    context = np.empty_like(symbols) if known is None else known.copy()
    for depth in range(int(known is None), order + 1):
        at = np.flatnonzero(age >= depth)
        fit, score = train[at], test[at]
        if not fit.any() or not score.any():
            break
        if depth:
            previous = symbols[at - depth]
            context[at] = previous if known is None and depth == 1 else _pair(context[at], previous)
        ids = context[at]
        joint = _pair(ids, symbols[at])
        total = np.bincount(ids[fit], minlength=int(ids.max()) + 1)
        seen = np.bincount(joint[fit], minlength=int(joint.max()) + 1)
        index = at[score]
        n = total[ids[score]]
        prob[index] = np.where(n, (seen[joint[score]] + 0.5) / (n + bins / 2), prob[index])
    return prob


def _inputs(output, source, controls, train, test, breaks, order, bins):
    """Validate observations and use the same finite support for all models."""
    y, x = np.asarray(output, dtype=float), np.asarray(source, dtype=float)
    train, test = np.asarray(train), np.asarray(test)
    reset = np.zeros(y.shape, dtype=bool) if breaks is None else np.asarray(breaks)
    if y.ndim != 1 or any(a.shape != y.shape for a in (x, train, test, reset)):
        raise ValueError("expected matching vectors")
    if any(a.dtype != bool for a in (train, test, reset)) or np.any(train & test):
        raise ValueError("expected boolean masks with disjoint train and test")
    if not all(isinstance(v, (int, np.integer)) for v in (order, bins)):
        raise ValueError("order and bins must be integers")
    order, bins = int(order), int(bins)
    if order < 0 or bins < 2 or np.any((np.isfinite(y) & (y < 0)) | (np.isfinite(x) & (x < 0))):
        raise ValueError("need nonnegative changes, order >= 0 and bins >= 2")
    valid = np.isfinite(y) & np.isfinite(x)
    codes = None
    if controls is not None:
        codes = np.asarray(controls)
        if codes.shape != y.shape:
            raise ValueError("expected a control per frame")
        valid &= np.isfinite(codes)
        events = codes[valid]
        if np.any(events < 0) or (events.dtype.kind == "f" and np.any(events != np.floor(events))):
            raise ValueError("expected nonnegative integer event codes")

    return y, x, codes, train & valid, test & valid, reset


def _extend(prob, context, feature, symbols, train, test, age, order, bins):
    """Skip a covariate when it cannot distinguish additional training contexts."""
    combined = _pair(context, feature)
    if np.unique(combined[train]).size != np.unique(context[train]).size:
        prob = _conditional(prob, symbols, train, test, age, order, bins, combined)
    return prob, combined


def heldout_bits(
    output: np.ndarray,
    source: np.ndarray,
    controls: np.ndarray | None,
    train: np.ndarray,
    test: np.ndarray,
    *,
    order: int = 3,
    bins: int = 8,
    breaks: np.ndarray | None = None,
    past: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Score held-out changes in bits using only counts and bin boundaries fitted on training frames.

    The KT marginal backs off output history. Current source, then source with current control,
    each extend the preceding model with suffixes of increasing length starting at zero.
    Gaps, split changes, nonfinite observations and explicit breaks reset history before a frame.
    Optional past columns are already lagged, shortest first, with NaN for windows crossing
    boundaries. Each available prefix extends the known covariates for multiscale prediction.
    Unscored positions are NaN. Controls are discrete event codes known before the output.
    """
    y, x, codes, train, test, reset = _inputs(output, source, controls, train, test, breaks, order, bins)
    names = ["marginal", "history", "source"]
    if codes is not None:
        names.append("control")
    if past is not None:
        past = np.asarray(past, dtype=float)
        if past.ndim != 2 or past.shape[0] != y.size:
            raise ValueError("expected one row of lagged predictors per frame")
        names.append("multiscale")
    order, bins = int(order), int(bins)
    if not train.any() or not test.any():
        return {key: np.full(y.size, np.nan) for key in names}

    split = train.astype(int) - test
    index = np.arange(y.size)
    starts = reset | np.r_[True, split[1:] != split[:-1]]
    age = np.where(train | test, index - np.maximum.accumulate(np.where(starts, index, 0)), -1)
    _, symbols = np.unique(_symbols(y, train, bins), return_inverse=True)
    current = _symbols(x, train, bins)
    counts = np.bincount(symbols[train], minlength=int(symbols.max()) + 1)
    marginal = np.full(y.size, np.nan)
    marginal[test] = (counts[symbols[test]] + 0.5) / (train.sum() + bins / 2)
    args = (symbols, train, test, age, order, bins)
    history = _conditional(marginal, *args)
    conditioned = _conditional(history, *args, current)
    models = [marginal, history, conditioned]
    if codes is not None:
        event = np.unique(codes, return_inverse=True)[1]
        conditioned, current = _extend(conditioned, current, event, *args)
        models.append(conditioned)
    if past is not None:
        usable = age > 0
        for column in past.T:
            usable &= np.isfinite(column)
            if not (train & usable).any() or not (test & usable).any():
                break
            feature = _symbols(column, train & usable, bins)
            conditioned, current = _extend(
                conditioned, current, feature, symbols, train & usable, test & usable, age, order, bins
            )
        models.append(conditioned)
    return {key: -np.log2(p) for key, p in zip(names, models)}


def mixture_bits(models: dict[str, np.ndarray]) -> np.ndarray:
    """Causal equal-prior Bayesian mixture, restarting at each gap in the common test support.

    The cumulative surprise through an observation is the negative log of the
    mean expert likelihood for that prefix. Its increment scores the observation.
    """
    from scipy.special import logsumexp

    bits = np.stack(list(models.values()))
    good = np.isfinite(bits).all(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
    result = np.full(good.shape, np.nan)
    for start, stop in edges.reshape(-1, 2):
        logp = -np.log(2) * bits[:, start:stop].cumsum(axis=1)
        total = (np.log(len(models)) - logsumexp(logp, axis=0)) / np.log(2)
        result[start:stop] = np.diff(total, prepend=0.0)
    return result


def switching_bits(models: dict[str, np.ndarray]) -> np.ndarray:
    """Predict with a decaying share of uniform expert mass, restarting at every gap.

    Before event t (zero based), retain t/(t+1) of the previous posterior.
    Subtracting each row's best score keeps likelihoods representable even
    when every expert assigns a very small probability to the observation.
    """
    bits = np.column_stack(list(models.values()))
    result = np.full(len(bits), np.nan)
    at = np.flatnonzero(np.isfinite(bits).all(axis=1))
    scores = bits[at]
    best = scores.min(axis=1)
    likelihood = np.exp2(best[:, None] - scores)
    posterior = np.zeros(bits.shape[1])
    previous = -2
    age = 0
    for row, index in enumerate(at):
        age = age + 1 if index == previous + 1 else 0
        posterior *= age
        posterior += 1 / posterior.size
        posterior *= likelihood[row]
        mass = posterior.sum()
        result[index] = best[row] - np.log2(mass / (age + 1))
        posterior /= mass
        previous = index
    return result
