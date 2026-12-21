"""Equal-budget replay of parameter discovery on repeated, phase-aligned charts."""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.ensemble import ExtraTreesRegressor

from syncsummoner.compose.forecast import Trace, load_trace
from syncsummoner.progress import track


def propose(states: np.ndarray, calibration: np.ndarray, count: int) -> np.ndarray:
    """Extend a measured prefix by farthest-first traversal of predicted responses."""
    n = len(calibration)
    if states.ndim != 2 or calibration.ndim != 2 or n < 2 or not 0 < count <= len(states) - n:
        raise ValueError("need two or more calibration rows and enough candidate settings")
    if len(np.unique(states, axis=0)) != len(states):
        raise ValueError("settings must be distinct")
    model = ExtraTreesRegressor(random_state=0).fit(states[:n], calibration)
    predicted = model.predict(states[n:]).reshape(len(states) - n, -1)
    nearest = cdist(predicted, calibration, "cityblock").min(axis=1)
    selected = np.empty(count, dtype=int)
    for i in track(range(count), desc="predicted settings", unit="setting"):
        j = nearest.argmax()
        selected[i] = j + n
        np.minimum(nearest, np.abs(predicted - predicted[j]).sum(axis=1), out=nearest)
        nearest[j] = -1
    return selected


def _panel(trace: Trace, period: int, guard: int):
    if trace.states is None or period <= guard + trace.spans[-1] or guard < 0 or len(trace.times) % period:
        raise ValueError("need planned states and complete periods with room for settled history")
    slots = np.arange(len(trace.times)).reshape(-1, period)[:, guard:]
    states = trace.states[slots[:, -1]]
    if np.any(trace.states[slots] != states[:, None]) or np.any(trace.landings[slots] != 0):
        raise ValueError("controls must settle within the guard")
    changes = trace.values[slots[:, trace.spans[-1] :]]
    if not np.isfinite(changes).all() or not np.all(changes[:, :, :, 0] == changes[0, :, :, 0]):
        raise ValueError("expected complete repeated input motion at every phase")
    return states, changes[:, :, :, 1:].reshape(len(states), -1)


def score(first, repeat, prefix, additions):
    """Score independent repeat responses, in mean absolute digital levels."""
    chosen = np.r_[np.arange(prefix), additions]
    width = repeat.shape[1]
    distances = cdist(repeat, first[chosen], "cityblock") / width
    matches = distances[additions]
    diagonal = np.arange(len(additions)), np.arange(prefix, len(chosen))
    errors = matches[diagonal]
    matches[diagonal] = np.inf
    return {
        "additions": additions.tolist(),
        "diversity": float(pdist(repeat[chosen], "cityblock").mean() / width),
        "novelty": float(distances[additions, :prefix].min(axis=1).mean()),
        "coverage_error": float(distances.min(axis=1).mean()),
        "repeat_error": float(errors.mean()),
        "identified": int(np.count_nonzero(errors < matches.min(axis=1))),
    }


def compare(first: Path, repeat: Path, *, period: int, guard: int, prefix: int, count: int):
    """Compare the next Sobol block with a batch selected from the same candidate pool."""
    a, b = (load_trace(path.parent, {"take": path.name}) for path in (first, repeat))
    if (
        a.program != b.program
        or a.key == b.key
        or a.source != b.source
        or not np.array_equal(a.spans, b.spans)
    ):
        raise ValueError("need distinct takes of one program and source with matching spans")
    states, measured = _panel(a, period, guard)
    other, repeated = _panel(b, period, guard)
    lookup = {tuple(state): i for i, state in enumerate(other)}
    if len(lookup) != len(other) or set(lookup) != set(map(tuple, states)):
        raise ValueError("repeat must cover the same distinct settings")
    repeated = repeated[[lookup[tuple(state)] for state in states]]
    if prefix < 2 or prefix + count >= len(states):
        raise ValueError("reserve calibration and unselected settings")
    guided = propose(states, measured[:prefix], count)
    return {
        "program": a.program,
        "settings": len(states),
        "prefix": prefix,
        "sobol": score(measured, repeated, prefix, np.arange(prefix, prefix + count)),
        "guided": score(measured, repeated, prefix, guided),
    }
