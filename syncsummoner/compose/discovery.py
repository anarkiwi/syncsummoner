"""Equal-budget replay of parameter discovery on repeated, phase-aligned charts."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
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


def _aligned(paths, period, guard):
    first, *rest = paths
    base = load_trace(first.parent, {"take": first.name})
    states, measured = _panel(base, period, guard)
    vectors = list(map(tuple, states))
    unique = set(vectors)
    if len(unique) != len(states):
        raise ValueError("settings must be distinct")
    keys = {base.key}
    rows = [measured]
    for path in rest:
        trace = load_trace(path.parent, {"take": path.name})
        if (
            trace.program != base.program
            or trace.key in keys
            or trace.source != base.source
            or not np.array_equal(trace.spans, base.spans)
        ):
            raise ValueError("need distinct takes of one program and source with matching spans")
        keys.add(trace.key)
        other, repeated = _panel(trace, period, guard)
        lookup = {tuple(state): i for i, state in enumerate(other)}
        if len(lookup) != len(other) or lookup.keys() != unique:
            raise ValueError("repeat must cover the same distinct settings")
        rows.append(repeated[[lookup[v] for v in vectors]])
    return base.program, states, rows


def repeat_priority(first, second=None):
    """Rank isolated responses or, after two loads, observed disagreements."""
    if second is None:
        distance, _ = cKDTree(first).query(first, k=2, p=1)
        risk = distance[:, 1] / first.shape[1]
    else:
        risk = np.abs(first - second).mean(axis=1)
    return np.argsort(-risk, kind="stable")


def repeat_errors(loads, selected, *, paired):
    """Evaluate selected revisits and the exact expected MAE of uniform revisits."""
    a, b, c, test = loads
    original = (a + b) / 2 if paired else a
    median = np.median([a, b, c], axis=0)
    before = np.abs(original - test).mean(axis=1)
    after = np.abs(median - test).mean(axis=1)
    gain = before - after
    return {
        "baseline": float(before.mean()),
        "uniform": float(before.mean() - len(selected) / len(gain) * gain.mean()),
        "selective": float(before.mean() - gain[selected].sum() / len(gain)),
        "all": float(after.mean()),
        "improved": int(np.sum(gain[selected] > 0)),
        "worsened": int(np.sum(gain[selected] < 0)),
    }


def repeats(first: Path, second: Path | None, *, period: int, guard: int, count: int, audit=()):
    """Select repeat indices before using any audit responses."""
    paired = second is not None
    paths = [first, second] if paired else [first]
    if audit and len(paths) + len(audit) != 4:
        raise ValueError("audit requires four loads in total")
    program, states, rows = _aligned([*paths, *audit], period, guard)
    if not 0 < count < len(states):
        raise ValueError("repeat count must be positive and smaller than the pool")
    selected = repeat_priority(*rows[: len(paths)])[:count]
    result = {
        "program": program,
        "settings": len(states),
        "criterion": "disagreement" if paired else "isolation",
        "indices": selected.tolist(),
        "extra_slots": count if paired else 2 * count,
    }
    if audit:
        result["mae"] = repeat_errors(rows, selected, paired=paired)
    return result


def compare(first: Path, repeat: Path, *, period: int, guard: int, prefix: int, count: int):
    """Compare the next Sobol block with a batch selected from the same candidate pool."""
    program, states, (measured, repeated) = _aligned([first, repeat], period, guard)
    if prefix < 2 or prefix + count >= len(states):
        raise ValueError("reserve calibration and unselected settings")
    guided = propose(states, measured[:prefix], count)
    return {
        "program": program,
        "settings": len(states),
        "prefix": prefix,
        "sobol": score(measured, repeated, prefix, np.arange(prefix, prefix + count)),
        "guided": score(measured, repeated, prefix, guided),
    }
