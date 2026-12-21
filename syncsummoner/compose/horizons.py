"""Direct forecasts of next-frame motion at a future endpoint."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeRegressor


@dataclass(frozen=True)
class Examples:
    """Eligible targets in a single trace and inputs available at each forecast origin."""

    target: np.ndarray
    run: np.ndarray
    horizon: int
    source: np.ndarray
    history: np.ndarray
    control: np.ndarray | None
    seasonal: np.ndarray | None

    def designs(self) -> dict[str, np.ndarray]:
        """Nested ablations share the same endpoints."""
        source = self.source
        models = {
            "source": source,
            "history": self.history,
            "combined": np.column_stack((source, self.history)),
        }
        if self.control is not None:
            models["planned"] = np.column_stack((source, self.control))
            models["full"] = np.column_stack((models["planned"], self.history))
        return models


def examples(
    values: np.ndarray, horizon: int, *, states: np.ndarray | None = None, period: int | None = None
) -> Examples:
    """Use source preview, output through the origin and optional scheduled control states.

    Values have axes frame, span, signal (source then output). A missing one-frame
    change marks a boundary. The first span is the one-frame change.
    """
    for count in (horizon,) if period is None else (horizon, period):
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("horizon and period must be positive integers")
    x = np.asarray(values, dtype=float)
    if x.ndim != 3 or not x.shape[1] or x.shape[2] < 2:
        raise ValueError("expected frame, span and signal axes")
    valid = np.isfinite(x[:, 0, :2]).all(axis=1)
    run = np.cumsum(~valid)
    origin = np.arange(max(0, len(x) - horizon))
    end = origin + horizon
    ok = (
        valid[origin]
        & (run[origin] == run[end])
        & np.isfinite(x[origin, :, 1]).all(axis=1)
        & np.isfinite(x[end, :, 0]).all(axis=1)
    )
    seasonal = None
    if period is not None:
        previous = origin - (-horizon % period)
        ok &= (previous >= 0) & (run[previous.clip(min=0)] == run[end]) & valid[previous.clip(min=0)]
        seasonal = x[previous[ok], 0, 1]
    origin, end = origin[ok], end[ok]
    control = None
    if states is not None:
        states = np.asarray(states, dtype=float)
        if states.ndim != 2 or len(states) != len(x) or not np.isfinite(states).all():
            raise ValueError("expected finite scheduled states for every frame")
        movement = np.abs(np.diff(states, axis=0, prepend=states[:1]))
        cumulative = np.cumsum(movement, axis=0)
        control = np.column_stack(
            (
                states[end],
                movement[end],
                cumulative[end] - cumulative[origin],
                states[origin],
            )
        )
    return Examples(end, run[end], horizon, x[end, :, 0], x[origin, :, 1], control, seasonal)


@dataclass(frozen=True)
class Direct:
    """Independent regression trees for one horizon, fitted only on training recordings."""

    mean: float
    trees: dict[str, DecisionTreeRegressor]

    @classmethod
    def fit(cls, samples: list[Examples], targets: list[np.ndarray], *, models=None) -> Direct:
        """Fit conditional means using the training rows for each feature set."""
        designs = [sample.designs() for sample in samples]
        y = np.concatenate([trace[sample.target] for sample, trace in zip(samples, targets, strict=True)])
        if not y.size or not np.isfinite(y).all():
            raise ValueError("no valid training targets")
        trees = {}
        for model in designs[0] if models is None else models:
            x = np.concatenate([d[model] for d in designs])
            trees[model] = DecisionTreeRegressor(random_state=0).fit(x, y)
        return cls(float(y.mean()), trees)

    def predict(self, sample: Examples) -> dict[str, np.ndarray]:
        """Predict mean absolute 8-bit changes, including the persistence baselines."""
        predictions = {"mean": np.full(len(sample.target), self.mean), "persistence": sample.history[:, 0]}
        if sample.seasonal is not None:
            predictions["seasonal"] = sample.seasonal
        for name, x in sample.designs().items():
            if name not in self.trees:
                continue
            predictions[name] = self.trees[name].predict(x) if x.size else np.empty(0)
        return predictions


def _experts(sample: Examples):
    pair = ("planned", "full") if sample.control is not None else ("source", "combined")
    return ("persistence", *pair, "history")


def initial_expert(samples: list[Examples], targets: list[np.ndarray], groups: list[str]) -> dict:
    """Choose a cold-start expert using leave-one-group-out training errors."""
    names = _experts(samples[0])
    active = [i for i, row in enumerate(samples) if row.target.size]
    folds = dict.fromkeys(groups[i] for i in active)
    if len(folds) < 2:
        return {"expert": names[0], "folds": 0, "mae": {}}
    errors = []
    for group in folds:
        train = [i for i in active if groups[i] != group]
        fit = Direct.fit([samples[i] for i in train], [targets[i] for i in train], models=names[1:])
        held = []
        for i in active:
            if groups[i] == group:
                pred = fit.predict(samples[i])
                truth = targets[i][samples[i].target]
                held.append([np.abs(pred[k] - truth).mean() for k in names])
        errors.append(np.mean(held, axis=0))
    mae = dict(zip(names, np.mean(errors, axis=0).tolist()))
    return {"expert": min(mae, key=mae.get), "folds": len(folds), "mae": mae}


def adaptive(sample: Examples, predictions: dict[str, np.ndarray], observed: np.ndarray):
    """Follow the lowest absolute loss on resolved forecasts since the last reset."""
    names = _experts(sample)
    forecasts = np.column_stack([predictions[name] for name in names])
    end = sample.target
    losses = np.abs(forecasts - observed[end, None])
    scores = np.empty_like(losses)
    cold = np.empty(len(end), dtype=bool)
    boundaries = np.r_[0, np.flatnonzero(np.diff(sample.run)) + 1, len(end)]
    for start, stop in zip(boundaries, boundaries[1:]):
        targets = end[start:stop]
        resolved = np.searchsorted(targets, targets - sample.horizon, side="right")
        cold[start:stop] = resolved == 0
        prefix = np.zeros((len(targets) + 1, len(names)))
        np.cumsum(losses[start:stop], axis=0, out=prefix[1:])
        scores[start:stop] = prefix[resolved]
    choice = scores.argmin(axis=1)
    counts = np.bincount(choice, minlength=len(names))
    return forecasts[np.arange(len(end)), choice], dict(zip(names, counts.tolist())), cold
