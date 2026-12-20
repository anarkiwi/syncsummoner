"""Sequential prediction and a separate trainable fixed-order Markov model.

The series is quantized to ``n_bins`` levels and an order-``order`` transition
table is fitted with Laplace smoothing; surprisal is ``-log2 P(x_t | context)``.
Contexts are stored sparsely, so cost is O(T) in series length, not O(n_bins**order).
"""

import numpy as np

LAPLACE_ALPHA = 1.0


class SurprisalModel:
    """Order-N Markov predictor over a quantized scalar series."""

    def __init__(self, *, order: int = 3, n_bins: int = 16, rng: np.random.Generator):
        if order < 1 or n_bins < 2:
            raise ValueError("need order >= 1 and n_bins >= 2")
        self.order = int(order)
        self.n_bins = int(n_bins)
        self.rng = rng
        self._edges: np.ndarray | None = None
        self._contexts = np.empty(0, dtype=np.int64)
        self._conditional = np.empty((0, self.n_bins), dtype=np.float64)
        self._marginal = np.full(self.n_bins, 1.0 / self.n_bins)

    def _quantize(self, series: np.ndarray) -> np.ndarray:
        arr = np.asarray(series, dtype=np.float64).ravel()
        if self._edges is None:
            lo, hi = float(arr.min()), float(arr.max())
            span = hi - lo
            self._edges = (
                np.linspace(lo, hi, self.n_bins + 1)[1:-1]
                if span > 0.0
                else np.linspace(np.nextafter(lo, -np.inf), np.nextafter(lo, np.inf), self.n_bins - 1)
            )
        return np.searchsorted(self._edges, arr, side="right").astype(np.int64)

    def _context_ids(self, symbols: np.ndarray) -> np.ndarray:
        windows = np.lib.stride_tricks.sliding_window_view(symbols[:-1], self.order)
        return windows @ (self.n_bins ** np.arange(self.order, dtype=np.int64))

    def fit(self, series: np.ndarray) -> "SurprisalModel":
        """Estimate the transition table from a series; returns self."""
        if not np.size(series) or not np.isfinite(series).all():
            raise ValueError("fit needs finite training samples")
        self._edges = None
        self._contexts = np.empty(0, dtype=np.int64)
        symbols = self._quantize(series)
        counts = np.bincount(symbols, minlength=self.n_bins) + LAPLACE_ALPHA
        self._marginal = counts / counts.sum()
        if symbols.size <= self.order:
            return self
        ids = self._context_ids(symbols)
        self._contexts, inverse = np.unique(ids, return_inverse=True)
        flat = inverse.ravel() * self.n_bins + symbols[self.order :]
        table = np.bincount(flat, minlength=self._contexts.size * self.n_bins).astype(np.float64)
        table = table.reshape(self._contexts.size, self.n_bins) + LAPLACE_ALPHA
        self._conditional = table / table.sum(axis=1, keepdims=True)
        return self

    def information_content(self, series: np.ndarray) -> np.ndarray:
        """Surprisal ``-log2 P(x_t | context)`` per sample, ``(T,) float32``."""
        symbols = self._quantize(series)
        probs = self._marginal[symbols].copy()
        if symbols.size > self.order and self._contexts.size:
            ids = self._context_ids(symbols)
            slot = np.searchsorted(self._contexts, ids)
            slot = np.clip(slot, 0, self._contexts.size - 1)
            known = self._contexts[slot] == ids
            rows = self._conditional[slot[known]]
            probs[self.order :][known] = rows[np.arange(rows.shape[0]), symbols[self.order :][known]]
        return (-np.log2(probs)).astype(np.float32)

    def sample(self, n_samples: int) -> np.ndarray:
        """Draw a symbol sequence from the fitted model using the caller's generator."""
        out = np.empty(int(n_samples), dtype=np.int64)
        powers = self.n_bins ** np.arange(self.order, dtype=np.int64)
        for t in range(out.size):
            dist = self._marginal
            if t >= self.order and self._contexts.size:
                ctx = int(out[t - self.order : t] @ powers)
                slot = int(np.searchsorted(self._contexts, ctx))
                if slot < self._contexts.size and self._contexts[slot] == ctx:
                    dist = self._conditional[slot]
            out[t] = self.rng.choice(self.n_bins, p=dist)
        return out


def _previous(keys: np.ndarray) -> np.ndarray:
    """Number of prior occurrences of each key, preserving temporal order within ties."""
    order = np.argsort(keys, kind="stable")
    start = np.r_[True, np.diff(keys[order]) != 0]
    index = np.arange(keys.size)
    result = np.empty_like(index)
    result[order] = index - np.maximum.accumulate(np.where(start, index, 0))
    return result


def predictive_bits(symbols: np.ndarray, *, order: int, n_bins: int) -> np.ndarray:
    """Predict before updating, backing each context off to its shorter suffix.

    The marginal uses the Krichevsky-Trofimov prior. Each conditional has one
    pseudo-observation distributed according to the shorter-context prediction.
    """
    x = np.asarray(symbols, dtype=np.int64).ravel()
    if order < 0 or n_bins < 2 or np.any((x < 0) | (x >= n_bins)):
        raise ValueError("invalid order, alphabet or symbol")
    if not x.size:
        return np.empty(0, np.float32)
    prob = (_previous(x) + 0.5) / (np.arange(x.size) + n_bins / 2)
    context = x
    for depth in range(1, min(order + 1, x.size)):
        _, ids = np.unique(context[:-1], return_inverse=True)
        context = ids * n_bins + x[depth:]
        prob[depth:] = (_previous(context) + prob[depth:]) / (_previous(ids) + 1)
    return -np.log2(prob).astype(np.float32)


def information_content(
    series: np.ndarray,
    *,
    rng: np.random.Generator,
    order: int = 3,
    n_bins: int = 16,
    edges: np.ndarray | None = None,
) -> np.ndarray:
    """Causal information content with fixed edges or symmetric arctangent companding."""
    del rng
    x = np.asarray(series, dtype=np.float64).ravel()
    if not np.isfinite(x).all():
        raise ValueError("expected finite observations")
    if edges is None:
        edges = np.tan(np.pi * (np.arange(1, n_bins) / n_bins - 0.5))
    if np.shape(edges) != (n_bins - 1,) or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("need n_bins - 1 strictly increasing finite edges")
    return predictive_bits(np.searchsorted(edges, x, side="right"), order=order, n_bins=n_bins)


def entropy_rate(series: np.ndarray, *, rng: np.random.Generator, order: int = 3, n_bins: int = 16) -> float:
    """Mean predictive information content in bits per sample."""
    return float(np.mean(information_content(series, rng=rng, order=order, n_bins=n_bins)))
