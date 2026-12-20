"""Matched-control statistics: each frame's change against step-free frames of like source motion.

Scores are robust departures from the nearest controls' median; p values are empirical; a
parameter's steps combine by Fisher's method, shrunk for serial dependence (docs/evidence.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from scipy.special import ndtri_exp  # pylint: disable=no-name-in-module
from scipy.stats import chi2

from syncsummoner.aesthetics.temporal import frame_change

__all__ = [
    "Regime",
    "frame_change",
    "matched_change",
    "matched_scores",
    "tail_p",
    "fisher_z",
    "fisher_z_log",
    "effective",
]


@dataclass(frozen=True)
class Regime:
    """Each clip frame's gating regime as a code, and the bits of it each parameter's own switch sets.

    A step is tested against the step-free frames of its regime, its own switch aside.
    """

    code: np.ndarray
    own: Mapping[int, int] = field(default_factory=dict)

    def of(self, param: int, frames: np.ndarray) -> np.ndarray:
        """The regime of ``frames`` as seen by a step of ``param``."""
        return self.code[frames] & ~self.own.get(param, 0)


def matched_change(
    d_out: np.ndarray, d_src: np.ndarray, frames: np.ndarray, controls: np.ndarray, quantum: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each frame's output change less the median of the controls nearest it in source change, and their MAD.

    The ``sqrt(n)`` nearest controls (Loftsgaarden and Quesenberry), the frame itself left out;
    ``quantum``, the measure's resolution, stands in for a MAD of zero.
    """
    k = max(1, int(round(math.sqrt(controls.size))))
    order = np.argsort(d_src[controls], kind="stable")
    ranked, values = controls[order], d_src[controls][order]
    residual, spread = np.full(frames.size, np.nan), np.full(frames.size, np.nan)
    if not controls.size:
        return residual, spread
    offsets = np.arange(-k - 1, k + 1)
    for start in range(0, frames.size, 1024):
        block = slice(start, start + 1024)
        query = frames[block, None]
        loc = np.searchsorted(values, d_src[query]) + offsets
        window = ranked[loc.clip(0, ranked.size - 1)]
        distance = np.abs(d_src[window] - d_src[query]).astype(float)
        distance[(loc < 0) | (loc >= ranked.size) | (window == query)] = np.inf
        order = np.argsort(distance, axis=1, kind="stable")[:, :k]
        near = np.take_along_axis(window, order, axis=1)
        ref = d_out[near]
        centre = np.median(ref, axis=1)
        residual[block] = d_out[query[:, 0]] - centre
        spread[block] = np.maximum(1.4826 * np.median(np.abs(ref - centre[:, None]), axis=1), quantum)
    if controls.size == 1:
        residual[frames == controls[0]] = spread[frames == controls[0]] = np.nan
    return residual, spread


def matched_scores(
    d_out: np.ndarray, d_src: np.ndarray, frames: np.ndarray, controls: np.ndarray, quantum: float
) -> np.ndarray:
    """Each frame's output change against the controls nearest it in source change, in robust units."""
    residual, spread = matched_change(d_out, d_src, frames, controls, quantum)
    return residual / spread


def tail_p(scores: np.ndarray, null: np.ndarray) -> np.ndarray:
    """One-sided p of each score in the empirical distribution of the null scores (mid-p)."""
    ordered = np.sort(null)
    above = null.size - np.searchsorted(ordered, scores, side="left")
    ties = np.searchsorted(ordered, scores, side="right") - np.searchsorted(ordered, scores, side="left")
    return (above - 0.5 * ties + 0.5) / (null.size + 1)


def fisher_z(p: np.ndarray) -> tuple[float, float]:
    """Fisher's combination of one-sided p values as a z score, and the independent samples behind it.

    Serial dependence shrinks the statistic and its degrees of freedom by ``n_eff / n`` (Brown).
    """
    return fisher_z_log(np.log(p))


def fisher_z_log(log_p: np.ndarray) -> tuple[float, float]:
    """:func:`fisher_z` from the p values' logarithms, so p values too small for a float still combine.

    Past where the chi-squared tail underflows, the statistic is mapped by Wilson and Hilferty's cube root.
    """
    if not log_p.size:
        return 0.0, 0.0
    terms = -2.0 * np.asarray(log_p, dtype=np.float64)
    n_eff = effective(terms)
    stat, df = float(terms.sum()) * n_eff / log_p.size, 2.0 * n_eff
    tail = chi2.logsf(stat, df)
    if np.isfinite(tail):
        return float(-ndtri_exp(tail)), n_eff
    spread = 2.0 / (9.0 * df)
    return float(((stat / df) ** (1.0 / 3.0) - (1.0 - spread)) / math.sqrt(spread)), n_eff


def effective(u: np.ndarray) -> float:
    """Independent samples behind a mean of a first-order autoregressive series."""
    if u.size < 3:
        return float(u.size)
    if np.ptp(u) == 0:
        return float(u.size)
    d = u - u.mean()
    rho = float(d[:-1] @ d[1:] / float(d @ d))
    return float(np.clip(u.size * (1 - rho) / (1 + rho), 1.0, u.size))
