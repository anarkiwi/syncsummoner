"""Beat-level alignment diagnostics for visual surprise on a known presentation clock."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from syncsummoner.compose.features import AudioFeatures, phrases

CONTROLS = 99


def _windows(times, bits, starts, ends):
    """Half-open musical windows, including empty intervals and excluded samples."""
    left, right = np.searchsorted(times, [starts, ends])
    finite = np.isfinite(bits)
    counts = np.r_[0, np.cumsum(finite)]
    origin = bits[finite.argmax()] if finite.any() else 0.0
    sums = np.r_[0.0, np.cumsum(np.where(finite, bits - origin, 0.0))]
    size, valid = right - left, counts[right] - counts[left]
    means = origin + np.divide(
        sums[right] - sums[left], valid, out=np.full(valid.size, np.nan), where=valid > 0
    )
    rows = [
        {
            "start_s": float(a),
            "end_s": float(b),
            "frames": int(n),
            "valid": int(m),
            "coverage": float(m / n) if n else None,
            "mean_bits": float(v) if m else None,
        }
        for a, b, n, m, v in zip(starts, ends, size, valid, means)
    ]
    return rows, means


def _correlation(x, y):
    """Pearson correlation on jointly observed beats."""
    use = np.isfinite(x) & np.isfinite(y)
    x, y = x[use], y[use]
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    x, y = x - x.mean(), y - y.mean()
    return float(np.clip((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1))


def _permutations(groups):
    """Reorder entire phrases, preserving the sequence of beats inside each."""
    blocks = np.split(np.arange(groups.size), np.flatnonzero(np.diff(groups)) + 1)
    n = len(blocks)
    if n < 2:
        return
    if n <= 5:
        orders = permutations(range(n))
    else:
        rng = np.random.default_rng(0)
        orders = (rng.permutation(n) for _ in range(CONTROLS))
    identity = np.arange(n)
    for order in orders:
        if not np.array_equal(order, identity):
            yield np.concatenate([blocks[i] for i in order])


def _alignment(visual, audio, groups):
    """Compare the observed pairing with bounded reference samples, keeping visual gaps fixed."""
    observed = _correlation(visual, audio)

    def summary(samples):
        scores = [r for sample in samples if (r := _correlation(visual, sample)) is not None]
        return {
            "count": len(scores),
            "mean": float(np.mean(scores)) if scores else None,
            "fraction_at_least_observed": (
                float(np.mean(np.asarray(scores) >= observed)) if scores and observed is not None else None
            ),
        }

    n = audio.size
    offsets = np.linspace(1, n - 1, min(CONTROLS, max(0, n - 1)), dtype=int)
    return {
        "paired_beats": int(np.count_nonzero(np.isfinite(visual) & np.isfinite(audio))),
        "correlation": observed,
        "circular": summary(np.roll(audio, k) for k in offsets),
        "phrase_permutation": summary(audio[p] for p in _permutations(groups)),
    }


def audio_report(audio: AudioFeatures, times: np.ndarray, bits: np.ndarray) -> dict:
    """Pool frame surprise on the audio grid and compare it to onsets at beat starts."""
    times, bits = np.asarray(times, dtype=float), np.asarray(bits, dtype=float)
    if (
        times.ndim != 1
        or times.shape != bits.shape
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("need increasing finite times and one surprise per frame")
    bars = audio.phrase_bars
    spans = [s for s in phrases(audio.sections, audio.downbeats, bars) if s.start < audio.duration]
    start = np.array([s.start for s in spans])
    end = np.array([s.end for s in spans])
    report = {
        "phrase_bars": bars,
        "phrases": _windows(times, bits, start, np.minimum(end, audio.duration))[0],
        "limitations": [
            "Coverage counts valid supplied frames. Missing timestamps are not inferred.",
            "Correlations pair beat-mean bits with the onset at that beat. No lag search.",
            "Control fractions are descriptive. Blocks group beats by the phrase containing their start.",
        ],
    }
    down = audio.downbeats[audio.downbeats < audio.duration]
    ticks = audio.beats[audio.beats < audio.duration]
    report["bars"], _ = _windows(times, bits, down, np.append(down, audio.duration)[1:])
    report["beats"], means = _windows(times, bits, ticks, np.append(ticks, audio.duration)[1:])
    inside = np.zeros(ticks.size, dtype=bool)
    if times.size and audio.times.size:
        inside = (ticks >= max(times[0], audio.times[0])) & (ticks <= min(times[-1], audio.times[-1]))
    beat = ticks[inside]
    groups = np.searchsorted(start, beat, side="right")
    strength = np.interp(beat, audio.times, audio.onset_strength) if beat.size else np.empty(0)
    report["alignment"] = {
        "onset_strength": _alignment(means[inside], strength, groups),
        "onset_ic": _alignment(means[inside], audio.onset_ic[: ticks.size][inside], groups),
    }
    return report
