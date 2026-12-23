"""Picture checks on independent movement intervals of a structured chart."""

from __future__ import annotations

import numpy as np

from syncsummoner.compose.stimulus import phases
from syncsummoner.device.recorder import TakeReport, inspect_luma


def structured_picture(
    luma: np.ndarray, record: dict, valid: np.ndarray, breaks: np.ndarray
) -> tuple[TakeReport, tuple[TakeReport | None, ...]]:
    """Inspect aligned forward and reverse motion, excluding incomplete or discontinuous intervals."""
    spec = record["stimulus"]
    period = spec["shot_frames"]
    spans = phases(period, spec["structured"], spec["phase"])
    if spans != record["phases"]:
        raise ValueError("structured phases disagree with stimulus")
    start, stop = spans["forward"][0], spans["reverse"][1]
    windows = []
    for offset in range(0, len(luma), period):
        lo, hi = offset + start, offset + stop
        if hi > len(luma) or not valid[lo:hi].all() or breaks[lo + 1 : hi].any():
            windows.append(None)
        else:
            windows.append(inspect_luma(luma[lo:hi], every=1))

    measured = [w for w in windows if w is not None]
    if not measured:
        return TakeReport(), tuple(windows)
    motion = [w.motion for w in measured if w.motion is not None]
    return TakeReport(
        frames=sum(w.frames for w in measured),
        picture=sum(w.picture for w in measured),
        spread=int(np.median([w.spread for w in measured])),
        motion=float(np.mean(motion)) if motion else None,
        frozen=2 * sum(w.usable for w in measured) <= len(measured),
        luma=float(np.mean([w.luma for w in measured])),
    ), tuple(windows)
