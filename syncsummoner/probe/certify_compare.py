"""Certify takes against their archive, setting by setting, above a noise floor the archive measures.

A clip frame shown under one setpoint in both takes is compared on its calibration-size planar YUV: each
plane's mean absolute difference in 8-bit levels. The floor is that measure between captures of one clip
frame through Passthru in different sessions of the archive itself (docs/judging.md).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from syncsummoner.probe.archive import GAP
from syncsummoner.progress import LOG

__all__ = [
    "LOW_QUANTILE",
    "MARGIN",
    "MIN_FRAMES",
    "MIN_SHARE",
    "PLANES",
    "TOLERANCE_MIN",
    "Side",
    "compare_take",
    "floor_of",
    "floor_stats",
    "keyed",
    "last_of",
    "lead_in_pairs",
    "plane_mad",
    "settings_verdicts",
    "tolerance",
]

PLANES = ("Y", "U", "V")
#: The share of a setting's frames below which its compared frames sit, for its verdict.
LOW_QUANTILE = 0.1
#: How far above the floor's worst frame a setting's low quantile may sit and still match.
MARGIN = 4.0
#: The least tolerance on any plane, in 8-bit levels, where the floor measured none (a clip with no chroma).
TOLERANCE_MIN = 0.5
#: Frames a setting needs in both takes to be judged at all.
MIN_FRAMES = 5
#: Share of the archive's measured settings a canary must judge for its verdict to stand.
MIN_SHARE = 0.8
#: Pictures differenced at once.
CHUNK = 256
#: Bits a key keeps for the clip frame below its setpoint.
SHOWN_BITS = 32


def plane_mad(a: Any, b: Any) -> np.ndarray:
    """Each plane's mean absolute difference of planar ``(n, 3, h, w)`` pictures, ``(n, 3)``."""
    out = np.empty((len(a), len(PLANES)), dtype=np.float64)
    for at in range(0, len(a), CHUNK):
        x = np.asarray(a[at : at + CHUNK], dtype=np.float32)
        y = np.asarray(b[at : at + CHUNK], dtype=np.float32)
        out[at : at + CHUNK] = np.abs(x - y).mean(axis=(2, 3))
    return out


def last_of(key: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each distinct ``key`` once, sorted, and the last of the captures ``frame`` carrying it."""
    key, frame = np.asarray(key, dtype=np.int64), np.asarray(frame, dtype=np.int64)
    order = np.lexsort((frame, key))
    key, frame = key[order], frame[order]
    last = np.r_[key[1:] != key[:-1], True] if key.size else np.zeros(0, dtype=bool)
    return key[last], frame[last]


def keyed(setpoint: np.ndarray, shown: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each settled ``(setpoint, shown)`` once as one sortable key, and the last capture showing it."""
    setpoint, shown, frame = (np.asarray(x, dtype=np.int64) for x in (setpoint, shown, frame))
    keep = (setpoint != GAP) & (shown >= 0)
    return last_of((setpoint[keep] << SHOWN_BITS) + shown[keep], frame[keep])


@dataclass(frozen=True)
class Side:
    """One take as compared: its settled rows and calibration-size pictures, and its chroma verdict.

    ``exchanged`` is the take's own verdict that its chroma pair came back exchanged; ``judged`` whether it
    had one at all (a lead-in with no chroma cannot tell).
    """

    setpoint: np.ndarray
    shown: np.ndarray
    frame: np.ndarray
    small: Any
    exchanged: bool = False
    judged: bool = True

    @classmethod
    def of_rows(cls, rows: Sequence[dict], small: Any, *, exchanged: bool, judged: bool) -> "Side":
        """From a take's archive rows (``locked.rows_path``), those the frame clock left ambiguous dropped."""
        clear = [r for r in rows if not int(r.get("ambiguity") or 0)]

        def column(name: str) -> np.ndarray:
            return np.array([GAP if r.get(name) is None else int(r[name]) for r in clear], dtype=np.int64)

        return cls(column("setpoint"), column("shown"), column("frame"), small, exchanged, judged)

    def pictures(self, at: np.ndarray, *, swap: bool = False) -> np.ndarray:
        """Captures ``at``'s pictures, chroma put back in the clip's order, then exchanged on ``swap``."""
        got = np.asarray(self.small[np.asarray(at, dtype=np.int64)])
        return got[:, [0, 2, 1]] if self.exchanged != swap else got


def compare_take(archived: Side, certified: Side, *, free_chroma: bool) -> dict[str, Any]:
    """Every frame both takes settled under one setpoint: its setpoint, clip frame and plane differences.

    With ``free_chroma``, where either lead-in could not judge its chroma order, the certify side is also
    read exchanged and the order differing least over the take kept: an exchange is the session's packing.
    """
    ka, at_a = keyed(archived.setpoint, archived.shown, archived.frame)
    kc, at_c = keyed(certified.setpoint, certified.shown, certified.frame)
    both, ia, ic = np.intersect1d(ka, kc, assume_unique=True, return_indices=True)
    a = archived.pictures(at_a[ia])
    mad = plane_mad(a, certified.pictures(at_c[ic]))
    swapped = False
    if free_chroma and both.size and not (archived.judged and certified.judged):
        other = plane_mad(a, certified.pictures(at_c[ic], swap=True))
        if other[:, 1:].sum() < mad[:, 1:].sum():
            mad, swapped = other, True
    return {
        "setpoint": both >> SHOWN_BITS,
        "shown": both & ((1 << SHOWN_BITS) - 1),
        "mad": mad,
        "swapped": swapped,
    }


def settings_verdicts(
    setpoint: np.ndarray, mad: np.ndarray, limit: Sequence[float], *, low: float = LOW_QUANTILE
) -> list[dict]:
    """Per setpoint: frames compared, each plane's low quantile, median and worst difference, and a verdict.

    A setting matches when its low quantile is within ``limit`` on every plane: a firmware that changes what
    a setting shows changes every frame under it, while the chain's noise touches frames one by one.
    """
    out = []
    setpoint, limit = np.asarray(setpoint, dtype=np.int64), np.asarray(limit, dtype=np.float64)
    for k in np.unique(setpoint):
        got = mad[setpoint == k]
        quantile = np.quantile(got, low, axis=0)
        judged = len(got) >= MIN_FRAMES
        out.append(
            {
                "setpoint": int(k),
                "frames": int(len(got)),
                "judged": bool(judged),
                "ok": bool(not judged or np.all(quantile <= limit)),
                "low": [round(float(v), 3) for v in quantile],
                "median": [round(float(v), 3) for v in np.median(got, axis=0)],
                "max": [round(float(v), 3) for v in got.max(axis=0)],
            }
        )
    return out


def floor_stats(mad: np.ndarray, *, takes: int) -> dict:
    """The floor: frames and takes pooled, the share identical, and per plane median, 99.9th pct and worst."""
    mad = np.asarray(mad, dtype=np.float64).reshape(-1, len(PLANES))
    if mad.size == 0:
        raise ValueError("no clip frame was captured under Passthru in two sessions of the archive; no floor")
    return {
        "frames": int(len(mad)),
        "takes": int(takes),
        "identical": round(float(np.mean(np.all(mad == 0, axis=1))), 4),
        "median": [round(float(v), 4) for v in np.median(mad, axis=0)],
        "p999": [round(float(v), 4) for v in np.quantile(mad, 0.999, axis=0)],
        "max": [round(float(v), 4) for v in mad.max(axis=0)],
    }


def tolerance(floor: dict) -> list[float]:
    """Each plane's tolerance: :data:`MARGIN` times the floor's worst frame, at least
    :data:`TOLERANCE_MIN`."""
    return [round(max(MARGIN * float(v), TOLERANCE_MIN), 4) for v in floor["max"]]


def lead_in_pairs(
    reference: tuple[np.ndarray, Any], other: tuple[np.ndarray, np.ndarray, Any], before_ns: int, flipped: Any
) -> np.ndarray:
    """Plane differences, ``(n, 3)``, of ``other``'s captures before ``before_ns`` showing a frame in
    ``flipped``, against the reference's last capture of that frame.

    ``reference`` is ``(codes, small)``, ``other`` ``(codes, t_ns, small)``, codes as clip frames; -1,
    which an unreadable strip also reads as, is never paired.
    """
    codes, small = reference
    ref_key, ref_at = last_of(np.asarray(codes), np.arange(len(codes)))
    o_codes, o_t, o_small = (np.asarray(other[0]), np.asarray(other[1]), other[2])
    pick = (
        (o_t < before_ns)
        & np.isin(o_codes, np.asarray(flipped))
        & (o_codes != -1)
        & np.isin(o_codes, ref_key)
    )
    at = np.flatnonzero(pick)
    if not at.size:
        return np.zeros((0, len(PLANES)))
    ref = ref_at[np.searchsorted(ref_key, o_codes[at])]
    return plane_mad(np.asarray(small[ref]), np.asarray(o_small[at]))


def clip_codes(raw: np.ndarray, bits: int) -> np.ndarray:
    """Strip codes as clip frames, an unreadable strip as -1."""
    from syncsummoner.compose.lock import signed  # pylint: disable=import-outside-toplevel

    raw = np.asarray(raw, dtype=np.int64)
    return np.where(raw < 0, -1, signed(raw, bits))


def floor_of(
    reference: str | Path,
    others: Iterable[str | Path],
    *,
    spec: Any,
    limit: int | None = None,
    features: Any = None,
    wire: Any = None,
) -> tuple[np.ndarray, int]:
    """Plane differences of Passthru across one archive's sessions, ``(n, 3)``, and the sessions pooled.

    Each of ``others`` with no dry control, up to ``limit`` of them, gives its captures before its program
    loaded, against the Passthru take ``reference``'s capture of the same clip frame.
    """
    from syncsummoner.device.wire import load_wire  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel

    features = features or (lambda path: decoded.features(path, spec, store=False))
    wire = wire or load_wire
    ref = features(reference)
    codes = clip_codes(ref.codes, spec.bits)
    found = []
    for take in others:
        if limit is not None and len(found) >= limit:
            break
        said = wire(take)
        loads = json.loads(str(said["loads"]))
        if json.loads(str(said["dry"])) is not None or not loads:
            continue
        t0 = int(loads[0]["t0_ns"])
        flipped = said["shown"]["frame"][said["shown"]["t_ns"] < t0]
        got = features(take)
        mad = lead_in_pairs(
            (codes, ref.small), (clip_codes(got.codes, spec.bits), got.log["t_ns"], got.small), t0, flipped
        )
        LOG.info("%s: %d captures under Passthru before its load", Path(take).name, len(mad))
        found.append(mad)
    return (np.concatenate(found) if found else np.zeros((0, len(PLANES)))), len(found)
