"""Whether a sweep's signal losses follow its settings: loss events on the settings in effect, takes compared.

A loss event is a frame log gap long enough to be the card losing the device's signal. Losses settings cause
recur at one clip frame in every take of a plan, so coincidences are tested against circular shifts.
Usage: ``python -P -m tools.signalloss take-<program>-00.mkv:sweep-<program>.json [...]``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from syncsummoner.compose import frameline
from syncsummoner.progress import track

#: A frame log gap at least this long is the card losing the device's signal, not a late capture.
LOSS_GAP_NS = 600e6


def loss_events(t_ns: np.ndarray, sequence: np.ndarray, gap_ns: float = LOSS_GAP_NS) -> np.ndarray:
    """The capture before each break in the frame log at least ``gap_ns`` long: where each loss began."""
    seg = frameline.segments(t_ns, sequence)
    after = np.flatnonzero(np.diff(seg)) + 1
    t = np.asarray(t_ns, dtype=np.float64)
    return after[t[after] - t[after - 1] >= gap_ns] - 1


def clip_frames(at_ns: np.ndarray, picked: np.ndarray, t_ns: np.ndarray) -> np.ndarray:
    """The clip frame at each time in ``at_ns``, on the picked captures' times; -1 outside them.

    ``picked`` is each clip frame's capture, -1 for none.
    """
    has = np.flatnonzero(np.asarray(picked) >= 0)
    times = np.asarray(t_ns, dtype=np.float64)[np.asarray(picked)[has]]
    at = np.interp(np.asarray(at_ns, dtype=np.float64), times, has, left=-1, right=-1)
    return np.floor(at).astype(np.int64)


def planned_starts(targets: np.ndarray, owner: np.ndarray, setpoints: int) -> np.ndarray:
    """Each setpoint's first planned write frame; the start state's is 0, a setpoint never written's -1."""
    never = np.iinfo(np.int64).max
    start = np.full(setpoints, never, dtype=np.int64)
    body = np.asarray(targets) > 0
    np.minimum.at(start, np.asarray(owner)[body], np.asarray(targets)[body])
    start[0] = 0
    return np.where(start == never, -1, start)


def setpoints_at(frames: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The setpoint in effect, as planned, at each clip frame, and how many frames into it the frame is."""
    order = np.flatnonzero(starts >= 0)
    order = order[np.argsort(starts[order], kind="stable")]
    k = order[np.clip(np.searchsorted(starts[order], frames, side="right") - 1, 0, None)]
    return k, np.asarray(frames) - starts[k]


def coincidences(events: Sequence[np.ndarray], within: int) -> int:
    """Pairs of events, from different takes, at most ``within`` clip frames apart."""
    total = 0
    for i, a in enumerate(events):
        for b in events[i + 1 :]:
            total += int(np.count_nonzero(np.abs(np.subtract.outer(a, b)) <= within))
    return total


def shifted_p(
    events: Sequence[np.ndarray], frames: int, within: int, *, trials: int, rng: np.random.Generator
) -> tuple[int, float, float]:
    """Observed :func:`coincidences`, their mean and the chance of as many with each take shifted circularly.

    Each take's events move together by one random shift over ``frames``, which keeps their spacing.
    """
    seen = coincidences(events, within)
    null = np.empty(trials, dtype=np.int64)
    for n in track(range(trials), desc=f"shifts within {within}", total=trials, unit="trial"):
        null[n] = coincidences([(e + rng.integers(frames)) % frames for e in events], within)
    return seen, float(null.mean()), float((1 + np.count_nonzero(null >= seen)) / (1 + trials))


def chunk_of(take: str | Path) -> int:
    """The plan chunk a sweep take recorded, from its ``-NN.mkv`` name."""
    found = re.search(r"-(\d+)\.mkv$", str(take))
    if found is None:
        raise ValueError(f"{take}: not named as a sweep take")
    return int(found.group(1))


def take_events(take: str | Path, plan: str | Path, config: Any) -> dict:
    """A session take's loss events on its clip frames and plan setpoints, and its lost clip frames."""
    from syncsummoner.compose import lock  # pylint: disable=import-outside-toplevel
    from syncsummoner.device.v4l2rec import read_log  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.locked import read_plan  # pylint: disable=import-outside-toplevel

    record = np.load(lock.lock_path(take))
    if "session" not in record.files:
        raise ValueError(f"{take}: not a session take")
    log = read_log(take)
    codes = decoded.features(take, decoded.Spec.of(config)).codes
    session_take = lock._session_take  # pylint: disable=protected-access
    found = session_take(take, record, codes, log, bits=config.bits)
    chunk = read_plan(plan)[0][chunk_of(take)]
    at = clip_frames(log["t_ns"][loss_events(log["t_ns"], log["sequence"])], found.picked, log["t_ns"])
    inside = at[at >= 0]
    setpoint, into = setpoints_at(
        inside, planned_starts(chunk.plan["target"], chunk.owner, len(chunk.states))
    )
    return {
        "frames": int(found.picked.size),
        "events": inside,
        "outside": int(np.count_nonzero(at < 0)),
        "setpoints": setpoint + chunk.first,
        "into": into,
        "lost": lock.lost_frames(found.picked, log),
    }


def report(takes: Sequence[str], said: Sequence[dict], within: Sequence[int], trials: int) -> list[str]:
    """Each take's lost spans and loss events on its setpoints, then the takes' coincidences."""
    from syncsummoner.probe.footage import runs  # pylint: disable=import-outside-toplevel

    lines = []
    for name, one in zip(takes, said):
        spans = ", ".join(f"{a}-{b - 1}" for a, b in runs(one["lost"])) or "none"
        lines.append(f"{name}: {int(one['lost'].sum())}/{one['frames']} clip frames lost over {spans}")
        lines.append(f"  {one['events'].size} loss events in the clip, {one['outside']} outside it")
        lines += [
            f"  frame {f:5d}: setpoint {k:3d} + {d} frames"
            for f, k, d in zip(one["events"], one["setpoints"], one["into"])
        ]
    if len(said) > 1:
        frames = min(one["frames"] for one in said)
        rng = np.random.default_rng(0)
        for w in within:
            seen, mean, p = shifted_p([one["events"] for one in said], frames, w, trials=trials, rng=rng)
            lines.append(f"within {w} frames: {seen} coincidences, {mean:.2f} by chance, p {p:.3f}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Print :func:`report` for the ``take.mkv:sweep.json`` pairs given."""
    from syncsummoner.compose.render import RenderConfig  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("takes", nargs="+", help="take.mkv:sweep.json")
    parser.add_argument("--within", type=int, nargs="+", default=[10, 22, 45], help="clip frames apart")
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--format", default="1080p30")
    parser.add_argument("--strip-px", type=int, default=8)
    args = parser.parse_args(argv)
    config = RenderConfig.for_format(args.format, strip_px=args.strip_px)
    said = [take_events(*pair.split(":", 1), config) for pair in args.takes]
    print("\n".join(report(args.takes, said, args.within, args.trials)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
