"""Exact attribution of a locked take: which capture shows each clip frame.

Each gap-free run's frame starts lie on a straight line on the capture clock (:mod:`frameline`),
named by the strips the dry lead-in and lead-out carry and fitted through every start the strips
or the captures' bytes show; each capture shows the frame its time falls in on that line.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pyvidcapturectl import clock as frameline, recovery as relock
from pyvidcapturectl.clock import capture_times
from pyvidcapturectl.alignment import signed, changes, anchors, by_frame, signal_lost, lost_frames
from pyvidcapturectl.attribution import (
    LockError,
    LostTimecodeError,
    SignalLossError,
    AnchorError,
    ANCHOR_FRAMES,
    require_anchor,
    Attribution,
    View,
    displays,
    run_line,
    attribute,
)
from syncsummoner.probe import decoded
from syncsummoner.probe import footage
from syncsummoner.probe.patterns import read_codes
from syncsummoner.progress import LOG

__all__ = [
    "LockError",
    "LostTimecodeError",
    "SignalLossError",
    "AnchorError",
    "ANCHOR_FRAMES",
    "require_anchor",
    "Attribution",
    "View",
    "displays",
    "run_line",
    "attribute",
    "frameline",
    "relock",
    "capture_times",
    "signed",
    "changes",
    "anchors",
    "by_frame",
    "signal_lost",
    "lost_frames",
]


def lock_path(take: str | Path) -> Path:
    """Where a take's lock record sits: the Pi's flip log and what the clip played."""
    return Path(f"{take}.lock.npz")


def picked_path(take: str | Path) -> Path:
    """Where a take's attribution sits: per clip frame, the capture index showing it."""
    return Path(f"{take}.picked.npy")


def save_lock(
    take: str | Path,
    flips: np.ndarray,
    *,
    hold: int,
    lead: int,
    count: int,
    tail: int = 0,
    wet: bool = False,
    **session: Any,
) -> None:
    """Keep what attribution needs from the Pi next to the take; ``wet`` when a program played the clip.

    A take of a session also keeps the session's own (:func:`session_record`), ``lead``, ``count``
    and ``tail`` then being the session's.
    """
    np.savez(lock_path(take), flips=flips, hold=hold, lead=lead, count=count, tail=tail, wet=wet, **session)


def session_record(said: dict, log: np.ndarray, codes: np.ndarray, span: tuple[float, float] | None) -> dict:
    """A session's share of each take's lock record: ``said`` (its id, this take's index, every take's
    clip frame offset and count, the clip's own lead-in), the session's whole capture log, the strip code
    read at each capture (its anchors; -1 where none was read), and when a program processed the picture.
    """
    return {
        "session": np.array(json.dumps({**said, "processed": span})),
        "session_log": log,
        "session_codes": np.asarray(codes, dtype=np.int64),
    }


def session_log(logs: Sequence[np.ndarray]) -> np.ndarray:
    """One capture log from a session's takes' logs: every capture once, in the card's order.

    Takes recorded back to back share the captures either side of each roll (:mod:`~.v4l2rec`).
    """
    whole = np.concatenate(list(logs)) if logs else np.zeros(0)
    return whole[np.unique(whole["sequence"], return_index=True)[1]] if whole.size else whole


def save_clock(take: str | Path, clock: Sequence[dict]) -> None:
    """Keep the capture clock's numbering of the take's runs in its lock record, every other key as it was."""
    with np.load(lock_path(take)) as record:
        kept = {key: record[key] for key in record.files if key != "clock"}
    np.savez(lock_path(take), **kept, clock=np.array(json.dumps(list(clock))))


def read_clock(take: str | Path) -> list[dict]:
    """The capture clock's numbering of the take's runs as its lock record keeps it; none if never judged."""
    with np.load(lock_path(take)) as record:
        return json.loads(str(record["clock"])) if "clock" in record.files else []


def _trusted(take: str | Path, record: Any, frames: np.ndarray) -> np.ndarray | None:
    if "session" in record.files:
        span = json.loads(str(record["session"]))["processed"]
    else:
        span = processed(take, record, frames)
    if span is None:
        return None
    t = frames["t_ns"]
    return (t < span[0]) | (t > span[1])


def processed(take: str | Path, record: Any, frames: np.ndarray) -> tuple[float, float] | None:
    """When a program processed the take's picture, ``(from, to)`` on the host clock; None if it never did.

    From the first write leaving the dry state, or the program's load command, to the close of the
    landing window of the write or reload making it dry again: that write's echo, or the reload's
    return, then the latency band and the frame it lands on. A take without those times on file, a wet
    lockcheck's, is processed from the end of its first run, the load's outage, to the start of its last
    when it played a lead-out, the reload's, and to its end when it did not.
    """
    from syncsummoner.device.wire import load_wire, wire_path  # pylint: disable=import-outside-toplevel

    wet = bool(record["wet"]) if "wet" in record else wire_path(take).is_file()
    if not wet:
        return None
    if wire_path(take).is_file():
        wire = load_wire(take)
        span = _written_span(wire, int(record["count"]))
        if span is not None:
            return span
    seg = frameline.segments(frames["t_ns"], frames["sequence"])
    t = frames["t_ns"]
    reloaded = int(record["tail"]) > 0 if "tail" in record else False
    return int(t[seg == seg[0]][-1]), (
        int(t[seg == seg[-1]][0]) if reloaded and seg[-1] != seg[0] else np.inf
    )


def _written_span(wire: Any, count: int) -> tuple[float, float] | None:
    """:func:`processed` from a wire record: the dry control's writes, else the loads it recorded.

    Processing ends once the device has ticked twice past the end: the frame it took effect on, and
    the frame after, whose capture shows its picture whole.
    """
    from syncsummoner.compose.evidence import (
        START,
        UNBOUNDED,
        count_after,
    )  # pylint: disable=import-outside-toplevel
    from syncsummoner.device.wire import echoed  # pylint: disable=import-outside-toplevel

    ticks = wire["ticks"] if "ticks" in wire else None
    if ticks is None or not ticks.size:
        return None

    def settled(t_ns: int) -> float:
        later = int(count_after(ticks, np.array([t_ns]))[0])
        k = np.flatnonzero(ticks["field"] >= later + 2) if later != UNBOUNDED else np.zeros(0, np.int64)
        return int(ticks["t1_ns"][k[0]]) if k.size else np.inf

    loads = json.loads(str(wire["loads"])) if "loads" in wire else []
    if json.loads(str(wire["dry"])) is None:
        if len(loads) < 2:
            return None
        return int(loads[0]["t0_ns"]), settled(int(loads[-1]["t1_ns"]))
    sends = wire["sends"]
    moved = np.flatnonzero(sends["target"] != START)
    back = np.flatnonzero(sends["target"] == count)
    if not moved.size or not back.size:
        return None
    took = echoed(sends, wire["receipts"], wire["reads"], wire["cc_map"], read_errors=wire.get("read_errors"))
    end = took[back[-1], 1]
    end = int(sends["t1_ns"][back[-1]]) if not np.isfinite(end) else int(end)
    return int(sends["t0_ns"][moved[0]]), settled(end)


def recorded_attribution(take, record, codes: np.ndarray, frames: np.ndarray, *, bits: int) -> Attribution:
    """Fit the recorded clock without requiring complete attribution or writing any sidecars."""
    if "session" in record.files:
        found = _session_take(take, record, codes, frames, bits=bits)
    else:
        found = attribute(
            codes,
            frames,
            record["flips"],
            hold=int(record["hold"]),
            lead=int(record["lead"]),
            count=int(record["count"]),
            tail=int(record["tail"]) if "tail" in record else 0,
            bits=bits,
            trusted=_trusted(take, record, frames),
        )
    return found


def attribute_take(
    take: str | Path,
    *,
    config: Any,
    codes: np.ndarray | None = None,
    features: decoded.Features | None = None,
) -> Attribution:
    """The take's :class:`~syncsummoner.compose.lock.Attribution`, checked exact; ``picked`` saved beside it.

    Strips read as ``codes``, else as the take's :class:`~syncsummoner.probe.decoded.Features` hold them.
    Every clip frame must have a capture, and no strip at a boundary capture nor byte change in the
    clip may contradict the line; anything less is a :class:`~syncsummoner.compose.lock.LockError`, a
    :class:`SignalLossError` where a clip frame no capture shows is one the card lost the signal over
    (:func:`lost_frames`).
    """
    from pyvidcapturectl.v4l2rec import read_log  # pylint: disable=import-outside-toplevel

    try:
        record = np.load(lock_path(take))
    except FileNotFoundError as err:
        raise LostTimecodeError(f"{take}: no lock record, so it was not played by the locked player") from err
    if codes is None:
        if features is None:
            features = decoded.features(
                take, decoded.Spec.of(config), ffmpeg=getattr(config, "ffmpeg", "ffmpeg")
            )
        codes = features.codes
    frames = read_log(take)
    with record:
        found = recorded_attribution(take, record, codes, frames, bits=config.bits)
    LOG.info("%s: %s", take, found.summary())
    if not found.complete:
        lost = lost_frames(found.picked, frames)
        if (lost & (found.picked < 0)).any():
            spans = ", ".join(f"{a}-{b - 1}" for a, b in footage.runs(lost))
            breaks = int(frameline.segments(frames["t_ns"], frames["sequence"])[-1])
            raise SignalLossError(
                f"{take}: signal loss: the card lost the device's signal over clip frames {spans} "
                f"at {breaks} breaks in the capture log; {found.summary()}"
            )
        raise LockError(f"{take}: {found.summary()}")
    if found.faults or found.strays:
        raise LockError(f"{take}: the strips or bytes contradict the frame line: {found.summary()}")
    np.save(picked_path(take), found.picked)
    return found


def _session_take(
    take: str | Path, record: Any, codes: np.ndarray, frames: np.ndarray, *, bits: int
) -> Attribution:
    """A session take's attribution: the session's frame line, through every capture of the session.

    The take's own strips stand where the session read none; a lead-out strip, read as the last take's
    clip frame, is renumbered to the session's. The lead-in's strips must fix it (:func:`require_anchor`).
    """
    said = json.loads(str(record["session"]))
    log = record["session_log"]
    whole = np.array(record["session_codes"], dtype=np.int64)
    at = np.searchsorted(log["sequence"], frames["sequence"])
    if at.size and (at.max() >= log.size or not np.array_equal(log["sequence"][at], frames["sequence"])):
        raise LockError(f"{take}: its captures are not the session's {said['id']}")
    own = np.asarray(codes, dtype=np.int64)[: at.size]
    whole[at[: own.size]] = np.where(own >= 0, own, whole[at[: own.size]])
    t = log["t_ns"]
    span = said["processed"]
    trusted = None if span is None else (t < span[0]) | (t > span[1])
    after = (whole >= 0) & (signed(whole, bits) >= 0) & (t > (np.inf if span is None else span[1]))
    whole[after] = (whole[after] + said["offsets"][-1]) & ((1 << bits) - 1)
    index = int(said["index"])
    found = attribute(
        whole,
        log,
        record["flips"],
        hold=int(record["hold"]),
        lead=int(record["lead"]),
        count=int(record["count"]),
        tail=int(record["tail"]),
        bits=bits,
        trusted=trusted,
        view=View(int(said["offsets"][index]), int(said["counts"][index]), at),
    )
    return replace(
        require_anchor(found, f"{take} (session {said['id']})"), source_lead=int(said["source_lead"])
    )


def read_live(
    path: str | Path, *, strip_px: int, bits: int, size: tuple[int, int], ffmpeg: str = "ffmpeg"
) -> tuple[np.ndarray, np.ndarray]:
    """One pass over a recording as far as it is written: strip codes, and the body small in planar YUV.

    The strip is area-scaled to the body's width, which keeps every cell several samples wide.
    """
    width, height = size
    graph = (
        f"[0:v]split[a][b];[a]crop=iw:ih-{strip_px}:0:0,scale={width}:{height}:flags=area[s];"
        f"[b]crop=iw:{strip_px}:0:ih-{strip_px},scale={width}:{strip_px}:flags=area[t];"
        "[s][t]vstack,format=yuv444p[o]"
    )
    from pyvidcapturectl.storage import captures  # pylint: disable=import-outside-toplevel

    with captures(path, ffmpeg=ffmpeg) as source:
        argv = [ffmpeg, "-loglevel", "quiet", *source, "-filter_complex", graph, "-map", "[o]"]
        argv += ["-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
        data = subprocess.run(argv, check=False, capture_output=True).stdout
    rows = height + strip_px
    count = len(data) // (3 * width * rows)
    stack = np.frombuffer(data, np.uint8, count * 3 * width * rows).reshape(count, 3, rows, width)
    strip = np.repeat(stack[:, 0, height:, :, None], 3, axis=3) / np.float32(255.0)
    return read_codes(strip, bits=bits), stack[:, :, :height]


def live_attribution(
    take: str | Path, flips: np.ndarray, codes: np.ndarray, *, config: Any, hold: int, lead: int, count: int
) -> tuple:
    """A take's attribution so far, read while it records: ``(attribution, frame log)``.

    The captures the recording has stored are attributed as a finished take's would be; the
    frame log is cut to them, since the card's sidecar runs ahead of the encoder's file.
    """
    from pyvidcapturectl.v4l2rec import read_log  # pylint: disable=import-outside-toplevel

    frames = read_log(take)
    size = min(codes.size, frames.size)
    LOG.info(
        "%s: live attribution over %d captures (%d decoded, %d logged), %d flips",
        take,
        size,
        codes.size,
        frames.size,
        flips.size,
    )
    found = attribute(codes[:size], frames[:size], flips, hold=hold, lead=lead, count=count, bits=config.bits)
    return require_anchor(found, str(take)), frames[:size]


def take_start(take: str | Path, *, config: Any) -> float:
    """Seconds into a take at which clip frame 0's first capture lands, from its attribution."""
    found = attribute_take(take, config=config)
    return float(found.first_capture) / (found.per_frame * config.fps)
