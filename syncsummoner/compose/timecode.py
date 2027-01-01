"""Adapt generated stimuli and indexed raster layouts to timecoded clips."""

from dataclasses import replace
from itertools import chain
from pathlib import Path
from typing import Any
import os
import numpy as np
from pyvidcapturectl import clips
from pyvidcapturectl.clips import (
    ClipLayout,
    LayoutError,
    source_stream,
    TIMECODE_TAG,
    TIMECODE_X264,
    TIMECODE_SCHEMA,
    LEAD_TAG,
    TAIL_TAG,
)

from syncsummoner.compose.stimulus import Stimulus

__all__ = [
    "ClipLayout",
    "LayoutError",
    "source_stream",
    "TIMECODE_TAG",
    "TIMECODE_X264",
    "TIMECODE_SCHEMA",
    "LEAD_TAG",
    "TAIL_TAG",
    "clip_layout",
    "timecode_key",
    "timecode_cache",
    "write_timecoded",
    "write_chart",
]


def clip_layout(path: str | Path, *, ffprobe: str = "ffprobe") -> ClipLayout:
    """How a timecoded clip's frames lie, from the tags it was written with and its packet count."""
    if Path(path).suffix == ".ssr":
        from syncsummoner.raster import Raster

        clip = Raster(path)
        return ClipLayout(clip.lead, clip.count - clip.lead - clip.tail, clip.tail)
    return clips.clip_layout(path, ffprobe=ffprobe)


def _source(source):
    if not isinstance(source, Stimulus):
        return source

    def render(total, lead, tail):
        if source.structured or source.repeat_shot is not None:
            if total % source.shot_frames:
                raise ValueError("repeating clip requires whole shots, use --periods")
            moving = replace(source, structured=0, phase=0, repeat_shot=None)
            return chain(
                moving.frames(-lead, lead),
                source.frames(0, total),
                moving.frames(total, tail),
            )
        return source.frames(-lead, lead + total + tail)

    return clips.Generated(source.key(), render, bool(source.structured))


def timecode_key(source, config, **settings):
    """Identity of a file or stimulus with its encoding settings."""
    return clips.timecode_key(_source(source), config, **settings)


def timecode_cache(cache: str | Path | None = None) -> Path:
    """Where clips are kept: ``cache``, else ``SYNCSUMMONER_TIMECODE_CACHE``, else ``.timecode-cache``."""
    return Path(cache or os.environ.get("SYNCSUMMONER_TIMECODE_CACHE") or ".timecode-cache").resolve()


def write_timecoded(
    source: Any,
    out: str | Path,
    *,
    config: Any,
    seconds: float | None = None,
    start: float = 0.0,
    lead: int,
    tail: int,
    cache: str | Path | None = None,
) -> int:
    """Write the source at session geometry, each frame's index burnt in, between a lead-in and a lead-out.

    The lead-in is numbered ``-lead..-1``, wrapped to the strip's width, and the lead-out on from the clip:
    a :class:`~.stimulus.Stimulus`'s own frames there, so they move, else copies of a file's first and last.
    Returns the clip frames, neither included.

    A clip the playout can identify frame by frame is what lets the source be
    played from the other end, where it can run at rate. ``start`` skips into it,
    which is how an excerpt gets the footage it was composed against. The clip is
    kept in :func:`timecode_cache` under :func:`timecode_key`, so the same source
    and settings are encoded once whatever ``out`` is named; an entry whose file
    no longer has the size and mtime it was built with is rebuilt.
    """
    return clips.write_timecoded(
        _source(source),
        out,
        config=config,
        seconds=seconds,
        start=start,
        lead=lead,
        tail=tail,
        cache=timecode_cache(cache),
    )


def write_chart(
    source: Stimulus,
    out: Path,
    *,
    config: Any,
    periods: int,
    lead: int,
    tail: int,
    predecessor_seed: int | None = None,
) -> int:
    """Compile each chart into two tiles with one row shift per display frame."""
    from syncsummoner.device.playout import to_fb565
    from syncsummoner import raster

    rows = config.strip_px
    if not (
        source.structured
        and periods
        and periods > 0
        and config.bits == 16
        and config.fps == 30
        and 0 < rows < source.height
    ):
        raise ValueError("raster playback requires a structured 30 fps chart, 16-bit codes and whole periods")

    period = source.shot_frames
    total = period * periods
    shot, phase = np.divmod(np.arange(-lead, total + tail), period)
    records = np.empty((len(phase), 2), dtype=np.uint32)
    tiles = []
    charts = [source]
    if predecessor_seed is not None:
        if periods % 2:
            raise ValueError("a predecessor chart needs an even number of periods")
        charts.append(replace(source, seed=predecessor_seed))
    for i, chart in enumerate(charts):
        for frame in (0, period - 1):
            pixels = chart.frame(frame)[:-rows].astype(np.float32) / 255
            tiles.append(
                np.frombuffer(to_fb565(pixels, limited_range=False), "<u2").reshape(pixels.shape[:2])
            )
        selected = slice(None) if not i else (shot >= 0) & (shot < periods) & (shot % 2 == 0)
        at = phase[selected]
        records[selected, 0] = 2 * i + (at >= period - chart.phase)
        records[selected, 1] = chart.path(0)[at, 0].astype(int) % chart.width
    raster.write(out, tiles, records, lead=lead, tail=tail, strip_rows=rows)
    return total
