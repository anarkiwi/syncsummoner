"""Indexed raster adapter for the shared capture feature cache."""

import subprocess
import threading
from fractions import Fraction
from pathlib import Path
from typing import Callable
import numpy as np
from pyvidcapturectl import decoded as video
from pyvidcapturectl.decoded import (
    CALIBRATION_SIZE,
    CHUNK,
    Features,
    Spec,
    SCHEMA,
    cache_path,
    content_key,
    packets,
    segments,
    ffprobe_for,
)
from syncsummoner.progress import track
from syncsummoner.raster import Raster

__all__ = [
    "CALIBRATION_SIZE",
    "CHUNK",
    "Features",
    "Spec",
    "SCHEMA",
    "cache_path",
    "content_key",
    "packets",
    "segments",
    "ffprobe_for",
    "features",
    "decode",
    "segment",
    "calibration_colour",
    "raster_filter",
    "raster_index",
]


def _drain(pipe, into: list[bytes]) -> None:
    with pipe:
        while chunk := pipe.read(1 << 20):
            into.append(chunk)


def raster_index(raster: Raster, strip_px: int, start: int = 0, stop: int | None = None):
    """One representative per distinct picture, and each presentation's index into them."""
    if strip_px != raster.strip_rows:
        raise ValueError("strip height differs from raster")
    _, first, inverse = np.unique(raster.records[start:stop], axis=0, return_index=True, return_inverse=True)
    return first + start, inverse.ravel()


def raster_filter(raster: Raster, first: np.ndarray, graph: str, ffmpeg: str) -> np.ndarray:
    """Stream distinct RGB565LE frames through the same area filter used for video sources."""
    argv = [
        ffmpeg,
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb565le",
    ]
    argv += ["-s", f"{raster.width}x{raster.height}", "-r", "30", "-i", "pipe:0"]
    argv += ["-vf", graph, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]

    chunks = []
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        reading = threading.Thread(target=_drain, args=(proc.stdout, chunks), daemon=True)
        reading.start()
        try:
            with proc.stdin:
                for i in track(first, total=first.size, desc="raster", unit="frame"):
                    proc.stdin.write(raster.frame(int(i)))
        finally:
            reading.join()
        if proc.wait():
            raise RuntimeError("raster scaling failed")
    return np.frombuffer(b"".join(chunks), dtype=np.uint8)


def _raster_segment(raster, spec, start, count, ffmpeg, done):
    """Only the strip and clock vary between occurrences of the same tile and shift."""
    if spec.bits != 16:
        raise ValueError("raster requires 16-bit timecode")
    indices = np.arange(start, min(start + count, raster.count))
    first, inverse = raster_index(raster, spec.strip_px, start, start + count)
    sw, sh = spec.survival
    cw, ch = spec.calibration
    luma = raster_filter(raster, first, spec.gray(), ffmpeg).reshape(first.size, sh, sw)
    small = raster_filter(raster, first, spec.colour(), ffmpeg).reshape(first.size, 3, ch, cw)
    done(indices.size)
    return {
        "times": indices.astype(np.float32) / np.float32(30),
        "times_ns": (indices * 1_000_000_000 + 15) // 30,
        "codes": (indices - raster.lead) % 65536,
        "luma": luma[inverse],
        "small": small[inverse],
    }


def segment(
    path: str | Path,
    spec: Spec,
    *,
    start_s: Fraction | None,
    count: int,
    width: int,
    ffmpeg: str,
    done: Callable[[int], None],
) -> dict[str, np.ndarray]:
    """One segment's ``count`` captures from ``start_s`` on: times, codes, luma and calibration YUV."""
    if Path(path).suffix == ".ssr":
        raster = Raster(path)
        if raster.width != width:
            raise ValueError("width differs from raster")
        return _raster_segment(raster, spec, int(np.ceil((start_s or 0) * 30)), count, ffmpeg, done)
    return video.segment(path, spec, start_s=start_s, count=count, width=width, ffmpeg=ffmpeg, done=done)


def decode(
    path: str | Path,
    spec: Spec = Spec(),
    *,
    workers: int | None = None,
    ffmpeg: str = "ffmpeg",
) -> dict[str, np.ndarray]:
    """Decode a recording to its per-capture features, ``workers`` segments at once.

    A segment keeps only the captures timed before the next one's start, so none is handed twice;
    joined times other than the demuxer's packet times, one for one, are said.
    """
    if Path(path).suffix == ".ssr":
        raster = Raster(path)
        return _raster_segment(raster, spec, 0, raster.count, ffmpeg, lambda _: None)
    return video.decode(path, spec, workers=workers, ffmpeg=ffmpeg)


def calibration_colour(path: str | Path, spec: Spec = Spec(), *, ffmpeg: str = "ffmpeg") -> tuple[bool, str]:
    """Whether the calibration YUV :func:`decode` makes of ``path`` is full range, and its matrix tag.

    Read from the first picture through the same branch, as ffmpeg converts it: a YUV stream keeps its own
    range, and RGB is scaled to studio swing.
    """
    if Path(path).suffix == ".ssr":
        return False, "unknown"
    return video.calibration_colour(path, spec, ffmpeg=ffmpeg)


def features(path, spec=Spec(), *, workers=None, ffmpeg="ffmpeg", store=True):
    """Cache raster and ordinary video sources with the same format."""
    return video.features(path, spec, workers=workers, ffmpeg=ffmpeg, store=store, decoder=decode)
