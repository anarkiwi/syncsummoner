"""Natural footage as a stimulus: which source frame every captured frame shows.

The player shows frame ``n`` of a timecoded clip at ``origin + n * interval`` on its own
clock, so identity is a line fitted through the captures whose strip still reads, unwrapped
over the loop; a capture is attributed by its time, so a program that mangles the strip loses none.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvidaesthetics as aesthetics
from pyvidcapturectl import footage as core
from pyvidcapturectl.footage import runs

from syncsummoner.device.recorder import INSPECT_SIZE
from syncsummoner.probe import decoded

__all__ = [
    "ClockModel",
    "Recording",
    "attribute",
    "clock_model",
    "decode_recording",
    "motion_model",
    "nanoseconds",
    "recording_of",
    "runs",
    "source_series",
    "unit_frames",
]


@dataclass(frozen=True)
class ClockModel:
    """When the player showed each clip frame, in the capture clock's seconds.

    ``origin`` is the centre of frame 0's display interval and ``interval`` the fitted frame
    period; ``period`` is the loop length in frames, or None for a clip played once.
    """

    origin: float
    interval: float
    period: int | None = None
    support: int = 0
    _native: core.ClockModel | None = None

    @classmethod
    def identity(cls, fps: float) -> ClockModel:
        """The corresponding clock for an unedited recording."""
        return cls(0.0, 1 / float(fps))

    @classmethod
    def from_ns(cls, model):
        """Expose the public clock in seconds."""
        if model is None:
            return None
        return cls(model.origin / _SECOND, model.interval / _SECOND, model.period, model.support, model)

    def as_ns(self):
        """The clock used for capture attribution."""
        return self._native or core.ClockModel(
            round(self.origin * _SECOND), self.interval * _SECOND, self.period, self.support
        )

    def unwrapped(self, times):
        """Unwrapped frame numbers at the given capture times."""
        return self.as_ns().unwrapped(nanoseconds(times))

    def index(self, times):
        """Frame numbers folded over the loop."""
        return self.as_ns().index(nanoseconds(times))

    def centre(self, index):
        """Display centre in seconds for each unwrapped frame number."""
        return self.as_ns().centre(index).astype(np.float32) / np.float32(_SECOND)


_SECOND = 1_000_000_000


def nanoseconds(times):
    """Accept native integer ns or a legacy seconds array."""
    values = np.asarray(times)
    if values.dtype.kind in "iu":
        return values.astype(np.int64, copy=False)
    return np.fromiter((round(float(t) * _SECOND) for t in values), dtype=np.int64, count=len(values))


def clock_model(times, codes, **options):
    """Fit strip readings to the capture clock."""
    return ClockModel.from_ns(core.clock_model(nanoseconds(times), codes, **options))


def motion_model(times, output_ti, source_ti, **options):
    """Fit motion to the capture clock."""
    return ClockModel.from_ns(core.motion_model(nanoseconds(times), output_ti, source_ti, **options))


def attribute(times, model, *, frames=None):
    """Choose one capture per displayed frame."""
    return core.attribute(nanoseconds(times), model.as_ns(), frames=frames)


@dataclass(frozen=True)
class Recording:
    """Every frame of one recording at survival size, with its capture time and strip reading."""

    times: np.ndarray
    codes: np.ndarray
    frames: np.ndarray
    times_ns: np.ndarray | None = None


def decode_recording(
    path: str | Path,
    *,
    strip_px: int,
    bits: int,
    size: tuple[int, int] = INSPECT_SIZE,
    ffmpeg: str = "ffmpeg",
) -> Recording:
    """A recording as :class:`Recording`: luma area-scaled to ``size``, the strip read at full width.

    Read from the recording's :func:`~syncsummoner.probe.decoded.features`, decoded once and cached.
    """
    found = decoded.features(path, decoded.Spec(strip_px=strip_px, bits=bits, survival=size), ffmpeg=ffmpeg)
    return recording_of(found)


def recording_of(found: decoded.Features) -> Recording:
    """The :class:`Recording` a recording's features hold."""
    return Recording(times=found.times, codes=found.codes, frames=found.luma, times_ns=found.times_ns)


def source_series(
    clip: str | Path | decoded.Features,
    *,
    strip_px: int,
    size: tuple[int, int] = INSPECT_SIZE,
    ffmpeg: str = "ffmpeg",
) -> tuple[np.ndarray, np.ndarray]:
    """SI and TI of every frame of the clip that was played, in clip order, at survival size.

    ``clip`` is a path or its decoded features. A locked take's lead-in, numbered below zero and
    so wrapped to the strip's top half, is skipped.
    """
    if isinstance(clip, decoded.Features):
        recording = recording_of(clip)
    else:
        recording = decode_recording(clip, strip_px=strip_px, bits=16, size=size, ffmpeg=ffmpeg)
    clip_codes = (recording.codes >= 0) & (recording.codes < 1 << 15)
    lead = int(np.argmax(clip_codes)) if np.any(recording.codes >= 1 << 15) else 0
    return aesthetics.information(unit_frames(recording.frames[lead:]))


def source_frame(shown: np.ndarray, lead: int) -> np.ndarray:
    """The :func:`source_series` frame a capture shows, from the played frame it names, lead-in counted.

    The one conversion between the two numberings: rows name played frames, the series starts at clip frame 0.
    """
    return np.asarray(shown, dtype=np.int64) - int(lead)


def motion_span(shown: np.ndarray, stimulus: dict, setpoint: int) -> slice:
    """Indices of one complete forward and reverse traversal in a setting's ordered played frames."""
    if stimulus.get("family") != "structured-v1":
        return slice(None)
    clip = source_frame(shown, stimulus["lead"])
    phases = stimulus["phases"]
    start, stop = phases["forward"][0], phases["reverse"][1]
    period = phases["decay"][1]
    at = np.flatnonzero(clip % period == start)
    if at.size == 1:
        span = slice(int(at[0]), int(at[0]) + stop - start)
        if np.array_equal(clip[span], clip[at[0]] + np.arange(stop - start)):
            return span
    raise ValueError(f"setpoint {setpoint} lacks a unique complete motion window")


def unit_frames(frames: np.ndarray):
    """Stored 8-bit frames one at a time in the unit range the metrics take."""
    return (frame.astype(np.float32) / np.float32(255.0) for frame in frames)
