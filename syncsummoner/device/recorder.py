"""Videomancer signal checks, take inspection and probe recording."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pyvidcapturectl.inspection import (
    INSPECT_SIZE,
    SIGMA,
    TakeReport,
    held,
    inspect_luma,
    inspect_take,
    luma_report,
)
from pyvidcapturectl.recorder import Recorder as CaptureRecorder
from pyvidcapturectl.recorder import RecorderError
from pyvidcapturectl.v4l2rec import read_log
from pyvmancer.route import describe_route, route_name

from .transport import transmitting

__all__ = [
    "BlankTakeError",
    "InputRouteError",
    "Recorder",
    "RecorderError",
    "RouteError",
    "SIGMA",
    "INSPECT_SIZE",
    "luma_report",
    "SignalLostError",
    "TakeReport",
    "await_transmitting",
    "held",
    "inspect_luma",
    "inspect_take",
    "require_input",
    "require_route",
    "rig_state",
    "require_signal",
    "settle",
]


class BlankTakeError(RuntimeError):
    """The device never returned a picture, or the take held none that moved."""


class SignalLostError(BlankTakeError):
    """The Videomancer's transmitter was not driving the session timing when it had to be."""


def _lost(program: str, timing: str, status: Any, when: str) -> SignalLostError:
    """The error for a transmitter not driving ``timing``, carrying the status that said so."""
    known = transmitting(status, timing) is not None
    why = f"the transmitter is not driving {timing}" if known else "the firmware reports no transmitter state"
    return SignalLostError(f"{program}: {why} {when}; last video status {json.dumps(status.raw)}")


class InputRouteError(RuntimeError):
    """The device has selected an input other than the one the session feeds."""


def require_input(transport: Any, *, program: str, source: str | None) -> Any:
    """The video status, when the device reads from ``source``; :class:`InputRouteError` if not.

    Under Vid Route Mode Auto a dropped source link can leave the device on
    another input, black, with nothing else amiss. None skips the check.
    """
    status = transport.video_status()
    if source is not None and str(status.input_source).lower() != source.lower():
        raise InputRouteError(
            f"{program}: the device reads input {status.input_source!r}, the session feeds {source!r}; "
            "check front panel SETTINGS > Vid Route Mode"
        )
    return status


class RouteError(InputRouteError):
    """Front panel Vid Route Mode reads other than the value the session needs."""


def require_route(transport: Any, *, program: str, route: int | None) -> int | None:
    """Vid Route Mode's settings value, when it reads ``route``; :class:`RouteError` if not.

    Under another route the device can report the session's input locked and transmit while
    every program outputs black, so nothing in ``video status`` shows it. None skips the check.
    """
    if route is None:
        return None
    value = transport.route()
    if value != route:
        raise RouteError(
            f"{program}: Vid Route Mode reads {describe_route(value)}, the session needs "
            f"{describe_route(route)}; set SETTINGS > Vid Route Mode to {route_name(route)} "
            "on the front panel"
        )
    return value


def rig_state(transport: Any) -> str:
    """Vid Route Mode, the selected input and its lock, and the transmitter, as one line; never raises."""
    try:
        status = transport.video_status()
        sent = status.raw.get("hdmi_tx") or {}
        lock = "locked" if status.source_locked else "unlocked"
        return (
            f"Vid Route Mode {describe_route(transport.route())}, input {status.input_source} {lock}, "
            f"transmitter vic {sent.get('vic')} de {sent.get('de')}"
        )
    except Exception as exc:
        return f"rig state unread: {type(exc).__name__}: {exc}"


def await_transmitting(
    transport: Any,
    *,
    program: str,
    timing: str,
    poll_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Wait, on liveness, for the transmitter to drive ``timing``; returns that video status.

    The transmitter coming back after a load is the event waited for, so there
    is no deadline: every answered ``video status`` shows the device alive, and
    the transport's watch ends the wait if it leaves USB or, when its opt-in
    stall guard is set, if nothing in the status changes for that long. A
    firmware that reports no transmitter state cannot show the event, so that
    raises :class:`SignalLostError` at once.
    """
    watch = transport.watch(f"waiting for {program} to transmit {timing}")
    status = transport.video_status()
    while not (sending := transmitting(status, timing)):
        if sending is None:
            raise _lost(program, timing, status, "after the load")
        shown = json.dumps([status.raw.get(key) for key in ("output", "hdmi_tx")], sort_keys=True)
        watch.observe("transmitter down", shown)
        sleep(poll_s)
        status = transport.video_status()
    return status


def require_signal(transport: Any, *, program: str, timing: str, when: str) -> Any:
    """The video status, when it shows the transmitter driving ``timing``; :class:`SignalLostError` if not.

    A pass brackets its recording with this, so a transmitter that dropped
    while it ran fails the pass rather than archiving the card's own frames.
    """
    status = transport.video_status()
    if not transmitting(status, timing):
        raise _lost(program, timing, status, when)
    return status


class Recorder(CaptureRecorder):
    """Present the capture clock in the seconds used by harvest windows."""

    def timestamps(self, path: str | Path) -> np.ndarray:
        """When the card delivered each recorded frame, in seconds of ``CLOCK_MONOTONIC``.

        These are the driver's own buffer times from the sidecar, the clock
        :func:`time.monotonic` reads, so the host's schedule and the recording share one timeline.
        """
        return read_log(path)["t_ns"] / 1e9


def settle(
    recorder: Recorder,
    transport: Any,
    *,
    program: str,
    timing: str,
    probe_timeout_s: float,
    probe_path: str | Path,
    probe_s: float = 2.0,
    poll_s: float = 0.5,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> TakeReport:
    """Wait out a load: the transmitter driving ``timing`` first, then a probe the card delivers.

    The card reports no signal state of its own, so :func:`await_transmitting`
    waits, on liveness, for the Videomancer to drive the session timing before
    anything is recorded. Once it does every frame is the program's, so the
    first probe that holds frames is returned for the caller to judge; a
    recorder that will not start yet is retried until ``probe_timeout_s``, a
    budget for the card and the recorder, not for the device.
    """
    await_transmitting(transport, program=program, timing=timing, poll_s=poll_s, sleep=sleep)
    deadline = clock() + probe_timeout_s
    probe = Path(str(probe_path))
    said = "no recording finished"
    try:
        while clock() < deadline:
            try:
                with recorder.recording(probe, seconds=probe_s):
                    sleep(probe_s)
            except RecorderError as exc:
                said = str(exc)
                continue
            report = inspect_take(probe, ffmpeg=recorder.ffmpeg)
            if report.frames:
                return report
            said = str(report)
    finally:
        probe.unlink(missing_ok=True)
    raise BlankTakeError(
        f"{program}: transmitting {timing} but nothing captured within {probe_timeout_s}s ({said})"
    )
