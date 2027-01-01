"""Loop coding with Videomancer program-style policy."""

import enum
from dataclasses import dataclass

from pyvidcapturectl import codeframes as core
from pyvidcapturectl.codeframes import (
    ChannelLock,
    ChannelState,
    CodeLoop,
    FrameCode,
    Registration,
    build_loop,
    channel_lock,
    decode_frame,
    estimate_rate,
    read_strip,
    register,
    step_rate,
    DEFAULT_COUNT,
    HUE_ROTATION_MIN,
    LINEARITY_MIN,
    LUMA,
    REGISTER_SAMPLES,
    SURVIVAL_MIN,
)

from syncsummoner.device.profile import ProgramStyle

__all__ = [
    "ChannelLock",
    "ChannelState",
    "CodeLoop",
    "FrameCode",
    "LoopReport",
    "Registration",
    "Verdict",
    "analyse",
    "build_loop",
    "channel_lock",
    "classify",
    "decode_frame",
    "estimate_rate",
    "read_strip",
    "register",
    "step_rate",
    "DEFAULT_COUNT",
    "HUE_ROTATION_MIN",
    "LINEARITY_MIN",
    "LUMA",
    "REGISTER_SAMPLES",
    "SURVIVAL_MIN",
]


class Verdict(enum.Enum):
    """Class of processing implied by which index channels survived."""

    PASSTHROUGH = "passthrough"
    FROZEN = "frozen"
    GEOMETRIC = "geometric"
    VALUE = "value"
    MIXED = "mixed"
    DESTRUCTIVE = "destructive"

    @property
    def style(self) -> ProgramStyle:
        """Program style this verdict implies."""
        return _STYLE[self]


_STYLE = {
    Verdict.PASSTHROUGH: ProgramStyle.UNKNOWN,
    Verdict.FROZEN: ProgramStyle.UNKNOWN,
    Verdict.GEOMETRIC: ProgramStyle.DIGITAL,
    Verdict.VALUE: ProgramStyle.ANALOG,
    Verdict.MIXED: ProgramStyle.MIXED,
    Verdict.DESTRUCTIVE: ProgramStyle.MIXED,
}


@dataclass(frozen=True)
class LoopReport(core.LoopReport):
    """Loop measurements with the corresponding program style."""

    verdict: Verdict
    style: ProgramStyle


def classify(hue, ramp, **evidence):
    """Classify channel locks using the local verdict type."""
    verdict, confidence = core.classify(hue, ramp, **evidence)
    return Verdict(verdict.value), confidence


def analyse(captures, loop, *, samples=REGISTER_SAMPLES, rate=None, fps=None):
    """Attach a program style to the measured loop behaviour."""
    report = core.analyse(captures, loop, samples=samples, rate=rate, fps=fps)
    verdict = Verdict(report.verdict.value)
    return LoopReport(**{**vars(report), "verdict": verdict}, style=verdict.style)
