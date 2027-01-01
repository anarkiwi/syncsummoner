"""Compatibility exports for synthetic patterns and Gray-code strips."""

from pyvidcapturectl.patterns import BAND_NOISE_SIGMA, PATTERNS, centred, generate
from pyvidcapturectl.timecode import (
    burn_timecode,
    crop_strip,
    read_codes,
    read_state_index,
    read_timecode,
    state_index_capacity,
    timecode_row,
    with_state_index,
)

__all__ = [
    "BAND_NOISE_SIGMA",
    "PATTERNS",
    "burn_timecode",
    "centred",
    "crop_strip",
    "generate",
    "read_codes",
    "read_state_index",
    "read_timecode",
    "state_index_capacity",
    "timecode_row",
    "with_state_index",
]
