"""Capture-clock fitting API."""

from pyvidcapturectl.clock import (
    boundary,
    Line,
    LineError,
    Polygon,
    capture_line,
    extend,
    fit,
    segments,
    periods_since,
)

__all__ = [
    "boundary",
    "Line",
    "LineError",
    "Polygon",
    "capture_line",
    "extend",
    "fit",
    "segments",
    "periods_since",
]
