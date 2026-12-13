"""Probe tests: synthetic arrays only, no hardware, no network, no image fixtures."""

import numpy as np


def assert_unit_rgb(frame, height, width):
    """``frame`` is an ``(height, width, 3)`` float32 picture inside the unit range."""
    assert frame.shape == (height, width, 3)
    assert frame.dtype == np.float32
    assert 0.0 <= frame.min() and frame.max() <= 1.0
