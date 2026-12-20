"""Bounded-memory temporal measurements for aligned planar image sequences."""

from __future__ import annotations

import numpy as np


def _blocks(count, span, batch):
    if span < 1 or batch < 1:
        raise ValueError("span and batch must be positive")
    for start in range(span, count, batch):
        yield start, min(start + batch, count)


def frame_change(stack: np.ndarray, span: int = 1, *, batch: int = 128) -> np.ndarray:
    """Mean absolute change over all planes, undefined before the first complete span."""
    out = np.full(len(stack), np.nan)
    for start, end in _blocks(len(stack), span, batch):
        delta = np.subtract(stack[start:end], stack[start - span : end - span], dtype=np.float32)
        np.abs(delta, out=delta)
        out[start:end] = delta.reshape(len(delta), -1).mean(axis=1)
    return out


def _backend(name):
    if name == "cpu":
        return np
    if name == "cuda":
        try:
            import cupy  # pylint: disable=import-error
        except ImportError as exc:
            raise RuntimeError("CUDA temporal analysis requires the gpu extra") from exc
        return cupy
    raise ValueError(f"unknown backend {name}")


def temporal_changes(
    source: np.ndarray, output: np.ndarray, *, span: int = 1, batch: int = 128, backend: str = "cpu"
) -> np.ndarray:
    """Per-plane mean absolute changes in source, output and output minus source.

    Input is aligned uint8 (frames, planes, height, width). Result axes are
    (frames, signal, planes). Missing history is NaN. Units are digital levels.
    """
    if source.shape != output.shape or source.ndim != 4 or min(source.shape[1:]) < 1:
        raise ValueError("expected matching (frames, planes, height, width) arrays")
    if source.dtype != np.uint8 or output.dtype != np.uint8:
        raise ValueError("expected uint8 samples")
    xp = _backend(backend)
    result = np.full((len(source), 3, source.shape[1]), np.nan)

    def change(stack, start, end):
        if span <= end - start:
            data = xp.asarray(stack[start - span : end])
            return xp.subtract(data[span:], data[:-span], dtype=xp.int16)
        return xp.subtract(
            xp.asarray(stack[start:end]), xp.asarray(stack[start - span : end - span]), dtype=xp.int16
        )

    for start, end in _blocks(len(source), span, batch):
        src, out = change(source, start, end), change(output, start, end)
        values = xp.stack([xp.abs(d).sum(axis=(-2, -1)) for d in (src, out, out - src)], axis=1)
        result[start:end] = values if xp is np else xp.asnumpy(values)
    return result / (source.shape[-2] * source.shape[-1])
