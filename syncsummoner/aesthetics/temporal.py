"""Bounded-memory temporal measurements for aligned planar image sequences."""

from __future__ import annotations

from functools import cache
from operator import index

import gateburner as gb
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


def _cpu_changes(part):
    source, output, spans = part.source
    lo, hi = (v + min(spans) for v in part.core_range)
    pixels = source.shape[2] * source.shape[3]
    accumulator = np.int32 if pixels <= np.iinfo(np.int32).max // 510 else np.int64
    result = np.full((hi - lo, len(spans), 3, source.shape[1]), np.nan)
    for col, span in enumerate(spans):
        start = max(lo, span)
        if start >= hi:
            continue
        now, then = slice(start, hi), slice(start - span, hi - span)
        src = np.subtract(source[now], source[then], dtype=np.int16)
        dst = np.subtract(output[now], output[then], dtype=np.int16)
        for signal, delta in enumerate((src, dst, dst - src)):
            np.abs(delta, out=delta)
            result[start - lo :, col, signal] = delta.sum(axis=(2, 3), dtype=accumulator)
        del src, dst, delta
    return slice(lo, hi), result


@cache
def _kernel(xp):
    """Reduce a plane per block, accumulating all three signals in one pass."""
    return xp.RawKernel(
        r"""
extern "C" __global__ void changes(const unsigned char *x, const unsigned char *y,
                                   const long long *pairs, double *result,
                                   long long pixels, int planes) {
  int plane = blockIdx.x % planes;
  int row = blockIdx.x / planes;
  long long a = (pairs[2 * row] * planes + plane) * pixels;
  long long b = (pairs[2 * row + 1] * planes + plane) * pixels;
  long long sums[3] = {};
  for (long long i = threadIdx.x; i < pixels; i += blockDim.x) {
    int dx = x[a + i] - x[b + i];
    int dy = y[a + i] - y[b + i];
    sums[0] += abs(dx);
    sums[1] += abs(dy);
    sums[2] += abs(dy - dx);
  }
  __shared__ long long partial[3][32];
  int lane = threadIdx.x % warpSize;
  int warp = threadIdx.x / warpSize;
  for (int s = 0; s < 3; ++s) {
    for (int d = warpSize / 2; d; d /= 2)
      sums[s] += __shfl_down_sync(0xffffffff, sums[s], d);
    if (!lane)
      partial[s][warp] = sums[s];
  }
  __syncthreads();
  if (!warp) {
    for (int s = 0; s < 3; ++s) {
      long long sum = lane < blockDim.x / warpSize ? partial[s][lane] : 0;
      for (int d = warpSize / 2; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
      if (!lane)
        result[(row * 3 + s) * planes + plane] = sum;
    }
  }
}
""",
        "changes",
    )


def _batch_pairs(start, end, spans):
    """Map frame and lag rows to endpoint pairs in a compact, sorted frame buffer."""
    history = np.arange(start, end)[:, None] - spans
    rows, cols = np.nonzero(history >= 0)
    pairs = np.column_stack((start + rows, history[rows, cols]))
    if max(spans) <= end - start:
        base = max(0, start - max(spans))
        return rows, cols, slice(base, end), pairs - base
    frames, offsets = np.unique(pairs, return_inverse=True)
    take = slice(frames[0], frames[-1] + 1) if frames[-1] - frames[0] + 1 == len(frames) else frames
    return rows, cols, take, offsets.reshape(-1, 2)


def _gather(part):
    source, output, spans = part.source
    start, end = (v + min(spans) for v in part.core_range)
    rows, cols, take, offsets = _batch_pairs(start, end, spans)
    x, y = (np.ascontiguousarray(arr[take]) for arr in (source, output))
    return start + rows, cols, offsets, x, y


@gb.stage(device="cuda", precision="double")
def _cuda_changes(data, ctx):
    rows, cols, offsets, source, output = data
    xp = ctx.xp
    planes, height, width = source.shape[1:]
    x, y = (ctx.asarray(arr, dtype=xp.uint8) for arr in (source, output))
    values = xp.empty((len(rows), 3, planes), dtype=xp.float64)
    args = (x, y, ctx.asarray(offsets, dtype=xp.int64), values, xp.int64(height * width), xp.int32(planes))
    _kernel(xp)((len(rows) * planes,), (256,), args)
    return (rows, cols), ctx.host(values)


def _cpu_workspace(part):
    source, _, spans = part.source
    count = part.core_range[1] - part.core_range[0]
    # Three int16 differences and the per-plane sums plus reduction scratch.
    return count * (6 * source[0].nbytes + (3 * len(spans) + 1) * source.shape[1] * 8)


def _gpu_workspace(part):
    source, _, spans = part.source
    start, end = (v + min(spans) for v in part.core_range)
    pairs = (end - start) * len(spans)
    frames = min(end, (end - start) + min(pairs, max(spans)))
    inputs = 2 * frames * source[0].nbytes
    sums = pairs * 3 * source.shape[1] * 8
    # Host indexing includes the two-column pairs, unique sort and inverse permutation.
    return gb.Cost(host=2 * inputs + sums + 16 * pairs * 8, gpu=inputs + sums + 2 * pairs * 8)


def _measure(source, output, spans, batch, backend, budget):
    if backend not in ("auto", "cuda", "cpu"):
        raise ValueError(f"unknown backend {backend}")
    try:
        device = gb.Context(
            "cpu" if backend == "auto" and budget is not None and not budget.gpu else backend
        ).device
    except RuntimeError as exc:
        raise RuntimeError("CUDA temporal analysis requires the gpu extra and a visible device") from exc
    if len(source) <= min(spans):
        return
    first = min(spans)
    if batch is None:
        batch = len(source) - first if device == "cuda" else 128
    parts = gb.partition(
        [(source, output, spans)], length=lambda item: len(item[0]) - first, size=batch, minimum=1
    )
    if device == "cuda":
        stages = (
            gb.Stage(_gather, executor="thread", workspace=_gpu_workspace),
            _cuda_changes,
        )
    else:
        stages = (gb.Stage(_cpu_changes, executor="thread", workspace=_cpu_workspace, precision="double"),)
    total = (len(source) - first + batch - 1) // batch
    yield from gb.run(parts, *stages, total=total, budget=budget, label=lambda p: str(p.core_range))


def multiscale_changes(
    source: np.ndarray,
    output: np.ndarray,
    *,
    spans=(1, 2, 4, 8, 16, 32),
    valid=None,
    breaks=None,
    batch: int | None = None,
    backend: str = "cpu",
    budget: gb.Cost | None = None,
) -> np.ndarray:
    """Mean absolute change for aligned uint8 (frames, planes, height, width) arrays.

    Return float64 (frames, spans, signals, planes) in digital levels. Signals are source,
    output and output minus source. Each span includes both endpoints. Missing history,
    any invalid frame or a reset after the earlier endpoint makes the measurement NaN.
    A true breaks[i] resets history immediately before frame i.
    CUDA shares endpoint frames across all lags and splits the recording as required by
    available memory. An explicit batch limits the number of output frames per partition.
    """
    if source.shape != output.shape or source.ndim != 4 or min(source.shape[1:]) < 1:
        raise ValueError("expected matching (frames, planes, height, width) arrays")
    if source.dtype != np.uint8 or output.dtype != np.uint8:
        raise ValueError("expected uint8 samples")
    spans = tuple(map(index, spans))
    if not spans or min(spans) < 1 or (batch is not None and index(batch) < 1):
        raise ValueError("spans and batch must be positive")
    count = len(source)
    valid = np.ones(count, bool) if valid is None else np.asarray(valid, bool)
    breaks = np.zeros(count, bool) if breaks is None else np.asarray(breaks, bool)
    if valid.shape != (count,) or breaks.shape != (count,):
        raise ValueError("valid and breaks must each have one entry per frame")
    result = np.full((count, len(spans), 3, source.shape[1]), np.nan)
    for key, values in _measure(source, output, spans, batch, backend, budget):
        result[key] = values
    segment = np.cumsum(breaks | ~valid)
    for col, span in enumerate(spans):
        ok = valid[:-span] & (segment[:-span] == segment[span:])
        result[span:, col][~ok] = np.nan
    result /= source.shape[2] * source.shape[3]
    return result


def temporal_changes(
    source: np.ndarray, output: np.ndarray, *, span: int = 1, batch: int | None = None, backend: str = "cpu"
) -> np.ndarray:
    """Single-span :func:`multiscale_changes`, with shape (frames, signals, planes)."""
    return multiscale_changes(source, output, spans=(span,), batch=batch, backend=backend)[:, 0]
