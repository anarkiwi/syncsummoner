"""Audit one SRT recording or compare it against USB capture or the timecoded source.

python -m tools.atemcompare srt.mkv [reference.mkv] [--frames N] [--samples K] [--out report.json]

Offsets measure elapsed file PTS (SRT minus reference) at the first capture of each
shared strip ID. They include recording start skew and cannot measure absolute latency.
Only adjacent readable strips establish repeats and gaps. IDs in disjoint runs are
ambiguous. Pixel measurements exclude the strip and give each matched ID equal weight.
"""

import argparse
import json
import subprocess
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from pyavermedia.stored import Stored, captures
from pyavermedia.v4l2rec import FLAG_ERROR
from tqdm import tqdm
from scipy.signal import correlate, correlation_lags

from syncsummoner.aesthetics import delta_e, ssim
from syncsummoner.probe.patterns import read_codes


def timeline(codes, bits, frames=None):
    """Report modular forward gaps and identify unique runs by first capture."""
    limit = 1 << bits
    valid = codes >= 0
    if frames is not None:
        valid &= codes < frames
    at = np.flatnonzero(valid)
    adjacent = valid[1:] & valid[:-1]
    steps = np.diff(codes)[adjacent]
    if frames is None:
        steps = (steps + limit // 2) % limit - limit // 2
    starts = np.flatnonzero(valid & np.r_[True, ~adjacent | (np.diff(codes) != 0)])
    ids, first, counts = np.unique(codes[starts], return_index=True, return_counts=True)
    positions = {int(code): int(i) for code, i in zip(ids[counts == 1], starts[first[counts == 1]])}
    interior = (
        np.count_nonzero(adjacent & (np.diff(codes) == 0) & (codes[1:] > 0) & (codes[1:] < frames - 1))
        if frames
        else None
    )
    report = {
        "interior_repeats": int(interior) if frames else None,
        "decoded": len(codes),
        "unreadable": int(np.count_nonzero(codes < 0)),
        "outside_range": int(np.count_nonzero((codes >= 0) & ~valid)),
        "first_id": int(codes[at[0]]) if at.size else None,
        "last_id": int(codes[at[-1]]) if at.size else None,
        "distinct_ids": len(ids),
        "ambiguous_ids": int(np.count_nonzero(counts > 1)),
        "repeats": int(np.count_nonzero(steps == 0)),
        "backward_steps": int(np.count_nonzero(steps < 0)),
        "gap_events": int(np.count_nonzero(steps > 1)),
        "skipped_ids": int((steps[steps > 1] - 1).sum()),
        "missing_ids": frames - len(ids) if frames is not None else None,
    }
    return report, positions


@dataclass
class Video:
    """Source IDs and zero-based presentation times, with no decoded picture cache."""

    path: Path
    size: tuple[int, int]
    times_ms: np.ndarray
    positions: dict[int, int]
    report: dict


@contextmanager
def _pictures(path, size, strip=0, indices=None):
    width, height = size
    shape = (strip or height, width, 3)
    frame = np.empty(shape, dtype=np.uint8)

    def read(pipe):
        while count := pipe.readinto(frame):
            if count != frame.nbytes:
                raise ValueError(f"{path}: truncated frame")
            yield frame

    with ExitStack() as stack:
        source = stack.enter_context(captures(path))
        argv = ["ffmpeg", "-v", "error", "-nostdin", *source, "-map", "0:v:0"]
        if strip:
            argv += ["-vf", f"crop=iw:{strip}:0:ih-{strip}:exact=1"]
        argv += ["-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        process = stack.enter_context(subprocess.Popen(argv, stdout=subprocess.PIPE))
        yield (rgb for index, rgb in enumerate(read(process.stdout)) if indices is None or index in indices)
        if process.wait():
            raise RuntimeError(f"{path}: video decode failed")


def scan(path, *, strip_px, bits, frames):
    """Read full-width bottom strips without converting the frame rate."""
    fields = "width,height,codec_name,avg_frame_rate,pix_fmt,time_base,color_space,color_range"
    argv = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
    argv += [f"stream={fields}:frame=best_effort_timestamp", "-of", "json", str(path)]
    probe = json.loads(subprocess.check_output(argv))
    if not probe.get("frames"):
        raise ValueError(f"{path}: no video frames")
    stream = probe["streams"][0]
    size = stream["width"], stream["height"]
    if not 0 < strip_px < size[1] or size[0] <= bits:
        raise ValueError(f"{path}: strip does not fit frame")
    stored = Stored.of(path)
    if stored is None:
        if any("best_effort_timestamp" not in f for f in probe["frames"]):
            raise ValueError(f"{path}: missing presentation timestamps")
        pts = np.array([f["best_effort_timestamp"] for f in probe["frames"]], dtype=np.int64)
        base = Fraction(stream["time_base"])
    else:
        pts, base = stored.rows["pts"], stored.layout.tb
    ms = (pts - pts[0]).astype(np.float32) * (
        np.float32(base.numerator * 1000) / np.float32(base.denominator)
    )
    with _pictures(path, size, strip_px) as strips:
        progress = tqdm(strips, total=len(pts), desc=path.name, unit="frame")
        codes = np.fromiter(
            (read_codes(row[None] / np.float32(255), bits=bits)[0] for row in progress), np.int32
        )
    if len(codes) != len(pts):
        raise ValueError(f"{path}: {len(codes)} frames for {len(pts)} timestamps")
    report, positions = timeline(codes, bits, frames)
    if frames and frames > 1:
        first = np.flatnonzero(codes == 0)
        last = np.flatnonzero(codes == frames - 1)
        if first.size and last.size and first[-1] < last[-1]:
            start = int(first[0])
            ending = last[last >= start]
            if ending.size and first[-1] < ending[0] and not np.any(codes[start : ending[0]] < 0):
                stop = int(ending[0]) + 1
                active, inside = timeline(codes[start:stop], bits, frames)
                if active["backward_steps"] == 0 and not active["outside_range"]:
                    report["clip"] = dict(active, start=start, stop=stop)
                    positions = {key: value + start for key, value in inside.items()}
    report.update(path=str(path), stream=stream, span_ms=float(ms[-1]))
    if stored is not None:
        rows = stored.rows
        report["v4l2"] = {
            "max_driver_interval_ns": int(np.diff(rows["t_ns"]).max()) if len(rows) > 1 else None,
            "driver_skips": int(np.maximum(np.diff(rows["sequence"]) - 1, 0).sum()),
            "error_flags": int(np.count_nonzero(rows["flags"] & FLAG_ERROR)),
            "identical_repeats": int(np.count_nonzero(np.diff(stored.index) == 0)),
        }
    if len(ms) > 1:
        gaps = np.diff(ms)
        report.update(min_interval_ms=float(gaps.min()), max_interval_ms=float(gaps.max()))
    return Video(path, size, ms, positions, report)


def _score(output, reference):
    error = output.astype(np.float32) - reference
    ref, out = reference[None], output[None]
    return np.array(
        [
            np.abs(error).mean(),
            np.square(error).mean(),
            np.abs(error).max(),
            ssim(ref, out)[0],
            delta_e(ref, out)[0],
            *error.mean(axis=(0, 1)),
        ],
        dtype=np.float32,
    )


def displacement(output, reference):
    """Estimate a constant (row, column) translation by full luma cross-correlation."""

    def centre(rgb):
        plane = rgb.mean(axis=2, dtype=np.float32)
        if not np.ptp(plane):
            raise ValueError("Registration needs a textured frame")
        return plane - plane.mean()

    peak = correlate(centre(output), centre(reference), method="fft")
    return tuple(
        int(correlation_lags(n, n)[i])
        for i, n in zip(np.unravel_index(peak.argmax(), peak.shape), output.shape[:2])
    )


def overlap(output, reference, offset):
    """Compare only common pixels, never wrap edges."""
    row, col = offset
    h, w = output.shape[:2]
    return (
        output[max(0, row) : h + min(0, row), max(0, col) : w + min(0, col)],
        reference[max(0, -row) : h - max(0, row), max(0, -col) : w - max(0, col)],
    )


def compare(srt, reference, *, strip_px, samples, align_id=None):
    """Align by unambiguous source IDs and score matching full-resolution RGB pictures."""
    ids = sorted(srt.positions.keys() & reference.positions.keys(), key=srt.positions.get)
    report = {"matched": len(ids), "scored": 0}
    if not ids:
        return report
    if srt.size != reference.size:
        raise ValueError("different video sizes, cannot compare native pixels")
    left = [srt.positions[i] for i in ids]
    right = [reference.positions[i] for i in ids]
    if np.any(np.diff(right) <= 0):
        raise ValueError("matched IDs have conflicting order, check the source and --frames")
    offsets = srt.times_ms[left] - reference.times_ms[right]
    report.update(
        first_id=ids[0],
        last_id=ids[-1],
        srt_minus_reference_ms={
            "min": float(offsets.min()),
            "median": float(np.median(offsets)),
            "max": float(offsets.max()),
        },
    )
    if samples is not None and samples < len(ids):
        ids = [ids[i * (len(ids) - 1) // max(1, samples - 1)] for i in range(samples)]

    offset = (0, 0)
    if align_id is not None:

        def calibration(video):
            with _pictures(video.path, video.size, indices={video.positions[align_id]}) as frames:
                (frame,) = tuple(f.copy() for f in frames)
            return frame[:-strip_px]

        if align_id not in srt.positions or align_id not in reference.positions:
            raise ValueError("Registration ID missing")
        offset = displacement(calibration(srt), calibration(reference))
        report["offset_yx"] = offset

    def selected(video):
        return _pictures(video.path, video.size, indices={video.positions[i] for i in ids})

    with selected(srt) as x, selected(reference) as y:
        pairs = tqdm(zip(x, y, strict=True), total=len(ids), desc="native RGB", unit="pair")
        scores = np.stack([_score(*overlap(a[:-strip_px], b[:-strip_px], offset)) for a, b in pairs])
    if len(scores) != len(ids):
        raise ValueError("missing selected frames")
    mae, mse, _, similarity, colour, *bias = scores.mean(axis=0)
    report.update(
        scored=len(ids),
        rgb_mae=float(mae),
        rgb_peak_error=int(scores[:, 2].max()),
        rgb_bias=[float(v) for v in bias],
        psnr_db=float(np.float32(10) * np.log10(np.float32(255**2) / mse)) if mse else None,
        ssim=float(similarity),
        delta_e_2000=float(colour),
        worst_mae_id=ids[int(scores[:, 0].argmax())],
        per_id=[
            {"id": i, "rgb_mae": float(row[0]), "ssim": float(row[3]), "delta_e_2000": float(row[4])}
            for i, row in zip(ids, scores)
        ],
    )
    return report


def main(argv=None):
    """Print the JSON report or save it at --out."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("srt", type=Path)
    parser.add_argument("reference", type=Path, nargs="?", help="USB capture or timecoded source")
    parser.add_argument("--strip-px", type=int, default=8)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--frames", type=int, help="restrict source IDs to [0, N)")
    parser.add_argument("--samples", type=int, help="score up to N uniformly spaced matches")
    parser.add_argument("--align-id", type=int, help="register once on this textured source ID")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.bits <= 30 or args.frames is not None and not 0 < args.frames <= 1 << args.bits:
        parser.error("require 1..30 bits and a positive source length within the code space")
    if args.samples is not None and args.samples <= 0:
        parser.error("--samples must be positive")
    options = {"bits": args.bits, "strip_px": args.strip_px, "frames": args.frames}
    srt = scan(args.srt, **options)
    report = {"srt": srt.report, **options}
    if args.reference:
        ref = scan(args.reference, **options)
        report["reference"] = ref.report
        report["comparison"] = compare(
            srt, ref, strip_px=args.strip_px, samples=args.samples, align_id=args.align_id
        )
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
