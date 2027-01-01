"""Audit one SRT recording or compare it against USB capture or the timecoded source.

python -m tools.atemcompare srt.mkv [reference.mkv] [--frames N] [--samples K] [--out report.json]

Offsets measure elapsed file PTS (SRT minus reference) at the first capture of each
shared strip ID. They include recording start skew and cannot measure absolute latency.
Only adjacent readable strips establish repeats and gaps. IDs in disjoint runs are
ambiguous. Pixel measurements exclude the strip and give each matched ID equal weight.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pyvidaesthetics import delta_e, ssim
from pyvidcapturectl import Synchronizer
from pyvidcapturectl.timeline import pictures, scan
from scipy.signal import correlate, correlation_lags
from tqdm import tqdm

from syncsummoner.probe.patterns import read_codes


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
    alignment = Synchronizer.align_videos(reference, srt)
    ids = alignment.ids
    report = {"matched": len(ids), "scored": 0}
    if not ids:
        return report
    if srt.size != reference.size:
        raise ValueError("different video sizes, cannot compare native pixels")
    left = alignment.recording_indices
    right = alignment.reference_indices
    offsets = srt.times_ms[left] - reference.times_ms[right]
    report.update(
        drift_ppm=alignment.drift_ppm,
        clocks=alignment.clocks,
        reference_coverage=alignment.confidence,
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
            with pictures(video.path, video.size, indices={video.positions[align_id]}) as frames:
                (frame,) = tuple(f.copy() for f in frames)
            return frame[:-strip_px]

        if align_id not in srt.positions or align_id not in reference.positions:
            raise ValueError("Registration ID missing")
        offset = displacement(calibration(srt), calibration(reference))
        report["offset_yx"] = offset

    def selected(video):
        return pictures(video.path, video.size, indices={video.positions[i] for i in ids})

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
    srt = scan(args.srt, read_codes=read_codes, **options)
    report = {"srt": srt.report, **options}
    if args.reference:
        ref = scan(args.reference, read_codes=read_codes, **options)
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
