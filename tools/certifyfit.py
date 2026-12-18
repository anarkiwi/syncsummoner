"""Fit each certify canary's pictures to its archived ones, plane by plane, to name a failed comparison.

Per plane, fits ``certified = gain * archived + offset`` over every frame both takes settled under one
setpoint, with the difference left after the fit and luma's binned transfer, so offset, range and structural
changes read apart. Usage: ``python -m tools.certifyfit certify/ --archive archive-bw [-o fit.json]``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from syncsummoner.probe import certify as cf
from syncsummoner.probe import certify_compare as cc
from syncsummoner.progress import LOG, track

#: Edges of the archived luma bins the transfer is read over.
BINS = np.arange(0, 257, 16)
#: Every this-many-th pixel of the paired pictures enters the fit.
STRIDE = 7


def paired(archived: cc.Side, certified: cc.Side) -> tuple[np.ndarray, np.ndarray]:
    """Both takes' pictures of every frame they settled under one setpoint, archived first."""
    ka, at_a = cc.keyed(archived.setpoint, archived.shown, archived.frame)
    kc, at_c = cc.keyed(certified.setpoint, certified.shown, certified.frame)
    _, ia, ic = np.intersect1d(ka, kc, assume_unique=True, return_indices=True)
    return archived.pictures(at_a[ia]), certified.pictures(at_c[ic])


def fit_planes(a: np.ndarray, c: np.ndarray, *, stride: int = STRIDE) -> list[dict[str, float]]:
    """Per plane, the least-squares gain, offset taking ``a`` to ``c`` and the difference before and after."""
    out = []
    for plane in range(a.shape[1]):
        x = a[:, plane].astype(np.float64).ravel()[::stride]
        y = c[:, plane].astype(np.float64).ravel()[::stride]
        gain, offset = np.polyfit(x, y, 1) if np.ptp(x) > 0 else (1.0, float((y - x).mean()))
        out.append(
            {
                "gain": round(float(gain), 4),
                "offset": round(float(offset), 3),
                "mad": round(float(np.abs(y - x).mean()), 3),
                "fitted_mad": round(float(np.abs(y - (gain * x + offset)).mean()), 3),
            }
        )
    return out


def transfer(a: np.ndarray, c: np.ndarray, *, stride: int = STRIDE) -> list[list[float]]:
    """Luma's transfer: for each occupied bin of archived luma, its mean and the certified mean over it."""
    x = a[:, 0].astype(np.float64).ravel()[::stride]
    y = c[:, 0].astype(np.float64).ravel()[::stride]
    which = np.digitize(x, BINS) - 1
    rows = []
    for b in range(len(BINS) - 1):
        hit = which == b
        if hit.sum() >= 100:
            rows.append([round(float(x[hit].mean()), 2), round(float(y[hit].mean()), 2)])
    return rows


def fit_canary(
    canary: cf.Candidate, certified: Sequence[Path], features: Callable[[str | Path, bool], Any]
) -> dict:
    """One canary's planes fitted over all its takes."""
    from syncsummoner.probe.fit import load_measurements  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.locked import rows_path  # pylint: disable=import-outside-toplevel

    pairs = []
    for arch, cert in zip(canary.takes, certified):
        if not rows_path(cert).is_file():
            continue
        sides = []
        for take, store in ((arch, False), (cert, True)):
            exchanged, judged = cf.chroma_verdict(take)
            rows = load_measurements(rows_path(take))
            sides.append(
                cc.Side.of_rows(rows, features(take, store).small, exchanged=exchanged, judged=judged)
            )
        pairs.append(paired(sides[0], sides[1]))
    if not sum(len(p[0]) for p in pairs):
        return {"program": canary.program, "archive": canary.archive, "frames": 0}
    a = np.concatenate([p[0] for p in pairs])
    c = np.concatenate([p[1] for p in pairs])
    return {
        "program": canary.program,
        "archive": canary.archive,
        "frames": int(len(a)),
        "planes": dict(zip("YUV", fit_planes(a, c))),
        "luma_transfer": transfer(a, c),
    }


def summary(row: dict) -> str:
    """One line per fitted canary: each plane's gain, offset and difference before and after the fit."""
    planes = "  ".join(
        f"{p} x{v['gain']:.3f}{v['offset']:+.2f} mad {v['mad']:.2f}->{v['fitted_mad']:.2f}"
        for p, v in row["planes"].items()
    )
    return f"{row['program']} ({row['archive']}): {planes}"


def fit_all(certify_dir: Path, roots: Sequence[cf.Root], features: Callable[[str | Path, bool], Any]) -> list:
    """Every canary of the battery under ``certify_dir`` fitted against its archive."""
    from syncsummoner.probe.sweep_cmds import take_path  # pylint: disable=import-outside-toplevel

    battery = json.loads((certify_dir / "battery.json").read_text())
    by_label = {r.label: r for r in roots}
    found = []
    for raw in track(battery["canaries"], desc="fit", unit="canary"):
        if raw["archive"] in by_label:
            raw = {**raw, "takes": [str(by_label[raw["archive"]].takes / Path(t).name) for t in raw["takes"]]}
        canary = cf.Candidate.from_dict(raw)
        certified = [
            take_path(certify_dir / canary.archive, canary.program, k) for k in range(len(canary.takes))
        ]
        found.append(fit_canary(canary, certified, features))
        if found[-1]["frames"]:
            LOG.info("%s", summary(found[-1]))
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Fit a certify directory's canaries and print, or write, the fits."""
    from syncsummoner.compose.render import RenderConfig  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("certify", type=Path, help="the certify directory")
    parser.add_argument("--archive", action="append", default=[], help="an archive directory (repeatable)")
    parser.add_argument("--format", default="1080p30", help="the session format")
    parser.add_argument("--strip-px", type=int, default=8, help="rows of timecode strip along the bottom")
    parser.add_argument("--workers", type=int, default=None, help="decoders at once")
    parser.add_argument("-o", "--out", type=Path, help="write the fits here as well")
    args = parser.parse_args(argv)
    spec = decoded.Spec.of(RenderConfig.for_format(args.format, strip_px=args.strip_px))
    roots = [cf.Root.of(a) for a in args.archive]
    fits = fit_all(
        args.certify, roots, lambda path, _: decoded.features(path, spec, workers=args.workers, store=False)
    )
    text = json.dumps(fits, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
