"""Dry-run ``probe certify compare`` on archived takes standing in for certify takes, optionally faulted.

Links every canary's archived takes into a certify directory and rewrites each one's decoded features with a
simulated firmware fault, so the criterion can be checked on real archives without the rig. Usage:
``python -m tools.certifydrill battery.json drill/ --fault range``, then ``probe certify compare drill/``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np

#: Studio swing of luma and chroma as 8-bit spans.
LUMA_SPAN, CHROMA_SPAN = 219.0, 224.0


def limited(small: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
    """Full-range planar YUV squeezed to studio swing, as a transmitter quantization range change would."""
    out = np.asarray(small, dtype=np.float32).copy()
    out[:, 0] = 16.0 + out[:, 0] * LUMA_SPAN / 255.0
    out[:, 1:] = 128.0 + (out[:, 1:] - 128.0) * CHROMA_SPAN / 255.0
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def exchanged(small: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
    """The chroma pair exchanged on every frame."""
    return np.asarray(small)[:, [0, 2, 1]]


def offset(levels: int) -> Callable[[np.ndarray, np.random.Generator], np.ndarray]:
    """Luma lifted by ``levels`` everywhere."""

    def lift(small: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
        out = np.asarray(small, dtype=np.int16).copy()
        out[:, 0] += levels
        return np.clip(out, 0, 255).astype(np.uint8)

    return lift


def noise(share: float) -> Callable[[np.ndarray, np.random.Generator], np.ndarray]:
    """Chain noise as the archive measured it: on every other frame, ``share`` of samples one level off."""

    def jitter(small: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.asarray(small, dtype=np.int16).copy()
        hit = (rng.random(out.shape) < share) & (np.arange(len(out)) % 2 == 0)[:, None, None, None]
        out[hit] += rng.choice(np.array([-1, 1], dtype=np.int16), size=int(hit.sum()))
        return np.clip(out, 0, 255).astype(np.uint8)

    return jitter


def fault(name: str) -> Callable[[np.ndarray, np.random.Generator], np.ndarray]:
    """A fault by name: ``range``, ``chroma``, ``offset:N`` or ``noise:SHARE``."""
    kind, _, arg = name.partition(":")
    found = {
        "range": lambda: limited,
        "chroma": lambda: exchanged,
        "offset": lambda: offset(int(arg or 1)),
        "noise": lambda: noise(float(arg or 0.12)),
    }
    if kind not in found:
        raise ValueError(f"no fault {name!r}; known: range, chroma, offset:N, noise:SHARE")
    return found[kind]()


def rewrite(features: Path, into: Path, change: Callable, rng: np.random.Generator) -> None:
    """``features`` written to ``into`` with its pictures changed, its cache key kept."""
    with np.load(features, allow_pickle=False) as got:
        arrays = {k: got[k] for k in got.files}
    arrays["small"] = change(arrays["small"], rng)
    with open(into, "wb") as handle:
        np.savez(handle, **arrays)


def drill(
    battery: Path, out: Path, *, change: Callable | None, programs: tuple[str, ...] = (), seed: int = 0
) -> int:
    """Stand each canary's archived takes in for certify takes under ``out``; the takes written."""
    doc = json.loads(battery.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    count = 0
    for canary in doc["canaries"]:
        if programs and canary["program"] not in programs:
            continue
        directory = out / canary["archive"]
        directory.mkdir(parents=True, exist_ok=True)
        plan = Path(canary["plan"])
        (directory / plan.name).unlink(missing_ok=True)
        os.symlink(plan, directory / plan.name)
        for take in map(Path, canary["takes"]):
            for side in take.parent.glob(take.name + "*"):
                target = directory / side.name
                target.unlink(missing_ok=True)
                if change is not None and side.name.endswith(".features.npz"):
                    rewrite(side, target, change, rng)
                else:
                    os.symlink(side, target)
            count += 1
    (out / "battery.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    stand_in = {"firmware": "drill", "format": "1080p30", "settings": []}
    (out / "environment.json").write_text(
        json.dumps({"before": stand_in, "after": stand_in, "stable": True}), encoding="utf-8"
    )
    return count


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("battery")
    parser.add_argument("out", help="the certify directory to write")
    parser.add_argument(
        "--fault", help="range, chroma, offset:N or noise:SHARE; none links the takes unchanged"
    )
    parser.add_argument("--program", action="append", default=[], help="only this canary (repeatable)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    count = drill(
        Path(args.battery),
        out,
        change=fault(args.fault) if args.fault else None,
        programs=tuple(args.program),
        seed=args.seed,
    )
    print(f"{out}: {count} takes standing in")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
