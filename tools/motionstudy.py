"""Run a paired Stoneburner development study on labelled structured captures."""

import argparse
from contextlib import closing, nullcontext
from functools import partial
import hashlib
import json
from pathlib import Path

import gateburner as gb
import numpy as np
from stoneburner import protected_bundle, protected_coordinates
from stoneburner.contract import decode, encode
from stoneburner.ledger import Ledger

from syncsummoner.compose import motion
from syncsummoner.device import recorder
from syncsummoner.compose.lock import recorded_attribution
from syncsummoner.device.v4l2rec import read_log
from syncsummoner.progress import configure, track


def _run(detector):
    return detector()


def evaluate(luma, first, picked, record, expected, *, dispatch=map):
    """Compare take usability on identical inputs and negative controls."""
    if not isinstance(expected, bool) or record.get("family") != "structured-v1":
        raise ValueError("expected a boolean usable label and structured chart")
    if len(picked) == 0 or len(picked) % record["stimulus"]["shot_frames"]:
        raise ValueError("study requires whole shots")
    valid = np.ones(len(picked), bool)
    scores = {arm: {"correct": {}} for arm in ("stride", "aligned", "phases")}
    selected = luma[picked]
    selected.flags.writeable = False
    still = selected[np.argmax(np.ptp(selected, axis=(1, 2)))]
    for case, frames, label in (
        ("take", luma, expected),
        ("held", np.broadcast_to(still, luma.shape), False),
        ("uniform", np.broadcast_to(np.uint8(128), luma.shape), False),
    ):
        aligned = selected if case == "take" else np.broadcast_to(frames[0], selected.shape)
        detectors = (
            partial(recorder.inspect_luma, frames, start=first),
            partial(recorder.inspect_luma, aligned, every=1),
            partial(motion.structured_picture, aligned, record, valid, ~valid),
        )
        stride, whole, (phased, _) = dispatch(_run, detectors)
        for arm, result in zip(scores.values(), (stride, whole, phased), strict=True):
            arm["correct"][case] = int(result.usable == label)
    return scores


def replay(root, case, dispatch):
    """Reconstruct the original judge's first capture and verify temporal attribution."""
    take = root / case["take"]
    record = case["chart"]
    with (
        np.load(f"{take}.features.npz") as features,
        np.load(f"{take}.lock.npz") as lock,
        np.load(f"{take}.temporal.npz") as temporal,
    ):
        found = recorded_attribution(take, lock, features["codes"], read_log(take), bits=case.get("bits", 16))
        if not (
            json.loads(str(features["meta"]))["key"] == str(temporal["take_key"]) == case["take_key"]
            and np.shape(temporal["valid"]) == np.shape(temporal["breaks"]) == found.picked.shape
            and found.complete
            and not found.faults
            and not found.strays
            and np.array_equal(found.picked, temporal["capture"])
            and np.all(temporal["valid"])
            and not np.any(temporal["breaks"])
        ):
            raise ValueError(f"{take}: need continuous, fully attributed frames")
        return evaluate(
            features["luma"], found.first_capture, found.picked, record, case["usable"], dispatch=dispatch
        )


def inventory(root, case):
    """Pin the recording and stimulus before comparing the classifiers."""
    with np.load(root / (case["take"] + ".temporal.npz")) as temporal:
        return {
            **case,
            "take_key": str(temporal["take_key"]),
            "source_key": str(temporal["source_key"]),
            "chart": decode((root / case["stimulus"]).read_bytes()),
        }


def study(manifest: Path, output: Path, *, workers: int = 1):
    """Register the labelled inventory and import both protected comparisons."""
    if workers < 1:
        raise ValueError("workers must be positive")
    cases = {unit: inventory(manifest.parent, case) for unit, case in decode(manifest.read_bytes()).items()}
    metrics = {"correct": "max"}
    if len({c["take_key"] for c in cases.values()}) != len(cases):
        raise ValueError("duplicate recording")
    plan = {
        "project": "syncsummoner-motion",
        "scope": "development",
        "budget": 2,
        "protocol": {"evaluator": "structured-motion/1", "stoneburner_protected_v1": metrics},
        "units": sorted(cases),
        "coordinates": protected_coordinates(metrics),
        "gates": [],
        "cases": cases,
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(motion.__file__), Path(recorder.__file__))
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    path = output / "plan.json"
    path.write_bytes(encode(plan))
    ledger = Ledger(output / "study.sqlite")
    with closing(ledger.db):
        key = ledger.register(path, "stride")
        with gb.ThreadPoolExecutor(min(workers, 3)) if workers > 1 else nullcontext() as pool:
            dispatch = pool.map if pool else map
            results = {
                name: replay(manifest.parent, cases[name], dispatch)
                for name in track(plan["units"], desc="motion")
            }
        before = {name: result["stride"] for name, result in results.items()}
        for arm in ("aligned", "phases"):
            after = {name: result[arm] for name, result in results.items()}
            protected_bundle(output / arm, plan, "stride", arm, before, after, [], case_witnesses=True)
            ledger.ingest(output / arm)
        return ledger.show(key)


def main():
    """Write a new study and print Stoneburner's development verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--workers", type=int, default=1, help="concurrent detectors per recording (up to three)"
    )
    args = parser.parse_args()
    configure()
    print(json.dumps(study(args.manifest, args.output, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
