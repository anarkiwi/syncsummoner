"""Offline doctor for failed and successful takes, including incomplete sweeps."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from syncsummoner import naming
from syncsummoner.compose import frameline, lock
from syncsummoner.device.playout import flip_summary
from syncsummoner.device.v4l2rec import FLAG_ERROR, read_log
from syncsummoner.probe import decoded, footage
from syncsummoner.progress import track


def capture_health(found, log: np.ndarray) -> dict:
    """Separate missing driver sequences, signal loss and unresolved clock candidates in the clip."""
    picked = found.picked
    have = picked[picked >= 0]
    if not have.size:
        raise ValueError("no clip frames attributed")
    first, last = int(have[0]), int(have[-1])
    inside = log[first : last + 1]
    lost = lock.lost_frames(picked, log)
    runs = [[int(a), int(b)] for a, b in footage.runs(lost)]
    sequence = np.diff(inside["sequence"])
    ambiguous = int(np.count_nonzero(found.ambiguity[have])) if found.ambiguity is not None else 0
    return {
        "frames": int(picked.size),
        "missing": int(picked.size - have.size),
        "ambiguous": ambiguous,
        "driver_drops": int(np.maximum(sequence - 1, 0).sum()),
        "driver_resets": int(np.count_nonzero(sequence <= 0)),
        "driver_errors": int(np.count_nonzero(inside["flags"] & FLAG_ERROR)),
        "signal_loss_frames": int(lost.sum()),
        "loss_spans": runs,
        "clock_faults": int(found.faults + found.strays),
    }


def _inspect(take, config, result):
    meta = naming.read_record(naming.meta_path(take))
    attempt = naming.last_attempt(meta)
    latest = meta.get(naming.attempt_key(attempt), {})
    before = latest.get("before", {})
    info = latest.get("program_info") or {}
    identity = dict(latest.get("identity", {}))
    identity.update(
        firmware=before.get("firmware"), program_id=info.get("id"), device_version=info.get("version")
    )
    result.update(program=latest.get("program"), attempt=attempt, identity=identity)
    issues = result["issues"]
    if latest.get("fault"):
        issues.append(latest["fault"])
        return
    if before.get("cc_map_ok") is False:
        issues.append("MIDI CC map failed before capture")
    log = read_log(take)
    if len(log) < 2:
        raise ValueError("incomplete capture log")
    with np.load(lock.lock_path(take)) as record:
        if "identity" in record.files:
            identity = json.loads(str(record["identity"]))
            result.update(program=identity.pop("program"), identity=identity)
        session = "session" in record.files
        codes = (
            np.empty(0, np.int64)
            if session
            else decoded.features(take, decoded.Spec.of(config), store=False).codes
        )
        flips = flip_summary(record["flips"], int(record["hold"]))
        result["playout"] = flips
        if flips["missed"] or flips["out_of_cadence"]:
            issues.append("playout cadence")
        found = lock.recorded_attribution(take, record, codes, log, bits=config.bits)
    health = capture_health(found, log)
    result["capture"] = health
    issues.extend(k for k, v in health.items() if v and k not in ("frames", "loss_spans"))
    if health["signal_loss_frames"]:
        result["next"] = "Compare Passthru on the same clip and repeat this program with unchanged settings."
    elif health["ambiguous"]:
        result["next"] = "Inspect clock candidates and the unprocessed lead-in and lead-out."


def diagnose_takes(takes, config) -> dict:
    """Keep each recording's evidence even when another recording or its metadata is unusable."""
    results = []
    for take in track(takes, desc="diagnosing", unit="take"):
        item = {"take": str(Path(take)), "issues": []}
        try:
            _inspect(take, config, item)
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            BadZipFile,
            lock.LockError,
            frameline.LineError,
        ) as err:
            item["issues"].append(f"{type(err).__name__}: {err}")
        item["ok"] = not item["issues"]
        results.append(item)
    return {"ok": all(item["ok"] for item in results), "takes": results}


def changes(before: dict, after: dict) -> dict:
    """Compare matching identities and check results, retaining missing observations."""

    def fields(report):
        items = {row["check"]: (row["ok"], row["detail"]) for row in report.get("findings", [])}
        for row in report.get("takes", []):
            name = row.get("program") or row["take"]
            if name in items:
                raise ValueError(f"multiple takes for {name}, compare one per program")
            items[name] = {"identity": row.get("identity"), "issues": row["issues"]}
        return items

    old, new = fields(before), fields(after)
    return {
        key: {"before": old.get(key), "after": new.get(key)}
        for key in sorted(old.keys() | new.keys())
        if old.get(key) != new.get(key)
    }
