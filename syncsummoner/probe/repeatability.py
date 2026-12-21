"""Matched capture checks for measured effect settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from syncsummoner.device.playout import file_digest
from syncsummoner.probe.archive import FrameArchive, stimulus_of
from syncsummoner.progress import track

FLAGS = ("blank", "static", "flashing", "red_flashing")


def by_setpoint(settings: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    """Settings keyed by setpoint."""
    return {int(s["setpoint"]): s for s in settings}


def provenance(directories: list[str], programs: list[str] | None) -> dict[str, dict]:
    """Verify common acquisition conditions and reject reused recording parts before decoding."""
    archives = [FrameArchive(d) for d in directories]
    records = [archive.committed() for archive in archives]
    result = {}
    clips = {}
    for name in track(
        sorted(records[0]) if programs is None else programs, desc="repeat checks", unit="program"
    ):
        seen = set()
        recordings = []
        identity = None
        for archive, committed in zip(archives, records):
            if name not in committed:
                raise ValueError(f"{name}: missing repeat in {archive.directory}")
            meta = committed[name]
            if (
                not meta.get("environment", {}).get("firmware")
                or not meta.get("key_digest")
                or meta.get("key_kind") not in ("content_env", "binary")
            ):
                raise ValueError(f"{name}: repeat check requires a program content key and recorded firmware")
            stimulus = stimulus_of(meta)
            clip = (Path(archive.directory) / stimulus["clip"]).resolve()
            if clip not in clips:
                clips[clip] = file_digest(clip)
            if clips[clip] != stimulus.get("sha256"):
                raise ValueError(f"{name}: missing or incorrect clip digest for {clip}")
            current = {k: meta[k] for k in ("key_digest", "environment", "width", "height", "fps")}
            current.update(program=name, sha256=clips[clip], strip_px=stimulus["strip_px"])
            if identity is not None and current != identity:
                raise ValueError(
                    f"{name}: repeat program, environment or input differs in {archive.directory}"
                )
            identity = current
            files = archive.files(name, meta)
            parts = [file_digest(p) for p in (files[1:] if meta.get("parts") else files)]
            if seen.intersection(parts) or len(set(parts)) != len(parts):
                raise ValueError(f"{name}: repeated recording in {archive.directory}")
            seen.update(parts)
            recordings.append(parts)
        result[name] = {"identity": identity, "recordings": recordings}
    return result


def assess(runs: list[list[dict]]) -> tuple[dict, list[dict]]:
    """Keep the primary measurements and withhold vectors unsafe in any matched exposure."""
    if len(runs) < 2 or not runs[0]:
        raise ValueError("need at least two nonempty runs")
    indexed = [by_setpoint(run) for run in runs]
    primary = indexed[0]
    for run, rows in zip(runs, indexed):
        if len(run) != len(rows) or rows.keys() != primary.keys():
            raise ValueError("missing or duplicate repeat setpoint")
        for k, row in rows.items():
            if row.get("ambiguous"):
                raise ValueError(f"setpoint {k}: ambiguous source frames")
            if row["params"] != primary[k]["params"] or row["window"] != primary[k]["window"]:
                raise ValueError(f"setpoint {k}: different parameters or source window")
    values = np.array([[rows[k]["intensity"] for k in primary] for rows in indexed], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite repeat intensity")
    ranks = rankdata(values, axis=1)
    spans = np.ptp(ranks, axis=0) / max(len(primary) - 1, 1)
    failures = []
    rejected = set()
    for number, rows in enumerate(indexed):
        for k, row in rows.items():
            flags = [flag for flag in FLAGS if row[flag]]
            if flags or not row["safe"]:
                rejected.add(tuple(row["params"]))
                failures.append({"run": number, "setpoint": k, "flags": flags})
    settings = []
    for row, column, span in zip(primary.values(), values.T, spans):
        check = {
            "accepted": tuple(row["params"]) not in rejected,
            "intensity": [float(column.min()), float(column.max())],
            "rank_span": float(span),
        }
        settings.append({**row, "repeatability": check})
    return {
        "runs": len(runs),
        "accepted": sum(s["repeatability"]["accepted"] for s in settings),
        "mean_rank_span": float(spans.mean()),
        "failures": failures,
    }, settings
