"""Matched capture checks for measured effect settings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from syncsummoner.device.playout import file_digest
from syncsummoner.probe.archive import FrameArchive, stimulus_of
from syncsummoner.probe.store import ProgramKey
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


def required_by_audit(path: Path, profiles: dict) -> set[str]:
    """Select repeat checks by program name. The audit is a screening heuristic."""

    def unique(items):
        if len(fields := dict(items)) != len(items):
            raise ValueError("duplicate --repeat-audit field")
        return fields

    audit = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    rows = audit.get("programs") if isinstance(audit, dict) else None
    if not isinstance(rows, list) or audit.get("config") != "hd_hdmi":
        raise ValueError("--repeat-audit requires an hd_hdmi program history report")
    statuses = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("program"), str) or not row["program"].strip():
            raise ValueError("invalid --repeat-audit program")
        name, status = row["program"], row.get("status")
        if name in statuses or status not in ("recursive", "buffered", "none", "unknown"):
            raise ValueError(f"invalid or duplicate --repeat-audit status for {name}")
        bitstream = row.get("bitstream")
        missing = status == "unknown" and bitstream is None
        if not missing and not (isinstance(bitstream, str) and bitstream.strip()):
            raise ValueError(f"invalid --repeat-audit bitstream for {name}")
        if name in profiles and status != "unknown":
            profile = profiles[name]
            digest = row.get("content")
            if not profile.archive_class or not isinstance(digest, str) or not digest:
                status = "unknown"
            elif ProgramKey.content_env(name, digest, profile.archive_class).digest != profile.archive_key:
                raise ValueError(f"--repeat-audit content differs from profile for {name}")
        statuses[name] = status
    return {name for name in profiles if statuses.get(name) not in ("none", "buffered")}
