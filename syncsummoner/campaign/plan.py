"""A sweep plan and the files each archiving step leaves beside it."""

from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime
from pathlib import Path

from syncsummoner import naming
from syncsummoner.campaign.config import now


class Plan:
    """A sweep plan's takes and where each archiving step leaves its files."""

    def __init__(self, path: Path, fps: float):
        said = json.loads(path.read_text(encoding="utf-8"))
        self.path, self.program, self.source = path, said["program"], said["source"]
        self.slug = naming.plan_slug(path)
        self.root = path.parent.parent
        self.fps = fps
        self.frames = [int(c["frames"]) for c in said["chunks"]]
        self.rig_s = float(said["regions"]["rig_s"])
        self.overhead_s = max(self.rig_s - sum(self.frames) / fps, 0.0)

    def take(self, k: int) -> Path:
        """Take ``k``'s video."""
        return naming.take_path(self.path.parent, self.slug, k)

    def attempts(self, k: int) -> dict:
        """Take ``k``'s capture records by attempt."""
        meta = naming.meta_path(self.take(k))
        try:
            return json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def last(self, k: int) -> int:
        """The highest attempt recorded for take ``k``."""
        return naming.last_attempt(self.attempts(k))

    def fault(self, k: int, attempt: int, missing: str) -> str:
        """Why take ``k``'s ``attempt`` faulted, ``missing`` when it recorded no fault."""
        return str(self.attempts(k).get(naming.attempt_key(attempt), {}).get("fault", missing))

    def uncaptured(self) -> list[int]:
        """The takes not on disk with an attempt that did not fault."""
        return [
            k
            for k in range(len(self.frames))
            if not self.take(k).is_file() or all("fault" in a for a in self.attempts(k).values())
        ]

    def seconds(self, ks: list[int]) -> float:
        """Rig seconds to capture ``ks``: one session for every take, else a session each."""
        sessions = 1 if len(ks) == len(self.frames) else len(ks)
        return sum(self.frames[k] / self.fps for k in ks) + self.overhead_s * sessions

    @property
    def hold(self) -> Path:
        """The program's measured hold."""
        return naming.hold_path(self.root / "holds", self.slug)

    @property
    def committed(self) -> Path:
        """The program's committed archive record."""
        return self.root / "archive" / f"{self.slug}.json"

    @property
    def profile(self) -> Path:
        """The program's fitted profile."""
        return naming.profile_path(self.root / "profiles-each", self.slug)

    @property
    def done(self) -> Path:
        """The marker the last step leaves."""
        return naming.done_path(self.root, self.slug)

    def settled_by_hold(self, k: int) -> bool:
        """Take ``k`` was judged with the program's measured hold."""
        try:
            said = json.loads(naming.evidence_path(self.take(k)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return said.get("settle", {}).get("source") == str(self.hold)

    def next_step(self) -> str:
        """The first step whose file is missing, ``done`` once the marker is down."""
        ks = range(len(self.frames))
        steps = (
            ("done", lambda: not self.done.exists()),
            ("capture", lambda: not self.uncaptured()),
            ("collect", lambda: all(naming.rows_path(self.take(k)).is_file() for k in ks)),
            ("hold", self.hold.is_file),
            ("collect-hold", lambda: all(self.settled_by_hold(k) for k in ks)),
            ("commit", self.committed.is_file),
            ("refit", self.profile.is_file),
        )
        return next((step for step, passed in steps if not passed()), "mark")


class PlanIndex:
    """Each archive's sweep plans by program, read from takes/ and rescanned on demand."""

    def __init__(self, fps: float):
        self.fps = fps
        self._seen: dict[Path, dict[str, Path]] = {}
        self._files: dict[Path, set[str]] = {}
        self._lock = threading.Lock()

    def find(self, archive: Path, program: str, rescan: bool = False) -> Plan | None:
        """The plan for ``program`` in ``archive``, if one has been written."""
        with self._lock:
            if archive not in self._seen or rescan:
                self._scan(archive)
            path = self._seen[archive].get(program)
        return Plan(path, self.fps) if path else None

    def _scan(self, archive: Path) -> None:
        seen = self._seen.setdefault(archive, {})
        files = self._files.setdefault(archive, set())
        takes = archive / "takes"
        for path in sorted(takes.glob("sweep-*.json")) if takes.is_dir() else []:
            if path.name in files:
                continue
            try:
                seen[json.loads(path.read_text(encoding="utf-8"))["program"]] = path
                files.add(path.name)
            except (OSError, ValueError, KeyError):
                continue


def shelve(plan: Plan, k: int, attempt: int) -> None:
    """Move a take's files to a dated failed directory, its meta copied so its attempts accumulate."""
    where = plan.root / f"failed-{datetime.now():%Y%m%d}" / f"{plan.slug}-{k:02d}-{attempt}"
    where.mkdir(parents=True, exist_ok=True)
    take = plan.take(k)
    for path in sorted(take.parent.glob(take.name + "*")):
        (shutil.copy2 if path.name.endswith(".meta.json") else shutil.move)(str(path), str(where / path.name))
    (where / "README").write_text(
        f"{plan.program} take {k} attempt {attempt}: {plan.fault(k, attempt, 'not judged ok')}\n"
    )


def file_fault(root: Path, program: str, k: int, why: str) -> None:
    """Append a fault to the archive's faults log."""
    with naming.faults_path(root).open("a", encoding="utf-8") as handle:
        handle.write(naming.fault_line(now(), program, k, why))
