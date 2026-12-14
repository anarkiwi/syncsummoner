"""Install a fetched card mirror onto the device by content, and verify the device against it.

What to upload is decided by bytes against the offline card copy, never by size, so a changed program
of an unchanged size is still sent; ``manifest.json`` always goes, last. Pruning removes card programs the
mirror lacks. Verification is read-only: firmware version, program list and every file's size.
"""

from __future__ import annotations

import contextlib
import filecmp
import json
import os
import posixpath
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pyvmancer.errors import ShellError, TransportError, VmancerError
from pyvmancer.shell import DEFAULT_AUTHOR

from syncsummoner.program.library import DEFAULTS, ENV, Library
from syncsummoner.progress import LOG, transfer

__all__ = ["CARD_ROOT", "InstallError", "Plan", "apply", "card_files", "default_card", "plan", "verify"]

CARD_ROOT = "sd:/programs"
MANIFEST = "manifest.json"
RELEASE_JSON = "release.json"


class InstallError(RuntimeError):
    """An upload the card did not take, or a link that would not come back."""


def default_card(root: Path | None = None) -> Path:
    """The offline card copy: ``$SYNCSUMMONER_CARD``, else ``captures/card/programs``."""
    return Path(os.environ.get(ENV["card"]) or (Path.cwd() if root is None else root) / DEFAULTS["card"])


def mirror_files(mirror: Path) -> dict[str, Path]:
    """Every file of a card mirror by its path under ``programs/``."""
    return {p.relative_to(mirror).as_posix(): p for p in sorted(mirror.rglob("*")) if p.is_file()}


def card_files(shell: Any) -> dict[str, int]:
    """Every file under the card's ``programs/`` one directory deep, with its size."""
    found = {}
    for entry in shell.listdir(CARD_ROOT):
        name = entry.get("name")
        if entry.get("type") == "file":
            found[name] = int(entry.get("size", -1))
            continue
        try:
            listing = shell.listdir(f"{CARD_ROOT}/{name}")
        except VmancerError:
            continue
        for item in listing:
            if item.get("type") == "file":
                found[f"{name}/{item.get('name')}"] = int(item.get("size", -1))
    return found


@dataclass
class Plan:
    """What an install sends, keeps and removes, by path under ``programs/``."""

    upload: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    prune: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)

    @property
    def bytes(self) -> int:
        """Bytes the uploads carry."""
        return sum(self.sizes[rel] for rel in self.upload)

    def summary(self) -> dict[str, Any]:
        """Counts, bytes, and each path with why it is uploaded."""
        return {
            "upload": len(self.upload),
            "unchanged": len(self.unchanged),
            "prune": len(self.prune),
            "bytes": self.bytes,
            "uploads": {rel: self.reasons[rel] for rel in self.upload},
            "prunes": self.prune,
        }


def plan(mirror: Path, old_card: Path, *, prune: bool = False, card: dict[str, int] | None = None) -> Plan:
    """Uploads where the mirror's bytes differ from ``old_card`` (or ``card`` sizes disagree), and prunes.

    Prunes are the ``.vmprog`` files ``card`` (the device's listing) holds and the mirror lacks, or
    without a listing those of ``old_card``.
    """
    files = mirror_files(mirror)
    out = Plan(sizes={rel: path.stat().st_size for rel, path in files.items()})
    for rel, path in files.items():
        old = old_card / rel
        if rel == MANIFEST:
            reason = "manifest"
        elif not old.is_file():
            reason = "new"
        elif not filecmp.cmp(path, old, shallow=False):
            reason = "changed"
        elif card is not None and card.get(rel) != out.sizes[rel]:
            reason = "card differs"
        else:
            out.unchanged.append(rel)
            continue
        out.reasons[rel] = reason
        out.upload.append(rel)
    out.upload.sort(key=lambda rel: (rel == MANIFEST, rel))
    if prune:
        held = (
            card
            if card is not None
            else {p.relative_to(old_card).as_posix(): 0 for p in old_card.glob("*/*.vmprog")}
        )
        out.prune = sorted(rel for rel in held if rel.endswith(".vmprog") and rel not in files)
    return out


def reopener(
    serial: str | None = None,
    *,
    settle: float = 3.0,
    attempts: int = 10,
    interval: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    open_shell: Callable[..., Any] | None = None,
    **client: Any,
) -> Callable[[], Any]:
    """A callable that waits for the device to come back on USB and opens a fresh shell."""

    def reopen() -> Any:
        if open_shell is None:
            from pyvmancer.device import open_shell as opened  # pylint: disable=import-outside-toplevel
        else:
            opened = open_shell
        sleep(settle)
        last: Exception | None = None
        for _ in range(attempts):
            try:
                return opened(serial_number=serial, **client)
            except VmancerError as err:
                last = err
                sleep(interval)
        raise InstallError(f"device did not come back after the link dropped: {last}")

    return reopen


class _Card:
    """A shell that, on a dropped link, reopens and retries the operation that was in flight.

    A write the device refuses part way (``ShellError``) is sent again after ``pause`` seconds: the card
    refuses one now and then in a long run of puts and takes the same file again at once.
    """

    def __init__(
        self,
        shell: Any,
        reopen: Callable[[], Any] | None,
        attempts: int,
        *,
        pause: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.shell, self.reopen, self.attempts, self.drops = shell, reopen, attempts, 0
        self.pause, self.sleep, self.refused = pause, sleep, 0

    def run(self, what: str, operation: Callable[[Any], Any], *, resend: bool = False) -> Any:
        """``operation(shell)``, retried on a fresh shell after each dropped link, and resent when refused."""
        refused = 0
        while True:
            try:
                return operation(self.shell)
            except ShellError as err:
                if not resend or refused + 1 >= self.attempts:
                    raise InstallError(
                        f"{what}: the device refused the write ({err}); re-run to resume"
                    ) from err
                refused += 1
                self.refused += 1
                LOG.warning("%s: the device refused the write (%s); sending it again", what, err)
                self.sleep(self.pause)
            except TransportError as err:
                self.drops += 1
                if self.reopen is None or self.drops >= self.attempts:
                    raise InstallError(f"{what}: link lost ({err}); re-run to resume") from err
                LOG.warning("link dropped on %s; reconnecting and resuming", what)
                with contextlib.suppress(Exception):
                    self.shell.close()
                self.shell = self.reopen()


def _put(path: str, payload: bytes) -> Callable[[Any], None]:
    def put(shell: Any) -> None:
        shell.put_file(path, payload)
        landed = int(shell.stat(path).get("size", -1))
        if landed != len(payload):
            raise InstallError(f"{path}: card holds {landed} of {len(payload)} bytes")

    return put


def _mkdir(path: str) -> Callable[[Any], None]:
    def make(shell: Any) -> None:
        try:
            shell.mkdir(path)
        except TransportError:
            raise
        except VmancerError:
            pass

    return make


def apply(
    shell: Any,
    mirror: Path,
    steps: Plan,
    *,
    held: dict[str, int],
    reopen: Callable[[], Any] | None = None,
    attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Upload the plan's files (``manifest.json`` last, after any prune), each checked by ``fs stat``.

    ``held`` is the card's listing before the install, so only missing author directories are made and
    directories a prune empties are removed.
    """
    card = _Card(shell, reopen, attempts, sleep=sleep)
    dirs = {posixpath.dirname(rel) for rel in steps.upload} - {""}
    present = {posixpath.dirname(rel) for rel in held} - {""}
    for directory in sorted(dirs - present):
        card.run(f"mkdir {directory}", _mkdir(f"{CARD_ROOT}/{directory}"))
    files = [rel for rel in steps.upload if rel != MANIFEST]
    done = 0
    with transfer(steps.bytes, desc="upload") as progress:
        for rel in files:
            card.run(rel, _put(f"{CARD_ROOT}/{rel}", (mirror / rel).read_bytes()), resend=True)
            done += steps.sizes[rel]
            progress(done)
            LOG.debug("uploaded %s (%d bytes)", rel, steps.sizes[rel])
        for rel in steps.prune:
            card.run(f"rm {rel}", lambda s, rel=rel: s.remove(f"{CARD_ROOT}/{rel}"))
            LOG.info("pruned %s", rel)
        kept = set(held) - set(steps.prune) | set(steps.upload)
        for directory in sorted({posixpath.dirname(rel) for rel in steps.prune}):
            if not any(rel.startswith(f"{directory}/") for rel in kept):
                card.run(f"rmdir {directory}", lambda s, d=directory: s.remove(f"{CARD_ROOT}/{d}"))
        if MANIFEST in steps.upload:
            card.run(MANIFEST, _put(f"{CARD_ROOT}/{MANIFEST}", (mirror / MANIFEST).read_bytes()), resend=True)
            progress(done + steps.sizes[MANIFEST])
    if card.shell is not shell:
        with contextlib.suppress(Exception):
            card.shell.close()
    return {
        "uploaded": steps.upload,
        "pruned": steps.prune,
        "bytes": steps.bytes,
        "link_drops": card.drops,
        "refused_writes": card.refused,
    }


def device_name(row: dict[str, Any]) -> str:
    """The name the device lists a manifest row under: bare for the default author, else ``author/Name``."""
    folder = row["file"].split("/")[0]
    return row["program_name"] if folder == DEFAULT_AUTHOR else f"{folder}/{row['program_name']}"


def verify(shell: Any, into: Path) -> dict[str, Any]:
    """The device against a fetched release: its firmware version, program list and file sizes."""
    release = json.loads((into / RELEASE_JSON).read_text())
    mirror = into / "card" / "programs"
    rows = json.loads((mirror / MANIFEST).read_text())["programs"]
    expected = {device_name(row) for row in rows}
    image = into / "firmware" / release["firmware"]["asset"]
    builtins = {p.name for p in Library.of([image]).every if not p.folder}
    listed = set(shell.programs())
    version = str(shell.version()).strip()
    held = card_files(shell)
    files = {rel: path.stat().st_size for rel, path in mirror_files(mirror).items()}
    report = {
        "firmware": {"expected": release["firmware"]["version"], "device": version},
        "programs": {
            "missing": sorted(expected - listed),
            "unexpected": sorted(listed - expected - builtins),
        },
        "files": {
            "missing": sorted(rel for rel in files if rel not in held),
            "size_mismatch": {
                rel: {"card": held[rel], "mirror": size}
                for rel, size in sorted(files.items())
                if rel in held and held[rel] != size
            },
        },
    }
    report["ok"] = (
        version == release["firmware"]["version"]
        and not any(report["programs"].values())
        and not any(report["files"].values())
    )
    return report
