"""What an upgrade leaves to archive: the programs on the new release whose content key has no archive.

``upgrade plan`` keys every program of the new sources on its content and a certified class, and lists
those no archive directory holds (nor marks dark) under that key, as the ``name<TAB>program id`` list
``plan.sh`` reads. A program whose ``supported_timings`` exclude the session format is not archivable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from syncsummoner.probe.archive import FrameArchive
from syncsummoner.probe.environment import Registry
from syncsummoner.probe.keying import library_of
from syncsummoner.probe.store import ProgramKey, atomic_write
from syncsummoner.program.content import ContentError, resolve, supports
from syncsummoner.program.library import Library
from syncsummoner.progress import LOG, track

__all__ = ["add_parser", "plan", "program_list"]

ARCHIVED, DARK, TO_ARCHIVE, NOT_ARCHIVABLE, UNRESOLVED = (
    "archived",
    "dark",
    "to archive",
    "not archivable",
    "unresolved",
)


def plan(
    library: Library, archives: Sequence[FrameArchive], *, class_id: str, fmt: str
) -> list[dict[str, Any]]:
    """Per program on ``library``, whether an archive in ``class_id`` holds its content at ``fmt``."""
    rows = []
    for name in track(sorted({p.name for p in library.every}), desc="keying", unit="program"):
        if not any(supports(p.package.config, fmt) for p in library.every if p.name == name):
            rows.append(
                {"program": name, "status": NOT_ARCHIVABLE, "reason": f"supported_timings exclude {fmt}"}
            )
            continue
        try:
            found = resolve(library, name, timing=fmt)
        except ContentError as err:
            rows.append({"program": name, "status": UNRESOLVED, "reason": str(err)})
            continue
        cfg = found.program.package.config
        key = ProgramKey.content_env(name, found.digest, class_id)
        if any(a.has(name, key) for a in archives):
            status = ARCHIVED
        elif any(a.dark(name, key) for a in archives):
            status = DARK
        else:
            status = TO_ARCHIVE
        rows.append(
            {
                "program": name,
                "status": status,
                "program_id": cfg.program_id,
                "version": cfg.version_text,
                "content": found.digest,
            }
        )
    return rows


def program_list(rows: Sequence[dict[str, Any]]) -> str:
    """The programs left to archive as ``plan.sh`` reads them: ``name<TAB>program id`` per line."""
    return "".join(f"{r['program']}\t{r['program_id']}\n" for r in rows if r["status"] == TO_ARCHIVE)


def _plan_cmd(args: argparse.Namespace) -> int:
    registry = Registry.load(args.registry)
    if args.class_id not in registry.classes:
        raise KeyError(f"no class {args.class_id!r} in {registry.path}; it has {sorted(registry.classes)}")
    rows = plan(
        library_of(args.sources),
        [FrameArchive(d) for d in args.archive],
        class_id=args.class_id,
        fmt=args.format,
    )
    if args.json:
        sys.stdout.write(json.dumps(rows, indent=1) + "\n")
    else:
        for r in rows:
            sys.stdout.write(
                f"{r['status']}\t{r['program']}\t{r.get('content', '')}\t{r.get('reason', '')}\n"
            )
    if args.out:
        text = program_list(rows)
        atomic_write(Path(args.out), lambda tmp: tmp.write_text(text, encoding="utf-8"))
    tally: dict[str, int] = {}
    for r in rows:
        tally[r["status"]] = tally.get(r["status"], 0) + 1
    LOG.info("class %s at %s: %s", args.class_id, args.format, json.dumps(tally))
    return 0


def add_parser(sub: Any) -> None:
    """The ``upgrade`` command and its ``plan`` subcommand."""
    upgrade = sub.add_parser("upgrade", help="what a firmware or library upgrade leaves to archive")
    upgrade_sub = upgrade.add_subparsers(dest="upgrade_cmd", required=True)
    node = upgrade_sub.add_parser("plan", help="programs on the new release whose content has no archive")
    node.add_argument("--archive", action="append", required=True, help="archive directory (repeatable)")
    node.add_argument(
        "--sources",
        required=True,
        help="comma-separated release files of the new release: .uf2, .zip, card dir",
    )
    node.add_argument("--registry", help="environment registry (default: $SYNCSUMMONER_ENVIRONMENTS)")
    node.add_argument("--class", dest="class_id", required=True, help="the environment class, e.g. E1")
    node.add_argument("--format", default="1080p30", help="the session format")
    node.add_argument("--out", help="write the programs to archive here, as plan.sh's name<TAB>id list")
    node.add_argument("--json", action="store_true")
    node.set_defaults(func=_plan_cmd)
