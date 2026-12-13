"""The ``upgrade`` commands: fetch a release set, install and verify it, and what it leaves to archive.

``upgrade plan`` keys every program of the new sources on its content and a certified class, and lists
those no archive directory holds (nor marks dark) under that key, as the ``name<TAB>program id`` list
``plan.sh`` reads. A program whose ``supported_timings`` exclude the session format is not archivable.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from syncsummoner.device import cardsync, release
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


def _fetch_cmd(args: argparse.Namespace) -> int:
    record = release.fetch(
        args.into,
        firmware=args.firmware,
        programs=args.programs,
        community=args.community,
        prereleases=args.prereleases,
    )
    sys.stdout.write(json.dumps(record, indent=1) + "\n")
    LOG.info("sources for program diff and upgrade plan: %s", record["sources"])
    return 0


def _shell(args: argparse.Namespace) -> Any:
    from pyvmancer.device import open_shell  # pylint: disable=import-outside-toplevel

    return open_shell(serial_number=args.serial, report=LOG.info, stall=args.stall)


def _close(shell: Any) -> None:
    with contextlib.suppress(Exception):
        shell.close()


def _install_cmd(args: argparse.Namespace) -> int:
    mirror = args.dir / "card" / "programs"
    if not (mirror / cardsync.MANIFEST).is_file():
        raise FileNotFoundError(f"{mirror} holds no manifest.json; run upgrade fetch --into {args.dir} first")
    old = args.old_card or cardsync.default_card()
    if not old.is_dir():
        LOG.warning("no offline card copy at %s: every file counts as new", old)
    steps = cardsync.plan(mirror, old, prune=args.prune)
    if not args.yes:
        sys.stdout.write(json.dumps(steps.summary(), indent=1) + "\n")
        LOG.info(
            "dry run against %s: %d to upload (%d bytes), %d unchanged, %d to prune; --yes installs",
            old,
            len(steps.upload),
            steps.bytes,
            len(steps.unchanged),
            len(steps.prune),
        )
        return 0
    shell = _shell(args)
    try:
        held = cardsync.card_files(shell)
        steps = cardsync.plan(mirror, old, prune=args.prune, card=held)
        LOG.info(
            "installing: %d to upload (%d bytes), %d unchanged, %d to prune",
            len(steps.upload),
            steps.bytes,
            len(steps.unchanged),
            len(steps.prune),
        )
        result = cardsync.apply(
            shell,
            mirror,
            steps,
            held=held,
            reopen=cardsync.reopener(args.serial, report=LOG.info, stall=args.stall),
        )
    finally:
        _close(shell)
    sys.stdout.write(json.dumps({**steps.summary(), "link_drops": result["link_drops"]}, indent=1) + "\n")
    LOG.warning(
        "power cycle the device: it indexes its programs at boot. Then run upgrade verify %s, "
        "and make %s the offline card copy ($SYNCSUMMONER_CARD)",
        args.dir,
        mirror,
    )
    return 0


def _verify_cmd(args: argparse.Namespace) -> int:
    shell = _shell(args)
    try:
        report = cardsync.verify(shell, args.dir)
    finally:
        _close(shell)
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    return 0 if report["ok"] else 1


def _release_parsers(upgrade_sub: Any) -> None:
    fetch = upgrade_sub.add_parser(
        "fetch", help="download and verify a firmware, official and community library, and build the card"
    )
    for role in ("firmware", "programs", "community"):
        fetch.add_argument(f"--{role}", default="latest", help=f"{role} release version (default: latest)")
    fetch.add_argument("--prereleases", action="store_true", help="let latest pick prereleases")
    fetch.add_argument("--into", type=Path, required=True, help="directory to fetch into, resumable")
    fetch.set_defaults(func=_fetch_cmd)
    install = upgrade_sub.add_parser("install", help="upload a fetched card's new and changed files")
    install.add_argument("dir", type=Path, help="the directory upgrade fetch wrote")
    install.add_argument(
        "--old-card", type=Path, help="offline copy of the card as it is (default: $SYNCSUMMONER_CARD)"
    )
    install.add_argument("--prune", action="store_true", help="remove card programs the release lacks")
    install.add_argument("--yes", action="store_true", help="install (default: print the plan only)")
    install.set_defaults(func=_install_cmd)
    check = upgrade_sub.add_parser("verify", help="check the device runs a fetched release, read-only")
    check.add_argument("dir", type=Path, help="the directory upgrade fetch wrote")
    check.set_defaults(func=_verify_cmd)


def add_parser(sub: Any) -> None:
    """The ``upgrade`` command and its ``fetch``, ``install``, ``verify`` and ``plan`` subcommands."""
    upgrade = sub.add_parser("upgrade", help="fetch, install and verify a release, and plan its archive")
    upgrade_sub = upgrade.add_subparsers(dest="upgrade_cmd", required=True)
    _release_parsers(upgrade_sub)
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
