"""Rekey name-and-firmware records on content and environment class, from the release files they ran.

Archives, dark verdicts and result store entries keyed ``name_firmware`` are resolved against the
firmware, library and card copies that were on the device; only their key fields are rewritten, the old
ones kept as ``key_previous``. Each record is its own atomic write, so a run is resumable and idempotent.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from syncsummoner.probe.archive import DARK_SUFFIX
from syncsummoner.probe.environment import Environment, Registry
from syncsummoner.probe.keying import library_of, read_settings
from syncsummoner.probe.store import KeyKind, ProgramKey, atomic_write
from syncsummoner.program.content import ContentError, resolve
from syncsummoner.program.library import Library
from syncsummoner.progress import LOG, track

__all__ = ["Rekey", "add_parser", "apply", "find_records", "plan", "summary", "table"]


@dataclass
class Rekey:
    """One keyed record and what rekeying makes of it."""

    path: Path
    program: str
    record: str
    old: str
    status: str
    content: str = ""
    class_id: str = ""
    source: str = ""
    fields: Mapping[str, Any] | None = None


def find_records(directory: Path) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Each keyed JSON record under ``directory``: ``(path, document, "archive" | "dark" | "results")``."""
    for path in sorted(directory.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict) or "program" not in doc or "key_digest" not in doc:
            continue
        if path.name.endswith(DARK_SUFFIX):
            yield path, doc, "dark"
        else:
            yield path, doc, "results" if "records" in doc else "archive"


def _firmware_of(doc: Mapping[str, Any], kind: str, firmwares: Sequence[str]) -> str | None:
    """The firmware a name-and-firmware record was keyed on; a dark verdict's, by its digest."""
    if doc.get("key_kind") == KeyKind.NAME_FIRMWARE.value:
        return str(doc["key_material"])
    if kind == "dark" and "key_kind" not in doc:
        program, digest = str(doc["program"]), str(doc["key_digest"])
        return next(
            (fw for fw in firmwares if ProgramKey(program, fw, KeyKind.NAME_FIRMWARE).digest == digest), None
        )
    return None


def plan(
    directories: Sequence[Path],
    *,
    library: Library,
    fmt: str,
    registry: Registry,
    settings: list | None,
) -> list[Rekey]:
    """What rekeying every record under ``directories`` would do; founds classes in ``registry`` only."""
    found = [(path, doc, kind) for d in directories for path, doc, kind in find_records(Path(d))]
    firmwares = sorted({str(d["key_material"]) for _, d, _ in found if d.get("key_kind") == "name_firmware"})
    out = []
    for path, doc, kind in track(found, desc="resolving", unit="record"):
        out.append(
            _one(path, doc, kind, firmwares, library=library, fmt=fmt, registry=registry, settings=settings)
        )
    return out


def _one(path, doc, kind, firmwares, *, library, fmt, registry, settings) -> Rekey:
    program = str(doc["program"])
    if doc.get("key_kind") == KeyKind.CONTENT_ENV.value:
        return Rekey(path, program, kind, str(doc["key_material"]), "already")
    firmware = _firmware_of(doc, kind, firmwares)
    old = f"{doc.get('key_kind', 'name_firmware')}:{firmware or doc.get('key_material', '?')}"
    if firmware is None:
        return Rekey(path, program, kind, old, "failed: not keyed on name and firmware")
    try:
        if settings is not None:
            env = Environment.from_device(firmware, fmt, settings)
        else:
            env = _environment_held(registry, firmware, fmt)
        class_id = registry.class_of(env) or registry.found(
            env, reason=f"probe rekey of {path.parent}", settings=settings
        )
        wanted = (doc.get("program_info") or {}).get("id")
        found = resolve(library, program, timing=fmt, program_id=wanted)
    except (ContentError, ValueError) as err:
        return Rekey(path, program, kind, old, f"failed: {err}")
    key = ProgramKey.content_env(program, found.digest, class_id)
    previous = {
        "key_kind": KeyKind.NAME_FIRMWARE.value,
        "key_material": firmware,
        "key_digest": doc["key_digest"],
    }
    fields = {
        "key_kind": key.kind.value,
        "key_material": key.material,
        "key_digest": key.digest,
        "key_previous": previous,
        "environment": {**env.as_dict(), "class": class_id},
        "key_source": found.origin,
    }
    return Rekey(path, program, kind, old, "planned", found.digest, class_id, found.origin, fields)


def _environment_held(registry: Registry, firmware: str, fmt: str) -> Environment:
    """The environment the registry holds for ``firmware`` at ``fmt``, when it holds exactly one."""
    held = [
        Environment(str(m["firmware"]), str(m["format"]), str(m["settings"]))
        for members in registry.classes.values()
        for m in members
        if m.get("firmware") == firmware and m.get("format") == fmt
    ]
    if len(held) != 1:
        raise ValueError(
            f"firmware {firmware} at {fmt} has {len(held)} environments in {registry.path}: "
            "give the settings export it ran under with --settings"
        )
    return held[0]


def apply(rekeys: Sequence[Rekey]) -> int:
    """Rewrite each planned record's key fields atomically; how many were rewritten."""
    done = 0
    for item in track([r for r in rekeys if r.status == "planned"], desc="rekeying", unit="record"):
        doc = json.loads(item.path.read_text(encoding="utf-8"))
        doc.update(item.fields or {})
        payload = json.dumps(doc, indent=2)
        atomic_write(item.path, lambda tmp, text=payload: tmp.write_text(text, encoding="utf-8"))
        item.status = "rekeyed"
        done += 1
    return done


def table(rekeys: Sequence[Rekey]) -> list[str]:
    """One tab-separated line per record: program, record, old key, content, class, source, status."""
    head = "program\trecord\told key\tcontent\tclass\tsource\tstatus"
    return [head] + [
        "\t".join((r.program, r.record, r.old, r.content, r.class_id, r.source, r.status)) for r in rekeys
    ]


def summary(rekeys: Sequence[Rekey]) -> dict[str, int]:
    """How many records ended in each status, failures counted together."""
    out: dict[str, int] = {}
    for r in rekeys:
        status = "failed" if r.status.startswith("failed") else r.status
        out[status] = out.get(status, 0) + 1
    return out


def _rekey_cmd(args: argparse.Namespace) -> int:
    registry = Registry.load(args.registry)
    settings = read_settings(args.settings) if args.settings else None
    rekeys = plan(
        [Path(d) for d in args.archive],
        library=library_of(args.sources),
        fmt=args.format,
        registry=registry,
        settings=settings,
    )
    failed = [r for r in rekeys if r.status.startswith("failed")]
    if not args.dry_run:
        if registry.classes:
            registry.save()
        apply(rekeys)
    sys.stdout.write("\n".join(table(rekeys)) + "\n")
    LOG.info("%s%s", "dry run: " if args.dry_run else "", json.dumps(summary(rekeys)))
    for r in failed:
        LOG.warning("%s (%s): %s", r.program, r.path, r.status)
    return 1 if failed else 0


def add_parser(probe_sub: Any) -> None:
    """``probe rekey``."""
    node = probe_sub.add_parser(
        "rekey", help="key name-and-firmware archives on content and environment class, offline"
    )
    node.add_argument("--archive", action="append", required=True, help="archive directory (repeatable)")
    node.add_argument(
        "--sources",
        required=True,
        help="comma-separated release files that were on the device: firmware .uf2, library .zip, card dir",
    )
    node.add_argument("--format", default="1080p30", help="the session format the archives ran at")
    node.add_argument(
        "--settings",
        help="the settings export the archives ran under (default: the registry's one environment "
        "for each firmware)",
    )
    node.add_argument(
        "--registry",
        help="environment registry (default: $SYNCSUMMONER_ENVIRONMENTS, else environments.json)",
    )
    node.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    node.set_defaults(func=_rekey_cmd)
