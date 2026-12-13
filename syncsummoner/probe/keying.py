"""Keys for a session's records: each program's content digest and the environment class it runs in.

The class comes from the registry (``probe.environment``); a fresh rig founds one on request. Every
program is resolved before anything runs, so a program the sources cannot key stops the run up front.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from syncsummoner.device.settings import settings_entries
from syncsummoner.probe.environment import Environment, Registry
from syncsummoner.probe.store import ProgramKey
from syncsummoner.program.content import ContentError, Resolved, resolve
from syncsummoner.program.library import Library
from syncsummoner.progress import LOG

__all__ = [
    "SessionKeys",
    "add_args",
    "environment_class",
    "from_device",
    "library_of",
    "read_settings",
    "session_keys",
]


def read_settings(path: str | Path) -> list[dict[str, Any]]:
    """The entries of a settings export file (the device's ``{"entries": [...]}``, or the bare list)."""
    return settings_entries(json.loads(Path(path).read_text(encoding="utf-8")))


def library_of(sources: str | None) -> Library:
    """The release files ``sources`` lists, comma-separated, else the default card copy and firmware."""
    return Library.of([s for s in sources.split(",") if s]) if sources else Library.default()


def environment_class(
    registry: Registry,
    env: Environment,
    *,
    found: bool,
    settings: Iterable[Mapping[str, Any]] | None,
    reason: str,
) -> str:
    """The class ``env`` is in; with ``found``, a new class for it (saved) when it is in none."""
    if not found or registry.class_of(env) is not None:
        return registry.require(env)
    class_id = registry.found(env, reason=reason, settings=settings)
    registry.save()
    LOG.info(
        "founded environment class %s for firmware %s at %s in %s",
        class_id,
        env.firmware,
        env.format,
        registry.path,
    )
    return class_id


@dataclass(frozen=True)
class SessionKeys:
    """Every program of a session resolved to its content, under one environment class."""

    environment: Environment
    class_id: str
    resolved: Mapping[str, Resolved] = field(default_factory=dict)

    def key(self, program: str) -> ProgramKey:
        """``program``'s ``CONTENT_ENV`` key."""
        return ProgramKey.content_env(program, self.resolved[program].digest, self.class_id)

    def record(self) -> dict[str, str]:
        """The environment as archives record it: firmware, format, settings digest and class."""
        return {**self.environment.as_dict(), "class": self.class_id}


def session_keys(
    programs: Sequence[str],
    *,
    environment: Environment,
    registry: Registry,
    library: Library,
    found: bool = False,
    settings: Iterable[Mapping[str, Any]] | None = None,
    reason: str = "",
    program_ids: Mapping[str, str] | None = None,
) -> SessionKeys:
    """Resolve every program's content at the environment's format and look its class up, failing closed.

    ``program_ids`` are ids the device reported, which each program's package must carry.
    """
    class_id = environment_class(registry, environment, found=found, settings=settings, reason=reason)
    resolved, failed = {}, []
    for name in programs:
        try:
            wanted = (program_ids or {}).get(name)
            resolved[name] = resolve(library, name, timing=environment.format, program_id=wanted)
        except ContentError as err:
            failed.append(str(err))
    if failed:
        raise ContentError(f"{len(failed)} programs cannot be keyed: " + "; ".join(failed))
    return SessionKeys(environment, class_id, resolved)


def from_device(
    transport: Any, programs: Sequence[str], args: argparse.Namespace, *, reason: str
) -> SessionKeys:
    """:func:`session_keys` for the device behind ``transport``, as :func:`add_args` configured them."""
    settings = transport.settings()
    env = Environment.from_device(transport.firmware(), args.format, settings)
    return session_keys(
        programs,
        environment=env,
        registry=Registry.load(args.registry),
        library=library_of(args.sources),
        found=args.found_environment,
        settings=settings,
        reason=reason,
    )


def add_args(parser: argparse.ArgumentParser) -> None:
    """``--registry``, ``--sources`` and ``--found-environment``, for a command that keys new records."""
    parser.add_argument(
        "--registry",
        help="environment registry (default: $SYNCSUMMONER_ENVIRONMENTS, else environments.json)",
    )
    parser.add_argument(
        "--sources",
        help="comma-separated release files on the device: firmware .uf2, library .zip, card programs "
        "directory (default: the card copy and firmware images)",
    )
    parser.add_argument(
        "--found-environment",
        action="store_true",
        help="found a new environment class when this one is in none (a fresh rig, not an upgrade)",
    )
