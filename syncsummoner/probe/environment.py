"""Equivalence classes of the conditions an archive was recorded under.

An environment is a firmware, session format and settings digest; environments certified
to give the same picture share a class, and archives are keyed on the class
(docs/upgrade.md), so an upgrade that passes certification reuses every archive.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from syncsummoner.probe.store import atomic_write

__all__ = [
    "REGISTRY_ENV",
    "REGISTRY_SCHEMA_VERSION",
    "VOLATILE_SETTINGS",
    "Environment",
    "Registry",
    "UnknownEnvironmentError",
    "default_registry_path",
    "settings_digest",
    "stable_settings",
]

REGISTRY_SCHEMA_VERSION = 1
#: Environment variable naming the registry file.
REGISTRY_ENV = "SYNCSUMMONER_ENVIRONMENTS"
#: Settings keys recording what the device last did (program, boot count, author folder), not how it
#: treats video.
VOLATILE_SETTINGS = frozenset({7, 9, 19})


class UnknownEnvironmentError(LookupError):
    """The environment belongs to no class: certify it, or found a class for it."""


def default_registry_path() -> Path:
    """``$SYNCSUMMONER_ENVIRONMENTS``, else ``environments.json`` in the working directory."""
    return Path(os.environ.get(REGISTRY_ENV, "environments.json"))


def stable_settings(entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """A settings export's entries without the volatile ones, ordered by key."""
    kept = [
        {"k": int(e["k"]), "t": int(e.get("t", 0)), "v": e.get("v")}
        for e in entries
        if int(e["k"]) not in VOLATILE_SETTINGS
    ]
    return sorted(kept, key=lambda e: e["k"])


def settings_digest(entries: Iterable[Mapping[str, Any]]) -> str:
    """Digest of a settings export's entries (``{"k", "t", "v"}``), volatile keys dropped."""
    blob = json.dumps(stable_settings(entries), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Environment:
    """One firmware, session format and settings digest."""

    firmware: str
    format: str
    settings: str

    @classmethod
    def from_device(cls, firmware: str, fmt: str, entries: Iterable[Mapping[str, Any]]) -> "Environment":
        """The environment of a device reporting ``firmware`` and settings ``entries``, run at ``fmt``."""
        return cls(str(firmware), str(fmt), settings_digest(entries))

    def as_dict(self) -> dict[str, str]:
        """The identifying fields, as stored in the registry."""
        return {"firmware": self.firmware, "format": self.format, "settings": self.settings}


class Registry:
    """Classes of environments, loaded from and saved to one JSON file."""

    def __init__(
        self, path: str | os.PathLike[str], classes: Mapping[str, list[dict[str, Any]]] | None = None
    ):
        self.path = Path(path)
        self.classes: dict[str, list[dict[str, Any]]] = {k: list(v) for k, v in (classes or {}).items()}

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None) -> "Registry":
        """The registry at ``path`` (default :func:`default_registry_path`), empty when absent."""
        path = default_registry_path() if path is None else Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls(path)
        if int(raw.get("schema_version", 0)) > REGISTRY_SCHEMA_VERSION:
            raise ValueError(f"{path} is registry schema {raw['schema_version']}, newer than this code reads")
        return cls(path, raw.get("classes", {}))

    def save(self) -> Path:
        """Write the registry atomically."""
        doc = {"schema_version": REGISTRY_SCHEMA_VERSION, "classes": self.classes}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(self.path, lambda tmp: tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8"))
        return self.path

    def class_of(self, env: Environment) -> str | None:
        """The class ``env`` belongs to, or None."""
        want = env.as_dict()
        for class_id, members in self.classes.items():
            if any({k: m.get(k) for k in want} == want for m in members):
                return class_id
        return None

    def require(self, env: Environment) -> str:
        """The class ``env`` belongs to; raises :class:`UnknownEnvironmentError` naming the fix."""
        found = self.class_of(env)
        if found is None:
            raise UnknownEnvironmentError(
                f"firmware {env.firmware} at {env.format} (settings {env.settings}) is in no class of "
                f"{self.path}: run `syncsummoner probe certify` against an existing archive, "
                "or found a new class for a fresh archive with --found-environment"
            )
        return found

    @staticmethod
    def _member(
        env: Environment,
        *,
        certified_by: str,
        settings: Iterable[Mapping[str, Any]] | None,
        now: float | None,
    ) -> dict[str, Any]:
        stamp = datetime.fromtimestamp(now, timezone.utc) if now is not None else datetime.now(timezone.utc)
        member: dict[str, Any] = {**env.as_dict(), "certified_by": certified_by, "added": stamp.isoformat()}
        if settings is not None:
            member["settings_entries"] = stable_settings(settings)
        return member

    def found(
        self,
        env: Environment,
        *,
        reason: str,
        settings: Iterable[Mapping[str, Any]] | None = None,
        now: float | None = None,
    ) -> str:
        """A new class with ``env`` as its only member, or the class it is already in."""
        existing = self.class_of(env)
        if existing is not None:
            return existing
        taken = {int(k[1:]) for k in self.classes if k[:1] == "E" and k[1:].isdigit()}
        class_id = f"E{max(taken, default=0) + 1}"
        self.classes[class_id] = [self._member(env, certified_by=reason, settings=settings, now=now)]
        return class_id

    def join(
        self,
        env: Environment,
        class_id: str,
        *,
        certified_by: str,
        settings: Iterable[Mapping[str, Any]] | None = None,
        now: float | None = None,
    ) -> str:
        """Admit ``env`` to ``class_id`` on the strength of the report ``certified_by``."""
        if class_id not in self.classes:
            raise KeyError(f"no class {class_id!r} in {self.path}; it has {sorted(self.classes)}")
        existing = self.class_of(env)
        if existing is not None and existing != class_id:
            raise ValueError(f"firmware {env.firmware} is already in class {existing}, not {class_id}")
        if existing is None:
            self.classes[class_id].append(
                self._member(env, certified_by=certified_by, settings=settings, now=now)
            )
        return class_id
