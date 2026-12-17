"""A campaign file: its defaults, its paths and the outcomes every part shares."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

COMPLETE, FAILED, BAD_CONFIG, ABORTED, LOCKED = 0, 1, 2, 3, 4


DEFAULTS: dict[str, Any] = {
    "exclude": [],
    "source_host": "pi@videopi",
    "format": "1080p30",
    "fps": 30.0,
    "stall": 40,
    "floor_bytes": 500e9,
    "rate_bytes_s": 44.9e6,
    "attempts": 3,
    "streak": 3,
    "cpu_jobs": 2,
    "cpu_mem_bytes": 8e9,
    "job_cpus": 8,
    "plan_workers": 2,
    "plan_settings": 64,
    "seed": 1014583970,
    "judge_workers": 8,
    "effects_jobs": 2,
    "foreign_pid_files": [],
    "heartbeat_s": 300.0,
    "timeouts": {
        "capture_factor": 2.0,
        "capture_margin_s": 900.0,
        "cover_s": 14400.0,
        "plan_s": 21600.0,
        "collect_s": 3600.0,
        "hold_s": 3600.0,
        "commit_s": 1800.0,
        "refit_s": 7200.0,
        "effects_s": 43200.0,
        "doctor_s": 900.0,
    },
    "launcher": {
        "kind": "docker",
        "image": "syncsummoner:upgrade",
        "mounts": ["/scratch"],
        "devices": ["/dev/video0", "/dev/ttyACM0", "/dev/snd"],
        "groups": ["dialout", "audio", "video"],
        "env": {},
    },
}


class Abort(Exception):
    """The campaign cannot go on unattended; the message is the one-line reason."""


class ConfigError(Exception):
    """The campaign file is unusable."""


def now() -> str:
    """Local time as logged."""
    return f"{datetime.now():%F %T}"


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` so a reader sees the old or the new file, never a part."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class Config:
    """A campaign file resolved against its own directory."""

    path: Path
    root: Path
    raw: dict

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def resolve(self, value: str, base: Path | None = None) -> Path:
        """A configured path, relative to ``base`` (default: the campaign file's directory)."""
        return Path(os.path.normpath((base or self.path.parent) / os.path.expanduser(value)))

    @property
    def archives(self) -> list[tuple[Path, Path]]:
        """Each archive directory with the clip its takes play."""
        out = []
        for spec in self.raw["archives"]:
            root = self.resolve(spec["dir"])
            out.append((root, self.resolve(spec["clip"], root)))
        return out


def merged(defaults: dict, given: dict) -> dict:
    """``given`` over ``defaults``, nested dicts merged key by key."""
    out = dict(defaults)
    for key, value in given.items():
        out[key] = merged(defaults[key], value) if isinstance(defaults.get(key), dict) else value
    return out


def load_config(path: str | Path) -> Config:
    """Read a campaign file, fill defaults and check the keys every run needs."""
    path = Path(path).absolute()
    try:
        raw = merged(DEFAULTS, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as err:
        raise ConfigError(f"{path}: {err}") from err
    missing = [k for k in ("programs", "covers", "archives") if not raw.get(k)]
    if missing:
        raise ConfigError(f"{path}: missing {', '.join(missing)}")
    cfg = Config(path, Path(), raw)
    cfg.root = cfg.resolve(raw.get("dir", "."))
    return cfg


def read_programs(cfg: Config) -> list[tuple[str, str]]:
    """``(name, id)`` for each line of the programs list, in order."""
    out = []
    for line in cfg.resolve(cfg["programs"]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            name, ident = line.split("\t")[:2]
            out.append((name.strip(), ident.strip()))
    return out
