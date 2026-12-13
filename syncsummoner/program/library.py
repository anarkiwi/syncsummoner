"""Where programs come from: card copies, firmware images, and the sources they were built from."""

from __future__ import annotations

import os
import re
import tomllib
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .vmprog import Package, PackageError, embedded_packages, read_package, uf2_image

ENV = {
    "card": "SYNCSUMMONER_CARD",
    "firmware": "SYNCSUMMONER_FIRMWARE",
    "sdk": "SYNCSUMMONER_SDK",
    "community": "SYNCSUMMONER_COMMUNITY",
}
DEFAULTS = {
    "card": "captures/card/programs",
    "firmware": "captures/firmware",
    "sdk": "captures/upstream/videomancer-sdk",
    "community": "captures/upstream/videomancer-community-programs",
}
#: Firmware programs under this id prefix are listed by the device without a folder.
BUILTIN_PREFIX = "com.lzxindustries."


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _card(root: Path):
    """Each ``author/program.vmprog`` under a card's programs directory, with its folder."""
    for path in sorted(root.glob("*/*.vmprog")):
        try:
            yield read_package(path.read_bytes()), str(path), path.parent.name
        except PackageError:
            continue


def _image(image: Path):
    """Each package built into a firmware image, a built-in with no folder and any other in its author's."""
    for offset, package in embedded_packages(uf2_image(image.read_bytes())):
        builtin = package.config.program_id.startswith(BUILTIN_PREFIX)
        yield package, f"{image}@{offset:#x}", "" if builtin else _key(package.config.author)


def _zip(path: Path):
    """Each ``.../author/program.vmprog`` in a release zip, with the folder it installs to."""
    with zipfile.ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".vmprog")):
            parts = name.split("/")
            try:
                package = read_package(archive.read(name))
            except PackageError:
                continue
            yield package, f"{path}!{name}", parts[-2] if len(parts) > 1 else ""


def release(path: Path):
    """Every package a release file holds: a firmware ``.uf2``, a library ``.zip`` or a card directory."""
    if path.is_dir():
        yield from _card(path)
    elif path.suffix == ".uf2":
        yield from _image(path)
    elif path.suffix == ".zip":
        yield from _zip(path)
    else:
        raise ValueError(f"{path} is not a firmware .uf2, a library .zip or a card programs directory")


def matches(program: "Program", name: str) -> bool:
    """Whether a device name (``author/Name`` or ``Name``) or program id names ``program``."""
    folder, _, title = name.rpartition("/")
    cfg = program.package.config
    return cfg.program_id == name or (
        _key(cfg.name) == _key(title)
        and (not folder or _key(folder) in (_key(program.folder), _key(cfg.author)))
    )


@dataclass(frozen=True)
class Program:
    """One installed program and, where published, the VHDL it was built from."""

    package: Package
    origin: str
    folder: str
    sources: tuple[Path, ...] = ()

    @property
    def name(self) -> str:
        """``folder/Program Name``, or the bare name for firmware built-ins, as the device lists it."""
        return f"{self.folder}/{self.package.config.name}" if self.folder else self.package.config.name

    @property
    def key(self) -> str:
        """Cache key: program id, version and package digest."""
        cfg = self.package.config
        return f"{cfg.program_id}-{cfg.version_text}-{self.package.digest[:12]}"


def narrowed(hits: list[Program], name: str) -> list[Program]:
    """A bare name's hits narrowed to the built-ins among them, as the device lists a built-in bare."""
    if len(hits) > 1 and "/" not in name:
        return [p for p in hits if not p.folder] or hits
    return hits


@dataclass
class Library:
    """Every program found under the card copy and firmware images, with sources matched by id and version."""

    card: Path | None = None
    firmware: Path | None = None
    sdk: Path | None = None
    community: Path | None = None
    releases: tuple[Path, ...] = ()
    _programs: list[Program] = field(default_factory=list, init=False, repr=False)

    @classmethod
    def default(cls, root: Path | None = None) -> "Library":
        """Paths from ``SYNCSUMMONER_*`` variables, else the gitignored ``captures/`` layout."""
        root = Path.cwd() if root is None else root
        paths = {k: Path(os.environ.get(var) or root / DEFAULTS[k]) for k, var in ENV.items()}
        return cls(**{k: p if p.exists() else None for k, p in paths.items()})

    @classmethod
    def of(cls, releases: "list[str | Path] | tuple[str | Path, ...]") -> "Library":
        """A library of exactly these release files: firmware ``.uf2``, library ``.zip``, card directories."""
        paths = tuple(Path(p) for p in releases)
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"no such release file: {', '.join(missing)}")
        return cls(releases=paths)

    @cached_property
    def sources(self) -> dict[tuple[str, str], tuple[Path, ...]]:
        """VHDL files per (program_id, version) from every TOML under the SDK and community trees."""
        found = {}
        for tree in filter(
            None, (self.sdk and self.sdk / "programs", self.community and self.community / "programs")
        ):
            for toml in sorted(tree.rglob("*.toml")):
                try:
                    prog = tomllib.loads(toml.read_text()).get("program", {})
                except (tomllib.TOMLDecodeError, UnicodeDecodeError):
                    continue
                if "program_id" in prog:
                    vhd = tuple(sorted(toml.parent.glob("*.vhd")))
                    found.setdefault((prog["program_id"], str(prog.get("program_version", ""))), vhd)
        return found

    @property
    def programs(self) -> list[Program]:
        """Card packages first, then firmware built-ins not already on the card."""
        if not self._programs:
            seen = set()
            for package, origin, folder in self._scan():
                cfg = package.config
                if (cfg.program_id, cfg.version_text) in seen:
                    continue
                seen.add((cfg.program_id, cfg.version_text))
                src = self.sources.get((cfg.program_id, cfg.version_text), ())
                self._programs.append(Program(package, origin, folder, src))
        return self._programs

    @cached_property
    def every(self) -> list[Program]:
        """Every package found, in scan order, the same program from several places included."""
        return [Program(package, origin, folder) for package, origin, folder in self._scan()]

    def _scan(self):
        if self.card:
            yield from _card(self.card)
        if self.firmware:
            images = [self.firmware] if self.firmware.is_file() else sorted(self.firmware.glob("*.uf2"))
            for image in images:
                yield from _image(image)
        for path in self.releases:
            yield from release(path)

    def find(self, name: str) -> Program:
        """A program by device name (``author/Name`` or ``Name``) or by program id."""
        hits = narrowed([p for p in self.programs if matches(p, name)], name)
        if len(hits) != 1:
            raise KeyError(f"{name!r} matches {len(hits)} programs: {[p.name for p in hits]}")
        return hits[0]


def program_names(names: list[str]) -> list[str]:
    """``names``, or every program in the default library's for ``["all"]``."""
    return [p.name for p in Library.default().programs] if names == ["all"] else names
