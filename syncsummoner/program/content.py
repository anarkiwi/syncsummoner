"""What a program is to the device: the bitstreams it loads at a timing, and how it forms register words.

Same content digest, same picture for the same control state, whatever the name, version or presets.
Bitstream selection: every bitstream of the timing's SD or HD family plus the generic one, since the
firmware's choice among routes is unpublished; the route is a setting, so part of the environment.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .library import Library, Program, matches, narrowed
from .vmprog import Package, ProgramConfig, SectionType

__all__ = [
    "HD_SECTIONS",
    "SD_SECTIONS",
    "SD_TIMINGS",
    "TIMINGS",
    "ContentError",
    "Resolved",
    "bitstream_digest",
    "content_digest",
    "counts",
    "declaration",
    "declaration_digest",
    "diff",
    "resolve",
    "selected",
    "supports",
    "timing_id",
]

#: The SDK's timing names by ``video_timing_id`` (``videomancer_abi.hpp``).
TIMINGS = (
    "ntsc",
    "1080i50",
    "1080i5994",
    "1080p24",
    "480p",
    "720p50",
    "720p5994",
    "1080p30",
    "pal",
    "1080p2398",
    "1080i60",
    "1080p25",
    "576p",
    "1080p2997",
    "720p60",
)
#: Timings run by SD (27 MHz) bitstreams, ``vmprog_pack.py``'s SD mask 0x1111; the rest are HD (74.25 MHz).
SD_TIMINGS = frozenset({"ntsc", "pal", "480p", "576p"})
SD_SECTIONS = (SectionType.SD_ANALOG, SectionType.SD_HDMI, SectionType.SD_DUAL, SectionType.SD_STANDALONE)
HD_SECTIONS = (SectionType.HD_ANALOG, SectionType.HD_HDMI, SectionType.HD_DUAL, SectionType.HD_STANDALONE)
_DIGEST_CHARS = 16
#: Content digests already worked out, by package digest and timing.
_KNOWN: dict[tuple[str, str], str] = {}


class ContentError(LookupError):
    """A program that cannot be keyed: not found, ambiguous, or with nothing to load at the timing."""


def timing_id(timing: str) -> int:
    """The ``video_timing_id`` of a timing name, case-insensitively."""
    try:
        return TIMINGS.index(timing.lower())
    except ValueError:
        raise ValueError(f"unknown timing {timing!r}; the SDK's are {', '.join(TIMINGS)}") from None


def supports(config: ProgramConfig, timing: str) -> bool:
    """Whether a program declares ``timing`` among its ``supported_timings`` (none declared is all)."""
    return not config.supported_timings or bool(config.supported_timings >> timing_id(timing) & 1)


def selected(package: Package, timing: str) -> dict[SectionType, bytes]:
    """The bitstreams the device may load at ``timing``: its family's, and the generic one."""
    timing_id(timing)
    family = SD_SECTIONS if timing.lower() in SD_TIMINGS else HD_SECTIONS
    wanted = {SectionType.FPGA_BITSTREAM, *family}
    return {kind: data for kind, data in package.bitstreams().items() if kind in wanted}


def bitstream_digest(package: Package, timing: str) -> str:
    """Digest of the bitstreams :func:`selected` for ``timing``; raises when there are none."""
    found = selected(package, timing)
    if not found:
        raise ContentError(f"{package.config.name} carries no bitstream for {timing}")
    return json_digest({int(kind): hashlib.sha256(data).hexdigest() for kind, data in sorted(found.items())})


def declaration(config: ProgramConfig) -> dict[str, Any]:
    """The declared fields the device acts on, without names, labels, version, presets or description.

    Per control: its id, control mode and range, which ``vmprog_parameter_utils.hpp`` can scale by.
    """
    return {
        "core": config.core,
        "program_type": config.program_type,
        "processing_delay_clks": config.processing_delay_clks,
        "hw_mask": config.hw_mask,
        "supported_timings": config.supported_timings,
        "params": sorted([p.parameter_id, p.control_mode, p.min_value, p.max_value] for p in config.params),
    }


def declaration_digest(config: ProgramConfig) -> str:
    """Digest of :func:`declaration`."""
    return json_digest(declaration(config))


def content_digest(package: Package, *, timing: str) -> str:
    """Digest of the bitstreams loaded at ``timing`` and the declaration that forms their register words."""
    key = (package.digest, timing.lower())
    if key not in _KNOWN:
        _KNOWN[key] = json_digest(
            {
                "bitstreams": bitstream_digest(package, timing),
                "declaration": declaration_digest(package.config),
            }
        )
    return _KNOWN[key]


def json_digest(blob: Any) -> str:
    """Short SHA-256 of a JSON-able value, keys sorted and separators compact."""
    text = json.dumps(blob, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_DIGEST_CHARS]


@dataclass(frozen=True)
class Resolved:
    """A device name resolved to one package, and its content digest at a timing."""

    name: str
    program: Program
    digest: str

    @property
    def origin(self) -> str:
        """Where the package was read from: a card file, ``image.uf2@offset`` or ``release.zip!path``."""
        return self.program.origin

    @property
    def program_id(self) -> str:
        """The package's program id."""
        return self.program.package.config.program_id


def resolve(library: Library, name: str, *, timing: str, program_id: str | None = None) -> Resolved:
    """The one package ``name`` loads, as the device names it, failing closed.

    Copies across the sources with one content digest are one program; ``program_id``, when the device
    reported it, must be the package's.
    """
    hits = narrowed([p for p in library.every if matches(p, name)], name)
    if program_id is not None:
        kept = [p for p in hits if p.package.config.program_id == program_id]
        if hits and not kept:
            ids = sorted({p.package.config.program_id for p in hits})
            raise ContentError(
                f"{name!r} is program id {program_id!r} on the device, but {ids} in the sources"
            )
        hits = kept
    if not hits:
        raise ContentError(f"{name!r} is in none of the sources")
    digests: dict[str, Program] = {}
    for program in hits:
        digests.setdefault(content_digest(program.package, timing=timing), program)
    if len(digests) > 1:
        where = sorted(f"{d} ({p.origin})" for d, p in digests.items())
        raise ContentError(f"{name!r} is ambiguous: {len(digests)} different programs: {', '.join(where)}")
    digest, program = next(iter(digests.items()))
    return Resolved(name, program, digest)


def _named(library: Library, timing: str) -> dict[str, dict[str, Any]]:
    """Per device name, its bitstream and declaration digests, or why it cannot be keyed."""
    out: dict[str, dict[str, Any]] = {}
    for name in sorted({p.name for p in library.every}):
        try:
            found = resolve(library, name, timing=timing)
        except ContentError as err:
            out[name] = {"error": str(err)}
            continue
        cfg = found.program.package.config
        out[name] = {
            "content": found.digest,
            "bitstreams": bitstream_digest(found.program.package, timing),
            "declaration": declaration_digest(cfg),
            "version": cfg.version_text,
            "program_id": cfg.program_id,
            "supported": supports(cfg, timing),
            "origin": found.origin,
        }
    return out


def diff(old: Library, new: Library, *, timing: str) -> list[dict[str, Any]]:
    """Per device name, ``identical``, ``bitstream changed``, ``declaration changed``, ``new`` or ``gone``.

    ``unresolved`` where either side cannot key the program.
    """
    before, after = _named(old, timing), _named(new, timing)
    return [
        {"program": name, "status": _status(before.get(name), after.get(name))}
        | {"old": before.get(name), "new": after.get(name)}
        for name in sorted(set(before) | set(after))
    ]


def _status(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> str:
    if a is None or b is None:
        return "new" if a is None else "gone"
    if "error" in a or "error" in b:
        return "unresolved"
    if a["content"] == b["content"]:
        return "identical"
    return "bitstream changed" if a["bitstreams"] != b["bitstreams"] else "declaration changed"


def counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """How many programs fall under each status."""
    out: dict[str, int] = {}
    for row in rows:
        out[row["status"]] = out.get(row["status"], 0) + 1
    return out
