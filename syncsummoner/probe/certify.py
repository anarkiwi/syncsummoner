"""``probe certify``: admit a firmware to an archive's environment class by re-running a canary battery.

``select`` picks canaries covering every channel through which firmware shapes a picture, ``capture``
re-runs each one's archived sweep plan on the rig, ``compare`` judges the takes against the archive above
its own noise floor, and ``admit`` joins the device's environment to the class (docs/workflow.md).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from syncsummoner.probe import certify_compare as cc
from syncsummoner.probe import certify_effects as ce
from syncsummoner.progress import LOG, human, stage, track

__all__ = [
    "BATTERY_SCHEMA",
    "CHANNELS",
    "PASSTHRU",
    "Candidate",
    "Root",
    "add_parser",
    "admit",
    "candidates",
    "capture",
    "channel_of",
    "compare",
    "coverage_table",
    "elements_of",
    "family",
    "judge",
    "select",
]

BATTERY_SCHEMA = 1
PASSTHRU = "Passthru"
#: The ways a firmware shapes a picture without changing a program's bitstream.
CHANNELS = {
    1: "video chain: receiver and transmitter configuration",
    2: "controls: control curves, the parameter sum and the toggle threshold",
    3: "modulation generation",
    4: "bitstream selection",
    5: "timing registers",
}
#: A program's VHDL reading the video timing id the firmware writes.
TIMING_READ = re.compile(r"registers_in\s*\(\s*8\s*\)")
#: Toggle slots, which the firmware reads on from 512.
TOGGLES = range(7, 12)
FADER = 12
#: Steps through a list in an order that spreads any prefix of it evenly.
GOLDEN = 0.6180339887498949
FAMILIES = (
    ("linear", range(0, 4)),
    ("boolean", range(4, 5)),
    ("steps", range(5, 12)),
    ("polar", range(12, 18)),
    ("easing", range(18, 36)),
)


def family(mode: int) -> str:
    """The family of a declared control mode: linear, boolean, steps, polar or easing."""
    return next((name for name, modes in FAMILIES if int(mode) in modes), "linear")


def channel_of(element: str) -> int:
    """The channel a coverage element exercises."""
    kind = element.split(":", 1)[0]
    return {
        "passthru": 1,
        "core": 1,
        "mode": 2,
        "fader": 2,
        "toggle": 2,
        "modulation": 3,
        "bitstream": 4,
        "program": 4,
        "timing": 5,
    }[kind]


@dataclass(frozen=True)
class Root:
    """An archive as recorded: its committed frames and the takes and plans they came from."""

    label: str
    frames: Path
    takes: Path

    @classmethod
    def of(cls, path: str | Path) -> "Root":
        """The archive at ``path``: a directory of ``archive/`` and ``takes/``, or the frames directory."""
        path = Path(path).resolve()
        if (path / "archive").is_dir():
            return cls(path.name, path / "archive", path / "takes")
        return cls(path.parent.name, path, path.parent / "takes")

    def as_dict(self) -> dict[str, str]:
        """JSON-ready."""
        return {"label": self.label, "frames": str(self.frames), "takes": str(self.takes)}


@dataclass(frozen=True)
class Candidate:
    """One archived program as a canary: its plan and takes, its rig time and what it exercises."""

    program: str
    archive: str
    plan: str
    takes: tuple[str, ...]
    clip: str
    rig_s: float
    chroma: float
    elements: tuple[str, ...]
    in_score: bool = False

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready."""
        return {**asdict(self), "takes": list(self.takes), "elements": list(self.elements)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Candidate":
        """Inverse of :meth:`as_dict`."""
        return cls(
            program=str(d["program"]),
            archive=str(d["archive"]),
            plan=str(d["plan"]),
            takes=tuple(d["takes"]),
            clip=str(d["clip"]),
            rig_s=float(d["rig_s"]),
            chroma=float(d["chroma"]),
            elements=tuple(d["elements"]),
            in_score=bool(d.get("in_score", False)),
        )


def elements_of(
    config: Any,
    states: np.ndarray,
    *,
    live: Iterable[int] | None = None,
    sources: Iterable[str] = (),
    bitstream: str | None = None,
    modulated: bool = False,
) -> set[str]:
    """What a program's archived sweep exercises: its core, each control mode, fader and toggle among the
    ``live`` parameters whose register word its settings move, the bitstream it loads, a timing id read and
    modulation when driven."""
    from syncsummoner.program.declared import register_value  # pylint: disable=import-outside-toplevel
    from syncsummoner.program.vmprog import ControlMode  # pylint: disable=import-outside-toplevel

    found = {f"core:{config.core}"} | ({f"bitstream:{bitstream}"} if bitstream else set())
    states = np.asarray(states, dtype=np.int64).reshape(-1, 12)
    live = None if live is None else set(live)
    for decl in config.params:
        if live is not None and decl.parameter_id not in live:
            continue
        if np.unique(register_value(decl, states[:, decl.parameter_id - 1])).size < 2:
            continue
        mode = int(decl.control_mode)
        known = mode in {m.value for m in ControlMode}
        found.add(f"mode:{ControlMode(mode).name.lower() if known else mode}")
        if decl.parameter_id == FADER:
            found.add("fader")
        if decl.parameter_id in TOGGLES:
            found.add("toggle")
    if any(TIMING_READ.search(text) for text in sources):
        found.add("timing")
    if modulated:
        found.add("modulation")
    return found


def session_bitstream(package: Any) -> str | None:
    """The bitstream a 1080p HDMI session loads from ``package``: its HD HDMI one, else its only one."""
    from syncsummoner.program.vmprog import SectionType  # pylint: disable=import-outside-toplevel

    found = package.bitstreams()
    for kind in (SectionType.HD_HDMI, SectionType.FPGA_BITSTREAM):
        if kind in found:
            return kind.name
    return None


def clip_chroma(clip: str | Path, spec: Any, *, features: Callable[..., Any] | None = None) -> float:
    """How far a clip's chroma planes sit from neutral, in mean 8-bit levels, over a sample of its frames."""
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel

    small = (features or (lambda path: decoded.features(path, spec, store=False)))(clip).small
    picked = np.asarray(small[:: max(len(small) // 64, 1)], dtype=np.float32)
    return round(float(np.abs(picked[:, 1:] - 128.0).mean()), 4) if len(picked) else 0.0


def score_programs(path: str | Path | None) -> set[str]:
    """The program names in the first column of a score listing (``score.tsv``), none without one."""
    if path is None or not Path(path).is_file():
        return set()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {line.split("\t", 1)[0].strip() for line in lines if line.strip()}


def candidates(
    root: Root,
    library: Any,
    *,
    score: set[str] = frozenset(),
    spec: Any = None,
    chroma: Callable[[str], float] | None = None,
) -> list[Candidate]:
    """Every program committed to ``root`` whose plan and collected takes are kept, as a canary."""
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.archive import FrameArchive  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.locked import read_plan, rows_path  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.store import slug  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.sweep_cmds import take_path  # pylint: disable=import-outside-toplevel

    spec = spec or decoded.Spec()
    chroma = chroma or (lambda clip: clip_chroma(clip, spec))
    measured: dict[str, float] = {}
    out = []
    for program, meta in sorted(FrameArchive(root.frames).committed().items()):
        plan = root.takes / f"sweep-{slug(program)}.json"
        if not plan.is_file():
            LOG.warning("%s: %s has no sweep plan %s; not a canary", root.label, program, plan.name)
            continue
        chunks, said = read_plan(plan)
        takes = [take_path(root.takes, program, k) for k in range(len(chunks))]
        if not all(rows_path(t).is_file() for t in takes):
            LOG.warning("%s: %s has takes with no rows; not a canary", root.label, program)
            continue
        try:
            found = library.find(program)
        except KeyError as err:
            LOG.warning("%s: %s is declared nowhere (%s); not a canary", root.label, program, err)
            continue
        sources = [
            Path(s).read_text(encoding="utf-8", errors="replace") for s in getattr(found, "sources", ())
        ]
        dims = said.get("regions", {}).get("dims")
        states = np.concatenate([c.states for c in chunks])
        clip = str(said["source"])
        if clip not in measured:
            measured[clip] = chroma(clip)
        rig_s = said.get("regions", {}).get("rig_s") or sum(c.frames for c in chunks) / float(meta["fps"])
        elements = elements_of(
            found.package.config,
            states,
            live=None if dims is None else {int(p) for d in dims.values() for p in d},
            sources=sources,
            bitstream=session_bitstream(found.package),
            modulated=bool(meta.get("modulation")),
        )
        if program == PASSTHRU:
            elements.add(f"passthru:{root.label}")
        out.append(
            Candidate(
                program=program,
                archive=root.label,
                plan=str(plan),
                takes=tuple(str(t) for t in takes),
                clip=clip,
                rig_s=round(float(rig_s), 1),
                chroma=measured[clip],
                elements=tuple(sorted(elements)),
                in_score=program in score,
            )
        )
    return out


def select(
    found: Sequence[Candidate], *, max_programs: int = 12, max_takes: int = 16, depth: int = 2
) -> tuple[list[Candidate], list[str]]:
    """The battery, Passthru on every archive and then greedily the canary exercising most elements fewer
    than ``depth`` canaries do yet, and the elements no canary exercises.

    Ties go to a program of the score, then the clip with more chroma, fewer takes, less rig time and name;
    each program runs on one clip, and the battery stops at ``max_programs`` programs or ``max_takes`` takes.
    """
    chosen = [c for c in found if c.program == PASSTHRU]
    counts: dict[str, int] = {}
    for e in (e for c in chosen for e in c.elements):
        counts[e] = counts.get(e, 0) + 1
    taken = {c.program for c in chosen}

    def gain(c: Candidate) -> int:
        return sum(counts.get(e, 0) < depth for e in c.elements)

    while len(taken) < max_programs:
        takes = sum(len(c.takes) for c in chosen)
        fits = [c for c in found if c.program not in taken and takes + len(c.takes) <= max_takes and gain(c)]
        if not fits:
            break
        best = max(fits, key=lambda c: (gain(c), c.in_score, c.chroma, -len(c.takes), -c.rig_s, c.program))
        chosen.append(best)
        taken.add(best.program)
        for e in best.elements:
            counts[e] = counts.get(e, 0) + 1
    universe = {e for c in found for e in c.elements}
    return chosen, sorted(universe - set(counts), key=lambda e: (channel_of(e), e))


def ordered(elements: Iterable[str]) -> list[str]:
    """Elements by channel, then name."""
    return sorted(set(elements), key=lambda e: (channel_of(e), e))


def coverage_table(battery: Mapping[str, Any]) -> str:
    """The battery's coverage matrix: a row a canary, a column an element under its channel."""
    canaries = [Candidate.from_dict(c) for c in battery["canaries"]]
    columns = ordered(battery["coverage"])
    width = max([len(f"{c.program} ({c.archive})") for c in canaries] + [7])
    head = " ".join(f"{channel_of(e):>{len(e)}}" for e in columns)
    lines = [f"{'channel':<{width}}  {head}", f"{'':<{width}}  {' '.join(columns)}"]
    for c in canaries:
        marks = " ".join(f"{'x' if e in c.elements else '.':>{len(e)}}" for e in columns)
        lines.append(f"{f'{c.program} ({c.archive})':<{width}}  {marks}")
    takes = sum(len(c.takes) for c in canaries)
    lines.append(
        f"{len(canaries)} programs, {takes} takes, {human(sum(c.rig_s for c in canaries))} of rig time; "
        f"uncovered: {', '.join(battery['uncovered']) or 'none'}"
    )
    lines += [f"channel {k} {reason}" for k, reason in sorted(battery.get("unused", {}).items())]
    return "\n".join(lines)


def floor_measure(
    found: Sequence[Candidate],
    roots: Sequence[Root],
    *,
    takes: int,
    spec: Any,
    floor_of: Callable | None = None,
) -> dict:
    """The archives' noise floor: Passthru across each archive's sessions, pooled, and each archive's own."""
    floor_of = floor_of or cc.floor_of
    pooled, per = [], {}
    for root in roots:
        mine = [c for c in found if c.archive == root.label]
        ref = next((c for c in mine if c.program == PASSTHRU), None)
        others = [c.takes[0] for c in mine if c.program != PASSTHRU]
        if ref is None or not others:
            LOG.warning("%s: no Passthru take and another session to measure a floor on", root.label)
            continue
        spread = [others[int(i)] for i in np.argsort((np.arange(len(others)) * GOLDEN) % 1.0, kind="stable")]
        with stage("floor", archive=root.label, takes=takes) as said:
            mad, used = floor_of(
                ref.takes[0], track(spread, desc="floor", unit="take"), spec=spec, limit=takes
            )
            if len(mad):
                per[root.label] = cc.floor_stats(mad, takes=used)
                said.update(frames=len(mad), worst=per[root.label]["max"])
        pooled.append(mad)
    stats = cc.floor_stats(
        np.concatenate(pooled) if pooled else np.zeros((0, 3)), takes=sum(v["takes"] for v in per.values())
    )
    return {**stats, "archives": per}


def battery_of(
    roots: Sequence[Root],
    library: Any,
    *,
    score: Mapping[str, set[str]] | None = None,
    max_programs: int = 12,
    max_takes: int = 16,
    floor_takes: int = 8,
    depth: int = 2,
    spec: Any = None,
    chroma: Callable[[str], float] | None = None,
    floor_of: Callable | None = None,
) -> dict:
    """The battery for ``roots``: its canaries, their coverage, each element's programs and the floor."""
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel

    spec = spec or decoded.Spec()
    score = score or {}
    found = [
        c
        for root in roots
        for c in candidates(root, library, score=score.get(root.label, set()), spec=spec, chroma=chroma)
    ]
    chosen, uncovered = select(found, max_programs=max_programs, max_takes=max_takes, depth=depth)
    rank = {r.label: k for k, r in enumerate(roots)}
    chosen = sorted(chosen, key=lambda c: rank[c.archive])
    every: dict[str, set[str]] = {}
    for c in found:
        for e in c.elements:
            every.setdefault(e, set()).add(c.program)
    unused = {} if "modulation" in every else {3: "is unused: no archived take drives modulation"}
    return {
        "schema": BATTERY_SCHEMA,
        "archives": {r.label: {**r.as_dict(), **recorded_under(r)} for r in roots},
        "canaries": [c.as_dict() for c in chosen],
        "coverage": {
            e: sorted(c.program for c in chosen if e in c.elements)
            for e in ordered(e for c in chosen for e in c.elements)
        },
        "uncovered": uncovered,
        "unused": unused,
        "elements": {e: sorted(every[e]) for e in ordered(every)},
        "programs": sorted({c.program for c in found}),
        "rig_s": round(sum(c.rig_s for c in chosen), 1),
        "takes": sum(len(c.takes) for c in chosen),
        "floor": floor_measure(found, roots, takes=floor_takes, spec=spec, floor_of=floor_of),
    }


def recorded_under(root: Root) -> dict[str, list[str]]:
    """The firmwares and environment classes an archive's committed programs were recorded under."""
    from syncsummoner.probe.archive import (  # pylint: disable=import-outside-toplevel
        ENVIRONMENT,
        FrameArchive,
        recorded_firmware,
    )

    metas = FrameArchive(root.frames).committed().values()
    return {
        "firmware": sorted({recorded_firmware(m) for m in metas}),
        "classes": sorted(
            {str(m[ENVIRONMENT]["class"]) for m in metas if m.get(ENVIRONMENT, {}).get("class")}
        ),
    }


def read_json(path: str | Path) -> dict:
    """A JSON document."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, doc: Any) -> Path:
    """Write ``doc`` as JSON, atomically."""
    from syncsummoner.probe.store import atomic_write  # pylint: disable=import-outside-toplevel

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=1, default=str)
    atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return path


def device_environment(open_transport: Callable[[], Any], fmt: str) -> dict:
    """The attached device's firmware and settings export at the session format ``fmt``."""
    from syncsummoner.probe.environment import stable_settings  # pylint: disable=import-outside-toplevel

    with open_transport() as port:
        return {"firmware": str(port.firmware()), "format": fmt, "settings": stable_settings(port.settings())}


def loop_doctor(fmt: str, host: str | None) -> dict:  # pragma: no cover - needs the rig
    """``device doctor --loop``: bars and the chroma field pushed through Passthru and read back."""
    from pyvmancer.diagnose import report  # pylint: disable=import-outside-toplevel

    from syncsummoner.compose.render import SESSION_FORMATS  # pylint: disable=import-outside-toplevel
    from syncsummoner.device.doctor import Doctor, Format  # pylint: disable=import-outside-toplevel
    from syncsummoner.device.host import DEFAULT_HOST  # pylint: disable=import-outside-toplevel

    return report(Doctor(Format(fmt, *SESSION_FORMATS[fmt]), host=host or DEFAULT_HOST).checks(loop=True))


def next_attempt(takes: Iterable[Path]) -> int:
    """One more than the highest attempt any of ``takes`` recorded."""
    seen = [0]
    for take in takes:
        meta = take.with_name(take.name + ".meta.json")
        if meta.is_file():
            seen += [int(k.split("-", 1)[1]) for k in read_json(meta) if k.startswith("attempt-")]
    return max(seen) + 1


def archived_settle(take: str | Path) -> dict | None:
    """The settle an archived take's rows waited, as its evidence report records it."""
    from syncsummoner.compose.locktake import evidence_path  # pylint: disable=import-outside-toplevel

    path = evidence_path(take)
    return read_json(path).get("settle") if path.is_file() else None


@dataclass
class Rig:
    """What a certify capture drives: the device's environment, the loop check, and a plan's capture and
    collect, injectable so the capture runs offline under test."""

    environment: Callable[[], dict]
    doctor: Callable[[], dict] | None
    capture_plan: Callable[..., list[dict]]
    collect_plan: Callable[..., dict]
    config: Any = None
    workers: int | None = None


def capture(
    battery_path: str | Path, out: str | Path, rig: Rig, *, only: Sequence[str] = (), again: bool = False
) -> int:
    """Run the battery's canaries on the rig into ``out``, never into an archive; 0 when every take was
    captured and collected, 1 when the loop check failed, 2 when a take faulted.

    Each canary's archived plan is copied under ``out/<archive>/`` and captured as one session; its takes
    are collected waiting the settle their archived takes waited. A canary already collected is skipped.
    """
    from syncsummoner.probe.locked import rows_path  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.sweep_cmds import take_path  # pylint: disable=import-outside-toplevel

    out = Path(out)
    battery = read_json(battery_path)
    write_json(out / "battery.json", battery)
    canaries = [Candidate.from_dict(c) for c in battery["canaries"] if not only or c["program"] in only]
    before = rig.environment()
    LOG.info(
        "device: firmware %s at %s, settings %d entries",
        before["firmware"],
        before["format"],
        len(before["settings"]),
    )
    if rig.doctor is not None:
        with stage("loop check") as said:
            found = rig.doctor()
            write_json(out / "doctor.json", found)
            said["ok"] = found.get("ok")
        if not found.get("ok"):
            LOG.error("the loop check failed (%s); fix the rig before certifying", out / "doctor.json")
            return 1
    total, left, faults = len(canaries), sum(c.rig_s for c in canaries), 0
    for n, canary in enumerate(canaries, 1):
        directory = out / canary.archive
        directory.mkdir(parents=True, exist_ok=True)
        plan = directory / Path(canary.plan).name
        takes = [take_path(directory, canary.program, k) for k in range(len(canary.takes))]
        if not again and plan.is_file() and all(rows_path(t).is_file() for t in takes):
            LOG.info("canary %d/%d %s: already collected", n, total, canary.program)
            left -= canary.rig_s
            continue
        shutil.copyfile(canary.plan, plan)
        for take in takes:
            rows_path(take).unlink(missing_ok=True)
        LOG.info(
            "canary %d/%d %s on %s: %d takes, about %s; %s of the battery left",
            n,
            total,
            canary.program,
            canary.archive,
            len(takes),
            human(canary.rig_s),
            human(left),
        )
        left -= canary.rig_s
        faults += not take_canary(rig, canary, plan, takes)
    after = rig.environment()
    stable = record_environment(out / "environment.json", before, after)
    if not stable:
        LOG.error(
            "the device's firmware or settings changed during the battery: %s", out / "environment.json"
        )
    return 2 if faults else 0


def take_canary(rig: Rig, canary: Candidate, plan: Path, takes: Sequence[Path]) -> bool:
    """Capture one canary's plan as one session and collect its takes; whether every take was collected."""
    with stage("capture", program=canary.program, takes=len(takes)) as said:
        records = rig.capture_plan(plan, rig.config, None, next_attempt(takes))
        said["faults"] = sum("fault" in r for r in records)
    if said["faults"]:
        LOG.error("%s: a take faulted; capture it again with `--program`", canary.program)
        return False
    for k, archived in enumerate(track(canary.takes, desc=f"collect {canary.program}", unit="take")):
        try:
            summary = rig.collect_plan(
                plan, k, rig.config, settle=archived_settle(archived), workers=rig.workers
            )
        except Exception as err:  # pylint: disable=broad-exception-caught
            LOG.error(
                "%s take %d/%d: not collected: %s: %s",
                canary.program,
                k + 1,
                len(takes),
                type(err).__name__,
                err,
            )
            return False
        LOG.info(
            "%s take %d/%d: evidence %s",
            canary.program,
            k + 1,
            len(takes),
            "ok" if summary.get("evidence_ok") else "FAILED",
        )
    return True


def record_environment(path: Path, before: dict, after: dict) -> bool:
    """Add one capture run's device environment, before and after, to ``path``; whether every run saw one."""
    runs = (read_json(path).get("runs", []) if path.is_file() else []) + [{"before": before, "after": after}]
    first = runs[0]["before"]
    stable = all(r["before"] == first and r["after"] == first for r in runs)
    write_json(path, {"before": first, "after": runs[-1]["after"], "stable": stable, "runs": runs})
    return stable


def chroma_verdict(take: str | Path) -> tuple[bool, bool]:
    """Whether a take's lead-in came back chroma exchanged, and whether it could be judged at all."""
    from syncsummoner.compose.chroma import record_path  # pylint: disable=import-outside-toplevel

    path = record_path(take)
    said = read_json(path) if path.is_file() else {}
    judged = bool(said.get("judged"))
    return judged and not said.get("ok", True), judged


def judge(
    canary: Candidate,
    certified: Sequence[str | Path],
    *,
    limit: Sequence[float],
    features: Callable[[str | Path, bool], Any],
) -> dict:
    """One canary's verdict: its takes against its archived ones, setting by setting."""
    from syncsummoner.probe.archive import GAP  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.fit import load_measurements  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.locked import rows_path  # pylint: disable=import-outside-toplevel

    setpoint, mad, archived, swapped, missing = [], [], set(), False, []
    for arch, cert in zip(canary.takes, certified):
        rows = load_measurements(rows_path(arch))
        archived |= {int(r["setpoint"]) for r in rows if int(r["setpoint"]) != GAP}
        if not rows_path(cert).is_file():
            missing.append(str(cert))
            continue
        exchanged, judged = chroma_verdict(arch)
        a = cc.Side.of_rows(rows, features(arch, False).small, exchanged=exchanged, judged=judged)
        exchanged, judged = chroma_verdict(cert)
        c = cc.Side.of_rows(
            load_measurements(rows_path(cert)), features(cert, True).small, exchanged=exchanged, judged=judged
        )
        said = cc.compare_take(a, c, free_chroma=canary.program != PASSTHRU)
        setpoint.append(said["setpoint"])
        mad.append(said["mad"])
        swapped |= bool(said["swapped"])
    setpoint = np.concatenate(setpoint) if setpoint else np.zeros(0, dtype=np.int64)
    mad = np.concatenate(mad) if mad else np.zeros((0, 3))
    settings = cc.settings_verdicts(setpoint, mad, limit)
    judged = [s for s in settings if s["judged"]]
    failing = [s["setpoint"] for s in judged if not s["ok"]]
    share = len(judged) / len(archived) if archived else 0.0
    reason = shortfall(missing, failing, len(judged), len(archived))
    return {
        "program": canary.program,
        "archive": canary.archive,
        "elements": list(canary.elements),
        "ok": not reason,
        "reason": reason,
        "frames": int(len(mad)),
        "settings": len(archived),
        "judged": len(judged),
        "share": round(share, 3),
        "failing": failing,
        "chroma_exchanged_read": swapped,
        "percentiles": {
            q: [round(float(v), 3) for v in np.quantile(mad, float(q) / 100.0, axis=0)] if len(mad) else None
            for q in ("50", "99", "100")
        },
        "worst_low": [round(max((s["low"][p] for s in judged), default=0.0), 3) for p in range(3)],
        "setting_verdicts": settings,
    }


def shortfall(missing: Sequence[str], failing: Sequence[int], judged: int, archived: int) -> str:
    """Why a canary fails, or nothing when it passes."""
    if missing:
        return f"takes not collected: {list(missing)}"
    if failing:
        return f"{len(failing)} of {judged} settings differ"
    if not archived or judged / archived < cc.MIN_SHARE:
        return f"only {judged} of {archived} archived settings could be compared"
    return ""


def attribute(battery: Mapping[str, Any], canaries: Sequence[dict]) -> dict:
    """Which channels failed and which archived programs that puts in doubt.

    Only gating canaries count. An element fails when a failing canary exercises it and no passing one does;
    a failing canary all of whose elements a passing one clears fails on its own program. Passthru failing
    puts every program in doubt.
    """
    gating = [c for c in canaries if c.get("gating", True)]
    passing = {e for c in gating if c["ok"] for e in c["elements"]}
    suspects: dict[str, list[str]] = {}
    for c in gating:
        if c["ok"]:
            continue
        mine = [e for e in c["elements"] if e not in passing] or [f"program:{c['program']}"]
        for e in mine:
            suspects.setdefault(e, []).append(c["program"])
    if any(e.startswith("passthru:") for e in suspects):
        affected = set(battery["programs"])
    else:
        affected = set()
        for e in suspects:
            kind, _, name = e.partition(":")
            affected |= {name} if kind == "program" else set(battery["elements"].get(e, ()))
    unused = {int(k) for k in battery.get("unused", {})}
    channels = {}
    for k, name in CHANNELS.items():
        mine = [e for e in battery["coverage"] if channel_of(e) == k]
        failed = sorted(e for e in suspects if channel_of(e) == k)
        status = "fail" if failed else "unused" if k in unused else "pass" if mine else "uncovered"
        channels[str(k)] = {"name": name, "status": status, "elements": mine, "failing": failed}
    return {"channels": channels, "suspects": suspects, "affected": sorted(affected)}


def runs_of(certify: str | Path | Sequence[str | Path]) -> list[Path]:
    """One certify directory, or several captures of one battery, as a list."""
    return [Path(certify)] if isinstance(certify, (str, Path)) else [Path(d) for d in certify]


def canaries_of(battery: Mapping[str, Any], roots: Sequence[Root]) -> list[Candidate]:
    """The battery's canaries, their archived takes read from ``roots`` where one is given."""
    by_label = {r.label: r for r in roots}
    out = []
    for raw in battery["canaries"]:
        canary = Candidate.from_dict(raw)
        if canary.archive in by_label:
            root = by_label[canary.archive]
            canary = Candidate.from_dict(
                {**raw, "takes": [str(root.takes / Path(t).name) for t in canary.takes]}
            )
        out.append(canary)
    return out


def compare(
    certify: str | Path | Sequence[str | Path],
    roots: Sequence[Root] = (),
    *,
    features: Callable[[str | Path, bool], Any],
    effects: ce.Effects | None = None,
) -> dict:
    """The certification report of one or more certify runs of a battery against their archives.

    With ``effects``, each gating canary is judged on its measured effects and the pixel comparison is kept
    as information; without, a single run is judged on its pixels.
    """
    from syncsummoner.probe.sweep_cmds import take_path  # pylint: disable=import-outside-toplevel

    runs = runs_of(certify)
    if effects is None and len(runs) > 1:
        raise ValueError("several certify runs are judged on their effects: give the archived profiles")
    battery = read_json(runs[0] / "battery.json")
    for run in runs[1:]:
        other = read_json(run / "battery.json")
        if [(c["program"], c["archive"]) for c in other["canaries"]] != [
            (c["program"], c["archive"]) for c in battery["canaries"]
        ]:
            raise ValueError(f"{run} captured another battery than {runs[0]}")
    floor = battery["floor"]
    limit = cc.tolerance(floor)
    canaries = canaries_of(battery, roots)
    pixels: list[list[dict]] = []
    for canary in track(canaries, desc="compare", unit="canary"):
        mine = []
        for run in runs:
            certified = [take_path(run / canary.archive, canary.program, k) for k in range(len(canary.takes))]
            with stage("pixels", program=canary.program, archive=canary.archive, run=run.name) as said:
                found = judge(canary, certified, limit=limit, features=features)
                said.update(
                    ok=found["ok"], frames=found["frames"], judged=f"{found['judged']}/{found['settings']}"
                )
            mine.append(found)
        pixels.append(mine)
    envs = [
        read_json(run / "environment.json") if (run / "environment.json").is_file() else {} for run in runs
    ]
    if effects is None:
        results = [{**p[0], "criterion": "pixels", "gating": True} for p in pixels]
    else:
        results = ce.judge_canaries(
            canaries, runs, pixels, effects, envs, passthru=PASSTHRU, min_share=cc.MIN_SHARE
        )
    doctors = [read_json(run / "doctor.json") for run in runs if (run / "doctor.json").is_file()]
    blame = attribute(battery, results)
    problems = [f"{c['program']}: {c['reason']}" for c in results if c["gating"] and not c["ok"]]
    if not any(c["gating"] for c in results):
        problems.append("no canary's effects could be judged")
    if not all(envs):
        problems.append("no device environment was recorded at capture")
    elif not all(e.get("stable") for e in envs):
        problems.append("the device's firmware or settings changed during the battery")
    elif any(e["before"] != envs[0]["before"] for e in envs):
        problems.append("the certify runs ran under different device environments")
    if any(not d.get("ok") for d in doctors):
        problems.append("the loop check failed")
    return {
        "schema": BATTERY_SCHEMA,
        "certify": str(runs[0].resolve()),
        "runs": [str(r.resolve()) for r in runs],
        "archives": battery["archives"],
        "verdict": "fail" if problems else "pass",
        "problems": problems,
        "environment": envs[0].get("before"),
        "environment_stable": all(e.get("stable") for e in envs),
        "doctor_ok": None if not doctors else all(bool(d.get("ok")) for d in doctors),
        "floor": floor,
        "tolerance": dict(zip(cc.PLANES, limit)),
        "criterion": {
            "statistic": "per setting, the low quantile of per-frame plane mean absolute difference",
            "low_quantile": cc.LOW_QUANTILE,
            "margin": cc.MARGIN,
            "min_frames": cc.MIN_FRAMES,
            "min_share": cc.MIN_SHARE,
            "effects": (
                None
                if effects is None
                else {
                    "statistic": "per measure, the median over settings of |archived - run|, the best run's",
                    "measures": list(ce.MEASURES),
                    "noise_margin": ce.NOISE_MARGIN,
                    "spread_floor": ce.SPREAD_FLOOR,
                    "profiles": str(effects.profiles),
                }
            ),
        },
        "canaries": results,
        **blame,
    }


def admit(
    report_path: str | Path, registry: str | Path | None, class_id: str, *, now: float | None = None
) -> tuple[int, dict]:
    """Join the report's device environment to ``class_id`` if every canary passed; the exit status and what
    was done, or the failing channels and the programs whose archives they affect."""
    from syncsummoner.probe.environment import (
        Environment,
        Registry,
    )  # pylint: disable=import-outside-toplevel

    report = read_json(report_path)
    classes = {c for a in report.get("archives", {}).values() for c in a.get("classes", ())}
    if classes and class_id not in classes:
        report = {
            **report,
            "verdict": "fail",
            "problems": [f"the battery's archives are in class {sorted(classes)}, not {class_id}"],
        }
    if report.get("verdict") != "pass" or not report.get("environment"):
        failing = {k: v["failing"] for k, v in report.get("channels", {}).items() if v["status"] == "fail"}
        return 1, {
            "admitted": False,
            "class": class_id,
            "problems": report.get("problems", ["the report has no verdict"]),
            "failing_channels": failing,
            "affected": report.get("affected", []),
        }
    said = report["environment"]
    env = Environment.from_device(said["firmware"], said["format"], said["settings"])
    reg = Registry.load(registry)
    joined = reg.join(
        env, class_id, certified_by=str(Path(report_path).resolve()), settings=said["settings"], now=now
    )
    reg.save()
    return 0, {"admitted": True, "class": joined, "environment": env.as_dict(), "registry": str(reg.path)}


def _features(spec: Any, workers: int | None) -> Callable[[str | Path, bool], Any]:
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel

    return lambda path, store: decoded.features(path, spec, workers=workers, store=store)


def _select_cmd(args: argparse.Namespace) -> int:
    from syncsummoner.compose.render import RenderConfig  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel
    from syncsummoner.program.library import Library  # pylint: disable=import-outside-toplevel

    roots = [Root.of(a) for a in args.archive]
    score = {r.label: score_programs(args.score or (r.frames.parent / "score.tsv")) for r in roots}
    spec = decoded.Spec.of(RenderConfig.for_format(args.format, strip_px=args.strip_px))
    battery = battery_of(
        roots,
        Library.default(),
        score=score,
        max_programs=args.max_programs,
        max_takes=args.max_takes,
        floor_takes=args.floor_takes,
        depth=args.depth,
        spec=spec,
    )
    write_json(args.out, battery)
    print(coverage_table(battery))
    print(args.out)
    return 0


def _capture_cmd(args: argparse.Namespace) -> int:  # pragma: no cover - needs the rig
    from syncsummoner.compose.render import RenderConfig  # pylint: disable=import-outside-toplevel
    from syncsummoner.device.transport import Transport  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe import sweep_cmds  # pylint: disable=import-outside-toplevel

    config = RenderConfig.for_format(
        args.format, strip_px=args.strip_px, source_host=args.source_host, stall_s=args.stall
    )
    rig = Rig(
        environment=lambda: device_environment(lambda: Transport.open(stall=args.stall), args.format),
        doctor=None if args.no_doctor else lambda: loop_doctor(args.format, args.source_host),
        capture_plan=sweep_cmds.capture_plan,
        collect_plan=sweep_cmds.collect_plan,
        config=config,
        workers=args.workers,
    )
    return capture(args.battery, args.out, rig, only=args.program, again=args.again)


def _compare_cmd(args: argparse.Namespace) -> int:
    from syncsummoner.compose.render import RenderConfig  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe import decoded  # pylint: disable=import-outside-toplevel

    config = RenderConfig.for_format(args.format, strip_px=args.strip_px)
    report = compare(
        args.certify + args.run,
        [Root.of(a) for a in args.archive],
        features=_features(decoded.Spec.of(config), args.workers),
        effects=ce.Effects.of(
            args.profiles, config=config, sources=args.sources, jobs=args.jobs, work=args.work
        ),
    )
    write_json(args.out, report)
    for c in report["canaries"]:
        (LOG.info if c["ok"] or not c["gating"] else LOG.error)("%s", ce.verdict_line(c))
    for k, v in report["channels"].items():
        LOG.info("channel %s (%s): %s %s", k, v["name"], v["status"], ", ".join(v["failing"]))
    print(args.out)
    return 0 if report["verdict"] == "pass" else 1


def _admit_cmd(args: argparse.Namespace) -> int:
    status, said = admit(args.report, args.registry, args.class_id)
    if status:
        LOG.error("not admitted: %s", "; ".join(said["problems"]))
        for k, elements in said["failing_channels"].items():
            LOG.error("channel %s (%s) failed: %s", k, CHANNELS[int(k)], ", ".join(elements))
        LOG.error("%d archived programs affected; re-archive them", len(said["affected"]))
    print(json.dumps(said, indent=1))
    return status


def add_parser(probe_sub: Any) -> None:
    """The ``probe certify`` commands."""
    node = probe_sub.add_parser("certify", help="admit a firmware to an archive's environment class")
    sub = node.add_subparsers(dest="certify_cmd", required=True)
    pick = sub.add_parser("select", help="pick a canary battery covering every channel, offline")
    pick.add_argument("--archive", action="append", required=True, help="an archive directory (repeatable)")
    pick.add_argument(
        "--score", help="a score listing whose programs are preferred; default <archive>/score.tsv"
    )
    pick.add_argument("--max-programs", type=int, default=12)
    pick.add_argument("--max-takes", type=int, default=16)
    pick.add_argument("--floor-takes", type=int, default=8, help="sessions per archive the noise floor pools")
    pick.add_argument("--depth", type=int, default=2, help="canaries wanted exercising each element")
    pick.add_argument("-o", "--out", required=True, help="the battery to write")
    pick.set_defaults(func=_select_cmd)
    run = sub.add_parser("capture", help="re-run the battery's archived sweeps on the rig")
    run.add_argument("battery")
    run.add_argument("--out", required=True, help="the certify directory; never an archive")
    run.add_argument("--source-host", help="ssh target driving playout and the HDMI link")
    run.add_argument("--program", action="append", default=[], help="only this canary (repeatable)")
    run.add_argument("--again", action="store_true", help="capture canaries already collected again")
    run.add_argument("--no-doctor", action="store_true", help="skip the loop check before the battery")
    run.set_defaults(func=_capture_cmd)
    judge_ = sub.add_parser("compare", help="judge the certify takes against their archives, offline")
    judge_.add_argument("certify", nargs="+", help="the certify directories: one battery captured N times")
    judge_.add_argument("--run", action="append", default=[], help="another certify directory (repeatable)")
    judge_.add_argument("--archive", action="append", default=[], help="an archive directory (repeatable)")
    judge_.add_argument("--profiles", required=True, help="the archive's profiles, whose effects are judged")
    judge_.add_argument(
        "--work", help="measure each run's effects under <work>/<run name>; default <run>/effects"
    )
    judge_.add_argument("--sources", help="release files keying the scratch commits, as `probe sweep commit`")
    judge_.add_argument("--jobs", type=int, default=1, help="programs measured at once")
    judge_.add_argument("-o", "--out", required=True, help="the report to write")
    judge_.set_defaults(func=_compare_cmd)
    join = sub.add_parser("admit", help="join the certified environment to a class if every canary passed")
    join.add_argument("report")
    join.add_argument("--registry", help="the environment registry; default $SYNCSUMMONER_ENVIRONMENTS")
    join.add_argument("--class", dest="class_id", required=True, help="the class to join, e.g. E1")
    join.set_defaults(func=_admit_cmd)
    for n in (pick, run, judge_):
        n.add_argument("--format", default="1080p30", help="the session format")
        n.add_argument("--strip-px", type=int, default=8, help="rows of timecode strip along the bottom")
        n.add_argument("--workers", type=int, help="decoders at once")
