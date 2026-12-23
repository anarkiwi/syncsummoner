"""A finished take judged from its recording and sidecars alone, with no device attached.

The take and the clip it was fed are each decoded once (:mod:`syncsummoner.probe.decoded`), and
one attribution is handed to the evidence, the picture check and the take check (docs/judging.md).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import gateburner as gb
import numpy as np

from syncsummoner.aesthetics.temporal import multiscale_changes
from syncsummoner.compose import chroma, frameline, locktake
from syncsummoner.compose.cut import Cut
from syncsummoner.compose.evidence import Evidence, EvidenceError
from syncsummoner.compose.lock import Attribution, attribute_take, signal_lost
from syncsummoner.compose.motion import structured_picture
from syncsummoner.compose.score import Layer, Score
from syncsummoner.compose.takecheck import CheckReport, check_takes
from syncsummoner.device.profile import PARAM_COUNT
from syncsummoner.device.recorder import TakeReport, inspect_luma
from syncsummoner.device.v4l2rec import FLAG_ERROR
from syncsummoner.naming import evidence_path, meta_path, read_record
from syncsummoner.probe import decoded
from syncsummoner.probe.store import atomic_write
from syncsummoner.parallel import analysis
from syncsummoner.progress import LOG, configure

__all__ = ["Judged", "check_path", "judge_take", "judge_takes", "one_program", "recorded"]


@dataclass(frozen=True)
class Judged:
    """Everything a take was judged on and by."""

    take: Path
    program: str
    found: Attribution
    features: decoded.Features
    proof: Evidence
    report: TakeReport
    check: CheckReport | None = None
    windows: tuple[TakeReport | None, ...] = ()

    def lines(self) -> list[str]:
        """The attribution, the evidence lines, the picture and any take check, one per line."""
        said = [self.found.summary(), *self.proof.lines(), f"{self.program}: picture {self.report}"]
        return said + ([] if self.check is None else self.check.lines())


def check_path(take: str | Path) -> Path:
    """Where a take's check against the score sits."""
    return Path(f"{take}.check.json")


def one_program(score: Score, program: str) -> tuple[Score, list[Cut]]:
    """The score as one program's pass plays, its own layer or else the first, cut to it at every section."""
    layer = next((item for item in score.layers if item.program == program), None)
    layer = layer or (score.layers[0] if score.layers else None)
    gestures = list(layer.gestures) if layer is not None else []
    spans = [(s.start, s.end) for s in score.sections] or [(0.0, score.duration)]
    played = replace(score, layers=[Layer(index=0, program=program, gestures=gestures)])
    return played, [Cut(start, end, program) for start, end in spans]


def schedule_report(score: str | Path, profiles: Mapping[str, Any], program: str, config: Any) -> str:
    """``program``'s pass of the score at ``score`` as a take sends it: writes and messages per frame.

    Offline, the CC map is pyvmancer's default and the start state frame 0's writes over a parked panel.
    """
    from pyvmancer.const import DEFAULT_CC_MSB  # pylint: disable=import-outside-toplevel

    from syncsummoner.compose.planner import plan_automation  # pylint: disable=import-outside-toplevel
    from syncsummoner.compose.vocabulary import Automation  # pylint: disable=import-outside-toplevel
    from syncsummoner.device.wire import wire_messages  # pylint: disable=import-outside-toplevel

    played = one_program(Score.load(Path(score)), program)[0]
    auto = plan_automation(played, profiles, fps=config.fps).get(0, Automation.empty())
    plan = locktake.clip_plan(auto, played.duration, config)
    start = np.zeros(len(DEFAULT_CC_MSB), dtype=np.int64)
    for slot, value in locktake.initial_state({}, plan).items():
        start[slot - 1] = value
    rows = locktake.schedule(plan, start)
    return f"{program}: {locktake.describe_load(auto, plan, rows, wire_messages(DEFAULT_CC_MSB))}"


def landing_codes(rows, count):
    """One bit per parameter at exact landings. Ambiguous intervals have unknown controls."""
    codes = np.zeros(count, dtype=np.int64)
    first, last = rows["first"], rows["last"]
    exact = (first == last) & (first >= 0) & (first < count) & (rows["sent"] >= 0)
    np.bitwise_or.at(codes, first[exact], 1 << (rows["param"][exact].astype(np.int64) - 1))
    for start, end in zip(first[first < last], last[first < last]):
        codes[max(0, start) : max(0, int(end) + 1)] = -1
    return codes


def planned_controls(proof: Evidence, count: int) -> dict[str, np.ndarray]:
    """Signed nominal steps from the verified state before clip frame zero.

    Writes sharing a target and slot contribute their net change. Only scheduled
    values enter the predictor, including when delivery is late or unobserved.
    """
    if not proof.loaded.get("ok"):
        return {}
    initial = np.asarray(proof.loaded["want"], dtype=np.int64)
    rows = proof.landed.rows
    rows = rows[(rows["target"] >= 0) & (rows["target"] < count)]
    slots = rows["param"].astype(np.int64) - 1
    if initial.shape != (PARAM_COUNT,) or np.any((slots < 0) | (slots >= initial.size)):
        raise EvidenceError("invalid parameter layout in control plan")
    planned = np.zeros((count, initial.size), dtype=np.int64)
    if rows.size:
        order = np.lexsort((rows["target"], slots))
        slots = slots[order]
        values = rows["value"][order].astype(np.int64)
        first = np.r_[True, np.diff(slots) != 0]
        previous = np.roll(values, 1)
        previous[first] = initial[slots[first]]
        np.add.at(planned, (rows["target"][order], slots), values - previous)
    return {"initial": initial, "planned": planned}


def capture_masks(picked, ambiguity, log):
    """Valid captures and discontinuities before each selected frame."""
    valid = ambiguity == 0
    breaks = np.zeros(len(picked), bool)
    if log is not None:
        lost = signal_lost(log) | ((log["flags"] & FLAG_ERROR) != 0)
        valid &= ~lost[picked]
        run = frameline.segments(log["t_ns"], log["sequence"])
        breaks[1:] = np.diff((run + np.cumsum(lost))[picked]) != 0
    return valid, breaks


def _save_temporal(take, found, features, source, temporal, proof, clip):
    """Save aligned features and exclude transitions touching unresolved or flagged captures."""
    at = found.source_offset + np.arange(len(found.picked))
    picked = found.picked
    if np.any(picked < 0) or np.any(at < 0):
        raise ValueError("temporal analysis requires complete frame attribution")
    ambiguity = found.ambiguity[picked] if found.ambiguity is not None else np.zeros_like(picked)
    exchanged = chroma.exchanged(take)
    out = features.small[picked]
    if exchanged:
        out[:, [1, 2]] = out[:, [2, 1]]
    LOG.info("%s: measuring temporal changes on %s", take, temporal)
    valid, breaks = capture_masks(picked, ambiguity, features.log)
    spans = (1, 2, 4, 8, 16, 32)
    values = multiscale_changes(
        source.small[found.source_offset : found.source_offset + len(at)],
        out,
        spans=spans,
        valid=valid,
        breaks=breaks,
        backend=temporal,
    )
    times = source.times[at]
    record = read_record(Path(f"{clip}.stimulus.json"))
    stimulus = record.get("stimulus", {})
    extra = planned_controls(proof, len(at))
    predecessor = record.get("raster", {}).get("predecessor_seed")
    if predecessor is not None:
        extra["predecessor_seed"] = np.asarray(str(predecessor))

    def write(path):
        with path.open("wb") as stream:
            np.savez(
                stream,
                source_frame=at,
                capture=picked,
                ambiguity=ambiguity,
                valid=valid,
                breaks=breaks,
                times=times - times[0],
                spans=spans,
                changes=values[:, 0],
                longer=values[:, 1:],
                landings=landing_codes(proof.landed.rows, len(at)),
                program=proof.program,
                evidence_ok=proof.ok,
                source_key=source.key,
                source_seed=str(stimulus.get("seed", "")),
                take_key=features.key,
                exchanged=exchanged,
                version=2,
                **extra,
            )

    atomic_write(Path(f"{take}.temporal.npz"), write)


def judge_take(
    take: str | Path,
    *,
    clip: str | Path,
    config: Any,
    program: str | None = None,
    score: Score | None = None,
    source: decoded.Features | None = None,
    features: decoded.Features | None = None,
    predict: bool = True,
    temporal: str | None = None,
    workers: int | None = None,
) -> Judged:
    """Attribute a take once, prove its parameters, check its picture and, given a ``score``, its bars.

    ``<take>.evidence.json`` is written, and ``<take>.check.json`` with a score; a take that does
    not lock raises :class:`~syncsummoner.compose.lock.LockError`.
    """
    from syncsummoner.device.wire import load_wire  # pylint: disable=import-outside-toplevel

    ffmpeg = getattr(config, "ffmpeg", "ffmpeg")
    spec = decoded.Spec.of(config)
    if features is None:
        features = decoded.features(take, spec, workers=workers, ffmpeg=ffmpeg)
    if source is None:
        source = decoded.features(clip, spec, workers=workers, ffmpeg=ffmpeg)
    program = program or str(load_wire(take).get("program", Path(take).stem))
    found = attribute_take(take, config=config, features=features)
    proof = locktake.take_evidence(
        take,
        program=program,
        clip=clip,
        config=config,
        predict=predict,
        found=found,
        features=features,
        source=source,
    )
    evidence_path(take).write_text(proof.to_json(), encoding="utf-8")
    if temporal:
        _save_temporal(take, found, features, source, temporal, proof, clip)
    record = read_record(Path(f"{clip}.stimulus.json"))
    windows = ()
    if record.get("family") == "structured-v1":
        picked = found.picked
        ambiguity = found.ambiguity[picked] if found.ambiguity is not None else np.zeros_like(picked)
        masks = capture_masks(picked, ambiguity, features.log)
        report, windows = structured_picture(features.luma[picked], record, *masks)
    else:
        report = inspect_luma(features.luma, start=found.first_capture)
    check = None
    if score is not None:
        played, cuts = one_program(score, program)
        check = check_takes(
            played,
            cuts,
            {program: take},
            clip,
            strip_px=config.strip_px,
            bits=config.bits,
            attributions={program: found.picked},
            features={program: features},
            source=source,
            ffmpeg=ffmpeg,
        )
        check_path(take).write_text(
            json.dumps({"lines": check.lines(), "failed": [str(s) for s in check.failed]}, indent=1),
            encoding="utf-8",
        )
    return Judged(Path(take), program, found, features, proof, report, check, windows)


def recorded(take: str | Path, options: dict) -> dict:
    """Judge a recording and commit its outcome beside the take."""
    result, _ = _record(take, options)
    return _publish(take, result)


def _publish(take, result):
    meta_file = meta_path(take)
    meta = read_record(meta_file)
    meta["judged"] = result
    meta_file.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return result


def _record(take: str | Path, options: dict, *, defer=False):
    """Judge one take as ``options`` ask, its outcome kept under ``judged`` in ``<take>.meta.json``.

    ``options`` holds the render ``config``, ``source``, ``program``, ``score``, ``predict``, ``workers``
    and ``threads``, the BLAS threads each process may use; undetermined parameters go to
    ``<take>.schedule.json``.
    """
    from threadpoolctl import threadpool_limits  # pylint: disable=import-outside-toplevel

    from syncsummoner.compose.lock import LockError  # pylint: disable=import-outside-toplevel

    config = options["config"]
    score = Score.load(Path(options["score"])) if options["score"] else None
    temporal = None
    try:
        with threadpool_limits(options["threads"]):
            judged = judge_take(
                take,
                clip=options["source"],
                source=options.get("source_features"),
                config=config,
                program=options["program"],
                score=score,
                predict=options["predict"],
                temporal=None if defer else options.get("temporal"),
                workers=options["workers"],
                features=options.get("take_features"),
            )
    except LockError as err:
        LOG.error("%s: %s", take, err)
        result = {"lock": f"{type(err).__name__}: {err}"}
    except EvidenceError as err:
        LOG.error("%s: %s", take, err)
        result = {"lock": "ok", "evidence": f"{type(err).__name__}: {err}"}
    else:
        Path(f"{take}.schedule.json").write_text(
            json.dumps(judged.proof.schedule(), indent=1), encoding="utf-8"
        )
        for line in judged.lines():
            LOG.info("%s", line)
        result = {
            "lock": "ok",
            "per_frame": int(judged.found.per_frame),
            "frame_line": judged.found.record(),
            "clip_frames": int(judged.found.picked.size),
            "evidence_ok": bool(judged.proof.ok),
            "picture": str(judged.report),
            "usable": bool(judged.report.usable),
            **({} if judged.check is None else {"check_failed": [str(s) for s in judged.check.failed]}),
        }
        if getattr(judged, "windows", ()):
            result["motion_windows"] = [
                {**asdict(w), "usable": w.usable} if w is not None else None for w in judged.windows
            ]
        if defer and options.get("temporal"):
            temporal = judged.found, judged.proof
    return result, temporal


def judge_takes(
    takes: list[str], options: dict, *, jobs: int = 1, workers: int | None = None, verbosity: int = 0
) -> list[dict]:
    """:func:`recorded` over every take, ``jobs`` processes at once sharing the cores between their decoders.

    The clip is decoded first, once, so no two jobs decode it side by side.
    """
    jobs = max(1, min(jobs, len(takes)))
    workers = workers or max(1, gb.capacity() // jobs)
    config = options["config"]
    ffmpeg = getattr(config, "ffmpeg", "ffmpeg")
    source = decoded.features(options["source"], decoded.Spec.of(config), workers=workers, ffmpeg=ffmpeg)
    asked = {**options, "workers": workers, "threads": 2 if jobs > 1 else None}
    if jobs == 1:
        asked["source_features"] = source
        return [recorded(take, asked) for take in takes]
    if not source.cached:
        asked["source_features"] = source

    def inputs():
        for take in takes:
            found = decoded.features(take, decoded.Spec.of(config), workers=workers, ffmpeg=ffmpeg)
            yield take, found

    def request(item):
        take, found = item
        if not found.cached:
            return take, {**asked, "take_features": found}
        return take, asked

    results = gb.run(
        inputs(),
        gb.Stage(
            request,
            executor="thread",
            precision="double",
            workspace=lambda item: source.nbytes + item[1].nbytes,
        ),
        _assess,
        workers=jobs,
        window=jobs,
        total=len(takes),
        streaming=True,
        ordered=True,
        initializer=configure,
        initargs=(verbosity,),
        label=lambda item: item[0],
        result_key=lambda item: item,
    )
    reports = []
    for (take, features), (report, pending) in results:
        if pending is not None:
            found, proof = pending
            _save_temporal(take, found, features, source, options["temporal"], proof, options["source"])
        reports.append(_publish(take, report))
    return reports


@gb.stage(shared=True, precision="double")
def _assess(item, ctx):
    with analysis(ctx):
        return _record(*item, defer=True)
