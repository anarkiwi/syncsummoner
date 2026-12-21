"""``probe hold``, ``probe timecode`` and ``probe sweep``: an archive sweep as frame-locked takes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from syncsummoner import naming
from syncsummoner.naming import slug
from syncsummoner.probe import keying
from syncsummoner.probe.store import held_record
from syncsummoner.progress import LOG


def _hold_cmd(args: argparse.Namespace) -> int:
    """Each program's settle and hold from finished locked takes, written as ``hold-<program>.json``."""
    from syncsummoner.compose.render import RenderConfig
    from syncsummoner.compose.response import of_takes

    config = RenderConfig.for_format(args.format, strip_px=args.strip_px)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    found = of_takes(args.takes, clip=args.source, config=config, workers=args.workers)
    for program, said in sorted(found.items()):
        said.save(naming.hold_path(out, slug(program)))
        print(said.table())
    return 0 if all(r.bounded for r in found.values()) else 1


def _validate_repetition(args: argparse.Namespace) -> None:
    """Require paired colour modes and reserve chart phases for structured clips."""
    if args.structured is not None or args.repeat_shot is not None:
        if args.synthetic is None or not args.colour or args.one_texture:
            raise ValueError(
                "a repeating clip requires --synthetic and --colour bw or full without --one-texture"
            )
        if args.structured is not None and (not args.phase_frames or args.structured <= 0):
            raise ValueError("give a positive --structured guard and --phase-frames duration")
    elif args.periods is not None:
        raise ValueError("--periods requires --structured or --repeat-shot")
    if args.phase_frames is not None and args.structured is None:
        raise ValueError("--phase-frames requires --structured")


def _timecode_cmd(args: argparse.Namespace) -> int:
    """Timecode footage, or a synthetic stimulus, for sweep sessions, its lead-in and lead-out each holding
    the longest load a device wait allows (the stall guard), so no load the rig lets through outgrows it."""
    from syncsummoner.compose.locktake import LeadIn
    from syncsummoner.compose.render import RenderConfig
    from syncsummoner.compose.session import session_frames
    from syncsummoner.compose.stimulus import Coverage, Stimulus
    from syncsummoner.compose.timecode import write_timecoded
    from syncsummoner.device.loadtimes import stall_guard

    if (args.source is None) == (args.synthetic is None):
        raise SystemExit("give footage or --synthetic SEED, not both")
    config = RenderConfig.for_format(args.format, strip_px=args.strip_px)
    load_s = stall_guard(args.stall)
    lead, tail = session_frames(LeadIn(), config.fps, dry=False, load_s=load_s)
    source = args.source
    _validate_repetition(args)
    seconds = args.seconds
    if args.synthetic is not None:
        shot = {} if args.shot_frames is None else {"shot_frames": args.shot_frames}
        held = {"bw": Coverage().monochrome, "full": Coverage().full_colour}.get(args.colour)
        held = held or (Coverage().one_texture if args.one_texture else None)
        texture = {"coverage": held()} if held else {}
        if args.structured:
            shot.update(structured=args.structured, phase=args.phase_frames)
        source = Stimulus(
            seed=args.synthetic,
            width=config.width,
            height=config.height,
            repeat_shot=args.repeat_shot,
            **shot,
            **texture,
        )
        if source.structured:
            from syncsummoner.probe.regions import check_phases, guard_frames

            check_phases(source.key(), guard_frames(0))
        if args.periods is not None:
            if args.periods < 1 or seconds is not None:
                raise ValueError("give positive --periods instead of --seconds")
            seconds = args.periods * source.shot_frames / config.fps
    record = source.key() if isinstance(source, Stimulus) else {}
    if Path(args.out).suffix == ".ssr":
        from syncsummoner.compose.timecode import write_chart

        if not args.structured or not args.periods:
            raise ValueError(".ssr needs --structured and --periods")
        frames = write_chart(
            source,
            Path(args.out),
            config=config,
            periods=args.periods,
            lead=lead,
            tail=tail,
            predecessor_seed=args.predecessor_seed,
        )
        record["raster"] = {"version": 1, "predecessor_seed": args.predecessor_seed}
    else:
        if args.predecessor_seed is not None:
            raise ValueError("--predecessor-seed requires .ssr output")
        frames = write_timecoded(source, args.out, config=config, lead=lead, tail=tail, seconds=seconds)
    marker = Path(f"{args.out}.stimulus.json")
    if isinstance(source, Stimulus):
        marker.write_text(json.dumps(record, indent=1), encoding="utf-8")
    else:
        marker.unlink(missing_ok=True)
    print(f"{args.out}: {frames} frames, {lead} lead-in and {tail} lead-out frames, for a {load_s} s load")
    return 0


def _sweep_plan_cmd(args: argparse.Namespace) -> int:
    """Cut a program's covering sweep into locked takes one hold a level, from its measured hold."""
    from syncsummoner.compose.timecode import clip_layout
    from pyvmancer.midi import ParamKind, param_kind

    from syncsummoner.device.profile import PARAM_COUNT
    from syncsummoner.probe.locked import carried, joint, levels, plan_sweep, recorded, write_plan
    from syncsummoner.program import model
    from syncsummoner.program.gates import Gating, cover, representatives

    if stimulus_record(args.source).get("family"):
        raise ValueError("use sweep regions for a repeated stimulus")
    held = held_record(args.hold, args.program)
    frames = clip_layout(args.source).frames
    m = model(args.program)
    toggles = [p for p in range(1, PARAM_COUNT + 1) if param_kind(p) is ParamKind.TOGGLE]
    values = (
        {p: representatives(m, p, bits) for p, bits in m.resolution().items() if bits}
        if args.cover or args.joint
        else {}
    )
    if args.cover:
        states = recorded(json.loads(Path(args.cover).read_text(encoding="utf-8")), values)
    else:
        states = levels(cover(m, gating=Gating(m)))
    for selector, mover in (tuple(int(x) for x in pair.split(":")) for pair in args.joint):
        states = joint(states, selector, mover, values)
    states = carried(states, toggles)
    chunks = plan_sweep(states, settle=int(held["settle"]), hold=int(held["hold"]), frames=frames)
    path = write_plan(
        naming.plan_path(args.takes, slug(args.program)),
        chunks,
        program=args.program,
        response=held,
        source=args.source,
    )
    print(
        f"{args.program}: {len(states)} setpoints at a hold of {held['hold']} frames, "
        f"{len(chunks)} takes of {[c.frames for c in chunks]} frames; plan in {path}"
    )
    return 0


def stimulus_record(clip: str) -> dict:
    """Synthetic source description, empty for footage."""
    key = Path(f"{clip}.stimulus.json")
    return json.loads(key.read_text(encoding="utf-8")) if key.is_file() else {}


def _raster_colours(paths: list[str], body: slice) -> list[bool]:
    """Test RGB565 membership in the exact image of the 8-bit neutral axis."""
    import numpy as np

    from syncsummoner.device.playout import to_fb565
    from syncsummoner.raster import Raster

    rasters = [Raster(p) for p in paths]
    if not np.array_equal(rasters[0].records, rasters[1].records):
        raise ValueError("raster tile or shift schedules differ")
    axis = np.arange(256, dtype=np.float32) / 255
    neutral = np.zeros(65536, bool)
    neutral[
        np.frombuffer(to_fb565(np.broadcast_to(axis[:, None, None], (256, 1, 3)), limited_range=False), "<u2")
    ] = True
    tiles = np.unique(rasters[0].records[body, 0])
    return [any(not neutral[r.tiles[tile]].all() for tile in tiles) for r in rasters]


def _pair_cmd(args: argparse.Namespace) -> int:
    """Verify matching structured clips and report decoded luma differences per phase."""
    import numpy as np

    from syncsummoner.compose.timecode import clip_layout
    from syncsummoner.probe import decoded
    from syncsummoner.probe.effects import clip_kind

    records = [stimulus_record(path) for path in args.clips]
    if records[0].get("family") not in ("structured-v1", "fixed-v1") or records[0]["family"] != records[
        1
    ].get("family"):
        raise ValueError("both clips need the same repeated stimulus family")
    kinds = [clip_kind(r)[0] for r in records]
    specs = [{k: v for k, v in r["stimulus"].items() if k != "coverage"} for r in records]
    a, b = (clip_layout(path) for path in args.clips)
    if (
        len(set(kinds)) != 2
        or a != b
        or specs[0] != specs[1]
        or records[0].get("raster") != records[1].get("raster")
        or records[0].get("phases") != records[1].get("phases")
    ):
        raise ValueError("expected matching bw and colour clips with identical timing, seed and motion")
    spec = decoded.Spec(strip_px=args.strip_px)
    clips = [decoded.features(path, spec, workers=args.workers) for path in args.clips]
    codes = np.arange(-a.lead, a.frames + a.tail) % (1 << spec.bits)
    if not np.array_equal(clips[0].times, clips[1].times) or any(
        not np.array_equal(c.codes, codes) for c in clips
    ):
        raise ValueError("frame timestamps or timecode strips disagree")
    period = specs[0]["shot_frames"]
    if not a.frames or a.frames % period:
        raise ValueError("expected complete periods")
    body = slice(a.lead, a.lead + a.frames)
    samples = [c.luma[body] for c in clips]
    if records[0].get("raster"):
        colour = _raster_colours(args.clips, body)
    else:
        colour = [np.any(c.small[body, 1:] != 128) for c in clips]
    if colour != [k == "colour" for k in kinds]:
        raise ValueError("decoded chroma disagrees with the stimulus records")
    error = np.empty(a.frames)
    for start in range(0, a.frames, period):
        span = slice(start, start + period)
        error[span] = np.abs(samples[0][span].astype(np.int16) - samples[1][span]).mean(axis=(1, 2))
    per_phase = {
        name: float(error.reshape(-1, period)[:, start:end].mean())
        for name, (start, end) in records[0].get("phases", {"shot": (0, period)}).items()
    }
    print(
        json.dumps(
            {"clips": dict(zip(kinds, args.clips)), "periods": a.frames // period, "luma_mae": per_phase},
            indent=2,
        )
    )
    return 0


def bar_edges(source: str, audio: str | None, shot: int | None, fps: float) -> Any:
    """The track's bar frames a clip with no shots places its settings on; None for a clip with shots."""
    if shot is not None:
        return None
    if not audio:
        raise SystemExit(f"{source} has no shots, so its settings sit on the track's bars: pass --audio")
    return downbeat_frames(audio, fps)


def clip_ti(luma: Any, lead: int, tail: int) -> Any:
    """TI of each clip frame against the frame played before it, the lead-in's last for the first."""
    from syncsummoner.aesthetics.survival import information

    return information(luma[lead - 1 : len(luma) - tail])[1][1:]


def downbeat_frames(audio: str, fps: float) -> Any:
    """The track's downbeats as clip frames, the clip played from the track's start."""
    import numpy as np

    from syncsummoner.compose.features import beat_track, downbeat_times, load_audio, onset_strength

    y, sr = load_audio(audio)
    hop = 512
    env = onset_strength(y, sr, hop=hop)
    beats, _ = beat_track(env, sr / hop)
    return np.rint(downbeat_times(beats, env, sr / hop) * fps).astype(np.int64)


def _region_source(args: argparse.Namespace, config: Any, settle: int) -> tuple:
    """Use synthetic shot geometry directly, decoding activity only for real footage."""
    from syncsummoner.compose.timecode import clip_layout
    from syncsummoner.probe import decoded
    from syncsummoner.probe.regions import check_phases, guard_frames

    ti = None
    layout = clip_layout(args.source)
    record_key = stimulus_record(args.source)
    shot = int(record_key["stimulus"]["shot_frames"]) if record_key else None
    if shot is None:
        clip = decoded.features(args.source, decoded.Spec.of(config), workers=args.workers)
        ti = clip_ti(clip.luma, layout.lead, layout.tail)
    edges = bar_edges(args.source, args.audio, shot, config.fps)
    guard = guard_frames(settle)
    if record_key.get("family") == "structured-v1":
        check_phases(record_key, guard)
        guard = record_key["phases"]["settle"][1]
    return layout.frames, shot, ti, edges, guard, record_key if record_key.get("family") else {}


def _sweep_regions_cmd(args: argparse.Namespace) -> int:
    """Plan a program's region sweep: Sobol settings in each regime, each held as the follow test needs."""
    import numpy as np
    from pyvmancer.midi import ParamKind, param_kind

    from syncsummoner.compose import relocks
    from syncsummoner.compose.session import session_frames
    from syncsummoner.compose.render import RenderConfig
    from syncsummoner.device.profile import PARAM_COUNT
    from syncsummoner.probe.locked import joint, write_plan
    from syncsummoner.probe.regions import (
        allot,
        chunks_of,
        design,
        distinct,
        fill,
        region_dims,
        regimes,
        second_order,
        shot_slots,
        slots,
        without_bypass,
    )
    from syncsummoner.program import model
    from syncsummoner.program.gates import representatives

    config = RenderConfig.for_format(args.format, strip_px=args.strip_px)
    held = (
        held_record(args.hold, args.program)
        if args.hold
        else {"program": args.program, "settle": 0, "measured": False}
    )
    record = json.loads(Path(args.cover).read_text(encoding="utf-8"))
    frames, shot, ti, edges, guard, structured = _region_source(args, config, int(held["settle"]))
    m = model(args.program)
    ends = session_frames(relocks.lead_in(args.program), config.fps, dry=m.bypass() is not None)
    overhead_s = sum(ends) / config.fps + config.tail_s
    values = {p: representatives(m, p, bits) for p, bits in m.resolution().items() if bits}
    states = np.asarray(record["states"], dtype=np.int64)
    chosen = regimes(record)
    kept = without_bypass(values, m.bypass())
    dims = region_dims(record, kept)
    extra = np.zeros((0, PARAM_COUNT), dtype=np.int64)
    for selector, mover in (tuple(int(x) for x in pair.split(":")) for pair in args.joint):
        extra = np.r_[extra, joint(states[chosen[:1]], selector, mover, values)[1:]]
    if shot is None and args.budget_s is not None:
        placed = slots(ti, edges, guard=guard, budget_s=args.budget_s, overhead_s=overhead_s, fps=config.fps)
        room = max(len(placed) - len(extra) - sum(not d for d in dims), 0)
        counts = [
            min(n, distinct(d, kept)) if d else 1 for n, d in zip(allot(room, [len(d) for d in dims]), dims)
        ]
    else:
        caps = [distinct(d, kept) for d in dims]
        counts = (
            [min(second_order(len(d)), c) for d, c in zip(dims, caps)]
            if args.settings is None
            else fill(args.settings - len(extra), [len(d) for d in dims], caps)
        )
        limit = sum(counts) + len(extra)
        placed = (
            shot_slots(shot, frames, guard=guard, limit=limit)
            if shot is not None
            else slots(ti, edges, guard=guard, overhead_s=overhead_s, fps=config.fps, limit=limit)
        )
    every = np.concatenate(
        [
            design(states[i], d, kept, n, args.seed + k)
            for k, (i, d, n) in enumerate(zip(chosen, dims, counts))
        ]
        + [extra]
    )
    capacity, placed = len(placed), placed[: len(every)]
    toggles = [p for p in range(1, PARAM_COUNT + 1) if param_kind(p) is ParamKind.TOGGLE]
    chunks = chunks_of(every, placed, settle=int(held["settle"]), toggles=toggles)
    hold = np.array([s.hold for s in placed])
    regions = {
        "settings": int(len(every)),
        "capacity": capacity,
        "per_regime": dict(zip((str(i) for i in chosen), counts)),
        "dims": dict(zip((str(i) for i in chosen), dims)),
        "joint": int(len(extra)),
        "guard_frames": guard,
        "hold_frames": {"min": int(hold.min()), "median": float(np.median(hold)), "max": int(hold.max())},
        "budget_s": args.budget_s,
        "shot_frames": shot,
        **({"structured": structured} if structured else {}),
        "rig_s": float(sum(c.frames for c in chunks) / config.fps + overhead_s),
        "seed": args.seed,
    }
    path = write_plan(
        naming.plan_path(args.takes, slug(args.program)),
        chunks,
        program=args.program,
        response=held,
        source=args.source,
        regions=regions,
    )
    print(
        f"{args.program}: {regions['settings']} settings ({regions['per_regime']} by regime, "
        f"{len(extra)} joint) of {capacity} the budget holds, "
        f"hold {regions['hold_frames']} frames after a guard of {guard}, {len(chunks)} takes, "
        f"{regions['rig_s']:.0f} s of rig time; plan in {path}"
    )
    return 0


def _predecessors_cmd(args: argparse.Namespace) -> int:
    """Replay selected states as independent, position-balanced loads."""
    import numpy as np

    from syncsummoner.compose.timecode import clip_layout
    from syncsummoner.device.profile import toggle_slots
    from syncsummoner.probe import locked, regions

    chunks, original = locked.read_plan(args.plan)
    orders = regions.predecessor_orders(args.target, args.predecessors)
    states = {c.first + i: state for c in chunks for i, state in enumerate(c.states)}
    selected = np.unique(orders)
    if not set(selected).issubset(states):
        raise ValueError("unknown setpoint in predecessor design")
    if len(np.unique([states[k] for k in selected], axis=0)) != len(selected):
        raise ValueError("predecessors and target need distinct control vectors")
    stimulus = stimulus_record(args.source)
    if stimulus.get("family") != "structured-v1":
        raise ValueError("predecessor comparison needs a structured chart")
    settle = max(c.settle for c in chunks)
    regions.check_phases(stimulus, regions.guard_frames(settle))
    guard = stimulus["phases"]["settle"][1]
    period = stimulus["stimulus"]["shot_frames"]
    if clip_layout(args.source).frames != period * orders.shape[1]:
        raise ValueError(f"predecessor chart requires --periods {orders.shape[1]}")
    placed = [regions.Slot(0, k * period, guard, period - guard) for k in range(orders.shape[1])]
    program = original["program"]
    for i, order in enumerate(orders):
        parts = regions.chunks_of(
            np.stack([states[k] for k in order]), placed, settle=settle, toggles=toggle_slots()
        )
        path = naming.plan_path(Path(args.takes) / f"load-{i}", slug(program))
        path.parent.mkdir(parents=True, exist_ok=True)
        locked.write_plan(
            path,
            parts,
            program=program,
            response=original["response"],
            source=args.source,
            regions={"structured": stimulus, "shot_frames": period, "guard_frames": guard},
            order=order.tolist(),
        )
        print(f"{i+1}/{len(orders)} {path} {order.tolist()}")
    return 0


def take_path(directory: str | Path, program: str, chunk: int) -> Path:
    """Where chunk ``chunk`` of ``program``'s sweep is recorded in a takes directory."""
    return naming.take_path(directory, slug(program), chunk)


def _structured(said: dict, settle: int | None = None) -> dict:
    """Check the planned structured stimulus against the clip played on the rig."""
    from syncsummoner.probe.locked import SweepError

    key = stimulus_record(said["source"])
    planned = (said.get("regions") or {}).get("structured", {})
    if planned != (key if key.get("family") else {}):
        raise SweepError("structured stimulus changed or missing from plan; run sweep regions again")
    if planned and settle is not None:
        from syncsummoner.probe.regions import check_phases, guard_frames

        required = guard_frames(settle)
        if planned["family"] == "fixed-v1":
            guard = said["regions"].get("guard_frames")
            if not isinstance(guard, int) or guard < required:
                raise SweepError(f"fixed shot needs a guard of at least {required} frames")
        else:
            check_phases(planned, required)
    return planned


def capture_plan(plan: str | Path, config: Any, chunk: int | None = None, attempt: int = 1) -> list[dict]:
    """Capture a plan's chunks back to back as one session, or one chunk alone, beside the plan.

    Each take's attempt record is kept in its ``.meta.json`` under ``attempt-N``; the records are returned.
    """
    from syncsummoner.probe.locked import capture, read_plan

    chunks, said = read_plan(plan)
    picked = range(len(chunks)) if chunk is None else [chunk]
    _structured(said, max(chunks[k].settle for k in picked))
    outs = [take_path(Path(plan).parent, said["program"], k) for k in picked]
    previous = naming.attempt_key(attempt - 1)
    full_lead = attempt > 1 and any(
        naming.read_record(naming.meta_path(out))
        .get(previous, {})
        .get("fault", "")
        .startswith("LeadInTimeError:")
        for out in outs
    )
    if full_lead:
        LOG.info("%s: retrying with the full encoded lead-in after a setup timeout", said["program"])
    records = capture(
        config,
        [chunks[k] for k in picked],
        outs,
        program=said["program"],
        clip=said["source"],
        full_lead=full_lead,
    )
    for k, out, record in zip(picked, outs, records):
        meta = naming.meta_path(out)
        kept = naming.read_record(meta)
        kept[naming.attempt_key(attempt)] = record
        meta.write_text(json.dumps(kept, indent=1, default=str), encoding="utf-8")
        LOG.info("%s chunk %d: %s", said["program"], k, record.get("fault", "captured"))
    return records


def _sweep_cmd(args: argparse.Namespace) -> int:
    """Capture a plan's chunks back to back as one session, or one chunk alone; 2 on any take's fault."""
    from syncsummoner.compose.render import RenderConfig

    config = RenderConfig.for_format(
        args.format, strip_px=args.strip_px, source_host=args.source_host, stall_s=args.stall
    )
    records = capture_plan(args.plan, config, args.chunk, args.attempt)
    return 2 if any("fault" in r for r in records) else 0


def _smoke_cmd(args: argparse.Namespace) -> int:
    """A few frames toggling one parameter, captured as a sweep is, then landed from its wire alone."""
    import numpy as np

    from syncsummoner.compose.evidence import START
    from syncsummoner.compose.locktake import landing
    from syncsummoner.device.wire import load_wire
    from syncsummoner.probe.locked import plan_sweep, read_plan, write_plan

    chunks, said = read_plan(args.plan)
    states = np.tile(np.asarray(chunks[0].states[0], dtype=np.int64), (args.states, 1))
    states[0::2, args.param - 1], states[1::2, args.param - 1] = args.values
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = write_plan(
        naming.plan_path(out, slug(said["program"])),
        plan_sweep(states, settle=0, hold=args.hold, frames=args.states * args.hold),
        **{k: v for k, v in said.items() if k != "regions"},
    )
    code = _sweep_cmd(argparse.Namespace(**{**vars(args), "plan": str(plan), "chunk": 0, "attempt": 1}))
    wire = load_wire(take_path(str(out), said["program"], 0))
    shift, latch, landed = landing(wire, 1e9 / 30.0)
    latch = latch[wire["sends"]["target"] > START] if "sends" in wire else latch
    print(f"{said['program']}: device frames lead clip frames by {shift.lo}..{shift.hi}")
    print(f"{said['program']}: {landed.summary()}")
    for row in landed.rows:
        window = latch[row["sent"]].tolist() if row["sent"] >= 0 else None
        print(
            f"  target {row['target']:4d} P{row['param']}={row['value']:4d}: "
            f"device {window}, clip {row['first']}..{row['last']}"
        )
    return code or (0 if landed.ok and shift.exact else 3)


def _restagger_cmd(args: argparse.Namespace) -> int:
    """Rewrite plans so each setpoint's writes go one a frame, the original kept beside each."""
    from syncsummoner.probe.locked import read_plan, restaggered, write_plan

    for path in map(Path, args.plans):
        chunks, said = read_plan(path)
        kept = path.with_name(path.name + ".unstaggered")
        if not kept.exists():
            path.replace(kept)
        write_plan(path, [restaggered(c) for c in chunks], **said)
        LOG.info("%s: %d takes restaggered, the original kept as %s", path, len(chunks), kept.name)
    return 0


def settled_by(
    chunk: Any, program: str, hold: str | None, plan: str, *, measured: bool = True
) -> tuple[Any, dict]:
    """``chunk`` with the settle a ``probe hold`` record measured, else its plan's; where it came from, and
    whether it was measured: a plan made with no hold record (``measured`` false) waited none."""
    from dataclasses import replace  # pylint: disable=import-outside-toplevel

    if hold is None:
        return chunk, {"frames": int(chunk.settle), "source": str(plan), "measured": bool(measured)}
    held = held_record(hold, program)
    settle = int(held["settle"])
    return replace(chunk, settle=settle), {"frames": settle, "source": str(hold), "measured": True}


def collect_plan(
    plan: str | Path,
    chunk: int,
    config: Any,
    *,
    hold: str | None = None,
    settle: dict | None = None,
    workers: int | None = None,
) -> dict:
    """Judge one captured take of a plan and keep its archive rows beside it; the collect summary.

    Its rows wait the settle a ``probe hold`` record measured (``hold``), else ``settle`` as another take's
    evidence recorded it, else the plan's.
    """
    from dataclasses import replace  # pylint: disable=import-outside-toplevel

    from syncsummoner.probe.locked import collect, read_plan

    chunks, said = read_plan(plan)
    take = take_path(Path(plan).parent, said["program"], chunk)
    measured = said.get("response", {}).get("measured", True)
    if settle is not None and hold is None:
        picked, settle = replace(chunks[chunk], settle=int(settle["frames"])), dict(settle)
    else:
        picked, settle = settled_by(chunks[chunk], said["program"], hold, str(plan), measured=measured)
    _structured(said, picked.settle)
    return collect(take, picked, clip=said["source"], config=config, workers=workers, settle=settle)


def _sweep_collect_cmd(args: argparse.Namespace) -> int:
    """Judge one captured sweep take and keep its archive rows beside it."""
    from syncsummoner.compose.render import RenderConfig

    config = RenderConfig.for_format(args.format, strip_px=args.strip_px)
    summary = collect_plan(args.plan, args.chunk, config, hold=args.hold, workers=args.workers)
    print(json.dumps(summary, indent=1))
    return 0 if summary["evidence_ok"] else 1


def settle_measured(take: str | Path) -> bool:
    """Whether a collected take's rows waited a measured settle, as its evidence report records."""
    report = naming.read_record(naming.evidence_path(take))
    return bool(report.get("settle", {}).get("measured", True))


def take_settings(befores: list[dict]) -> list[dict]:
    """The settings a program's takes ran under, as each recorded them."""
    from syncsummoner.probe.environment import settings_digest  # pylint: disable=import-outside-toplevel

    if not befores or any("settings" not in b for b in befores):
        raise ValueError(
            "the takes recorded no device settings: give the rig's settings export with --settings"
        )
    if len({settings_digest(b["settings"]) for b in befores}) != 1:
        raise ValueError("the takes ran under different device settings")
    return list(befores[0]["settings"])


def commit_plan(
    plan: str | Path,
    archive_dir: str | Path,
    config: Any,
    *,
    settings: list[dict] | None = None,
    registry: str | Path | None = None,
    sources: str | None = None,
    found_environment: bool = False,
) -> dict:
    """Join the collected takes of ``plan`` into the archive at ``archive_dir``; the committed listing.

    ``settings`` stand in for the device settings the takes recorded; the class is keyed in ``registry``.
    """
    from syncsummoner.device.playout import file_digest

    from syncsummoner.compose.timecode import clip_layout
    from syncsummoner.probe import decoded
    from syncsummoner.probe.archive import FrameArchive
    from syncsummoner.probe.environment import Environment, Registry
    from syncsummoner.probe.locked import commit_sweep, read_plan

    chunks, said = read_plan(plan)
    structured = _structured(said)
    program = said["program"]
    takes = [take_path(Path(plan).parent, program, k) for k in range(len(chunks))]
    unmeasured = [str(t) for t in takes if not settle_measured(t)]
    if unmeasured:
        raise ValueError(
            f"{program}'s rows in {unmeasured} waited no measured settle: measure the program's hold with "
            "`probe hold` and collect them again with --hold"
        )
    metas = [json.loads(naming.meta_path(t).read_text(encoding="utf-8")) for t in takes]
    good = [next(a for _, a in sorted(m.items()) if "fault" not in a) for m in metas]
    firmware = {str(a["before"]["firmware"]) for a in good}
    if len(firmware) != 1:
        raise ValueError(f"{program}'s takes ran on firmware {sorted(firmware)}")
    settings = list(settings) if settings is not None else take_settings([a["before"] for a in good])
    keys = keying.session_keys(
        [program],
        environment=Environment.from_device(firmware.pop(), config.timing, settings),
        registry=Registry.load(registry),
        library=keying.library_of(sources),
        found=found_environment,
        settings=settings,
        reason="probe sweep commit --found-environment",
        program_ids={program: info["id"]} if (info := good[0].get("program_info") or {}).get("id") else None,
    )
    archive = FrameArchive(archive_dir)
    archive.directory.mkdir(parents=True, exist_ok=True)
    clip = Path(said["source"])
    shown = archive.directory / clip.name
    digest = file_digest(clip)
    if any(a.get("raster_sha256", digest) != digest for a in good):
        raise ValueError("raster differs from the uploaded stimulus")
    if not shown.exists():
        shown.symlink_to(clip.resolve())
    elif not shown.samefile(clip) and file_digest(shown) != digest:
        raise ValueError("archive already contains a different stimulus with this name")
    total = int(decoded.features(clip, decoded.Spec.of(config)).small.shape[0])
    stimulus = {
        **structured,
        "kind": "footage",
        "clip": clip.name,
        "sha256": digest,
        "frames": total,
        "fps": config.fps,
        "bits": config.bits,
        "strip_px": config.strip_px,
        "lead": clip_layout(clip).lead,
        "source": str(clip),
    }
    return commit_sweep(
        archive,
        program,
        keys.key(program),
        takes,
        chunks,
        width=config.width,
        height=config.height,
        fps=config.fps,
        program_info=good[0].get("program_info"),
        stimulus=stimulus,
        environment=keys.record(),
    )


def _sweep_commit_cmd(args: argparse.Namespace) -> int:
    """Join a program's collected sweep takes into its archive, keyed on content and environment class."""
    from syncsummoner.compose.render import RenderConfig

    meta = commit_plan(
        args.plan,
        args.archive,
        RenderConfig.for_format(args.format, strip_px=args.strip_px),
        settings=keying.read_settings(args.settings) if args.settings else None,
        registry=args.registry,
        sources=args.sources,
        found_environment=args.found_environment,
    )
    print(
        json.dumps({k: meta[k] for k in ("program", "frames", "measured", "key_material", "video")}, indent=1)
    )
    return 0


def _add_commit_args(commit: argparse.ArgumentParser) -> None:
    commit.add_argument("--archive", required=True)
    commit.add_argument(
        "--settings",
        help="the rig's settings export, for takes that recorded none (device JSON or entry list)",
    )
    keying.add_args(commit)
    commit.set_defaults(func=_sweep_commit_cmd)


def _add_timecode(probe_sub: Any) -> Any:
    stamp = probe_sub.add_parser(
        "timecode", help="timecode footage for sweep sessions, sized by the stall guard"
    )
    stamp.add_argument("source", nargs="?", help="the footage")
    stamp.add_argument(
        "--synthetic", type=int, metavar="SEED", help="a synthetic moving stimulus from this seed"
    )
    mode = stamp.add_mutually_exclusive_group()
    mode.add_argument("--repeat-shot", type=int, help="repeat the selected zero-based synthetic shot")
    mode.add_argument(
        "--structured",
        type=int,
        metavar="GUARD",
        help="repeat a structured chart with GUARD frames for writes and settling",
    )
    stamp.add_argument("--predecessor-seed", type=int, help="replace only the first chart of each .ssr pair")
    stamp.add_argument("--phase-frames", type=int, help="duration of each still and post-cut interval")
    stamp.add_argument("--periods", type=int, help="number of complete repeated shots")
    stamp.add_argument("--seconds", type=float, help="the clip's length; a stimulus needs one")
    stamp.add_argument(
        "--shot-frames", type=int, help="a stimulus's shot length; each sweep setting spans whole shots"
    )
    stamp.add_argument(
        "--one-texture", action="store_true", help="every shot the same texture, only its motion drawn"
    )
    stamp.add_argument(
        "--colour",
        choices=("bw", "full"),
        help="one texture in black and white, or in untinted colour as wide as the gamut holds",
    )
    stamp.add_argument(
        "--out", required=True, help="output clip (.ssr for native structured chart playback, .mkv for video)"
    )
    stamp.set_defaults(func=_timecode_cmd)
    pair = probe_sub.add_parser("pair", help="verify paired repeating clips and compare decoded luma")
    pair.add_argument("clips", nargs=2)
    pair.add_argument("--strip-px", type=int, default=8)
    pair.add_argument("--workers", type=int)
    pair.set_defaults(func=_pair_cmd)
    return stamp


def _add_smoke(sweep_sub: Any) -> Any:
    smoke = sweep_sub.add_parser(
        "smoke", help="capture a few seconds toggling one parameter and land every write by command order"
    )
    smoke.add_argument("plan", help="a sweep plan of the program, for its start state, clip and program")
    smoke.add_argument("--param", type=int, required=True, help="the 1-based parameter toggled")
    smoke.add_argument(
        "--values", type=int, nargs=2, required=True, help="the two device values toggled between"
    )
    smoke.add_argument("--states", type=int, default=8, help="settings, each held --hold frames")
    smoke.add_argument("--hold", type=int, default=8)
    smoke.add_argument("--out", required=True, help="where the plan and take go")
    smoke.add_argument("--source-host", help="ssh target driving playout and the HDMI link")
    smoke.set_defaults(func=_smoke_cmd)
    restagger = sweep_sub.add_parser("restagger", help="spread each setpoint's writes one a frame in plans")
    restagger.add_argument("plans", nargs="+")
    restagger.set_defaults(func=_restagger_cmd)
    return smoke


def _add_predecessors(sweep_sub):
    """Register balanced repeated settings."""
    repeat = sweep_sub.add_parser("predecessors", help="balance preceding settings across separate loads")
    repeat.add_argument("plan", help="original sweep plan providing the control vectors")
    repeat.add_argument("--source", required=True, help="structured chart with two periods per predecessor")
    repeat.add_argument("--takes", required=True, help="parent directory for the independent loads")
    repeat.add_argument("--target", required=True, type=int, help="setpoint to revisit")
    repeat.add_argument(
        "--predecessors", required=True, type=int, nargs="+", help="setpoints to visit before the target"
    )
    repeat.set_defaults(func=_predecessors_cmd)


def add_parsers(probe_sub: Any) -> None:
    """The ``probe hold``, ``probe timecode`` and ``probe sweep`` commands."""
    hold = probe_sub.add_parser("hold", help="each program's settle and archive hold from locked takes")
    hold.add_argument("takes", nargs="+")
    hold.add_argument("--source", required=True, help="the timecoded clip the takes played")
    hold.add_argument("--out", default=".", help="where hold-<program>.json goes")
    stamp = _add_timecode(probe_sub)
    sweep = probe_sub.add_parser(
        "sweep", help="an archive sweep as locked takes: plan, capture, collect, commit"
    )
    sweep_sub = sweep.add_subparsers(dest="sweep_cmd", required=True)
    plan = sweep_sub.add_parser("plan", help="cut a program's covering sweep into takes")
    plan.add_argument("program")
    plan.add_argument("--hold", required=True, help="the program's hold-<program>.json")
    plan.add_argument("--source", required=True, help="the timecoded clip the takes will play")
    plan.add_argument("--takes", required=True, help="the sweep's takes directory")
    plan.add_argument(
        "--structural", action="store_true", help="accepted for scripts: every cover is by observability"
    )
    plan.add_argument("--cover", help="a cover as `program cover --json` wrote it, in place of searching one")
    plan.add_argument(
        "--joint",
        action="append",
        default=[],
        metavar="SELECTOR:MOVER",
        help="also hold SELECTOR at each setting with a MOVER move under each (repeatable)",
    )
    plan.set_defaults(func=_sweep_plan_cmd)
    regions = sweep_sub.add_parser(
        "regions", help="plan a region sweep: Sobol settings per regime, held to judge motion"
    )
    regions.add_argument("program")
    regions.add_argument("--cover", required=True, help="a cover as `program cover --json` wrote it")
    regions.add_argument(
        "--hold",
        help="the program's hold-<program>.json; without one each setting's guard is its landing window "
        "alone, and its takes' rows must be collected again with a measured hold before they are committed",
    )
    regions.add_argument("--source", required=True, help="the timecoded clip the takes will play")
    regions.add_argument(
        "--audio", help="the track the clip is scored to, for its bars; needed only for a clip with no shots"
    )
    regions.add_argument("--takes", required=True, help="the sweep's takes directory")
    size = regions.add_mutually_exclusive_group()
    size.add_argument(
        "--budget-s",
        type=float,
        help="rig seconds the program's takes may use; without it or --settings each regime gets the "
        "settings a second-order model of its parameters needs, at most their distinct settings",
    )
    size.add_argument(
        "--settings",
        type=int,
        help="settings the program's takes hold, joint moves among them, shared by its regimes",
    )
    regions.add_argument("--seed", type=int, default=0, help="seed of the scrambled Sobol design")
    regions.add_argument("--joint", action="append", default=[], metavar="SELECTOR:MOVER", help="as for plan")
    regions.set_defaults(func=_sweep_regions_cmd)
    _add_predecessors(sweep_sub)
    smoke = _add_smoke(sweep_sub)
    run = sweep_sub.add_parser(
        "capture", help="capture a plan's takes back to back on the rig, its program loaded once"
    )
    run.add_argument("plan")
    run.add_argument("--chunk", type=int, help="capture only this take, alone, as for a recapture")
    run.add_argument("--attempt", type=int, default=1)
    run.add_argument("--source-host", help="ssh target driving playout and the HDMI link")
    run.set_defaults(func=_sweep_cmd)
    gather = sweep_sub.add_parser("collect", help="judge one captured take and keep its archive rows")
    gather.add_argument("plan")
    gather.add_argument("--chunk", type=int, required=True)
    gather.add_argument("--hold", help="a hold-<program>.json whose measured settle overrides the plan's")
    gather.set_defaults(func=_sweep_collect_cmd)
    commit = sweep_sub.add_parser("commit", help="join a program's collected takes into its archive")
    commit.add_argument("plan")
    _add_commit_args(commit)
    for node in (hold, stamp, plan, regions, run, smoke, gather, commit):
        node.add_argument("--format", default="1080p30", help="the session format")
        node.add_argument("--strip-px", type=int, default=8, help="rows of timecode strip along the bottom")
    for node in (hold, plan, regions, run, gather, commit):
        node.add_argument("--workers", type=int, help="decoders at once")
    hold.set_defaults(func=_hold_cmd)
