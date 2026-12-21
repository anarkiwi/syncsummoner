"""Held-out visual prediction from attributed temporal sidecars."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from syncsummoner.compose.horizons import Direct, adaptive, examples, initial_expert
from syncsummoner.aesthetics.prediction import heldout_bits, mixture_bits, switching_bits
from syncsummoner.device.profile import PARAM_COUNT, PARAM_MAX
from syncsummoner.progress import track


@dataclass
class Trace:
    """One recording, with frame indices relative to the timecoded clip body."""

    program: str
    source: str
    key: str
    times: np.ndarray
    spans: np.ndarray
    values: np.ndarray
    landings: np.ndarray
    events: dict
    clips: set
    seeds: set
    frames: np.ndarray
    audio: Path | None
    states: np.ndarray | None
    selected: np.ndarray


def _markers(indices, count):
    mask = np.zeros(count, bool)
    if len(indices):
        at = np.asarray(indices)
        if at.ndim != 1 or at.dtype.kind not in "iu" or np.any((at < 0) | (at >= count)):
            raise ValueError("event indices must be clip frame numbers")
        mask[at] = True
    return mask


def _segments(spec, source, count):
    labels, seeds = set(), set()
    selected, starts = np.zeros((2, count), bool)
    for part in spec.get("segments", [{}]):
        start, stop = part.get("start", 0), part.get("stop", count)
        if not 0 <= start < stop <= count or selected[start:stop].any():
            raise ValueError("expected disjoint, nonempty segments within the clip")
        starts[start] = True
        selected[start:stop] = True
        labels.add(str(part.get("clip", source)))
        if "seed" in part:
            seeds.add(str(part["seed"]))
    if not labels:
        raise ValueError("no selected segments")
    return labels, seeds, selected, starts


def load_trace(root: Path, spec: dict) -> Trace:
    """Apply exclusions before forming histories, including any precomputed longer lags."""
    path = root / spec["take"]
    with np.load(path, allow_pickle=False) as saved:
        if int(saved["version"]) != 2 or not bool(saved["evidence_ok"]):
            raise ValueError(f"{path}: need v2 temporal measurements with passing evidence")
        times, spans = np.asarray(saved["times"]), np.asarray(saved["spans"])
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("expected increasing source timestamps")
        n = len(times)
        source = str(saved["source_key"])
        labels, seeds, selected, starts = _segments(spec, source, n)
        for key in ("source_seed", "predecessor_seed"):
            if seed := str(saved.get(key, "")):
                seeds.add(seed)
        states = None
        if "planned" in saved or "initial" in saved:
            if "planned" not in saved or "initial" not in saved:
                raise ValueError("incomplete control plan")
            delta, initial = np.asarray(saved["planned"]), np.asarray(saved["initial"])
            if (
                delta.shape != (n, PARAM_COUNT)
                or initial.shape != (PARAM_COUNT,)
                or delta.dtype.kind != "i"
                or initial.dtype.kind not in "iu"
            ):
                raise ValueError("expected a signed 12-slot plan and initial state")
            states = (initial + np.cumsum(delta, axis=0)) / PARAM_MAX
            if np.any((states < 0) | (states > 1)):
                raise ValueError("planned controls outside 10-bit range")
        landings = np.asarray(saved["landings"])
        valid = selected & saved["valid"] & (landings >= 0)
        events = {k: _markers(spec.get(k, []), n) for k in ("source_cuts", "settings", "edits")}
        events["landings"] = landings > 0
        for mask in events.values():
            mask &= selected
        starts[1:] |= ~valid[:-1]
        starts |= saved["breaks"] | events["edits"] | ~valid
        values = np.concatenate((np.asarray(saved["changes"])[:, None], saved["longer"]), axis=1).mean(
            axis=-1
        )
        index = np.arange(n)
        age = index - np.maximum.accumulate(np.where(starts, index, 0))
        if (
            spans.ndim != 1
            or spans.size == 0
            or spans[0] != 1
            or np.any(np.diff(spans) <= 0)
            or values.shape != (n, len(spans), 3)
        ):
            raise ValueError("invalid temporal spans or changes")
        values[age[:, None] < spans] = np.nan
        return Trace(
            str(saved["program"]),
            source,
            str(saved["take_key"]),
            times,
            spans,
            values,
            landings,
            events,
            labels,
            seeds,
            np.asarray(saved["source_frame"])[selected],
            root / spec["audio"] if spec.get("audio") else None,
            states,
            selected,
        )


def _vectors(traces):
    for trace in traces:
        if trace.states is None:
            raise ValueError("settings split requires planned controls")
        yield from map(tuple, trace.states[trace.selected])


def check_split(train, test, *, split="strict"):
    """Reject repeated recordings and any overlap between training and evaluation groups."""
    if not train or not test:
        raise ValueError("supply both training and held-out recordings")
    all_takes = train + test
    if len({t.key for t in all_takes}) != len(all_takes):
        raise ValueError("supply one entry per recording")
    if any(not np.array_equal(t.spans, train[0].spans) for t in all_takes):
        raise ValueError("inconsistent temporal spans")
    if split not in ("strict", "loads", "stimuli", "settings"):
        raise ValueError("unknown forecast split")
    if split != "strict" and len({t.program for t in all_takes}) != 1:
        raise ValueError("within-program splits require one program")
    if split == "settings":
        if not set(_vectors(train)).isdisjoint(_vectors(test)):
            raise ValueError("overlapping control vectors across training and test")
        return
    if split == "loads":
        return
    for a in train:
        for b in test:
            if (split == "strict" and a.program == b.program) or a.clips & b.clips or a.seeds & b.seeds:
                raise ValueError("training and test overlap groups required to be disjoint by the split")
            if a.source == b.source and np.intersect1d(a.frames, b.frames, assume_unique=True).size:
                raise ValueError("overlapping source frames across training and test")


def _summary(models, mask):
    eligible = mask & np.isfinite(models["marginal"])
    count = int(eligible.sum())
    return {
        "events": count,
        "bits": {name: float(values[eligible].mean()) for name, values in models.items()} if count else {},
    }


def _test_report(trace, models):
    out = {
        "program": trace.program,
        "take_key": trace.key,
        "source_key": trace.source,
        "selected": int(trace.frames.size),
        **_summary(models, np.ones(len(trace.times), bool)),
    }
    out["labels"] = {
        key: {"marked": int(mask.sum()), **_summary(models, mask)} for key, mask in trace.events.items()
    }
    if trace.audio is not None:
        from syncsummoner.compose.features import analyze_audio, load_audio
        from syncsummoner.compose.temporal_audio import audio_report

        audio = analyze_audio(*load_audio(trace.audio), rng=np.random.default_rng(0))
        out["audio"] = audio_report(audio, trace.times, models["mixture"])
        out["switching_audio"] = audio_report(audio, trace.times, models["switching"])
    return out


def evaluate(manifest: Path, *, order: int = 3, bins: int = 8) -> dict:
    """Score each lag independently. On the frame target also compare prior multiscale changes."""
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    train, test = ([load_trace(manifest.parent, r) for r in spec[k]] for k in ("train", "test"))
    if "horizons" in spec:
        split = spec.get("split", "strict")
        check_split(train, test, split=split)
        return direct_report(
            train,
            test,
            spec["horizons"],
            split=split,
            period=spec.get("period"),
            initialize=spec.get("initialize", False),
        )
    check_split(train, test)
    traces = train + test
    sizes = [len(t.times) for t in traces]
    values = np.concatenate([t.values for t in traces])
    controls = np.concatenate([t.landings for t in traces])
    controls[controls < 0] = 0
    mask = np.arange(len(values)) < sum(sizes[: len(train)])
    past = np.full_like(values[:, 1:, 1], np.nan)
    past[1:] = values[:-1, 1:, 1]
    report = {"bins": bins, "order": order, "train": [t.program for t in train], "lags": {}}
    for i, span in enumerate(track(train[0].spans, desc="held-out prediction", unit="lag")):
        models = heldout_bits(
            values[:, i, 1],
            values[:, i, 0],
            controls,
            mask,
            ~mask,
            order=order,
            bins=bins,
            past=past if i == 0 else None,
        )
        experts = models.copy()
        if i == 0:
            short = {k: v for k, v in experts.items() if k != "multiscale"}
            models["short_mixture"] = mixture_bits(short)
            models["short_switching"] = switching_bits(short)
        models["mixture"] = mixture_bits(experts)
        models["switching"] = switching_bits(experts)
        report["lags"][str(span)] = _summary(models, ~mask)
        if i == 0:
            if not report["lags"][str(span)]["events"]:
                raise ValueError("no valid training or test transitions")
            at = int(mask.sum())
            reports = []
            for trace in test:
                end = at + len(trace.times)
                reports.append(_test_report(trace, {k: v[at:end] for k, v in models.items()}))
                at = end
            report["test"] = reports
    return report


def _errors(error, mask, names):
    """Matched-support errors in digital levels."""
    e = error[mask]
    if not e.size:
        return {"events": 0}
    return {
        "events": len(e),
        "mae": dict(zip(names, np.abs(e).mean(axis=0).tolist())),
        "rmse": dict(zip(names, np.sqrt((e * e).mean(axis=0)).tolist())),
    }


def direct_report(train, test, horizons, *, split, period, initialize=False):
    """Evaluate frozen direct models at each requested horizon, separately by recording."""
    if (
        not isinstance(horizons, list)
        or not horizons
        or any(not isinstance(h, int) or isinstance(h, bool) or h < 1 for h in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValueError("horizons must be distinct positive frame counts")
    if not isinstance(initialize, bool):
        raise ValueError("initialize must be boolean")
    traces = train + test
    controls = all(t.states is not None for t in traces)
    report = {
        "split": split,
        "period": period,
        "planned": controls,
        "train": [t.key for t in train],
        "horizons": {},
    }
    for h in track(horizons, desc="direct prediction", unit="horizon"):
        rows = [examples(t.values, h, states=t.states if controls else None, period=period) for t in traces]
        training = rows[: len(train)]
        targets = [t.values[:, 0, 1] for t in train]
        fit = Direct.fit(training, targets)
        if initialize:
            groups = [t.program if split == "strict" else t.key for t in train]
            initial = initial_expert(training, targets, groups)
        per_take = []
        errors = []
        crossing = []
        for t, row in zip(test, rows[len(train) :]):
            pred = fit.predict(row)
            pred["adaptive"], choices, cold = adaptive(row, pred, t.values[:, 0, 1])
            if initialize:
                pred["selected"] = pred[initial["expert"]]
                pred["initialized"] = np.where(cold, pred["selected"], pred["adaptive"])
            names = list(pred)
            end = row.target
            error = np.column_stack(list(pred.values())) - t.values[end, 0, 1, None]
            errors.append(error)
            changes = np.cumsum(t.events["settings"])
            crossed = changes[end] != changes[end - h]
            crossing.append(crossed)
            per_take.append(
                {
                    "take_key": t.key,
                    "program": t.program,
                    "adaptive_choices": choices,
                    "cold_events": int(cold.sum()),
                    "cold": _errors(error, cold, names),
                    **_errors(error, slice(None), names),
                    "across_settings": _errors(error, crossed, names),
                }
            )
        error = np.concatenate(errors)
        if not error.size:
            raise ValueError(f"no eligible test events at horizon {h}")
        crossed = np.concatenate(crossing)
        report["horizons"][str(h)] = {
            "train_events": sum(len(r.target) for r in rows[: len(train)]),
            **_errors(error, slice(None), names),
            "across_settings": _errors(error, crossed, names),
            "within_settings": _errors(error, ~crossed, names),
            "test": per_take,
        }
        if initialize:
            report["horizons"][str(h)]["initial"] = initial
    return report
