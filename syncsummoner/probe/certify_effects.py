"""Certify canaries by their effects: each run's takes measured as ``probe effects`` measures the archive.

A canary's takes from each certify run are committed into a scratch archive beside the run and measured;
per setting their intensity and colour are compared with the archived profile's, against a scale the runs'
own disagreement sets (docs/upgrade.md).
"""

from __future__ import annotations

import itertools
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from syncsummoner.progress import LOG, stage, track

__all__ = [
    "FLAGS",
    "MEASURES",
    "NOISE_MARGIN",
    "SPREAD_FLOOR",
    "Effects",
    "archived_effects",
    "by_setpoint",
    "distance",
    "flips",
    "judge_canaries",
    "judge_effects",
    "noise",
    "plan_kind",
    "run_effects",
    "spearman",
    "spread",
    "verdict_line",
    "workspace",
]

#: The per-setting measures a canary is judged on.
MEASURES = ("intensity", "colour")
#: The safety flags reported per setting, which do not gate.
FLAGS = ("blank", "static", "flashing", "red_flashing")
#: How many times the runs' own disagreement a canary may sit from its archive.
NOISE_MARGIN = 2.0
#: The least tolerance, as a share of the archived measure's p10 to p90 spread.
SPREAD_FLOOR = 0.05
#: Quantiles bounding the archived spread.
SPREAD_QUANTILES = (0.1, 0.9)


def by_setpoint(settings: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    """Settings keyed by setpoint."""
    return {int(s["setpoint"]): s for s in settings}


def paired(a: Sequence[Mapping], b: Sequence[Mapping], measure: str) -> tuple[np.ndarray, np.ndarray]:
    """``measure`` of the setpoints both ``a`` and ``b`` hold, in setpoint order."""
    x, y = by_setpoint(a), by_setpoint(b)
    common = sorted(set(x) & set(y))
    return (
        np.array([float(x[k][measure]) for k in common], dtype=np.float64),
        np.array([float(y[k][measure]) for k in common], dtype=np.float64),
    )


def distance(a: Sequence[Mapping], b: Sequence[Mapping], measure: str) -> float | None:
    """Median over common setpoints of ``|a - b|`` in ``measure``; None when they share none."""
    x, y = paired(a, b, measure)
    return float(np.median(np.abs(x - y))) if x.size else None


def spread(settings: Sequence[Mapping], measure: str) -> float:
    """The p10 to p90 spread of ``measure`` over ``settings``."""
    values = np.array([float(s[measure]) for s in settings], dtype=np.float64)
    if not values.size:
        return 0.0
    lo, hi = np.quantile(values, SPREAD_QUANTILES)
    return float(hi - lo)


def spearman(a: Sequence[Mapping], b: Sequence[Mapping], measure: str) -> float | None:
    """Spearman's rank correlation of ``measure`` over common setpoints; None where it is undefined."""
    x, y = paired(a, b, measure)
    if x.size < 2:
        return None
    rx, ry = rankdata(x), rankdata(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def noise(runs: Sequence[Sequence[Mapping]], measure: str) -> float:
    """The largest :func:`distance` between any two runs in ``measure``; 0 with fewer than two."""
    found = [distance(a, b, measure) for a, b in itertools.combinations(runs, 2)]
    return max((d for d in found if d is not None), default=0.0)


def flips(a: Sequence[Mapping], b: Sequence[Mapping]) -> dict[str, Any]:
    """The setpoints whose safety flags differ between ``a`` and ``b``, per flag, and their count."""
    x, y = by_setpoint(a), by_setpoint(b)
    common = sorted(set(x) & set(y))
    per = {f: [k for k in common if bool(x[k].get(f)) != bool(y[k].get(f))] for f in FLAGS}
    return {
        "count": len({k for v in per.values() for k in v}),
        "setpoints": {f: v for f, v in per.items() if v},
    }


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 5)


def judge_effects(
    archived: Sequence[Mapping], runs: Sequence[Sequence[Mapping] | None], *, min_share: float
) -> dict[str, Any]:
    """One canary's effects verdict: its runs' settings against the archived ones, per measure.

    A run sharing fewer than ``min_share`` of the archived setpoints is not judged; the canary passes when
    the best judged run sits within each measure's tolerance.
    """
    archived_points = set(by_setpoint(archived))
    common = [None if r is None else len(archived_points & set(by_setpoint(r))) for r in runs]
    usable = [
        k
        for k, (r, n) in enumerate(zip(runs, common))
        if r is not None and n and n >= min_share * len(archived)
    ]
    measured = [runs[k] for k in usable]
    measures, reasons = {}, []
    for m in MEASURES:
        scale = spread(archived, m)
        n = noise(measured, m)
        limit = max(NOISE_MARGIN * n, SPREAD_FLOOR * scale)
        d = [None if k not in usable else distance(archived, runs[k], m) for k in range(len(runs))]
        best = min((v for v in d if v is not None), default=None)
        ok = best is not None and best <= limit
        if usable and not ok:
            reasons.append(f"{m} sits {best:.4g} from the archive, beyond {limit:.4g}")
        measures[m] = {
            "spread": _round(scale),
            "noise": _round(n),
            "tolerance": _round(limit),
            "distance": [_round(v) for v in d],
            "best": _round(best),
            "rho": [None if r is None else _round(spearman(archived, r, m)) for r in runs],
            "ok": bool(ok),
        }
    if not usable:
        reasons.insert(0, f"no run measured {min_share:.0%} of the {len(archived)} archived settings")
    return {
        "ok": not reasons,
        "reason": "; ".join(reasons),
        "settings": len(archived),
        "common": common,
        "judged_runs": usable,
        "measures": measures,
        "flags": [None if r is None else flips(archived, r) for r in runs],
    }


def archived_effects(profiles: str | Path, program: str, kind: str) -> list[dict] | None:
    """The settings effects ``program``'s archived profile holds for clip ``kind``; None when it has none."""
    from syncsummoner.probe.fit import load_profile  # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.store import slug  # pylint: disable=import-outside-toplevel

    path = Path(profiles) / f"{slug(program)}.yaml"
    if not path.is_file():
        return None
    found = (load_profile(path).effects or {}).get(kind, {}).get("settings")
    return list(found) if found else None


def plan_kind(plan: str | Path) -> str:
    """The clip kind, ``bw`` or ``colour``, of the clip a sweep plan plays."""
    # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.effects import clip_kind, stimulus_record
    from syncsummoner.probe.locked import read_plan

    source = str(read_plan(plan)[1]["source"])
    return clip_kind(stimulus_record(Path(plan).parent, {"clip": Path(source).name, "source": source}))[0]


def workspace(run: str | Path, work: str | Path | None) -> Path:
    """Where a certify run's effects are measured: ``<run>/effects``, or ``<work>/<run name>``."""
    run = Path(run).resolve()
    return run / "effects" if work is None else Path(work) / run.name


@dataclass
class Effects:
    """How certify measures effects: the archived profiles, where runs are measured, and the commit and
    measurement themselves, injectable so the pipeline runs offline under test."""

    profiles: Path
    commit: Callable[..., Any]
    measure: Callable[[Path, list[str]], Mapping[str, tuple[dict, list[dict]]]]
    work: Path | None = None

    @classmethod
    def of(
        cls, profiles: str | Path, *, config: Any, sources: str | None, jobs: int, work: str | Path | None
    ) -> "Effects":
        """Takes committed as ``probe sweep commit --found-environment`` and measured as ``probe effects``."""
        # pylint: disable=import-outside-toplevel
        from syncsummoner.probe import effects, sweep_cmds

        def commit(plan: Path, archive_dir: Path, *, settings: list[dict] | None, registry: Path) -> dict:
            return sweep_cmds.commit_plan(
                plan,
                archive_dir,
                config,
                settings=settings,
                registry=registry,
                sources=sources,
                found_environment=True,
            )

        return cls(
            profiles=Path(profiles),
            commit=commit,
            measure=lambda directory, programs: effects.measure(directory, programs, jobs=jobs),
            work=Path(work) if work else None,
        )


def _done(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _copy_profile(profiles: Path, into: Path, program: str) -> Path:
    """Copy ``program``'s archived profile, YAML and parquet, into ``into`` unless already there."""
    from syncsummoner.probe.store import slug  # pylint: disable=import-outside-toplevel

    into.mkdir(parents=True, exist_ok=True)
    for suffix in (".yaml", ".parquet"):
        source = profiles / f"{slug(program)}{suffix}"
        if source.is_file() and not (into / source.name).is_file():
            shutil.copyfile(source, into / source.name)
    return into / f"{slug(program)}.yaml"


def _record(space: Path, program: str, stimulus: dict, settings: list[dict], profile: Path) -> dict:
    """Keep a program's measured settings, and write them into its profile copy as ``probe effects`` does."""
    # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.effects import clip_kind, stimulus_record, summarise
    from syncsummoner.probe.fit import load_profile, save_profile
    from syncsummoner.probe.store import slug

    kind, saturation = clip_kind(stimulus_record(space / "archive", stimulus))
    entry = {"clip": stimulus["clip"], "saturation": saturation, "summary": summarise(settings)}
    if profile.is_file():
        found = load_profile(profile)
        found.effects = {**(found.effects or {}), kind: {**entry, "settings": settings}}
        save_profile(found, profile)
    said = {"program": program, "kind": kind, **entry, "settings": settings}
    path = space / "measured" / f"{slug(program)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(said, indent=1, default=float), encoding="utf-8")
    return said


def run_effects(
    run: str | Path,
    label: str,
    programs: Sequence[str],
    effects: Effects,
    *,
    settings: list[dict] | None,
) -> dict[str, dict | str]:
    """Each of ``programs``' measured effects in certify ``run`` on archive ``label``, or why there are none.

    Takes are committed into ``<workspace>/<label>/archive``, keyed in ``<workspace>/environments.json``;
    what a previous call measured is read back.
    """
    # pylint: disable=import-outside-toplevel
    from syncsummoner.probe.archive import FrameArchive
    from syncsummoner.probe.locked import read_plan, rows_path
    from syncsummoner.probe.store import slug
    from syncsummoner.probe.sweep_cmds import take_path

    root = workspace(run, effects.work)
    space = root / label
    takes = Path(run) / label
    out: dict[str, dict | str] = {}
    pending = []
    committed = set(FrameArchive(space / "archive").committed())
    for program in track(programs, desc=f"commit {Path(run).name}/{label}", unit="program"):
        done = _done(space / "measured" / f"{slug(program)}.json")
        if done is not None:
            out[program] = done
            continue
        plan = takes / f"sweep-{slug(program)}.json"
        if not plan.is_file():
            out[program] = f"no sweep plan {plan}"
            continue
        chunks, _ = read_plan(plan)
        missing = [
            str(t)
            for t in (take_path(takes, program, k) for k in range(len(chunks)))
            if not rows_path(t).is_file()
        ]
        if missing:
            out[program] = f"takes not collected: {missing}"
            continue
        if program not in committed:
            try:
                with stage("commit", program=program, run=Path(run).name):
                    effects.commit(
                        plan, space / "archive", settings=settings, registry=root / "environments.json"
                    )
            except Exception as err:  # pylint: disable=broad-exception-caught
                LOG.error("%s (%s): not committed: %s: %s", program, Path(run).name, type(err).__name__, err)
                out[program] = f"not committed: {type(err).__name__}: {err}"
                continue
        _copy_profile(effects.profiles, space / "profiles", program)
        pending.append(program)
    if pending:
        with stage("effects", run=Path(run).name, archive=label, programs=len(pending)):
            found = effects.measure(space / "archive", pending)
        for program in pending:
            stimulus, measured = found[program]
            out[program] = _record(
                space, program, stimulus, measured, space / "profiles" / f"{slug(program)}.yaml"
            )
            LOG.info("%s (%s): %d settings measured", program, Path(run).name, len(measured))
    return out


def compact(found: Mapping[str, Any]) -> dict:
    """A pixel :func:`judge` without its per-setting verdicts."""
    return {k: v for k, v in found.items() if k not in ("program", "archive", "elements", "setting_verdicts")}


def effects_targets(
    canaries: Sequence[Any], profiles: Path, passthru: str
) -> dict[int, tuple[str, list[dict]] | str]:
    """Per canary, its clip kind and archived effects, or why its effects cannot be judged."""
    out: dict[int, tuple[str, list[dict]] | str] = {}
    for k, canary in enumerate(canaries):
        if canary.program == passthru:
            out[k] = f"{passthru} checks the video chain, not an effect"
            continue
        try:
            kind = plan_kind(canary.plan)
        except FileNotFoundError as err:
            out[k] = str(err)
            continue
        archived = archived_effects(profiles, canary.program, kind)
        out[k] = (kind, archived) if archived else f"its profile in {profiles} holds no {kind} effects"
    return out


def judge_canaries(
    canaries: Sequence[Any],
    runs: Sequence[Path],
    pixels: Sequence[Sequence[dict]],
    effects: Effects,
    envs: Sequence[Mapping[str, Any]],
    *,
    passthru: str,
    min_share: float,
) -> list[dict]:
    """Every canary's verdict on its effects in each run; one with none to judge reported, not gating.

    ``pixels`` holds each canary's pixel judgement per run, kept in its verdict as information.
    """
    targets = effects_targets(canaries, effects.profiles, passthru)
    measured: list[dict[tuple[str, str], dict | str]] = []
    for run, env in zip(runs, envs):
        settings = (env.get("before") or {}).get("settings")
        found: dict[tuple[str, str], dict | str] = {}
        for label in dict.fromkeys(c.archive for c in canaries):
            programs = [
                c.program
                for k, c in enumerate(canaries)
                if c.archive == label and isinstance(targets[k], tuple)
            ]
            if programs:
                got = run_effects(run, label, programs, effects, settings=settings)
                found.update({(label, p): v for p, v in got.items()})
        measured.append(found)
    results = []
    for k, canary in enumerate(canaries):
        mine = pixels[k]
        base = {
            "program": canary.program,
            "archive": canary.archive,
            "elements": list(canary.elements),
            "pixels": [compact(p) for p in mine],
        }
        target = targets[k]
        if isinstance(target, str):
            results.append(
                {
                    **base,
                    "criterion": "informational",
                    "gating": False,
                    "ok": all(p["ok"] for p in mine),
                    "reason": target,
                }
            )
            continue
        kind, archived = target
        said = [m.get((canary.archive, canary.program), "not measured") for m in measured]
        said = [
            f"measured on a {s['kind']} clip" if isinstance(s, dict) and s["kind"] != kind else s
            for s in said
        ]
        verdict = judge_effects(
            archived, [s["settings"] if isinstance(s, dict) else None for s in said], min_share=min_share
        )
        verdict["unmeasured"] = [s if isinstance(s, str) else None for s in said]
        results.append(
            {
                **base,
                "criterion": "effects",
                "gating": True,
                "kind": kind,
                "ok": verdict["ok"],
                "reason": verdict["reason"],
                "effects": verdict,
            }
        )
    return results


def verdict_line(c: Mapping[str, Any]) -> str:
    """One canary's verdict as the compare command logs it."""
    head = f"{c['program']} ({c['archive']}): {c['criterion']} "
    head += ("pass" if c["ok"] else f"FAIL: {c['reason']}") if c["gating"] else f"not gating: {c['reason']}"
    low = [p["worst_low"] for p in c.get("pixels", [c])]
    found = c.get("effects")
    if not found:
        return f"{head}; pixel worst low quantile {low}"
    said = "; ".join(
        f"{m} best {v['best']} within {v['tolerance']} (noise {v['noise']}, rho {v['rho']})"
        for m, v in found["measures"].items()
    )
    flipped = [f["count"] if f else None for f in found["flags"]]
    return f"{head}; {said}; flag flips {flipped}; pixel worst low quantile {low}"
