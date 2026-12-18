"""``probe certify compare`` by effects: the judgement maths, and the pipeline with its commit and measure
faked."""

# pylint: disable=missing-function-docstring

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from syncsummoner import cli
from syncsummoner import naming
from syncsummoner.device.profile import ProgramProfile, Source
from syncsummoner.probe import certify as C
from syncsummoner.probe import certify_effects as ce
from syncsummoner.probe import decoded, effects, sweep_cmds
from syncsummoner.probe import locked as L
from syncsummoner.probe.archive import MJPEG_PIX_FMT
from syncsummoner.probe.fit import load_profile, save_profile
from syncsummoner.probe.store import slug
from tests.probe.test_certify import certified

POINTS = 10


def settings(shift=0.0, colour_shift=0.0, *, flashing=(), points=range(POINTS)):
    """Synthetic setting effects: intensity and colour rising with setpoint, ``shift`` added."""
    return [
        {
            "setpoint": k,
            "intensity": 0.1 + 0.08 * k + shift,
            "colour": 2.0 + 3.0 * k + colour_shift,
            "blank": False,
            "static": False,
            "flashing": k in flashing,
            "red_flashing": False,
            "safe": k not in flashing,
        }
        for k in points
    ]


def judged(archived, runs):
    return ce.judge_effects(archived, runs, min_share=0.8)


def test_one_run_within_the_spread_floor_passes():
    archived = settings()
    floor = ce.SPREAD_FLOOR * ce.spread(archived, "intensity")
    said = judged(archived, [settings(shift=0.9 * floor)])
    assert said["ok"] and said["reason"] == ""
    assert said["measures"]["intensity"]["noise"] == 0.0
    assert said["measures"]["intensity"]["tolerance"] == pytest.approx(floor, abs=1e-5)
    assert said["measures"]["intensity"]["rho"] == [1.0]
    beyond = judged(archived, [settings(shift=1.1 * floor)])
    assert not beyond["ok"] and beyond["reason"].startswith("intensity sits")
    assert beyond["measures"]["colour"]["ok"] and not beyond["measures"]["intensity"]["ok"]


def test_runs_that_disagree_widen_the_tolerance_to_their_noise():
    archived = settings()
    alone = judged(archived, [settings(shift=0.1)])
    assert not alone["ok"]
    together = judged(archived, [settings(shift=0.1), settings(shift=-0.1)])
    assert together["measures"]["intensity"]["noise"] == pytest.approx(0.2)
    assert together["measures"]["intensity"]["tolerance"] == pytest.approx(ce.NOISE_MARGIN * 0.2)
    assert together["ok"]


def test_the_best_run_decides_and_colour_gates_too():
    archived = settings()
    said = judged(archived, [settings(shift=0.3), settings(shift=0.01)])
    assert said["measures"]["intensity"]["distance"] == [pytest.approx(0.3), pytest.approx(0.01)]
    assert said["measures"]["intensity"]["best"] == pytest.approx(0.01)
    assert said["ok"]
    colour = judged(archived, [settings(colour_shift=5.0)])
    assert not colour["ok"] and colour["reason"].startswith("colour sits")


def test_safety_flag_flips_are_reported_but_do_not_gate():
    archived = settings(flashing=(3,))
    said = judged(archived, [settings(flashing=(4,)), None])
    assert said["ok"]
    assert said["flags"] == [{"count": 2, "setpoints": {"flashing": [3, 4]}}, None]
    assert ce.flips(archived, archived) == {"count": 0, "setpoints": {}}


def test_a_run_measuring_too_few_settings_is_not_judged():
    archived = settings()
    said = judged(archived, [settings(points=range(3)), None])
    assert not said["ok"] and said["judged_runs"] == [] and said["common"] == [3, None]
    assert said["reason"].startswith("no run measured 80% of the 10 archived settings")
    assert said["measures"]["intensity"]["best"] is None


def test_spearman_ranks_and_is_undefined_without_variation():
    archived = settings()
    reverse = [{**s, "intensity": -s["intensity"]} for s in archived]
    flat = [{**s, "intensity": 0.5} for s in archived]
    assert ce.spearman(archived, reverse, "intensity") == pytest.approx(-1.0)
    assert ce.spearman(archived, flat, "intensity") is None
    assert ce.spearman(archived[:1], archived[:1], "intensity") is None
    assert ce.distance(archived[:2], archived[5:], "intensity") is None
    assert ce.spread([], "intensity") == 0.0
    assert ce.noise([archived], "intensity") == 0.0


def test_only_gating_canaries_clear_or_blame_elements():
    battery = {
        "coverage": {"passthru:a": ["Passthru"], "mode:linear": ["A", "B"]},
        "elements": {"passthru:a": ["Passthru"], "mode:linear": ["A", "B", "C"]},
        "programs": ["Passthru", "A", "B", "C"],
        "unused": {},
    }
    canaries = [
        {"program": "Passthru", "ok": False, "gating": False, "elements": ["passthru:a"]},
        {"program": "A", "ok": False, "gating": True, "elements": ["mode:linear"]},
        {"program": "B", "ok": True, "gating": False, "elements": ["mode:linear"]},
    ]
    said = C.attribute(battery, canaries)
    assert said["suspects"] == {"mode:linear": ["A"]} and said["affected"] == ["A", "B", "C"]
    assert said["channels"]["1"]["status"] == "pass" and said["channels"]["2"]["status"] == "fail"


def test_the_workspace_is_beside_the_run_or_under_a_work_directory(tmp_path):
    assert ce.workspace(tmp_path / "run", None) == (tmp_path / "run").resolve() / "effects"
    assert ce.workspace(tmp_path / "run", tmp_path / "w") == tmp_path / "w" / "run"


class Fakes:
    """Commits that leave a committed listing, and measurements canned per run and program."""

    def __init__(self, shifts):
        self.shifts, self.commits, self.measured = shifts, [], []

    def commit(self, plan, archive_dir, *, settings, registry):  # pylint: disable=redefined-outer-name
        _, said = L.read_plan(plan)
        program = said["program"]
        if program == "Gbr":
            raise ValueError("no measured settle")
        self.commits.append(
            (Path(plan).parent.parent.name, program, len(settings or []), Path(registry).name)
        )
        archive_dir.mkdir(parents=True, exist_ok=True)
        stem = slug(program)
        meta = {
            "schema_version": 5,
            "program": program,
            "pix_fmt": MJPEG_PIX_FMT,
            "video": f"{stem}.ffconcat",
        }
        meta |= {"fps": 30.0, "parts": [], "stimulus": {"clip": "clip.mkv", "source": said["source"]}}
        (archive_dir / f"{stem}.ffconcat").write_text("", encoding="utf-8")
        (archive_dir / f"{stem}.parquet").write_bytes(b"")
        (archive_dir / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")

    def measure(self, directory, programs):
        run = "certify-run2" if "certify-run2" in str(directory) else "certify"
        self.measured.append((run, tuple(programs)))
        out = {}
        for program in programs:
            meta = json.loads((Path(directory) / f"{slug(program)}.json").read_text(encoding="utf-8"))
            out[program] = (meta["stimulus"], settings(self.shifts.get((run, program), 0.0)))
        return out


def staged(tmp_path, *, profiled=("Lin", "Steps", "Gbr")):
    """Two certify runs of one battery, the clips' stimulus records, and the archived profiles."""
    roots, found, out, features = certified(tmp_path)
    for root in roots:
        saturation = [0.5, 0.5] if "colour" in root.label else [0.0, 0.0]
        (root.frames.parent / "clip.mkv.stimulus.json").write_text(
            json.dumps({"stimulus": {"coverage": {"saturation": saturation}}}), encoding="utf-8"
        )
    second = tmp_path / "certify-run2"
    shutil.copytree(out, second)
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    for program in profiled:
        profile = ProgramProfile(program, "fw", "a", Source.HW)
        profile.effects = {kind: {"settings": settings()} for kind in ("bw", "colour")}
        save_profile(profile, profiles / f"{slug(program)}.yaml")
        (profiles / f"{slug(program)}.parquet").write_bytes(b"p")
    return roots, found, [out, second], features, profiles


def test_the_pipeline_commits_measures_and_judges_each_run_once(tmp_path):
    roots, found, runs, features, profiles = staged(tmp_path)
    fakes = Fakes({("certify", "Steps"): 0.3, ("certify-run2", "Steps"): 0.32})
    rig = ce.Effects(profiles=profiles, commit=fakes.commit, measure=fakes.measure)
    report = C.compare(runs, roots, features=features, effects=rig)
    by = {(c["program"], c["archive"]): c for c in report["canaries"]}
    assert len(by) == len(found["canaries"])
    passthru = by[("Passthru", "archive-bw")]
    assert passthru["criterion"] == "informational" and not passthru["gating"]
    assert len(passthru["pixels"]) == 2 and passthru["pixels"][0]["ok"]
    timer = by[("Timer", "archive-colour")]
    assert not timer["gating"] and "holds no colour effects" in timer["reason"]
    lin = by[("Lin", "archive-colour")]
    assert lin["gating"] and lin["ok"] and lin["kind"] == "colour"
    steps = by[("Steps", "archive-bw")]
    assert not steps["ok"] and steps["effects"]["measures"]["intensity"]["noise"] == pytest.approx(0.02)
    gbr = by[("Gbr", "archive-colour")]
    assert not gbr["ok"] and gbr["effects"]["unmeasured"][0].startswith("not committed: ValueError")
    assert report["verdict"] == "fail" and report["channels"]["2"]["failing"] == ["mode:steps_4"]
    assert report["criterion"]["effects"]["noise_margin"] == ce.NOISE_MARGIN
    assert ("certify", "Lin", 1, "environments.json") in fakes.commits
    copy = runs[0] / "effects" / "archive-bw" / "profiles"
    assert (copy / "Steps.parquet").read_bytes() == b"p"
    assert load_profile(copy / "Steps.yaml").effects["bw"]["settings"][0]["intensity"] == pytest.approx(0.4)
    assert load_profile(profiles / "Steps.yaml").effects["bw"]["settings"][0]["intensity"] == pytest.approx(
        0.1
    )
    commits, measured = len(fakes.commits), len(fakes.measured)
    again = C.compare(runs, roots, features=features, effects=rig)
    assert len(fakes.commits) == commits and len(fakes.measured) == measured
    assert [c["ok"] for c in again["canaries"]] == [c["ok"] for c in report["canaries"]]


def test_run_effects_says_why_a_run_has_nothing_to_measure(tmp_path):
    _, _, runs, _, profiles = staged(tmp_path, profiled=("Lin",))
    rig = ce.Effects(
        profiles=profiles, commit=Fakes({}).commit, measure=Fakes({}).measure, work=tmp_path / "w"
    )
    plan = runs[1] / "archive-colour" / "sweep-Lin.json"
    naming.rows_path(sweep_cmds.take_path(plan.parent, "Lin", 0)).unlink()
    said = ce.run_effects(runs[1], "archive-colour", ["Lin"], rig, settings=None)
    assert said["Lin"].startswith("takes not collected")
    plan.unlink()
    said = ce.run_effects(runs[1], "archive-colour", ["Lin"], rig, settings=None)
    assert said["Lin"].startswith("no sweep plan")
    assert not (tmp_path / "w" / "certify-run2" / "archive-colour" / "archive").exists()


def test_a_run_measured_on_another_clip_kind_is_not_judged(tmp_path):
    roots, _, runs, features, profiles = staged(tmp_path, profiled=("Lin",))
    fakes = Fakes({})
    rig = ce.Effects(profiles=profiles, commit=fakes.commit, measure=fakes.measure, work=tmp_path / "w")
    first = C.compare(runs[:1], roots, features=features, effects=rig)
    assert all(c["ok"] for c in first["canaries"] if c["gating"])
    measured = tmp_path / "w" / "certify" / "archive-colour" / "measured" / "Lin.json"
    C.write_json(measured, {**json.loads(measured.read_text(encoding="utf-8")), "kind": "bw"})
    report = C.compare(runs[:1], roots, features=features, effects=rig)
    verdict = {c["program"]: c for c in report["canaries"]}["Lin"]["effects"]
    assert verdict["unmeasured"] == ["measured on a bw clip"] and verdict["judged_runs"] == []


def test_runs_must_share_a_battery_and_several_need_profiles(tmp_path):
    roots, _, runs, features, profiles = staged(tmp_path, profiled=("Lin",))
    rig = ce.Effects(profiles=profiles, commit=Fakes({}).commit, measure=Fakes({}).measure)
    with pytest.raises(ValueError, match="archived profiles"):
        C.compare(runs, roots, features=features)
    battery = json.loads((runs[1] / "battery.json").read_text(encoding="utf-8"))
    C.write_json(runs[1] / "battery.json", {**battery, "canaries": battery["canaries"][:1]})
    with pytest.raises(ValueError, match="another battery"):
        C.compare(runs, roots, features=features, effects=rig)


def test_runs_under_different_environments_or_no_judged_canary_fail(tmp_path):
    roots, _, runs, features, profiles = staged(tmp_path, profiled=())
    env = json.loads((runs[1] / "environment.json").read_text(encoding="utf-8"))
    env["before"] = {**env["before"], "firmware": "1.0.3"}
    env["runs"][0]["before"] = env["before"]
    C.write_json(runs[1] / "environment.json", env)
    rig = ce.Effects(profiles=profiles, commit=Fakes({}).commit, measure=Fakes({}).measure)
    report = C.compare(runs, roots, features=features, effects=rig)
    assert "no canary's effects could be judged" in report["problems"]
    assert "the certify runs ran under different device environments" in report["problems"]


def test_the_compare_command_judges_effects(tmp_path, monkeypatch, capsys):
    roots, _, runs, features, profiles = staged(tmp_path)
    fakes = Fakes({})
    monkeypatch.setattr(
        sweep_cmds,
        "commit_plan",
        lambda plan, archive_dir, _config, **kw: fakes.commit(
            plan, archive_dir, settings=kw["settings"], registry=kw["registry"]
        ),
    )
    monkeypatch.setattr(
        effects, "measure", lambda directory, programs, jobs: fakes.measure(directory, programs)
    )
    monkeypatch.setattr(
        decoded, "features", lambda path, _spec, workers=None, store=True: features(path, store)
    )
    archives = [x for r in roots for x in ("--archive", str(r.frames.parent))]
    report = tmp_path / "report.json"
    argv = ["probe", "certify", "compare", str(runs[0]), "--run", str(runs[1]), *archives]
    argv += ["--profiles", str(profiles), "--work", str(tmp_path / "w"), "-o", str(report)]
    assert cli.main(argv) == 1
    said = json.loads(report.read_text(encoding="utf-8"))
    assert said["problems"] == [
        f"Gbr: {next(c for c in said['canaries'] if c['program'] == 'Gbr')['reason']}"
    ]
    assert len(said["runs"]) == 2 and str(report) in capsys.readouterr().out
    lin = next(c for c in said["canaries"] if c["program"] == "Lin")
    assert "intensity best 0.0" in ce.verdict_line(lin) and "flag flips [0, 0]" in ce.verdict_line(lin)
    passthru = next(c for c in said["canaries"] if c["program"] == "Passthru")
    assert ce.verdict_line(passthru).startswith("Passthru (archive-bw): informational not gating")
    assert "pixel worst low" in ce.verdict_line({**passthru, "pixels": [{"worst_low": [0, 0, 0]}]})
    assert np.isfinite(lin["effects"]["measures"]["colour"]["tolerance"])
