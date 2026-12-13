"""``probe certify``: canary selection, capture, comparison and admission, on fake archives and takes."""

# pylint: disable=missing-function-docstring

import dataclasses
import json
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from syncsummoner import cli
from syncsummoner.probe import certify as C
from syncsummoner.probe import certify_compare as cc
from syncsummoner.probe import decoded
from syncsummoner.probe import locked as L
from syncsummoner.probe import sweep_cmds
from syncsummoner.probe.archive import MJPEG_PIX_FMT, FrameRow
from syncsummoner.probe.environment import Environment, Registry
from syncsummoner.probe.store import slug
from syncsummoner.program.vmprog import ControlMode, SectionType
from tests.declared import config, decl, toggle

HOLD = 6
SHAPE = (3, 4, 6)
CONFIGS = {
    "Passthru": config("Passthru", toggle(7), toggle(8)),
    "Lin": config("Lin", decl(1), decl(12)),
    "Steps": config("Steps", decl(1, mode=ControlMode.STEPS_4)),
    "Gbr": dataclasses.replace(config("Gbr", decl(1)), core="gbr444_30b"),
    "Timer": config("Timer", decl(2, mode=ControlMode.QUAD_IN)),
}
SOURCES = {"Timer": "s_x <= registers_in(8)(3 downto 0);"}


class Library:
    """``Library.find`` over :data:`CONFIGS`, each package carrying an HD HDMI bitstream."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path

    def find(self, name):
        if name not in CONFIGS:
            raise KeyError(f"{name!r} matches 0 programs")
        sources = ()
        if name in SOURCES:
            path = self.tmp_path / f"{name}.vhd"
            path.write_text(SOURCES[name], encoding="utf-8")
            sources = (path,)
        bitstreams = {SectionType.HD_HDMI: b"", SectionType.SD_HDMI: b""}
        package = SimpleNamespace(config=CONFIGS[name], bitstreams=lambda: bitstreams)
        return SimpleNamespace(package=package, sources=sources)


def states(*moves):
    """Full states from a base of zeros, each move setting ``{param: value}``."""
    out = np.zeros((len(moves) + 1, 12), dtype=np.int64)
    for k, move in enumerate(moves, 1):
        out[k] = out[k - 1]
        for p, v in move.items():
            out[k, p - 1] = v
    return out


SWEEPS = {
    "Passthru": states({7: 1023}, {8: 1023}),
    "Lin": states({1: 500}, {12: 900}),
    "Steps": states({1: 300}, {1: 900}),
    "Gbr": states({1: 700}),
    "Timer": states({2: 600}),
    "Ghost": states({1: 1}),
}


def take_rows(program, chunk):
    """One settled row a capture: setpoint ``k`` held for :data:`HOLD` clip frames."""
    count = len(chunk.states) * HOLD
    return [
        FrameRow(frame=i, program=program, params=(0,) * 12, setpoint=chunk.first + i // HOLD, shown=i)
        for i in range(count)
    ]


def archive(tmp_path, label, programs, *, modulated=(), plan_less=(), rows_less=()):
    """An archive root as a sweep commit leaves it: frames, plans and collected takes."""
    root = tmp_path / label
    (root / "archive").mkdir(parents=True)
    (root / "takes").mkdir()
    clip = root / "clip.mkv"
    clip.write_bytes(b"clip")
    for name in programs:
        stem = slug(name)
        chunks = L.plan_sweep(SWEEPS[name], settle=0, hold=HOLD, frames=64)
        if name not in plan_less:
            L.write_plan(
                root / "takes" / f"sweep-{stem}.json",
                chunks,
                program=name,
                source=str(clip),
                regions={"dims": {"0": list(range(1, 13))}, "rig_s": 30.0},
            )
        for k, chunk in enumerate(chunks):
            take = sweep_cmds.take_path(root / "takes", name, k)
            if name not in rows_less:
                L.save_rows(take, take_rows(name, chunk))
        meta = {
            "schema_version": 5,
            "program": name,
            "pix_fmt": MJPEG_PIX_FMT,
            "video": f"{stem}.ffconcat",
            "fps": 30.0,
            "parts": [],
            "modulation": name in modulated,
        }
        (root / "archive" / f"{stem}.ffconcat").write_text("", encoding="utf-8")
        (root / "archive" / f"{stem}.parquet").write_bytes(b"")
        (root / "archive" / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
    return C.Root.of(root)


def fake_floor(reference, others, *, spec, limit=None):
    del reference, spec
    used = list(others)[:limit]
    return np.full((3 * len(used), 3), 0.1), len(used)


def chroma_of(clip):
    return 5.0 if "colour" in str(clip) else 0.0


def battery(tmp_path, **kw):
    roots = [
        archive(tmp_path, "archive-bw", ["Passthru", "Lin", "Steps"]),
        archive(tmp_path, "archive-colour", ["Passthru", "Lin", "Gbr", "Timer"]),
    ]
    found = C.battery_of(roots, Library(tmp_path), chroma=chroma_of, floor_of=fake_floor, **kw)
    return roots, found


def test_family_and_channel_of_each_element():
    assert [C.family(m) for m in (0, 3, 4, 6, 14, 33)] == [
        "linear",
        "linear",
        "boolean",
        "steps",
        "polar",
        "easing",
    ]
    assert [C.channel_of(e) for e in ("passthru:a", "core:x", "mode:linear", "fader", "toggle")] == [
        1,
        1,
        2,
        2,
        2,
    ]
    assert [C.channel_of(e) for e in ("modulation", "bitstream:HD_HDMI", "program:P", "timing")] == [
        3,
        4,
        4,
        5,
    ]


def test_root_is_an_archive_directory_or_its_frames(tmp_path):
    (tmp_path / "bw" / "archive").mkdir(parents=True)
    whole, frames = C.Root.of(tmp_path / "bw"), C.Root.of(tmp_path / "bw" / "archive")
    assert whole == frames and whole.label == "bw" and whole.takes == (tmp_path / "bw" / "takes").resolve()
    assert whole.as_dict()["frames"].endswith("archive")


def test_elements_of_counts_only_live_parameters_whose_register_word_moves():
    lin = C.elements_of(CONFIGS["Lin"], SWEEPS["Lin"], bitstream="HD_HDMI")
    assert lin == {"core:yuv444_30b", "bitstream:HD_HDMI", "mode:linear", "fader"}
    assert "fader" not in C.elements_of(CONFIGS["Lin"], SWEEPS["Lin"], live=[1])
    flat = C.elements_of(CONFIGS["Steps"], states({1: 200}))
    assert flat == {"core:yuv444_30b"}
    assert "mode:steps_4" in C.elements_of(CONFIGS["Steps"], SWEEPS["Steps"])
    switch = C.elements_of(CONFIGS["Passthru"], SWEEPS["Passthru"], modulated=True)
    assert {"toggle", "mode:boolean", "modulation"} <= switch
    assert "timing" in C.elements_of(CONFIGS["Timer"], SWEEPS["Timer"], sources=[SOURCES["Timer"]])
    odd = dataclasses.replace(CONFIGS["Lin"], params=(decl(1, mode=99),))
    assert "mode:99" in C.elements_of(odd, SWEEPS["Lin"])


def test_session_bitstream_prefers_hd_hdmi():
    def package(*kinds):
        return SimpleNamespace(bitstreams=lambda: {k: b"" for k in kinds})

    assert C.session_bitstream(package(SectionType.SD_HDMI, SectionType.HD_HDMI)) == "HD_HDMI"
    assert C.session_bitstream(package(SectionType.FPGA_BITSTREAM)) == "FPGA_BITSTREAM"
    assert C.session_bitstream(package(SectionType.SD_DUAL)) is None


def test_candidates_need_a_plan_collected_rows_and_a_declaration(tmp_path):
    root = archive(
        tmp_path,
        "bw",
        ["Passthru", "Lin", "Steps", "Timer", "Ghost"],
        plan_less=["Steps"],
        rows_less=["Timer"],
    )
    found = C.candidates(root, Library(tmp_path), score={"Lin"}, chroma=chroma_of)
    assert [c.program for c in found] == ["Lin", "Passthru"]
    lin = found[0]
    assert lin.in_score and lin.rig_s == 30.0 and len(lin.takes) == 1
    assert "passthru:bw" in found[1].elements
    assert C.Candidate.from_dict(json.loads(json.dumps(lin.as_dict()))) == lin


def candidate(program, elements, *, takes=1, archive_="a", **kw):
    return C.Candidate(
        program=program,
        archive=archive_,
        plan="p",
        takes=tuple(f"t{k}" for k in range(takes)),
        clip="c",
        rig_s=kw.pop("rig_s", 60.0),
        chroma=kw.pop("chroma", 0.0),
        elements=tuple(elements),
        **kw,
    )


def test_select_covers_each_element_to_depth_within_the_budget():
    found = [
        candidate("Passthru", ["passthru:a", "core:y"]),
        candidate("A", ["core:y", "mode:linear", "fader"]),
        candidate("B", ["core:y", "mode:linear"], in_score=True),
        candidate("C", ["core:y", "mode:linear"]),
        candidate("D", ["timing"], takes=3),
        candidate("E", ["mode:steps_4"]),
    ]
    chosen, uncovered = C.select(found, max_programs=4, max_takes=4, depth=2)
    assert [c.program for c in chosen] == ["Passthru", "A", "B", "E"]
    assert uncovered == ["timing"]
    deep, _ = C.select(found, depth=1)
    assert [c.program for c in deep] == ["Passthru", "A", "E", "D"]


def test_battery_of_orders_canaries_by_archive_and_maps_each_element(tmp_path):
    roots, found = battery(tmp_path, floor_takes=1)
    assert [c["archive"] for c in found["canaries"]] == sorted(c["archive"] for c in found["canaries"])
    assert found["uncovered"] == [] and found["unused"] == {
        3: "is unused: no archived take drives modulation"
    }
    assert found["elements"]["mode:linear"] == ["Gbr", "Lin"]
    assert found["coverage"]["passthru:archive-bw"] == ["Passthru"]
    assert found["floor"]["takes"] == 2 and found["floor"]["max"] == [0.1, 0.1, 0.1]
    assert set(found["floor"]["archives"]) == {r.label for r in roots}
    lin = next(c for c in found["canaries"] if c["program"] == "Lin")
    assert lin["archive"] == "archive-colour"
    table = C.coverage_table(found)
    assert "Timer (archive-colour)" in table and "uncovered: none" in table
    assert "channel 3 is unused" in table


def test_a_modulated_archive_puts_modulation_in_the_battery(tmp_path):
    root = archive(tmp_path, "bw", ["Passthru", "Lin"], modulated=["Lin"])
    found = C.battery_of([root], Library(tmp_path), chroma=chroma_of, floor_of=fake_floor)
    assert not found["unused"] and "modulation" in found["coverage"]


def test_no_floor_without_a_passthru_take(tmp_path):
    root = archive(tmp_path, "bw", ["Lin"])
    with pytest.raises(ValueError, match="no floor"):
        C.battery_of([root], Library(tmp_path), chroma=chroma_of, floor_of=fake_floor)


class FakeRig:
    """Captures that write each take's attempt, and collects that write its rows."""

    def __init__(self, *, fault=False, broken=False, drift=False):
        self.fault, self.broken, self.drift = fault, broken, drift
        self.captured, self.settles, self.seen = [], [], 0

    def environment(self):
        self.seen += 1
        settings = [{"k": 1, "t": 0, "v": self.seen if self.drift else 3}]
        return {"firmware": "1.0.2", "format": "1080p30", "settings": settings}

    def capture_plan(self, plan, _config, chunk, attempt):
        assert chunk is None
        _, said = L.read_plan(plan)
        self.captured.append((said["program"], attempt))
        take = sweep_cmds.take_path(Path(plan).parent, said["program"], 0)
        take.with_name(take.name + ".meta.json").write_text(
            json.dumps({f"attempt-{attempt}": {}}), encoding="utf-8"
        )
        return [{"fault": "TakeFaultError"}] if self.fault else [{}]

    def collect_plan(self, plan, chunk, _config, *, settle, workers):
        del workers
        if self.broken:
            raise RuntimeError("no lock")
        chunks, said = L.read_plan(plan)
        self.settles.append(settle)
        L.save_rows(
            sweep_cmds.take_path(Path(plan).parent, said["program"], chunk),
            take_rows(said["program"], chunks[chunk]),
        )
        return {"evidence_ok": chunk == 0}

    def rig(self, doctor=True):
        return C.Rig(
            environment=self.environment,
            doctor=(lambda: {"ok": doctor}) if doctor is not None else None,
            capture_plan=self.capture_plan,
            collect_plan=self.collect_plan,
        )


def test_capture_runs_each_canary_once_into_the_certify_directory(tmp_path):
    _, found = battery(tmp_path)
    path = C.write_json(tmp_path / "battery.json", found)
    archived = Path(found["canaries"][0]["takes"][0])
    Path(f"{archived}.evidence.json").write_text(
        json.dumps({"settle": {"frames": 3, "source": "hold"}}), encoding="utf-8"
    )
    fake = FakeRig()
    out = tmp_path / "certify"
    assert C.capture(path, out, fake.rig()) == 0
    assert [p for p, _ in fake.captured] == [c["program"] for c in found["canaries"]]
    assert fake.settles[0] == {"frames": 3, "source": "hold"} and fake.settles[1] is None
    assert json.loads((out / "doctor.json").read_text())["ok"]
    env = json.loads((out / "environment.json").read_text())
    assert env["stable"] and env["before"]["firmware"] == "1.0.2"
    assert C.capture(path, out, fake.rig(doctor=None), only=["Lin"]) == 0
    assert len(fake.captured) == len(found["canaries"])
    assert C.capture(path, out, fake.rig(doctor=None), only=["Lin"], again=True) == 0
    assert fake.captured[-1] == ("Lin", 2)
    assert len(json.loads((out / "environment.json").read_text())["runs"]) == 3


def test_capture_stops_on_a_failed_loop_check_and_reports_faults(tmp_path):
    _, found = battery(tmp_path)
    path = C.write_json(tmp_path / "battery.json", found)
    assert C.capture(path, tmp_path / "a", FakeRig().rig(doctor=False)) == 1
    assert C.capture(path, tmp_path / "b", FakeRig(fault=True).rig(), only=["Lin"]) == 2
    assert not list((tmp_path / "b").rglob("*.rows.parquet"))
    assert C.capture(path, tmp_path / "c", FakeRig(broken=True).rig(), only=["Lin"]) == 2
    drift = tmp_path / "d"
    assert C.capture(path, drift, FakeRig(drift=True).rig(), only=["Lin"]) == 0
    assert not json.loads((drift / "environment.json").read_text())["stable"]


def pictures_of(take, count, *, lift=0):
    rng = np.random.default_rng(zlib.crc32(Path(take).name.encode()))
    small = rng.integers(20, 200, size=(count, *SHAPE), dtype=np.uint8)
    small[:, 0] += np.uint8(lift)
    return SimpleNamespace(small=small)


def certified(tmp_path, *, lift=None, missing=(), env=True):
    """A battery, its certify directory with every take collected, and features standing in for decodes."""
    roots, found = battery(tmp_path)
    out = tmp_path / "certify"
    rig = FakeRig()
    C.capture(C.write_json(tmp_path / "battery.json", found), out, rig.rig(doctor=None))
    for program in missing:
        canary = next(c for c in found["canaries"] if c["program"] == program)
        L.rows_path(sweep_cmds.take_path(out / canary["archive"], program, 0)).unlink()
    if not env:
        (out / "environment.json").unlink()
    lift = lift or {}

    def features(path, store):
        path = Path(path)
        archived = path.parent.name == "takes"
        assert store != archived
        program = next(c["program"] for c in found["canaries"] if slug(c["program"]) in path.name)
        twin = Path(next(c for c in found["canaries"] if c["program"] == program)["takes"][0])
        return pictures_of(twin, 64, lift=0 if archived else lift.get(program, 0))

    return roots, found, out, features


def test_a_battery_that_reproduces_its_archive_passes_every_channel(tmp_path):
    roots, found, out, features = certified(tmp_path)
    report = C.compare(out, roots, features=features)
    assert report["verdict"] == "pass" and report["problems"] == []
    assert {k: v["status"] for k, v in report["channels"].items()} == {
        "1": "pass",
        "2": "pass",
        "3": "unused",
        "4": "pass",
        "5": "pass",
    }
    assert all(c["ok"] and c["judged"] == c["settings"] for c in report["canaries"])
    assert report["tolerance"] == {"Y": cc.TOLERANCE_MIN, "U": cc.TOLERANCE_MIN, "V": cc.TOLERANCE_MIN}
    assert report["environment"]["firmware"] == "1.0.2" and report["affected"] == []
    assert len(report["canaries"]) == len(found["canaries"])
    registry = tmp_path / "environments.json"
    reg = Registry(registry)
    reg.found(Environment("1.0.2-rc.9", "1080p30", "abc"), reason="archive")
    reg.save()
    path = C.write_json(tmp_path / "report.json", report)
    status, said = C.admit(path, registry, "E1", now=0.0)
    assert status == 0 and said["admitted"] and said["class"] == "E1"
    member = Registry.load(registry).classes["E1"][-1]
    assert member["firmware"] == "1.0.2" and member["certified_by"] == str(path.resolve())
    assert member["settings_entries"] == [{"k": 1, "t": 0, "v": 3}]


def test_a_changed_control_fails_its_channel_and_names_the_programs_to_rearchive(tmp_path):
    roots, _, out, features = certified(tmp_path, lift={"Steps": 3})
    report = C.compare(out, roots, features=features)
    steps = next(c for c in report["canaries"] if c["program"] == "Steps")
    assert not steps["ok"] and steps["failing"] and steps["worst_low"][0] >= 3.0
    assert report["channels"]["2"]["status"] == "fail" and report["channels"]["2"]["failing"] == [
        "mode:steps_4"
    ]
    assert report["affected"] == ["Steps"] and report["verdict"] == "fail"
    path = C.write_json(tmp_path / "report.json", report)
    status, said = C.admit(path, tmp_path / "environments.json", "E1")
    assert (
        status == 1 and said["failing_channels"] == {"2": ["mode:steps_4"]} and said["affected"] == ["Steps"]
    )


def test_a_failing_passthru_puts_every_archive_in_doubt(tmp_path):
    roots, found, out, features = certified(tmp_path, lift={"Passthru": 9}, env=False)
    report = C.compare(out, roots, features=features)
    assert report["channels"]["1"]["status"] == "fail"
    assert report["affected"] == sorted({"Passthru", "Lin", "Steps", "Gbr", "Timer"})
    assert "no device environment was recorded at capture" in report["problems"]
    assert len(found["canaries"]) == len(report["canaries"])


def test_an_uncollected_take_fails_its_canary(tmp_path):
    roots, _, out, features = certified(tmp_path, missing=["Lin"])
    report = C.compare(out, roots, features=features)
    lin = next(c for c in report["canaries"] if c["program"] == "Lin")
    assert not lin["ok"] and lin["reason"].startswith("takes not collected")


def test_attribute_blames_a_program_its_passing_peers_clear():
    found = {
        "coverage": {"core:y": ["A", "B"], "mode:linear": ["A", "B"]},
        "elements": {"core:y": ["A", "B", "C"], "mode:linear": ["A", "B", "C"]},
        "programs": ["A", "B", "C"],
        "unused": {},
    }
    canaries = [
        {"program": "A", "ok": False, "elements": ["core:y", "mode:linear"]},
        {"program": "B", "ok": True, "elements": ["core:y", "mode:linear"]},
    ]
    said = C.attribute(found, canaries)
    assert said["suspects"] == {"program:A": ["A"]} and said["affected"] == ["A"]
    assert said["channels"]["4"]["status"] == "fail" and said["channels"]["5"]["status"] == "uncovered"


def test_admit_refuses_a_report_without_a_verdict(tmp_path):
    path = C.write_json(tmp_path / "r.json", {"verdict": "pass", "environment": None})
    status, said = C.admit(path, tmp_path / "reg.json", "E1")
    assert status == 1 and not said["admitted"] and said["affected"] == []


def test_device_environment_reads_firmware_and_settings_without_volatile_keys():
    class Port:
        """A transport that only answers firmware and settings."""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def firmware(self):
            return "1.0.2"

        def settings(self):
            return [{"k": 19, "t": 0, "v": 1}, {"k": 2, "t": 1, "v": "hdmi"}]

    said = C.device_environment(Port, "1080p30")
    assert said == {"firmware": "1.0.2", "format": "1080p30", "settings": [{"k": 2, "t": 1, "v": "hdmi"}]}


def test_take_sidecars_read_back(tmp_path):
    take = tmp_path / "take-P-00.mkv"
    assert C.next_attempt([take]) == 1 and C.archived_settle(take) is None
    assert C.chroma_verdict(take) == (False, False)
    take.with_name(take.name + ".meta.json").write_text(json.dumps({"attempt-2": {}, "other": 1}))
    Path(f"{take}.chroma.json").write_text(json.dumps({"judged": True, "ok": False}), encoding="utf-8")
    assert C.next_attempt([take]) == 3 and C.chroma_verdict(take) == (True, True)
    assert C.score_programs(None) == set()
    listing = tmp_path / "score.tsv"
    listing.write_text("Pinwheel\tcom.lzx.pinwheel\n\nczartroniks/Fray\tx\n", encoding="utf-8")
    assert C.score_programs(listing) == {"Pinwheel", "czartroniks/Fray"}


def test_clip_chroma_is_the_chroma_planes_distance_from_neutral():
    small = np.full((10, *SHAPE), 128, dtype=np.uint8)
    small[:, 1] = 138
    assert C.clip_chroma("c.mkv", None, features=lambda _p: SimpleNamespace(small=small)) == 5.0
    empty = SimpleNamespace(small=np.zeros((0, *SHAPE), dtype=np.uint8))
    assert C.clip_chroma("c.mkv", None, features=lambda _p: empty) == 0.0


def test_collect_plan_waits_the_settle_another_take_recorded(tmp_path, monkeypatch):
    plan = L.write_plan(
        tmp_path / "sweep-Lin.json",
        L.plan_sweep(SWEEPS["Lin"], settle=0, hold=HOLD, frames=64),
        program="Lin",
        source="c",
    )
    seen = {}

    def collect(take, chunk, *, settle, **_kw):
        seen.update(take=take, settle=chunk.settle, said=settle)
        return {}

    monkeypatch.setattr(L, "collect", collect)
    sweep_cmds.collect_plan(plan, 0, None, settle={"frames": 5, "source": "hold-Lin.json", "measured": True})
    assert seen["settle"] == 5 and seen["said"]["source"] == "hold-Lin.json"
    assert seen["take"] == tmp_path / "take-Lin-00.mkv"


def test_the_certify_commands_end_to_end(tmp_path, monkeypatch, capsys):
    roots, found, out, features = certified(tmp_path)
    monkeypatch.setattr(C, "battery_of", lambda *_a, **_kw: found)
    monkeypatch.setattr("syncsummoner.program.library.Library.default", classmethod(lambda cls: None))
    archives = [x for r in roots for x in ("--archive", str(r.frames.parent))]
    assert cli.main(["probe", "certify", "select", *archives, "-o", str(tmp_path / "b.json")]) == 0
    assert "uncovered: none" in capsys.readouterr().out
    monkeypatch.setattr(
        decoded, "features", lambda path, _spec, workers=None, store=True: features(path, store)
    )
    report = tmp_path / "report.json"
    assert cli.main(["probe", "certify", "compare", str(out), *archives, "-o", str(report)]) == 0
    registry = tmp_path / "environments.json"
    reg = Registry(registry)
    reg.found(Environment("1.0.2-rc.9", "1080p30", "abc"), reason="archive")
    reg.save()
    capsys.readouterr()
    assert (
        cli.main(["probe", "certify", "admit", str(report), "--registry", str(registry), "--class", "E1"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["admitted"]
    failed = C.write_json(tmp_path / "failed.json", {**json.loads(report.read_text()), "verdict": "fail"})
    assert (
        cli.main(["probe", "certify", "admit", str(failed), "--registry", str(registry), "--class", "E1"])
        == 1
    )


def test_a_failed_loop_check_or_a_drifting_device_fails_the_report(tmp_path, capsys):
    _, _, out, features = certified(tmp_path, lift={"Steps": 3})
    C.write_json(out / "doctor.json", {"ok": False})
    env = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    C.write_json(out / "environment.json", {**env, "stable": False})
    report = C.compare(out, features=features)
    assert "the loop check failed" in report["problems"] and report["doctor_ok"] is False
    assert "the device's firmware or settings changed during the battery" in report["problems"]
    path = C.write_json(tmp_path / "report.json", report)
    assert (
        cli.main(
            ["probe", "certify", "admit", str(path), "--registry", str(tmp_path / "r.json"), "--class", "E1"]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["failing_channels"] == {"2": ["mode:steps_4"]}


def test_shortfall_says_why_a_canary_fails():
    assert C.shortfall(["t.mkv"], [], 3, 3).startswith("takes not collected")
    assert C.shortfall([], [4, 5], 8, 8) == "2 of 8 settings differ"
    assert C.shortfall([], [], 3, 8) == "only 3 of 8 archived settings could be compared"
    assert C.shortfall([], [], 0, 0).startswith("only 0")
    assert C.shortfall([], [], 8, 8) == ""


def test_admit_refuses_a_class_the_archives_were_not_recorded_in(tmp_path):
    roots, _, out, features = certified(tmp_path)
    meta = roots[0].frames / "Lin.json"
    said = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(
        json.dumps({**said, "environment": {"class": "E1", "firmware": "1.0.2-rc.9"}}), encoding="utf-8"
    )
    doc = json.loads((out / "battery.json").read_text(encoding="utf-8"))
    doc["archives"] = {r.label: {**r.as_dict(), **C.recorded_under(r)} for r in roots}
    assert doc["archives"]["archive-bw"] == {
        **roots[0].as_dict(),
        "firmware": ["1.0.2-rc.9", "unknown"],
        "classes": ["E1"],
    }
    C.write_json(out / "battery.json", doc)
    path = C.write_json(tmp_path / "report.json", C.compare(out, roots, features=features))
    status, said = C.admit(path, tmp_path / "environments.json", "E2")
    assert status == 1 and said["problems"] == ["the battery's archives are in class ['E1'], not E2"]
