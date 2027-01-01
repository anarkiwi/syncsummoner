"""CLI wiring: the standing rule that every program load drops the source link."""

# pylint: disable=missing-function-docstring,protected-access

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pyavermedia import capture as capture_mod
from pyvidcapturectl import recorder as recording
from pyvmancer import CcMapError

from syncsummoner import cli
from syncsummoner.device import link as link_mod
from syncsummoner.device import recorder as recorder_mod
from syncsummoner.device import session as session_mod
from syncsummoner.device import transport as transport_mod
from syncsummoner.probe import harvest as harvest_mod
from syncsummoner.probe import keying as keying_mod
from syncsummoner.probe import repeatability
from syncsummoner.probe.store import ProgramKey
from syncsummoner.probe import runner as runner_mod
from syncsummoner.probe import store as store_mod


@pytest.mark.parametrize("active", [False, True])
def test_device_programs_lists_only_the_requested_scope(monkeypatch, capsys, active):
    device = SimpleNamespace(close=lambda: None)
    if active:
        device.active_programs = lambda: ["Isotherm"]
    else:
        device.programs = lambda: ["Isotherm", "guest/Other"]
    port = transport_mod.Transport(device)
    monkeypatch.setattr(transport_mod.Transport, "open", lambda **kwargs: port)
    assert cli.main(["device", "programs"] + (["--active"] if active else [])) == 0
    assert json.loads(capsys.readouterr().out) == (["Isotherm"] if active else ["Isotherm", "guest/Other"])


class Port:
    """Transport stub carrying one program and no manifest."""

    corrupt = False

    def __init__(self, serial=None, stall=None):
        self.serial, self.stall = serial, stall
        self.closed = False

    @classmethod
    def open(cls, *, serial=None, stall=None):
        """Open."""
        return cls(serial, stall)

    def programs(self):
        """Programs."""
        return ["Colorbars"]

    def firmware(self):
        """Firmware."""
        return "1.0.0-rc.37"

    def program_manifest(self):
        """Program manifest."""
        return None

    def program_info(self, name=None):
        """Program info."""
        del name
        return type("Info", (), {"params": []})()

    def verify_cc_map(self):
        """Verify the CC map, failing once ``corrupt`` is set."""
        if type(self).corrupt:
            raise CcMapError("device CC map differs from the CCs sent")

    def close(self):
        """Close."""
        self.closed = True


class Cap:
    """Capture stub recording the geometry it was opened at."""

    def __init__(self, device=None, *, width=720, height=576, fps=50):
        self.device, self.width, self.height, self.fps = device, width, height, fps

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Rec:
    """Recorder stub recording how the card was asked to be read."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class Sess:
    """Session stub recording the link every load was given."""

    loads = []

    def __init__(self, transport, **kwargs):
        self.transport, self.kwargs = transport, kwargs

    def load_program(self, name, *, park=True, link=None):
        """Load program."""
        del park
        type(self).loads.append((name, link))

    def ensure_live(self, capture, **kwargs):
        """Ensure live."""


class Link:
    """Link stub standing in for HDMI control of the stimulus source."""

    def __init__(self, host=None):
        self.host = host


@pytest.fixture(name="rig")
def rig_fixture(monkeypatch):
    """Patch every hardware endpoint the probe path reaches for."""
    Sess.loads = []
    Port.corrupt = False
    calls = {"plans": []}
    monkeypatch.setattr(transport_mod, "Transport", Port)
    monkeypatch.setattr(capture_mod, "Capture", Cap)
    monkeypatch.setattr(session_mod, "Session", Sess)
    monkeypatch.setattr(link_mod, "Link", Link)
    monkeypatch.setattr(runner_mod, "run_plan", lambda *a, **kw: calls["plans"].append(kw) or [])
    monkeypatch.setattr(keying_mod, "from_device", fake_keys(calls))
    return calls


def fake_keys(calls):
    """``keying.from_device`` stand-in: every program keyed on its name as content, in class E1."""

    def from_device(transport, names, args, *, reason):
        calls.setdefault("keyed", []).append((transport.firmware(), list(names), args.format, reason))
        return SimpleNamespace(
            key=lambda name: store_mod.ProgramKey.content_env(name, name, "E1"),
            record=lambda: {"class": "E1"},
        )

    return from_device


@pytest.mark.usefixtures("rig")
def test_probe_run_drops_the_link_across_every_program_load(tmp_path, capsys):
    """Standing rule: a Videomancer program change happens with the HDMI link down."""
    assert cli.main(["probe", "run", "--plan", "oat", "--out", str(tmp_path)]) == 0
    assert len(Sess.loads) == 1
    name, link = Sess.loads[0]
    assert name == "Colorbars" and isinstance(link, Link), "load_program must be handed a Link"
    assert capsys.readouterr().out.strip() == "[]"


@pytest.mark.usefixtures("rig")
def test_probe_run_honours_an_explicit_source_host_and_opting_out(tmp_path):
    cli.main(["probe", "run", "--out", str(tmp_path), "--source-host", "pi@other"])
    assert Sess.loads[0][1].host == "pi@other"
    cli.main(["probe", "run", "--out", str(tmp_path), "--no-link"])
    assert Sess.loads[1][1] is None


@pytest.mark.usefixtures("rig")
@pytest.mark.parametrize("corrupt", [False, True])
def test_probe_run_stores_nothing_measured_under_a_changed_cc_map(tmp_path, monkeypatch, capsys, corrupt):
    stored = []
    stored_keys = []
    monkeypatch.setattr(
        store_mod.ResultStore,
        "put",
        lambda _store, name, key, *_a, **_kw: stored.append(name) or stored_keys.append(key.material),
    )
    monkeypatch.setattr(runner_mod, "run_plan", lambda *a, **kw: ["record"])
    Port.corrupt = corrupt
    cli.main(["probe", "run", "--out", str(tmp_path)])
    assert stored == ([] if corrupt else ["Colorbars"])
    assert stored_keys == ([] if corrupt else ["content:Colorbars/env:E1"])
    assert ("CC map differs" in capsys.readouterr().err) is corrupt


def test_probe_run_measures_through_the_capture_and_archives_nothing(rig, tmp_path):
    """Archiving is its own subcommand now: the plan runner only measures."""
    cli.main(["probe", "run", "--out", str(tmp_path)])
    assert "archive" not in rig["plans"][0]


@pytest.fixture(name="harvested")
def harvested_fixture(monkeypatch):
    """Patch the archive run's endpoints, returning what ``harvest`` was handed."""
    seen = {}

    def fake_harvest(archive, **kwargs):
        seen.update(kwargs, archive=archive)
        return harvest_mod.HarvestReport(
            results=[
                harvest_mod.ProgramResult("Colorbars", frames=4),
                harvest_mod.ProgramResult("Roll Shutter", error="BlankTakeError: no picture"),
            ],
            seconds=60.0,
        )

    monkeypatch.setattr(transport_mod, "Transport", Port)
    monkeypatch.setattr(link_mod, "Link", Link)
    monkeypatch.setattr(recorder_mod, "Recorder", Rec)
    monkeypatch.setattr(recording, "require_ffmpeg", lambda *a, **kw: "ffmpeg")
    monkeypatch.setattr(harvest_mod, "harvest", fake_harvest)
    return seen


def test_probe_archive_drives_a_harvest_run_with_link_and_stimulus(harvested, tmp_path, capsys, monkeypatch):
    calls = {}
    monkeypatch.setattr(keying_mod, "from_device", fake_keys(calls))
    args = ["--out", str(tmp_path), "--dwell", "2.5", "--capture", "/dev/video9", "--found-environment"]
    assert cli.main(["probe", "archive"] + args) == 0
    assert harvested["keying"](Port(), ["Colorbars"]).key("Colorbars").material == "content:Colorbars/env:E1"
    assert calls["keyed"] == [("1.0.0-rc.37", ["Colorbars"], "1080p30", "probe archive --found-environment")]
    assert isinstance(harvested["link"], Link) and harvested["player"] is not None
    assert harvested["config"].dwell_s == 2.5
    assert harvested["programs"] is None
    err = capsys.readouterr().err
    assert (
        "4 frames from 2 programs in 1.0 min, 1 failed" in err
    ), "the run summary is a stage line, on stderr"
    assert "Roll Shutter: BlankTakeError: no picture" in err, "every failed program is named with its error"


def test_probe_archive_without_footage_plays_the_codeframe_loop(harvested, tmp_path):
    from syncsummoner.device.playout import LoopPlayer

    assert cli.main(["probe", "archive", "--out", str(tmp_path)]) == 0
    assert isinstance(harvested["player"], LoopPlayer) and harvested["config"].footage is None


def test_the_stall_guard_is_off_unless_asked_for(harvested, tmp_path):
    """Device waits run on liveness; ``--stall`` is the opt-in guard an unattended run may set."""
    assert cli.main(["probe", "archive", "--out", str(tmp_path)]) == 0
    assert harvested["open_transport"]().stall is None
    assert cli.main(["--stall", "600", "probe", "archive", "--out", str(tmp_path)]) == 0
    assert harvested["open_transport"]().stall == 600.0


def test_probe_archive_lists_dark_programs_and_retries_them_when_asked(harvested, tmp_path, capsys):
    from syncsummoner.probe.archive import FrameArchive
    from syncsummoner.probe.store import KeyKind

    FrameArchive(tmp_path).mark_dark("Lumarian", ProgramKey("Lumarian", "1", KeyKind.NAME_FIRMWARE), 0.4)
    assert cli.main(["probe", "archive", "--out", str(tmp_path)]) == 0
    assert harvested["retry_dark"] is False and "skipping dark: Lumarian" in capsys.readouterr().err
    assert cli.main(["probe", "archive", "--out", str(tmp_path), "--retry-dark"]) == 0
    assert harvested["retry_dark"] is True and "retrying dark: Lumarian" in capsys.readouterr().err


def test_probe_archive_records_the_card_losslessly(harvested, tmp_path):
    assert cli.main(["probe", "archive", "--out", str(tmp_path), "--capture", "/dev/video9"]) == 0
    kwargs = harvested["recorder"].kwargs
    assert kwargs["mode"] is recording.FFV1
    assert kwargs["device"] == "/dev/video9"
    assert (kwargs["width"], kwargs["height"], kwargs["fps"]) == (1920, 1080, 30)
    assert harvested["config"].timing == "1080p30"


def test_probe_archive_takes_raster_and_timing_from_one_format(harvested, tmp_path):
    """The transmitter is judged against the same format the card is recorded at."""
    assert cli.main(["probe", "archive", "--out", str(tmp_path), "--format", "ntsc"]) == 0
    config = harvested["config"]
    assert (config.width, config.height, config.capture_fps, config.timing) == (720, 480, 30, "ntsc")
    assert cli.main(["probe", "archive", "--out", str(tmp_path), "--format", "4k"]) == 1


def test_probe_archive_reports_a_device_gone_from_usb_as_a_failure(monkeypatch, tmp_path):
    """A wedge needs a power cycle, so the exit status has to say so."""
    monkeypatch.setattr(transport_mod, "Transport", Port)
    monkeypatch.setattr(link_mod, "Link", Link)
    monkeypatch.setattr(recorder_mod, "Recorder", Rec)
    monkeypatch.setattr(recording, "require_ffmpeg", lambda *a, **kw: "ffmpeg")
    monkeypatch.setattr(harvest_mod, "harvest", lambda *a, **kw: harvest_mod.HarvestReport(gone=True))
    assert cli.main(["probe", "archive", "--out", str(tmp_path)]) == 1


def test_probe_archive_fails_fast_with_no_ffmpeg_and_never_touches_the_rig(monkeypatch, tmp_path):
    """A missing tool must be a clear error before any rig time is spent, not a bare traceback."""

    def unreachable(*a, **kw):
        raise AssertionError("the rig must not be touched before require_ffmpeg is checked")

    monkeypatch.setattr(transport_mod, "Transport", SimpleNamespace(open=unreachable))
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert cli.main(["probe", "archive", "--out", str(tmp_path)]) == 1


def test_repeat_audit_scopes_rules_to_available_profiles(monkeypatch, tmp_path):
    audit = tmp_path / "audit.json"
    statuses = {
        "a": "none",
        "b": "buffered",
        "c": "recursive",
        "d": "unknown",
        "e": "none",
        "absent": "recursive",
    }
    rows = [
        {"program": name, "status": status, "bitstream": "digest", "content": "abc"}
        for name, status in statuses.items()
    ]
    del rows[3]["bitstream"]
    audit.write_text(json.dumps({"config": "hd_hdmi", "programs": rows}), encoding="utf-8")
    profiles = {
        name: SimpleNamespace(
            archive_class="E2", archive_key=ProgramKey.content_env(name, "abc", "E2").digest
        )
        for name in "abcdef"
    }
    monkeypatch.setattr(cli, "_profiles_in", lambda _: profiles)
    monkeypatch.setattr("syncsummoner.compose.features.analyze", lambda *a, **kw: None)
    seen = {}

    def search(*_, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(layers=[], duration=1, save=lambda path: None)

    monkeypatch.setattr("syncsummoner.compose.planner.search", search)
    assert cli.main(["compose", "clip", "--repeat-audit", str(audit), "--require-repeat", "e"]) == 0
    assert seen["require_repeat"] == ["c", "d", "e", "f"]
    profiles["a"].archive_class = ""
    assert "a" in repeatability.required_by_audit(audit, profiles)
    profiles["b"].archive_key = "stale"
    with pytest.raises(ValueError, match="content differs"):
        repeatability.required_by_audit(audit, profiles)


def test_repeat_audit_rejects_invalid_or_ambiguous_records(tmp_path):
    audit = tmp_path / "audit.json"
    row = {"program": "a", "status": "none", "bitstream": "digest"}
    for invalid in [
        None,
        {},
        [None],
        [{"program": "p"}],
        [dict(row, status="other")],
        [dict(row, bitstream=2)],
        [row, row],
    ]:
        audit.write_text(json.dumps({"config": "hd_hdmi", "programs": invalid}), encoding="utf-8")
        with pytest.raises(ValueError, match="repeat-audit"):
            repeatability.required_by_audit(audit, {})
    for raw in [
        '{"config":"sd_hdmi","programs":[]}',
        '{"config":"hd_hdmi","programs":[{"status":"unknown","status":"none"}]}',
    ]:
        audit.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError, match="repeat-audit"):
            repeatability.required_by_audit(audit, {})


def test_compose_passes_the_curve_through(monkeypatch, tmp_path):
    goals = tmp_path / "targets.json"
    goals.write_text('{"structure":[0.25]}', encoding="utf-8")
    seen = {}

    def fake_search(profiles, features, **kwargs):
        del profiles, features
        seen.update(kwargs)
        return SimpleNamespace(
            layers=[], duration=1.0, save=lambda path: Path(path).write_text("{}", encoding="utf-8")
        )

    monkeypatch.setattr("syncsummoner.compose.planner.search", fake_search)
    monkeypatch.setattr(
        "syncsummoner.compose.features.analyze", lambda *a, **k: SimpleNamespace(audio=None, video=None)
    )
    monkeypatch.setattr("syncsummoner.cli._profiles_in", lambda directory: {"p": object()})
    cli.main(
        [
            "compose",
            "clip.mkv",
            "--profiles",
            str(tmp_path),
            "--follow",
            "0.9",
            "--intensity",
            "0.2,0.7",
            "--targets",
            str(goals),
            "--change-bars",
            "2",
            "--quicken",
            "-0.5",
            "--passes",
            "3",
            "--kind",
            "bw",
            "--require-repeat",
            "vendor/Filter, one",
            "--require-repeat",
            "Other",
            "-o",
            str(tmp_path / "score.yaml"),
        ]
    )
    want = {"follow": 0.9, "low": 0.2, "high": 0.7, "bars": 2.0, "quicken": -0.5, "passes": 3, "kind": "bw"}
    assert dataclasses.asdict(seen["curve"]) == want
    assert seen["targets"] == {"structure": [0.25]}
    assert seen["require_repeat"] == ["vendor/Filter, one", "Other"]


@pytest.mark.parametrize(
    "command, flags",
    [
        (
            "render",
            [
                "--played",
                "--prepared",
                "--format",
                "--scratch",
                "--source",
                "--cut-programs",
                "--takes",
                "--reuse-takes",
            ],
        ),
        ("render", ["--audio", "--fade", "--fade-in", "--fade-out", "--no-master", "--take"]),
        ("audition", ["--seconds", "--start", "--audio", "--fade", "--cut-programs"]),
        (
            "compose",
            ["--follow", "--intensity", "--change-bars", "--quicken", "--passes", "--kind", "--format"],
        ),
        ("probe refit", ["--archive", "--jobs", "--ffmpeg"]),
        ("probe names", ["--archive", "--program"]),
        ("score show", ["--profiles"]),
        ("lockcheck", ["--take", "--scratch", "--prepared", "--judge", "--program", "--lead-in", "--route"]),
        (
            "probe archive",
            [
                "--capture",
                "--dwell",
                "--format",
                "--no-link",
            ],
        ),
        ("probe hold", ["--source", "--out", "--workers"]),
        ("probe sweep plan", ["--hold", "--source", "--takes", "--structural"]),
        ("probe sweep capture", ["--chunk", "--attempt", "--source-host"]),
        ("probe sweep collect", ["--chunk"]),
        ("probe sweep commit", ["--archive"]),
    ],
)
def test_every_documented_flag_is_actually_registered(command, flags, capsys):
    """A flag that silently failed to land takes an rig run to discover."""
    with pytest.raises(SystemExit):
        cli.main(command.split() + ["--help"])
    text = capsys.readouterr().out
    missing = [flag for flag in flags if flag not in text]
    assert not missing, f"{command} is missing {missing}"


def _render_stubs(monkeypatch, seen):
    """Stand in for the rig and for ffmpeg, recording what each was asked to do."""
    monkeypatch.setattr(recording, "require_ffmpeg", lambda *a, **k: "ffmpeg")
    monkeypatch.setattr(cli, "_profiles_in", lambda directory: {"g": object()})

    def fake_render(score, source, out, **kwargs):
        seen["render"] = (score, source, out, kwargs)
        Path(out).write_text("take", encoding="utf-8")
        return SimpleNamespace(usable=True, __str__=lambda self: "ok")

    def fake_master(take, audio, out, **kwargs):
        seen["master"] = (take, audio, out, kwargs)
        return kwargs.get("seconds") or 42.0

    monkeypatch.setattr("syncsummoner.compose.render.render_played", fake_render)
    monkeypatch.setattr("syncsummoner.compose.render.take_start", lambda path, **kw: 1.5)
    monkeypatch.setattr("syncsummoner.compose.master.master", fake_master)


def _score_file(tmp_path, sections=1):
    from syncsummoner.compose.score import GestureInstance, Layer, Score, Section

    span = 120.0 / sections
    score = Score(
        duration=120.0,
        sections=[Section(span * i, span * (i + 1), "A") for i in range(sections)],
        layers=[Layer("g", 0, [GestureInstance("hold", 10.0, 1.0)])],
    )
    path = tmp_path / "score.yaml"
    score.save(path)
    return str(path)


def test_render_masters_the_take_into_the_output(monkeypatch, tmp_path):
    seen = {}
    _render_stubs(monkeypatch, seen)
    out = tmp_path / "final.mp4"
    assert (
        cli.main(
            [
                "render",
                _score_file(tmp_path),
                "--source",
                "clip.mkv",
                "--audio",
                "t.flac",
                "-o",
                str(out),
                "--fade",
                "2.5",
            ]
        )
        == 0
    )
    take, audio, mastered, kwargs = seen["master"]
    assert (Path(take).name, audio, mastered) == ("final.take.mp4", "t.flac", str(out))
    assert (kwargs["fade_in"], kwargs["fade_out"], kwargs["seconds"]) == (2.5, 2.5, None)
    assert kwargs["video_start"] == 1.5, "the finished clip starts where the picture does"


def test_render_can_stop_at_the_raw_take(monkeypatch, tmp_path):
    seen = {}
    _render_stubs(monkeypatch, seen)
    take = tmp_path / "raw.mkv"
    assert (
        cli.main(
            [
                "render",
                _score_file(tmp_path),
                "--source",
                "clip.mkv",
                "--take",
                str(take),
                "--no-master",
                "-o",
                str(tmp_path / "final.mp4"),
            ]
        )
        == 0
    )
    assert seen["render"][2] == str(take)
    assert "master" not in seen


def test_audition_windows_the_score_and_masters_that_length(monkeypatch, tmp_path):
    seen = {}
    _render_stubs(monkeypatch, seen)
    assert (
        cli.main(
            [
                "audition",
                _score_file(tmp_path),
                "--source",
                "clip.mkv",
                "--audio",
                "t.flac",
                "--seconds",
                "20",
                "--start",
                "5",
                "-o",
                str(tmp_path / "aud.mp4"),
            ]
        )
        == 0
    )
    assert seen["render"][0].duration == pytest.approx(20.0)
    assert seen["master"][3]["seconds"] == pytest.approx(20.0)
    assert seen["master"][3]["audio_start"] == pytest.approx(5.0)


def test_a_blank_take_is_never_mastered(monkeypatch, tmp_path):
    seen = {}
    _render_stubs(monkeypatch, seen)
    monkeypatch.setattr(
        "syncsummoner.compose.render.render_played",
        lambda *a, **k: SimpleNamespace(usable=False, __str__=lambda self: "blank"),
    )
    assert (
        cli.main(["render", _score_file(tmp_path), "--source", "clip.mkv", "-o", str(tmp_path / "final.mp4")])
        == 1
    )
    assert "master" not in seen


def test_an_existing_take_is_remastered_without_a_pass(monkeypatch, tmp_path):
    seen = {}
    _render_stubs(monkeypatch, seen)
    take = tmp_path / "raw.mkv"
    take.write_bytes(b"take")
    argv = ["render", _score_file(tmp_path), "--source", "clip.mkv", "--take", str(take)]
    assert cli.main(argv + ["--reuse-takes", "-o", str(tmp_path / "final.mp4")]) == 0
    assert "render" not in seen and seen["master"][0] == str(take)
    assert seen["master"][3]["video_start"] == 1.5


def test_a_take_with_no_lock_record_is_not_mastered(monkeypatch, tmp_path, capsys):
    from syncsummoner.compose import lock

    seen = {}
    _render_stubs(monkeypatch, seen)
    monkeypatch.setattr("syncsummoner.compose.render.take_start", lock.take_start)
    argv = ["render", _score_file(tmp_path), "--source", "clip.mkv", "-o", str(tmp_path / "final.mp4")]
    assert cli.main(argv) == 1
    assert "master" not in seen and "no lock record" in capsys.readouterr().err


def test_a_cut_render_asks_the_device_for_programs_only_through_render_cuts(monkeypatch, tmp_path):
    """Asking up front would open the device even when every take is reused."""
    seen = {}
    _render_stubs(monkeypatch, seen)

    def fake_cuts(*_args, **kwargs):
        seen["cuts"] = kwargs
        return []

    monkeypatch.setattr("syncsummoner.compose.render.render_cuts", fake_cuts)
    monkeypatch.setattr("syncsummoner.compose.render.device_programs", lambda: pytest.fail("device opened"))
    argv = ["render", _score_file(tmp_path), "--source", "clip.mkv", "--cut-programs", "g"]
    assert cli.main(argv + ["--reuse-takes", "--no-master", "-o", str(tmp_path / "final.mp4")]) == 0
    assert seen["cuts"]["reuse"] and callable(seen["cuts"]["available"])


def test_default_fades_come_from_the_library(monkeypatch, tmp_path):
    seen = {}
    _render_stubs(monkeypatch, seen)
    from syncsummoner.compose.master import DEFAULT_FADE_S

    cli.main(
        [
            "render",
            _score_file(tmp_path),
            "--source",
            "clip.mkv",
            "--fade-out",
            "0",
            "-o",
            str(tmp_path / "final.mp4"),
        ]
    )
    assert (seen["master"][3]["fade_in"], seen["master"][3]["fade_out"]) == (DEFAULT_FADE_S, 0.0)


def test_the_package_version_is_the_one_that_was_packaged():
    """A release tag is checked against pyproject; this checks the import agrees."""
    tomllib = pytest.importorskip("tomllib")  # 3.11+; the assertion holds on every version

    import syncsummoner

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    packaged = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert syncsummoner.__version__ == packaged


def test_score_show_prints_the_audit_and_fails_on_a_flag(monkeypatch, tmp_path, capsys):
    from syncsummoner.compose.score import Layer, Score

    path = tmp_path / "score.yaml"
    Score(duration=4.0, layers=[Layer("missing", 0, [])]).save(path)
    monkeypatch.setattr(cli, "_profiles_in", lambda directory: {})
    assert cli.main(["score", "show", str(path)]) == 1
    assert "layer 0: missing  ! no profile" in capsys.readouterr().out


def test_render_timing_flags_reach_the_config(monkeypatch, tmp_path):
    seen = {}
    _render_stubs(monkeypatch, seen)
    argv = [
        "render",
        _score_file(tmp_path),
        "--source",
        "clip.mkv",
        "--no-master",
        "-o",
        str(tmp_path / "f.mp4"),
    ]
    assert cli.main(argv + ["--format", "1080p30"]) == 0
    config = seen["render"][3]["config"]
    assert config.fps == 30.0 and not hasattr(config, "cc_budget_hz")
    for retired in (["--cc-budget", "150"], ["--latency-ms", "25"]):
        with pytest.raises(SystemExit):
            cli.main(argv + retired)


def test_evidence_is_judging_by_another_name():
    args = cli.build_parser().parse_args(["evidence", "take.mkv", "--source", "tc.mkv"])
    assert args.func is cli._judge_cmd and args.score is None  # pylint: disable=protected-access


def _check_stubs(monkeypatch, seen, *, failed=False):
    """Stand in for the take check and the splice, recording what each was handed."""
    import numpy as np

    from syncsummoner.compose import render as render_mod
    from syncsummoner.compose import takecheck

    def check(score, plan, takes, clip, **kw):
        del score
        seen["check"] = (list(plan), dict(takes), clip, kw)
        traces = {name: takecheck.Trace(np.arange(3), None, None, None, None, "strip") for name in takes}
        dead = [takecheck.DeadSpan(plan[0].program, 0.0, 1.0, takecheck.Fault.FLAT, None)] if failed else []
        covered = [render_mod.Cut(0.0, 120.0, "Covering")]
        return takecheck.CheckReport(cuts=covered, spans=dead, traces=traces)

    monkeypatch.setattr(takecheck, "check_takes", check)
    monkeypatch.setattr(
        render_mod,
        "splice",
        lambda cuts, takes, picked, out, **kw: seen.update(splice=(cuts, picked, out, kw)),
    )


def test_a_master_is_checked_on_the_identity_clock(monkeypatch, tmp_path, capsys):
    from syncsummoner.probe.footage import ClockModel

    seen = {}
    _check_stubs(monkeypatch, seen, failed=True)
    argv = [
        "check",
        _score_file(tmp_path),
        "--source",
        "clip.mkv",
        "--master",
        "m.mp4",
        "--cut-programs",
        "A,B",
    ]
    assert cli.main(argv) == 1
    plan, takes, clip, kw = seen["check"]
    assert takes == {"master": "m.mp4"} and clip == "clip.mkv" and [c.program for c in plan] == ["master"]
    assert kw["models"] == {"master": ClockModel.identity(60.0)} and "splice" not in seen
    assert cli.main(argv + ["--splice", "x.mp4"]) == 1
    assert "--splice cuts takes, not a master" in capsys.readouterr().err


def test_check_splices_the_covered_plan_or_the_plan_as_rendered(monkeypatch, tmp_path):
    seen = {}
    _check_stubs(monkeypatch, seen)
    out = str(tmp_path / "v3.mp4")
    argv = ["check", _score_file(tmp_path), "--source", "clip.mkv", "--takes", "t", "--cut-programs", "A"]
    assert cli.main(argv + ["--splice", out]) == 0
    cuts, picked, written, kw = seen["splice"]
    assert [c.program for c in cuts] == ["Covering"] and written == out and set(picked) == {"A"}
    assert (kw["config"].width, kw["config"].fps) == (1920, 60.0)
    assert seen["check"][1] == {"A": str(Path("t") / "take-A.mkv")}
    assert cli.main(argv + ["--splice", out, "--as-planned"]) == 0
    assert [c.program for c in seen["splice"][0]] == ["A"]


def test_check_cuts_by_the_locked_attribution_beside_a_take_and_warns_without_one(
    monkeypatch, tmp_path, capsys
):
    import numpy as np

    seen = {}
    _check_stubs(monkeypatch, seen)
    np.save(tmp_path / "take-A.mkv.picked.npy", np.array([4, 6, 8]))
    argv = [
        "check",
        _score_file(tmp_path, 2),
        "--source",
        "clip.mkv",
        "--takes",
        str(tmp_path),
        "--cut-programs",
    ]
    assert cli.main(argv + ["A,B"]) == 0
    attributions = seen["check"][3]["attributions"]
    assert set(attributions) == {"A"} and attributions["A"].tolist() == [4, 6, 8]
    err = capsys.readouterr().err
    assert "B: no locked attribution beside" in err and "A: no locked" not in err


def _lockcheck_stubs(monkeypatch, seen, ok=True):
    """Stand in for the timecoding, the locked play and the verdict, recording what each was handed."""
    from syncsummoner.compose import lockcheck as lockcheck_mod
    from syncsummoner.compose import render as render_mod

    report = SimpleNamespace(ok=ok, summary=lambda: "LOCKED" if ok else "NOT LOCKED")
    monkeypatch.setattr(recording, "require_ffmpeg", lambda *a, **k: "ffmpeg")
    monkeypatch.setattr(
        render_mod,
        "write_timecoded",
        lambda source, out, **kw: seen.update(timecoded=(source, out, kw)) or 90,
    )
    monkeypatch.setattr(
        lockcheck_mod, "lockcheck", lambda take, **kw: seen.update(played=(take, kw)) or report
    )
    monkeypatch.setattr(lockcheck_mod, "judge", lambda take, **kw: seen.update(judged=(take, kw)) or report)


@pytest.mark.parametrize("ok", [True, False])
def test_lockcheck_timecodes_the_footage_plays_it_and_exits_on_the_verdict(monkeypatch, tmp_path, capsys, ok):
    seen = {}
    _lockcheck_stubs(monkeypatch, seen, ok)
    take, clip = tmp_path / "t" / "take.mkv", str(tmp_path / "c.mkv")
    argv = ["lockcheck", "film.mp4", "--take", str(take), "--scratch", clip, "--format", "1080p30"]
    assert cli.main(argv + ["--seconds", "4", "--start", "2", "--lead-in", "2"]) == (0 if ok else 1)
    source, out, kw = seen["timecoded"]
    assert (source, out, kw["seconds"], kw["start"], kw["lead"], kw["tail"]) == (
        "film.mp4",
        clip,
        4.0,
        2.0,
        60,
        60,
    )
    played, kw = seen["played"]
    assert (played, kw["clip"], kw["program"], kw["seconds"]) == (str(take), clip, None, 3.0)
    assert take.parent.is_dir() and "judged" not in seen
    assert capsys.readouterr().out.strip() == ("LOCKED" if ok else "NOT LOCKED")


@pytest.mark.parametrize(
    "flags,clip",
    [(["--judge"], "c.mkv"), (["--judge", "--program", "Teletext"], None)],
    ids=["passthru", "program"],
)
def test_lockcheck_judges_a_recorded_take_alone(monkeypatch, tmp_path, flags, clip):
    seen = {}
    _lockcheck_stubs(monkeypatch, seen)
    argv = ["lockcheck", "--take", str(tmp_path / "take.mkv"), "--scratch", "c.mkv"]
    assert cli.main(argv + flags) == 0
    assert seen["judged"][1]["clip"] == clip and "played" not in seen and "timecoded" not in seen


def test_lockcheck_plays_a_prepared_clip_as_it_is(monkeypatch, tmp_path):
    seen = {}
    _lockcheck_stubs(monkeypatch, seen)
    argv = ["lockcheck", "--prepared", "--take", str(tmp_path / "take.mkv"), "--scratch", "c.mkv"]
    assert cli.main(argv + ["--program", "Teletext"]) == 0
    assert "timecoded" not in seen and seen["played"][1]["seconds"] is None
    assert seen["played"][1]["program"] == "Teletext"


def _judge_stub(monkeypatch, seen):
    """Stand in for judging a take: one that names ``unlocked`` does not lock, ``unproven`` is not proven."""
    import numpy as np

    from syncsummoner.compose import judge as judge_mod
    from syncsummoner.compose.lock import LockError
    from syncsummoner.device.recorder import TakeReport
    from syncsummoner.probe import decoded

    def decode(path, spec, **kw):
        del spec
        seen.append(("clip", str(path), kw))
        return decoded.Features({"codes": np.arange(6)}, str(path))

    monkeypatch.setattr(decoded, "features", decode)

    def judge_take(
        take, *, clip, config, program, score, predict, workers, temporal, source=None, features=None
    ):
        assert temporal is None and source.key == str(clip)
        if features is not None:
            assert features.key == str(take)
        seen.append(
            ("judge", Path(take).name, clip, config.strip_px, program, score is not None, predict, workers)
        )
        if "unlocked" in str(take):
            raise LockError("4/6 clip frames attributed")
        proof = SimpleNamespace(ok="unproven" not in str(take), schedule=lambda: [{"param": 3}])
        found = SimpleNamespace(per_frame=2, picked=np.arange(6), record=lambda: {"drift_ppm": -70.0})
        return SimpleNamespace(
            proof=proof,
            found=found,
            report=TakeReport(frames=4, picture=4),
            check=None,
            lines=lambda: ["judged"],
        )

    monkeypatch.setattr(judge_mod, "judge_take", judge_take)


def test_takes_are_judged_offline_and_their_outcome_kept_beside_them(monkeypatch, tmp_path, capsys):
    seen = []
    _judge_stub(monkeypatch, seen)
    takes = [tmp_path / "take-a.mkv", tmp_path / "take-unproven.mkv"]
    Path(f"{takes[0]}.meta.json").write_text(json.dumps({"attempt-1": {"program": "a"}}), encoding="utf-8")
    argv = [
        "judge",
        *map(str, takes),
        "--source",
        "tc.mkv",
        "--strip-px",
        "4",
        "--workers",
        "3",
        "--no-model",
    ]
    assert cli.main(argv) == 1
    assert seen[0] == ("clip", "tc.mkv", {"workers": 3, "ffmpeg": "ffmpeg"})
    assert seen[1] == ("judge", "take-a.mkv", "tc.mkv", 4, None, False, False, 3)
    meta = json.loads(Path(f"{takes[0]}.meta.json").read_text(encoding="utf-8"))
    assert meta["attempt-1"] == {"program": "a"} and meta["judged"]["lock"] == "ok"
    assert meta["judged"]["evidence_ok"] and meta["judged"]["clip_frames"] == 6
    assert meta["judged"]["frame_line"] == {"drift_ppm": -70.0}
    assert json.loads(Path(f"{takes[1]}.schedule.json").read_text(encoding="utf-8")) == [{"param": 3}]
    assert len(capsys.readouterr().out.splitlines()) == 2
    assert cli.main(["judge", str(takes[0]), "--source", "tc.mkv"]) == 0


def test_a_take_that_does_not_lock_is_said_and_exits_2(monkeypatch, tmp_path):
    seen = []
    _judge_stub(monkeypatch, seen)
    take = tmp_path / "take-unlocked.mkv"
    score = tmp_path / "score.yaml"
    score.write_text("duration: 4.0\nfps: 30.0\n", encoding="utf-8")
    assert cli.main(["judge", str(take), "--source", "tc.mkv", "--score", str(score), "--jobs", "1"]) == 2
    assert seen[-1][5] is True
    judged = json.loads(Path(f"{take}.meta.json").read_text(encoding="utf-8"))["judged"]
    assert judged == {"lock": "LockError: 4/6 clip frames attributed"}


def _configure_judge_stub(_verbosity):
    _judge_stub(pytest.MonkeyPatch(), [])


def test_several_takes_are_judged_in_parallel_processes(monkeypatch, tmp_path):
    seen = []
    _judge_stub(monkeypatch, seen)
    monkeypatch.setattr("syncsummoner.compose.judge.configure", _configure_judge_stub)
    takes = [tmp_path / f"take-{n}.mkv" for n in ("a", "b", "c")]
    assert cli.main(["judge", *map(str, takes), "--source", "tc.mkv", "--jobs", "2", "--workers", "1"]) == 0
    assert all(
        json.loads(Path(f"{t}.meta.json").read_text(encoding="utf-8"))["judged"]["lock"] == "ok"
        for t in takes
    )


def _planned(monkeypatch, tmp_path, times, indices):
    """A score whose only layer plans the given writes, and the argv that schedules it."""
    import numpy as np

    from syncsummoner.compose.vocabulary import Automation

    auto = Automation(
        np.asarray(times, float), np.asarray(indices, np.int32), np.arange(len(times), dtype=np.int32) + 1
    )
    monkeypatch.setattr(cli, "_profiles_in", lambda directory: {})
    monkeypatch.setattr(
        "syncsummoner.compose.planner.plan_automation", lambda score, profiles, **kw: {0: auto}
    )
    return ["score", "plan", _score_file(tmp_path), "--program", "g"]


def test_score_plan_prints_the_messages_each_frame_carries(monkeypatch, tmp_path, capsys):
    """No capacity verdict: a frame of twelve writes is printed as it will be sent, one ack at a time."""
    import numpy as np

    frames = np.repeat(np.arange(1, 40) / 30.0 + 0.02, 12)
    argv = _planned(monkeypatch, tmp_path, frames, np.tile(np.arange(1, 13), 39))
    assert cli.main(argv) == 0
    said = capsys.readouterr().out
    assert said.startswith("g: 468 automation writes, 468 frame-plan rows, 468 sent; 39 frames carry writes")
    assert "busiest frame 2 with 24, median 24 a frame" in said


def test_a_score_carrying_its_cuts_is_cut_by_them_with_no_programs_named(monkeypatch, tmp_path):
    from syncsummoner.compose.cut import Cut
    from syncsummoner.compose.score import Score

    seen = {}
    _render_stubs(monkeypatch, seen)
    path = _score_file(tmp_path, 2)
    score = Score.load(path)
    score.cuts = [Cut(0.0, 60.0, "g"), Cut(60.0, 120.0, "g")]
    score.save(path)

    def fake_cuts(*_args, **kwargs):
        seen["cuts"] = kwargs
        return []

    monkeypatch.setattr("syncsummoner.compose.render.render_cuts", fake_cuts)
    argv = ["render", path, "--source", "clip.mkv", "--no-master", "-o", str(tmp_path / "final.mp4")]
    assert cli.main(argv) == 0
    assert seen["cuts"]["programs"] == [] and "render" not in seen


def test_screen_says_each_picture_safe_or_where_it_flashes(monkeypatch, capsys):
    from syncsummoner.aesthetics import FlashRisk
    from syncsummoner.compose import takecheck

    def gate(path, **kw):
        if path == "bad.mp4":
            raise takecheck.UnsafeOutputError("bad.mp4 flashes harmfully: 5.0 flashes/s")
        assert kw == {"strip_px": 8, "ffmpeg": "ffmpeg"}
        return FlashRisk(2.0, 1.0, 0.5, (), True)

    monkeypatch.setattr(takecheck, "gate", gate)
    assert cli.main(["screen", "good.mp4", "--strip-px", "8"]) == 0
    assert cli.main(["screen", "good.mp4", "bad.mp4", "--strip-px", "8"]) == 1
    said = capsys.readouterr().err
    assert "good.mp4: safe, peak 2.0 flashes/s, 0.5 red" in said and "bad.mp4 flashes harmfully" in said
