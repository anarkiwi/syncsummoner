"""Structured clips through the CLI, H.264 encoder, real decoder and profile selection."""

# pylint: disable=missing-function-docstring

import json
from types import SimpleNamespace

import numpy as np
import pytest

from syncsummoner import cli
from syncsummoner.compose import planner, render, session
from syncsummoner.probe import archive_doctor, decoded, effects, sweep_cmds
from syncsummoner.probe.sweep_cmds import _region_source, _structured


@pytest.fixture(name="stamp")
def stamp_fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNCSUMMONER_TIMECODE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setitem(render.SESSION_FORMATS, "1080p30", (320, 180, 30))
    monkeypatch.setattr(session, "session_frames", lambda *_a, **_kw: (4, 4))

    def make(name, *options, fixed=False, extension="mkv"):
        path = tmp_path / f"{name}.{extension}"
        argv = [
            "--stall",
            "1",
            "probe",
            "timecode",
            "--synthetic",
            "4",
            "--shot-frames",
            "40",
            *([] if fixed else ["--structured", "16", "--phase-frames", "4"]),
            "--out",
            str(path),
        ]
        return str(path), cli.main([*argv, *options])

    return make


def test_paired_clips_decode_and_keep_separate_profiles(stamp, tmp_path, capsys):
    paths = []
    profiles = {"p": SimpleNamespace(effects={"bw": {"saturation": [0, 0]}})}
    entries = profiles["p"].effects
    for colour in ("bw", "full"):
        path, status = stamp(colour, "--colour", colour, "--periods", "2")
        assert status == 0
        paths.append(path)
        data = decoded.features(path, workers=1)
        assert np.array_equal(data.codes, np.arange(-4, 84) % 65536)
        delta = np.abs(np.diff(data.luma.astype(np.int16), axis=0)).mean(axis=(1, 2))
        assert min(delta[:3]) > 0 and min(delta[-3:]) > 0
        body = data.luma[4:84].astype(np.int16)
        for period in body.reshape(2, 40, *body.shape[1:]):
            changes = np.abs(np.diff(period, axis=0)).mean(axis=(1, 2))
            assert changes[19:35].min() > changes[:19].max()
            assert changes.argmax() == 35
        assert np.abs(body[:40] - body[40:]).mean() < np.abs(body[20] - body[24]).mean()
        record = sweep_cmds.stimulus_record(path)
        plans = {"p": {"source": path, "regions": {"structured": record, "shot_frames": 40}}}
        assert archive_doctor.shot_aligned(plans).ok
        key, entry = effects.entry_of(tmp_path, dict(record, clip=path, sha256=decoded.content_key(path)), [])
        assert entry["phases"]["reverse"] == [28, 36]
        entries[key] = entry
        assert planner.clip_kind(None, profiles, key)[0] == key
        record["stimulus"]["seed"] += 1
        assert not archive_doctor.shot_aligned(plans).ok
    assert len(entries) == 3 and planner.clip_kind(None, profiles)[0] == "bw"
    capsys.readouterr()
    assert cli.main(["probe", "pair", *paths, "--workers", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["periods"] == 2 and report["clips"]["colour"] == paths[1]
    assert max(report["luma_mae"].values()) < 2
    assert cli.main(["probe", "pair", paths[0], paths[0]]) == 1


def test_stamp_rejects_partial_or_ambiguous_periods(stamp):
    for args in (
        [],
        ["--colour", "bw", "--periods", "2", "--seconds", "1"],
        ["--colour", "full", "--seconds", "1"],
    ):
        assert stamp("invalid", *args)[1] == 1


def test_fixed_shot_plan_identity_and_moving_padding(stamp, tmp_path, capsys):
    paths = []
    for colour in ("bw", "full"):
        path, status = stamp(colour, "--repeat-shot", "8", "--colour", colour, "--periods", "2", fixed=True)
        assert status == 0
        paths.append(path)
        data = decoded.features(path, workers=1)
        assert np.array_equal(data.codes, np.arange(-4, 84) % 65536)
        delta = np.abs(np.diff(data.luma.astype(np.int16), axis=0)).mean(axis=(1, 2))
        assert min(delta[:3]) > 0 and min(delta[-3:]) > 0
        body = data.luma[4:84].astype(np.int16)
        assert np.abs(body[:40] - body[40:]).mean() < np.abs(np.diff(body[:40], axis=0)).mean()
        args = SimpleNamespace(source=path, audio=None)
        config = render.RenderConfig.for_format("1080p30")
        frames, shot, _, _, guard, record = _region_source(args, config, 2)
        assert (frames, shot, guard) == (80, 40, 15)
        assert record["family"] == "fixed-v1" and record["stimulus"]["repeat_shot"] == 8
        said = {"source": path, "regions": {"structured": record, "shot_frames": shot}}
        assert archive_doctor.shot_aligned({"p": said}).ok
        from syncsummoner.probe.locked import SweepError

        with pytest.raises(SweepError, match="guard of at least 15"):
            _structured(said, 2)
        said["regions"]["guard_frames"] = guard
        assert _structured(said, 2) == record
        with pytest.raises(SweepError, match="guard of at least 16"):
            _structured(said, 3)
        key, entry = effects.entry_of(tmp_path, dict(record, clip=path, sha256=decoded.content_key(path)), [])
        assert key.startswith("fixed-v1-") and "phases" not in entry
        record["stimulus"]["repeat_shot"] += 1
        assert not archive_doctor.shot_aligned({"p": said}).ok
        assert effects.profile_kind(record) != key
    capsys.readouterr()
    assert cli.main(["probe", "pair", *paths, "--workers", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["periods"] == 2 and set(report["luma_mae"]) == {"shot"}
    for opts in (["--phase-frames", "4"], ["--seconds", "1"]):
        assert stamp("invalid", "--repeat-shot", "0", "--colour", "full", *opts, fixed=True)[1] == 1


def test_raster_pair_checks_neutral_words_and_motion(stamp, capsys):
    from pathlib import Path
    from syncsummoner.raster import Raster, write

    paths = []
    for colour in ("bw", "full"):
        path, status = stamp(
            colour, "--colour", colour, "--periods", "2", "--predecessor-seed", "17", extension="ssr"
        )
        assert status == 0
        paths.append(path)
    assert cli.main(["probe", "pair", *paths]) == 0
    other = Raster(paths[1])
    Path(paths[0]).write_bytes(Path(paths[1]).read_bytes())
    assert cli.main(["probe", "pair", *paths]) == 1
    assert "chroma" in capsys.readouterr().err
    other.records[4, 1] = 1
    write(paths[1], other.tiles, other.records, lead=4, tail=4, strip_rows=8)
    assert cli.main(["probe", "pair", *paths]) == 1
    assert "schedules" in capsys.readouterr().err
