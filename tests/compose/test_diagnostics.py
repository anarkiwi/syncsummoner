"""Offline program diagnostics with synthetic camera and playout clocks."""

# pylint: disable=missing-function-docstring

import json
from pathlib import Path

from syncsummoner import cli, naming
from syncsummoner.compose import diagnostics, lock
from syncsummoner.device import v4l2rec
from syncsummoner.probe import decoded
from tests.compose.locked import CLEAN, STANDARD, take


def test_doctor_keeps_good_and_bad_takes_without_a_rig(tmp_path, monkeypatch, capsys):
    good = tmp_path / "good.mkv"
    bad = tmp_path / "loss.mkv"
    data = {good: take(CLEAN), bad: take(STANDARD)}
    for path, played in data.items():
        lock.save_lock(path, played.flips, **played.kw)
        v4l2rec.sidecar(path).write_bytes(played.frames.tobytes())
        meta = {
            "attempt-1": {"fault": "previous failure"},
            "attempt-2": {
                "program": path.stem,
                "before": {"firmware": "1.0.2"},
                "program_info": {"id": "example.id"},
                "identity": {"local_content": "digest"},
            },
        }
        naming.meta_path(path).write_text(json.dumps(meta), encoding="utf-8")

    def cached(path, *_, store):
        assert not store
        return data[tmp_path / path]

    monkeypatch.setattr(decoded, "features", cached)
    assert cli.main(["device", "doctor", "--takes", str(good), str(bad), str(tmp_path / "missing")]) == 1
    first, second, missing = json.loads(capsys.readouterr().out)["takes"]
    assert first["ok"] and first["identity"]["local_content"] == "digest"
    assert first["identity"]["firmware"] == "1.0.2" and first["attempt"] == 2
    assert not second["ok"] and second["capture"]["driver_drops"] > 0
    assert not missing["ok"] and "FileNotFoundError" in missing["issues"][0]
    assert not lock.picked_path(good).is_file()


def test_fault_and_baseline_do_not_need_video(tmp_path, capsys):
    take_file = tmp_path / "take.mkv"
    naming.meta_path(take_file).write_text(
        json.dumps({"attempt-1": {"program": "P", "fault": "load failed"}}), encoding="utf-8"
    )
    baseline = tmp_path / "old.json"
    baseline.write_text(
        json.dumps({"takes": [{"program": "P", "issues": [], "identity": {"firmware": "older"}}]}),
        encoding="utf-8",
    )
    assert cli.main(["device", "doctor", "--baseline", str(baseline), "--takes", str(take_file)]) == 1
    diff = json.loads(capsys.readouterr().out)["changes"]["P"]
    assert diff["before"]["identity"]["firmware"] == "older" and diff["after"]["issues"] == ["load failed"]
    assert cli.main(["device", "doctor", "--takes", str(take_file), "--fix"]) == 1


def test_live_changes_report_keeps_missing_checks_and_omits_unchanged():
    row = {"check": "firmware.version", "detail": "1.0.2", "ok": True}
    before = {"findings": [row, dict(row, check="program.identity")]}
    assert list(diagnostics.changes(before, {"findings": [row]})) == ["program.identity"]


def test_reference_tracks_wrong_and_unreadable_codes_separately():
    from types import SimpleNamespace
    import numpy as np

    pictures = np.arange(8, dtype=np.uint8).reshape(-1, 1, 1, 1)
    found = SimpleNamespace(picked=np.array([0, 1, 2, -1, 4, 5]), source_offset=2)
    source = SimpleNamespace(codes=np.arange(-2, 6), small=pictures)
    captured = SimpleNamespace(codes=np.array([0, 1, 3, 3, -1, 5]), small=pictures[2:])
    check = diagnostics.reference_health(found, captured, source)
    assert check["wrong"] == 1 and check["first_wrong"] == 2
    assert check["unreadable"] == 1 and check["checked"] == 5
    assert check["luma_mae"] == {"previous": 1, "expected": 0, "next": 1}


def test_doctor_compares_passthru_against_raster_and_checks_identity(tmp_path, monkeypatch, capsys):
    import numpy as np

    movie = tmp_path / "take.mkv"
    chart = tmp_path / "chart.ssr"
    played = take(CLEAN)
    lock.save_lock(movie, played.flips, **played.kw)
    v4l2rec.sidecar(movie).write_bytes(played.frames.tobytes())
    naming.meta_path(movie).write_text(
        json.dumps({"attempt-1": {"program": "Passthru", "raster_sha256": "known"}}), encoding="utf-8"
    )
    index = np.arange(played.lead + played.count + played.tail)
    images = (index % 251).astype(np.uint8)[:, None, None, None]
    source = decoded.Features({"codes": (index - played.lead) % 65536, "small": images}, "known")
    got = decoded.Features({"codes": played.codes, "small": images[played.frame % len(images)]}, "capture")
    monkeypatch.setattr(decoded, "features", lambda path, *a, **kw: source if Path(path) == chart else got)
    args = ["device", "doctor", "--reference", str(chart), "--takes", str(movie)]
    assert cli.main(args) == 0
    record = json.loads(capsys.readouterr().out)["takes"][0]
    assert record["reference"]["checked"] == played.count
    got.small[:] = images[(played.frame + 1) % len(images)]
    assert cli.main(args) == 1
    assert "picture alignment unresolved" in capsys.readouterr().out
    source.key = "changed"
    assert cli.main(args) == 1
    assert "differs from uploaded" in capsys.readouterr().out
