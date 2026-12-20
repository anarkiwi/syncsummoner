"""Offline program diagnostics with synthetic camera and playout clocks."""

# pylint: disable=missing-function-docstring

import json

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
