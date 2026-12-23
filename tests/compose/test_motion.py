"""Structured chart classification and protected paired comparisons."""

# pylint: disable=missing-function-docstring

import json
from types import SimpleNamespace

import numpy as np
import pytest

from syncsummoner.compose.motion import structured_picture
from syncsummoner.compose.stimulus import Stimulus
from tools import motionstudy

CHART = Stimulus(7, 128, 64, shot_frames=48, structured=8, phase=4).key()


def moving():
    x = np.arange(48)
    return np.broadcast_to(
        np.where((x[:, None] + x) % 24 < 12, 220, 30).astype(np.uint8)[:, None], (48, 8, 48)
    ).copy()


def test_setting_changes_cannot_animate_a_held_picture():
    shots = moving()
    data = np.repeat(shots[:4], 48, axis=0)
    rng = np.random.default_rng(11)
    data += rng.integers(0, 3, data.shape, dtype=np.uint8)
    report, windows = structured_picture(data, CHART, np.ones(192, bool), np.zeros(192, bool))
    assert report.frozen and report.mostly_picture and not report.usable
    assert len(windows) == 4


def test_uniform_setting_and_incomplete_intervals():
    frames = np.concatenate([moving(), moving(), np.zeros_like(moving()), moving()[:18]])
    valid = np.ones(len(frames), bool)
    report, windows = structured_picture(frames, CHART, valid, ~valid)
    assert report.usable and report.frames == 96 and report.picture == 64
    assert windows[0].usable and not windows[2].mostly_picture and windows[3] is None
    valid[15] = False
    breaks = np.zeros_like(valid)
    breaks[48 + 14] = True
    report, windows = structured_picture(frames, CHART, valid, breaks)
    assert windows[:2] == (None, None) and not report.usable
    assert not structured_picture(frames, CHART, ~np.ones_like(valid), breaks)[0].frames
    with pytest.raises(ValueError, match="phases"):
        structured_picture(frames, {**CHART, "phases": {}}, valid, breaks)


def test_stoneburner_replay(tmp_path, monkeypatch):
    clip = tmp_path / "chart.json"
    clip.write_text(json.dumps(CHART), encoding="utf8")
    manifest = tmp_path / "cases.json"
    manifest.write_text(
        json.dumps({"moving": {"take": "one", "stimulus": clip.name, "usable": True}}), encoding="utf8"
    )
    frames = moving()
    picked = np.arange(0, 96, 2)
    data = np.zeros((96, *frames.shape[1:]), np.uint8)
    data[picked] = frames
    data[::4] = frames[0]
    np.savez(tmp_path / "one.features.npz", luma=data, meta=json.dumps({"key": "one"}), codes=np.zeros(96))
    np.savez(tmp_path / "one.lock.npz")
    np.savez(
        tmp_path / "one.temporal.npz",
        take_key="one",
        source_key="source",
        capture=picked,
        valid=np.ones(48, bool),
        breaks=np.zeros(48, bool),
    )
    found = SimpleNamespace(complete=True, picked=picked, first_capture=0, faults=0, strays=0)
    monkeypatch.setattr(motionstudy, "recorded_attribution", lambda *a, **k: found)
    monkeypatch.setattr(motionstudy, "read_log", lambda _: None)
    result = motionstudy.study(manifest, tmp_path / "study")
    assert result["spent"] == 2
    assert "phases" in result["nominations"]
    assert result["arms"]["phases"]["losses"] == []
    parallel = motionstudy.study(manifest, tmp_path / "concurrent", workers=3)
    assert parallel == result
    for arm in ("aligned", "phases"):
        evidence = f"{arm}/evidence.json"
        assert (tmp_path / "study" / evidence).read_bytes() == (
            tmp_path / "concurrent" / evidence
        ).read_bytes()
    found.complete = False
    with pytest.raises(ValueError, match="continuous"):
        motionstudy.study(manifest, tmp_path / "broken")
    plan = json.loads((tmp_path / "broken" / "plan.json").read_bytes())
    assert plan["protected_cases"] == {"moving": {"correct": ["take", "held", "uniform"]}}
    assert set(plan["sources"]) == {"motionstudy.py", "motion.py", "recorder.py"}
    found.complete = True
    incomplete = {arm: {"correct": {"take": 1, "held": 1}} for arm in ("stride", "aligned", "phases")}
    monkeypatch.setattr(motionstudy, "replay", lambda *_: incomplete)
    with pytest.raises(ValueError, match="case"):
        motionstudy.study(manifest, tmp_path / "missing-control")


def test_study_rejects_ambiguous_labels_and_partial_shots():
    data = moving()
    picked = np.arange(len(data))
    with pytest.raises(ValueError, match="boolean"):
        motionstudy.evaluate(data, 0, picked, CHART, "false")
    with pytest.raises(ValueError, match="whole shots"):
        motionstudy.evaluate(data, 0, picked[:-1], CHART, True)


def test_study_rejects_duplicate_recordings_and_invalid_worker_count(tmp_path):
    manifest = tmp_path / "cases.json"
    output = tmp_path / "study"
    with pytest.raises(ValueError, match="workers"):
        motionstudy.study(manifest, output, workers=0)
    np.savez(tmp_path / "one.temporal.npz", take_key="same", source_key="source")
    (tmp_path / "chart.json").write_text(json.dumps(CHART), encoding="utf8")
    case = {"take": "one", "stimulus": "chart.json", "usable": True}
    manifest.write_text(json.dumps({"a": case, "b": case}), encoding="utf8")
    with pytest.raises(ValueError, match="duplicate recording"):
        motionstudy.study(manifest, output)
    assert not output.exists()
