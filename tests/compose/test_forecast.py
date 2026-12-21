"""Held-out CLI evaluation, coverage boundaries and split integrity."""

# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest

from syncsummoner import cli
from syncsummoner.compose import features, forecast, temporal_audio


def _record(root, name, **override):
    size = 16
    changes = np.broadcast_to((np.arange(size) % 2)[:, None, None], (size, 3, 3)).astype(float)
    fields = {
        "version": 2,
        "evidence_ok": True,
        "times": np.arange(size) / 30,
        "spans": [1, 2],
        "source_key": name,
        "take_key": name,
        "program": name,
        "source_frame": np.arange(size),
        "valid": np.ones(size, bool),
        "breaks": np.zeros(size, bool),
        "landings": np.zeros(size, int),
        "changes": changes,
        "longer": changes[:, None],
    }
    fields.update(override)
    np.savez(root / f"{name}.npz", **fields)
    return {"take": f"{name}.npz"}


def _manifest(root, **override):
    config = {"train": [_record(root, "one", source_seed="7")], "test": [_record(root, "two", **override)]}
    path = root / "split.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_temporal_cli(tmp_path, capsys, monkeypatch):
    path = _manifest(tmp_path, landings=np.r_[0, 0, 4, -1, np.zeros(12, int)])
    manifest = json.loads(path.read_text())
    manifest["test"][0].update(source_cuts=[0, 2, 4], edits=[8], settings=[9], audio="track.wav")
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(features, "load_audio", lambda path: (path,))
    monkeypatch.setattr(features, "analyze_audio", lambda path, rng: path.name)
    monkeypatch.setattr(
        temporal_audio,
        "audio_report",
        lambda audio, times, bits: [audio, len(times), int(np.isfinite(bits).sum())],
    )
    assert cli.main(["temporal", str(path), "--bins", "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    test = result["test"][0]
    assert test["audio"] == ["track.wav", 16, 12]
    assert test["switching_audio"] == ["track.wav", 16, 12]
    assert result["lags"]["2"]["events"] == 9
    assert test["labels"]["source_cuts"]["marked"] == 3
    assert {k: v["events"] for k, v in test["labels"].items()} == {
        "source_cuts": 1,
        "edits": 0,
        "settings": 1,
        "landings": 1,
    }
    assert test["bits"]["history"] < test["bits"]["marginal"]
    assert "short_mixture" in test["bits"]
    assert "short_switching" in test["bits"]
    assert test["bits"]["switching"] == result["lags"]["1"]["bits"]["switching"]


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("program", "one", "disjoint"),
        ("source_seed", "7", "disjoint"),
        ("take_key", "one", "one entry"),
        ("version", 1, "v2"),
        ("evidence_ok", False, "passing evidence"),
        ("times", np.zeros(16), "timestamps"),
        ("spans", [1, 3], "inconsistent"),
        ("spans", [2, 3], "invalid temporal"),
        ("valid", np.zeros(16, bool), "no valid"),
    ],
)
def test_reject_invalid(tmp_path, field, value, reason):
    with pytest.raises(ValueError, match=reason):
        forecast.evaluate(_manifest(tmp_path, **{field: value}))


def test_subclips(tmp_path):
    first = _record(tmp_path, "a")
    second = _record(tmp_path, "b", source_key="a")

    def part(start, stop):
        return {"start": start, "stop": stop, "clip": "b"}

    for parts, reason in [([], "no selected"), ([part(0, 5), part(3, 8)], "disjoint")]:
        with pytest.raises(ValueError, match=reason):
            forecast.load_trace(tmp_path, dict(second, segments=parts))
    with pytest.raises(ValueError, match="indices"):
        forecast.load_trace(tmp_path, dict(second, edits=[16]))
    train = forecast.load_trace(tmp_path, first)
    test = forecast.load_trace(tmp_path, dict(second, segments=[part(4, 8), part(8, 12)]))
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(test.values[:, 1, 0])), [6, 7, 10, 11])
    with pytest.raises(ValueError, match="overlapping"):
        forecast.check_split([train], [test])
    with pytest.raises(ValueError, match="both"):
        forecast.check_split([], [test])


def test_direct_cli_scores_the_future_without_crossing_edits(tmp_path, capsys):
    path = _manifest(tmp_path)
    spec = json.loads(path.read_text())
    spec.update(horizons=[1, 3])
    spec["test"][0].update(edits=[8], settings=[5])
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert cli.main(["temporal", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["planned"] is False
    first, third = report["horizons"].values()
    assert first["events"] == 10 and third["events"] == 6
    assert third["across_settings"]["events"] == 3
    assert third["within_settings"]["events"] == 3
    assert third["mae"]["persistence"] == 1
    assert third["rmse"]["source"] == 0
    assert third["test"][0]["adaptive_choices"]["persistence"] == 6
    assert third["test"][0]["cold_events"] == 6
    assert first["mae"]["adaptive"] < first["mae"]["persistence"]
    assert third["test"][0]["events"] == third["events"]


def test_direct_split_requires_distinct_scheduled_vectors_and_recordings(tmp_path):
    initial = np.zeros(12, int)
    plan = np.zeros((16, 12), int)
    a = _record(tmp_path, "A", program="same", initial=initial, planned=plan, source_seed="4")
    plan[1, 0] = 8
    b = _record(tmp_path, "B", program="same", initial=initial, planned=plan, predecessor_seed="4")
    path = tmp_path / "direct.json"

    def run(split):
        path.write_text(
            json.dumps({"train": [a], "test": [b], "horizons": [1], "split": split, "period": 4}),
            encoding="utf-8",
        )
        return forecast.evaluate(path)

    with pytest.raises(ValueError, match="overlapping control"):
        run("settings")
    with pytest.raises(ValueError, match="disjoint"):
        run("stimuli")
    assert run("loads")["planned"]
    b["segments"] = [{"start": 1, "stop": 16}]
    result = run("settings")["horizons"]["1"]
    assert result["events"] == 10
    assert {"full", "planned", "seasonal"} <= result["mae"].keys()
    assert result["mae"]["seasonal"] == 0
    c = _record(tmp_path, "C", program="same", initial=initial, planned=plan, source_seed="4")
    path.write_text(
        json.dumps({"train": [a, c], "test": [b], "horizons": [1], "split": "loads", "initialize": True})
    )
    initial_fit = forecast.evaluate(path)["horizons"]["1"]["initial"]
    assert initial_fit["folds"] == 2
    assert initial_fit["expert"] == "planned"
    b.update(a)
    with pytest.raises(ValueError, match="one entry"):
        run("loads")


@pytest.mark.parametrize("horizons", [[], [1, 1], [True], [-1], "1"])
def test_bad_horizons(tmp_path, horizons):
    path = _manifest(tmp_path)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), horizons=horizons)), encoding="utf-8")
    with pytest.raises(ValueError, match="horizons"):
        forecast.evaluate(path)


def test_invalid_forecast_plans_and_splits(tmp_path):
    for fields in [
        {"initial": [0] * 12},
        {"initial": [0] * 12, "planned": [[0]] * 16},
        {"initial": [1024] * 12, "planned": np.zeros((16, 12), int)},
    ]:
        with pytest.raises(ValueError, match="plan"):
            forecast.load_trace(tmp_path, _record(tmp_path, "bad", **fields))
    a, b, c = (
        forecast.load_trace(tmp_path, _record(tmp_path, name, program=name[0])) for name in ["a", "b", "aa"]
    )
    with pytest.raises(ValueError, match="unknown"):
        forecast.check_split([a], [b], split="groups")
    with pytest.raises(ValueError, match="one program"):
        forecast.check_split([a], [b], split="loads")
    with pytest.raises(ValueError, match="planned"):
        forecast.check_split([a], [c], split="settings")


def test_training_only_start_and_reset(tmp_path):
    path = _manifest(tmp_path)
    spec = json.loads(path.read_text())
    spec.update(initialize=True, horizons=[1])
    spec["test"][0]["edits"] = [8]

    def run():
        path.write_text(json.dumps(spec))
        return forecast.evaluate(path)["horizons"]["1"]

    spec["train"].append(_record(tmp_path, "repeat", program="one"))
    fallback = run()
    assert fallback["initial"] == {"expert": "persistence", "folds": 0, "mae": {}}
    assert fallback["mae"]["adaptive"] == fallback["mae"]["initialized"]
    spec["train"].append(_record(tmp_path, "other"))
    result = run()
    assert result["initial"]["folds"] == 2
    assert result["initial"]["expert"] == "source"
    assert result["initial"]["mae"]["persistence"] == 1
    assert result["mae"]["initialized"] == 0
    assert result["mae"]["adaptive"] == pytest.approx(2 / result["events"])
    assert result["test"][0]["cold"]["events"] == 2
    changed = np.zeros((16, 3, 3))
    changed[:, 0] = (np.arange(16) % 2)[:, None]
    spec["test"] = [_record(tmp_path, "changed", changes=changed)]
    revised = run()
    assert revised["initial"] == result["initial"]
    assert revised["mae"]["selected"] > revised["mae"]["initialized"] > 0
    assert revised["mae"]["adaptive"] == 0
    spec["initialize"] = "false"
    with pytest.raises(ValueError, match="initialize"):
        run()
