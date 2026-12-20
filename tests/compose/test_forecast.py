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
