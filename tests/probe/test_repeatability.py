"""Repeated exposures of measured settings must agree on identity, timing and safety."""

# pylint: disable=missing-function-docstring

from copy import deepcopy

import pytest

from syncsummoner.probe.repeatability import assess


def exposure(setpoint, value, intensity, *, hazard=None):
    return {
        "setpoint": setpoint,
        "params": [value] + [512] * 11,
        "window": [setpoint * 45 + 13, (setpoint + 1) * 45],
        "safe": hazard is None,
        "static": hazard == "static",
        "blank": hazard == "blank",
        "flashing": hazard == "flashing",
        "red_flashing": hazard == "red_flashing",
        "intensity": intensity,
    }


def test_match_by_setpoint_and_preserve_primary_measurements():
    runs = [
        [exposure(7, 255, 0.2), exposure(1, 511, 0.7)],
        [exposure(1, 511, 0.5), exposure(7, 255, 0.3)],
        [exposure(7, 255, 0.1), exposure(1, 511, 0.6)],
    ]
    original = deepcopy(runs)
    summary, settings = assess(runs)
    assert runs == original
    assert summary["runs"] == 3 and summary["accepted"] == 2
    for setting, primary, bounds in zip(settings, original[0], ([0.1, 0.3], [0.5, 0.7]), strict=True):
        assert {k: v for k, v in setting.items() if k != "repeatability"} == primary
        assert setting["repeatability"]["accepted"] is True
        assert setting["repeatability"]["intensity"] == bounds


@pytest.mark.parametrize("hazard", ["blank", "static", "flashing", "red_flashing"])
@pytest.mark.parametrize("unsafe_run", [0, 1, 2])
def test_one_unsafe_exposure_disqualifies_every_use_of_those_parameters(hazard, unsafe_run):
    runs = [[exposure(0, 40, 0.2), exposure(1, 41, 0.2), exposure(2, 40, 0.2)] for _ in range(3)]
    runs[unsafe_run][2] = exposure(2, 40, 0.3, hazard=hazard)
    original = deepcopy(runs)
    summary, settings = assess(runs)
    assert runs == original
    assert summary["accepted"] == 1
    assert [s["repeatability"]["accepted"] for s in settings] == [False, True, False]
    assert [s["safe"] for s in settings] == [True, True, unsafe_run != 0]
    assert [s["intensity"] for s in settings] == [s["intensity"] for s in original[0]]


@pytest.mark.parametrize("runs", [[], [[exposure(0, 1, 0.1)]]])
def test_repetition_requires_multiple_runs(runs):
    with pytest.raises(ValueError):
        assess(runs)


@pytest.mark.parametrize("run", [0, 1])
@pytest.mark.parametrize("mismatch", ["duplicate", "missing", "params", "window"])
def test_cannot_compare_mismatched_exposures(run, mismatch):
    runs = [[exposure(0, 100, 0.1), exposure(1, 200, 0.2)] for _ in range(2)]
    changed = runs[run]
    if mismatch == "duplicate":
        changed.append(deepcopy(changed[0]))
    elif mismatch == "missing":
        changed.pop()
    else:
        changed[1][mismatch][-1] += 1
    with pytest.raises(ValueError):
        assess(runs)


def test_matching_duplicate_setpoints_are_still_ambiguous():
    repeated = [exposure(1, 50, 0.2), exposure(1, 50, 0.3)]
    with pytest.raises(ValueError):
        assess([repeated, deepcopy(repeated)])


def test_rank_span_uses_midrank_and_keeps_safety_separate():
    primary = [exposure(i, i, v) for i, v in enumerate([0.1, 0.1, 0.5])]
    repeat = [exposure(i, i, v) for i, v in enumerate([0.5, 0.3, 0.1])]
    summary, rows = assess([primary, repeat])
    assert [s["repeatability"]["rank_span"] for s in rows] == [0.75, 0.25, 1.0]
    assert summary["mean_rank_span"] == pytest.approx(2 / 3)
    assert summary["accepted"] == 3


def test_ambiguous_or_nonfinite_exposure_cannot_support_a_repeat():
    row = exposure(1, 21, 0.1)
    with pytest.raises(ValueError, match="ambiguous"):
        assess([[row], [{**row, "ambiguous": True}]])
    with pytest.raises(ValueError, match="nonfinite"):
        assess([[row], [{**row, "intensity": float("nan")}]])
