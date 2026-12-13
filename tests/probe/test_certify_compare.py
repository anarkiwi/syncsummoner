"""Certify takes against their archive: pairing frames, the noise floor and per-setting verdicts."""

# pylint: disable=missing-function-docstring

import json
from types import SimpleNamespace

import numpy as np
import pytest

from syncsummoner.probe import certify_compare as cc
from syncsummoner.probe.archive import GAP

SHAPE = (3, 6, 8)


def pictures(count, seed=0):
    return np.random.default_rng(seed).integers(16, 240, size=(count, *SHAPE), dtype=np.uint8)


def rows(setpoints, shown, *, ambiguity=None):
    ambiguity = [0] * len(setpoints) if ambiguity is None else ambiguity
    return [
        {"frame": i, "setpoint": s, "shown": c, "ambiguity": a}
        for i, (s, c, a) in enumerate(zip(setpoints, shown, ambiguity))
    ]


def test_plane_mad_is_each_planes_mean_absolute_difference():
    a = np.zeros((300, *SHAPE), dtype=np.uint8)
    b = a.copy()
    b[:, 1] = 3
    b[7, 0, 0, 0] = 48
    got = cc.plane_mad(a, b)
    assert got.shape == (300, 3)
    np.testing.assert_allclose(got[:, 1], 3.0)
    assert got[7, 0] == pytest.approx(1.0) and got[6, 0] == 0.0


def test_last_of_keeps_each_keys_last_capture():
    key, at = cc.last_of(np.array([5, 3, 5, 3, 9]), np.array([0, 1, 2, 3, 4]))
    assert key.tolist() == [3, 5, 9] and at.tolist() == [3, 2, 4]
    assert cc.last_of(np.zeros(0), np.zeros(0))[0].size == 0


def test_keyed_drops_unsettled_and_unattributed_captures():
    key, at = cc.keyed(np.array([0, GAP, 1, 1]), np.array([4, 5, -1, 6]), np.arange(4))
    assert (key >> cc.SHOWN_BITS).tolist() == [0, 1] and at.tolist() == [0, 3]


def test_side_drops_ambiguous_rows_and_puts_an_exchange_back():
    small = pictures(3)
    side = cc.Side.of_rows(
        rows([0, 0, 1], [1, 2, 3], ambiguity=[0, 2, 0]), small, exchanged=True, judged=True
    )
    assert side.frame.tolist() == [0, 2]
    np.testing.assert_array_equal(side.pictures(np.array([2]))[0], small[2][[0, 2, 1]])
    np.testing.assert_array_equal(side.pictures(np.array([2]), swap=True)[0], small[2])


def take_pair(count=40, settings=4, seed=0):
    """An archived take and its certify take showing the same frames, captured in another order."""
    shown = np.arange(count)
    setpoint = shown * settings // count
    small = pictures(count, seed)
    order = np.r_[np.arange(1, count), 0]
    archived = cc.Side.of_rows(rows(setpoint, shown), small, exchanged=False, judged=True)
    return archived, setpoint, shown, small, order


def test_compare_take_pairs_frames_by_setpoint_and_clip_frame():
    archived, setpoint, shown, small, order = take_pair()
    certified = cc.Side.of_rows(
        rows(setpoint[order], shown[order]), small[order], exchanged=False, judged=True
    )
    got = cc.compare_take(archived, certified, free_chroma=True)
    assert got["setpoint"].tolist() == setpoint.tolist() and got["shown"].tolist() == shown.tolist()
    assert not got["mad"].any() and not got["swapped"]


def test_an_unjudged_exchange_is_read_put_right_only_when_free():
    archived, setpoint, shown, small, _ = take_pair()
    swapped = small[:, [0, 2, 1]]
    certified = cc.Side.of_rows(rows(setpoint, shown), swapped, exchanged=False, judged=False)
    free = cc.compare_take(archived, certified, free_chroma=True)
    assert free["swapped"] and not free["mad"].any()
    held = cc.compare_take(archived, certified, free_chroma=False)
    assert not held["swapped"] and held["mad"][:, 1:].min() > 0


def test_a_judged_exchange_is_read_from_the_takes_own_verdict():
    archived, setpoint, shown, small, _ = take_pair()
    certified = cc.Side.of_rows(rows(setpoint, shown), small[:, [0, 2, 1]], exchanged=True, judged=True)
    got = cc.compare_take(archived, certified, free_chroma=False)
    assert not got["mad"].any() and not got["swapped"]


def test_sporadic_noise_passes_and_a_systematic_change_fails():
    rng = np.random.default_rng(3)
    setpoint = np.repeat(np.arange(3), 30)
    mad = np.zeros((90, 3))
    noisy = rng.random(90) < 0.5
    mad[noisy] = rng.uniform(0.1, 3.0, size=(noisy.sum(), 3))
    mad[setpoint == 2, 0] += 1.0
    got = cc.settings_verdicts(setpoint, mad, [0.5, 0.5, 0.5])
    assert [s["ok"] for s in got] == [True, True, False]
    assert got[2]["low"][0] >= 1.0 and got[0]["frames"] == 30


def test_a_setting_with_too_few_frames_is_not_judged():
    got = cc.settings_verdicts(np.zeros(cc.MIN_FRAMES - 1), np.full((cc.MIN_FRAMES - 1, 3), 9.0), [0.5] * 3)
    assert got[0]["ok"] and not got[0]["judged"]


def test_floor_stats_and_tolerance():
    mad = np.array([[0.0, 0.0, 0.0], [0.12, 0.0, 0.0], [0.13, 0.01, 0.0]])
    stats = cc.floor_stats(mad, takes=2)
    assert (
        stats["frames"] == 3 and stats["takes"] == 2 and stats["identical"] == pytest.approx(1 / 3, abs=1e-4)
    )
    assert stats["max"] == [0.13, 0.01, 0.0]
    assert cc.tolerance(stats) == [pytest.approx(0.52), cc.TOLERANCE_MIN, cc.TOLERANCE_MIN]
    with pytest.raises(ValueError, match="no floor"):
        cc.floor_stats(np.zeros((0, 3)), takes=0)


def test_clip_codes_reads_the_lead_in_negative_and_keeps_unreadable():
    assert cc.clip_codes(np.array([-1, 3, (1 << 16) - 2]), 16).tolist() == [-1, 3, -2]


def test_lead_in_pairs_compares_frames_shown_before_the_load():
    small = pictures(6)
    reference = (np.array([-3, -3, -2, -2, -1, 0]), small)
    other_small = small.copy()
    other_small[1, 0] += 1
    other = (np.array([-3, -2, -1, -1, 0, 5]), np.arange(6) * 10, other_small[[1, 3, 4, 4, 5, 5]])
    got = cc.lead_in_pairs(reference, other, before_ns=45, flipped=np.array([-3, -2, -1, 0]))
    assert got.shape == (3, 3)
    assert got[0, 0] == pytest.approx(1.0) and not got[1:].any()
    assert not cc.lead_in_pairs(reference, other, before_ns=0, flipped=np.array([-3])).size


def test_floor_of_pools_takes_with_no_dry_control_up_to_a_limit():
    small = pictures(4)
    ref = SimpleNamespace(codes=np.array([65533, 65534, 65535, 0]), small=small)
    other = SimpleNamespace(
        codes=np.array([65533, 65534, 65535, 0]),
        small=small,
        log=np.array([(10,), (20,), (30,), (40,)], dtype=[("t_ns", "<i8")]),
    )
    shown = np.array([(-3, 5), (-2, 15), (-1, 25), (0, 35)], dtype=[("frame", "<i8"), ("t_ns", "<i8")])

    def wire(take):
        dry = "null" if take != "dry" else json.dumps({"param": 11})
        loads = "[]" if take == "idle" else json.dumps([{"t0_ns": 25}])
        return {"dry": np.array(dry), "loads": np.array(loads), "shown": shown}

    features = {"ref": ref, "a": other, "b": other, "dry": other, "idle": other}.__getitem__
    spec = SimpleNamespace(bits=16)
    mad, used = cc.floor_of(
        "ref", ["dry", "idle", "a", "b"], spec=spec, limit=1, features=features, wire=wire
    )
    assert used == 1 and mad.shape == (2, 3) and not mad.any()
    none, used = cc.floor_of("ref", ["dry"], spec=spec, features=features, wire=wire)
    assert used == 0 and none.shape == (0, 3)
