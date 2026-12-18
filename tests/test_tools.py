"""The pure analysis in the rig diagnostic tools."""

import json

import numpy as np
import pytest

from tools import certifydrill, certifyfit, chromaphase, latchtick

FIELD_NS = 33_333_333
POLL_NS = 2_000_000


def _events(latch_on_tick: bool, seconds: float = 6.0) -> np.ndarray:
    """Alternating field-count and readback polls over a device whose value follows MIDI sends."""
    rng = np.random.default_rng(1)
    sends = np.cumsum(rng.uniform(0.2e9, 0.4e9, size=int(seconds / 0.2))).astype(np.int64)
    sends = sends[sends < seconds * 1e9 - 0.5e9]
    values = np.arange(sends.size) % 2 * 100 + 7
    if latch_on_tick:
        lands = (sends // FIELD_NS + 1) * FIELD_NS
    else:
        lands = sends + 1_000_000

    def value_at(t: int) -> int:
        k = np.searchsorted(lands, t, side="right") - 1
        return int(values[k]) if k >= 0 else 0

    rows = [(int(t), int(t) + 500_000, latchtick.SEND, int(v)) for t, v in zip(sends, values)]
    t = 0
    while t < seconds * 1e9:
        rows.append((t, t + POLL_NS, latchtick.TICK, t // FIELD_NS))
        t += POLL_NS
        rows.append((t, t + POLL_NS, latchtick.READ, value_at(t)))
        t += POLL_NS
    return np.array(sorted(rows), dtype=latchtick.EVENT)


def test_judge_on_tick_latch():
    """A device that latches on its tick has no off-tick changes and one change per write."""
    found = latchtick.judge(_events(latch_on_tick=True))
    assert found["off_tick"] == 0
    assert found["writes"] == found["changes"] > 10
    assert found["ticks_per_s"] == pytest.approx(1e9 / FIELD_NS, rel=0.01)
    assert set(found["latch_hi_minus_floor"]) == {0}
    assert sum(found["latch_hi_minus_floor"].values()) == found["writes"]


def test_judge_flags_off_tick_changes():
    """A device that latches mid-field shows changes between two polls of the same count."""
    found = latchtick.judge(_events(latch_on_tick=False))
    assert found["off_tick"] > 0


def test_judge_rejects_overlapping_serial_replies():
    """Serial replies that overlap break the command-order premise."""
    events = _events(latch_on_tick=True)
    serial = np.flatnonzero(events["kind"] != latchtick.SEND)
    events["t1_ns"][serial[3]] = events["t0_ns"][serial[4]] + 1
    with pytest.raises(AssertionError, match="overlap"):
        latchtick.judge(events)


def test_corr():
    """Correlation is scale and offset free, and signed."""
    a = np.arange(10.0)
    assert chromaphase.corr(a, 3 * a + 1) == pytest.approx(1.0)
    assert chromaphase.corr(a, -a) == pytest.approx(-1.0)


def test_still_carries_u_on_x_and_v_on_y():
    """The still holds luma flat while U rises along x and V along y."""
    shown = chromaphase.still()
    assert shown.shape == (chromaphase.H, chromaphase.W, 3)
    yuv = shown @ chromaphase.M.T
    assert np.allclose(yuv[..., 0], 0.5, atol=0.01)
    assert np.all(np.diff(yuv[0, :, 1]) > 0)
    assert np.all(np.diff(yuv[:, 0, 2]) > 0)


@pytest.mark.parametrize(
    "order, pair",
    [("rgb", "uv"), ("bgr", "uv"), ("rgb", "vu")],
)
def test_fits_prefers_the_order_the_capture_was_made_in(order, pair):
    """A capture made under one channel order fits that hypothesis best."""
    shown = chromaphase.still()
    small = shown.reshape(chromaphase.SH, 20, chromaphase.SW, 20, 3).mean(axis=(1, 3))
    rgb = small[..., ::-1] if order == "bgr" else small
    p = rgb @ chromaphase.M601.T
    u, v = (p[..., 1], p[..., 2]) if pair == "uv" else (p[..., 2], p[..., 1])
    yuv = np.stack([p[..., 0], u, v])
    found = chromaphase.fits(yuv, shown)
    assert found[f"{order}-{pair}"] == [1.0, 1.0, 1.0]
    chroma = {k: v[1] + v[2] for k, v in found.items()}
    assert max(chroma, key=chroma.get) == f"{order}-{pair}"


def test_certifydrill_faults_change_pictures_as_named():
    """Each named fault changes the pictures as the firmware fault it stands for would."""
    rng = np.random.default_rng(0)
    small = np.full((4, 3, 2, 2), 128, dtype=np.uint8)
    small[:, 0] = 255
    assert certifydrill.fault("range")(small, rng)[0, 0, 0, 0] == 235
    swapped = small.copy()
    swapped[:, 1] = 7
    assert (certifydrill.fault("chroma")(swapped, rng)[:, 2] == 7).all()
    lifted = certifydrill.fault("offset:2")(np.full((1, 3, 2, 2), 100, dtype=np.uint8), rng)
    assert (lifted[:, 0] == 102).all() and (lifted[:, 1:] == 100).all()
    noisy = certifydrill.fault("noise:1.0")(small, rng).astype(int) - small
    assert np.abs(noisy[1::2]).sum() == 0 and (np.abs(noisy[0::2, 1:]) == 1).all()
    with pytest.raises(ValueError, match="no fault"):
        certifydrill.fault("melt")


def test_certifydrill_stands_archived_takes_in_for_certify_takes(tmp_path, capsys):
    """A drill links a canary's sidecars and rewrites only its features, faulted."""
    takes = tmp_path / "takes"
    takes.mkdir()
    plan = takes / "sweep-P.json"
    plan.write_text("{}", encoding="utf-8")
    take = takes / "take-P-00.mkv"
    take.write_bytes(b"mjpeg")
    small = np.full((2, 3, 2, 2), 100, dtype=np.uint8)
    np.savez(f"{take}.features.npz", small=small, codes=np.zeros(2))
    canary = {"program": "P", "archive": "bw", "plan": str(plan), "takes": [str(take)]}
    battery = tmp_path / "battery.json"
    battery.write_text(json.dumps({"canaries": [canary, {**canary, "program": "Q"}]}), encoding="utf-8")
    out = tmp_path / "drill"
    assert certifydrill.main([str(battery), str(out), "--fault", "offset:1", "--program", "P"]) == 0
    assert "1 takes standing in" in capsys.readouterr().out
    got = np.load(out / "bw" / "take-P-00.mkv.features.npz")
    assert (got["small"][:, 0] == 101).all() and (out / "bw" / "take-P-00.mkv").is_symlink()
    assert json.loads((out / "environment.json").read_text())["stable"]
    assert certifydrill.drill(battery, out, change=None) == 2
    assert (out / "bw" / "take-P-00.mkv.features.npz").is_symlink()


def test_certifyfit_recovers_a_range_squeeze_per_plane():
    """A full to studio squeeze reads back as each plane's gain and offset, and the fit leaves little."""
    rng = np.random.default_rng(3)
    a = rng.integers(0, 256, size=(40, 3, 16, 16)).astype(np.uint8)
    c = a.astype(np.float64)
    c[:, 0] = c[:, 0] * 0.86 + 16
    c[:, 1:] = c[:, 1:] * 0.88 + 15
    planes = certifyfit.fit_planes(a, np.round(c))
    assert planes[0]["gain"] == pytest.approx(0.86, abs=0.005) and planes[0]["offset"] == pytest.approx(
        16, abs=0.5
    )
    assert planes[2]["gain"] == pytest.approx(0.88, abs=0.005) and planes[2]["offset"] == pytest.approx(
        15, abs=0.5
    )
    assert all(p["fitted_mad"] < 0.5 < p["mad"] for p in planes)
    line = certifyfit.summary({"program": "P", "archive": "A", "planes": dict(zip("YUV", planes))})
    assert line.startswith("P (A): Y x0.86") and "->0." in line


def test_certifyfit_flat_plane_fits_an_offset_alone():
    """A plane with no spread fits as an offset with unit gain."""
    a = np.full((4, 1, 8, 8), 100, np.uint8)
    plane = certifyfit.fit_planes(a, a.astype(np.int16) + 3)[0]
    assert plane["gain"] == 1.0 and plane["offset"] == 3.0 and plane["fitted_mad"] == 0.0


def test_certifyfit_transfer_reads_occupied_bins_only():
    """Luma's transfer has a row for each bin holding enough pixels, and none for empty bins."""
    a = np.repeat(np.array([20, 200], np.uint8), 2000).reshape(-1, 1, 1, 1)
    rows = certifyfit.transfer(a, a.astype(np.float64) / 2, stride=1)
    assert rows == [[20.0, 10.0], [200.0, 100.0]]
