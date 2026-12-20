"""The synthetic stimulus: set by seed and index, moving as its known flow says, spanning its ranges."""

# pylint: disable=missing-function-docstring,no-member

import math

import cv2
import numpy as np
import pytest

from syncsummoner.compose import stimulus
from syncsummoner.compose.stimulus import Coverage, Stimulus, _texture

SMALL = {"width": 160, "height": 96, "texture": 128}


def test_a_frame_depends_only_on_the_seed_the_raster_and_its_index():
    one, two = Stimulus(seed=5, **SMALL), Stimulus(seed=5, **SMALL)
    assert (one.frame(7) == two.frame(7)).all() and (one.frame(-4) == two.frame(-4)).all()
    assert all((a == b).all() for a, b in zip(one.frames(6, 3), [one.frame(i) for i in (6, 7, 8)]))
    assert not (one.frame(7) == Stimulus(seed=6, **SMALL).frame(7)).all()


def test_the_next_frame_is_this_one_moved_by_its_flow():
    """Pull each pixel of the next frame back along the known flow: it reproduces this frame."""
    stim = Stimulus(seed=11, shot_frames=30, **SMALL)
    here, there = stim.frame(10).astype(np.float32), stim.frame(11).astype(np.float32)
    flow = stim.flow(10).astype(np.float32)
    y, x = np.indices((SMALL["height"], SMALL["width"]), dtype=np.float32)
    back = cv2.remap(
        there, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    inner = np.s_[12:-12, 12:-12]
    still = np.abs(here - there)[inner].mean()
    assert np.abs(here - back)[inner].mean() < still / 4, "the flow explains the motion"


def test_a_pure_drift_flows_the_same_everywhere_against_its_velocity():
    stim = Stimulus(seed=2, coverage=Coverage(spin=0.0, zoom=0.0, swing=(0.0, 0.0)), **SMALL)
    flow, shot = stim.flow(0), stim.shot(0)
    assert np.allclose(flow, flow[0, 0]), "the same everywhere"
    assert np.allclose(
        flow[0, 0] / np.hypot(*flow[0, 0]), -np.array(shot.velocity) / np.hypot(*shot.velocity)
    )


def test_the_flow_across_a_cut_is_unknown_and_the_shot_changes_there():
    stim = Stimulus(seed=2, shot_frames=5, **SMALL)
    assert np.isnan(stim.flow(4)).all() and not np.isnan(stim.flow(3)).any()
    assert stim.placed(5) == (1, 0) and stim.placed(-1) == (-1, 4)
    assert stim.shot(0) != stim.shot(1)


def test_a_texture_holds_one_band_and_wraps():
    tex = _texture(256, 16.0, 1)
    power = np.abs(np.fft.fft2(tex[..., 0])) ** 2
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256), indexing="ij"))
    peak = f.ravel()[np.argmax(power.ravel())]
    assert abs(math.log2(peak * 16.0)) < 0.5
    assert np.allclose(tex.std(axis=(0, 1)), 1.0, atol=1e-3)


def test_shots_span_their_ranges_evenly():
    """A scrambled Sobol run: 64 shots fill each eighth of every range."""
    stim = Stimulus(seed=9, **SMALL)
    shots = [stim.shot(k) for k in range(64)]
    cov = stim.coverage
    speed = [
        math.log(math.hypot(*s.velocity) / cov.speed[0]) / math.log(cov.speed[1] / cov.speed[0])
        for s in shots
    ]
    level = [(s.level - cov.level[0]) / (cov.level[1] - cov.level[0]) for s in shots]
    for u in (speed, level):
        counts = np.bincount(np.minimum((np.asarray(u) * 8).astype(int), 7), minlength=8)
        assert counts.min() >= 6 and counts.max() <= 10


def test_each_frames_ti_is_drawn_afresh_about_the_coverages_level():
    """The analytic TI each step is scaled to is the TI the rendered frames show, white frame to frame."""
    cov = Coverage(swing=(0.8, 0.8))
    stim = Stimulus(seed=4, shot_frames=400, coverage=cov, **SMALL)
    luma = [
        f.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) for f in stim.frames(0, 400)
    ]
    ti = np.array([(b - a).std() for a, b in zip(luma, luma[1:])])
    steps = np.diff(stim.path(0), axis=0)
    shot = stim.shot(0)
    cross = steps[:, 0] * shot.velocity[1] - steps[:, 1] * shot.velocity[0]
    assert np.allclose(cross, 0.0), "drift keeps its direction"
    assert np.median(ti) == pytest.approx(cov.ti() * math.exp(-0.5 * 0.8**2), rel=0.35)
    assert np.log(ti).std() == pytest.approx(0.8, rel=0.25)
    assert abs(np.corrcoef(ti[:-1], ti[1:])[0, 1]) < 0.2, "each frame an independent sample"
    assert (stim.path(0)[0] == 0).all()


def test_one_texture_holds_every_shot_alike_but_for_its_motion():
    stim = Stimulus(seed=3, coverage=Coverage().one_texture(), **SMALL)
    shots = [stim.shot(k) for k in range(8)]
    looks = {(s.wavelength, s.contrast, s.level, s.saturation) for s in shots}
    assert len(looks) == 1 and len({s.velocity for s in shots}) == 8
    assert Coverage().one_texture().ti() == pytest.approx(Coverage().ti())


def test_a_monochrome_clip_has_the_colour_clips_luma_and_no_chroma():
    grey = Stimulus(seed=3, coverage=Coverage().monochrome(), **SMALL).frame(5).astype(np.int16)
    assert (grey[..., 0] == grey[..., 1]).all() and (grey[..., 1] == grey[..., 2]).all()
    held = Coverage().one_texture()
    assert Coverage().monochrome() == Coverage().monochrome().one_texture().monochrome()
    assert Coverage().monochrome().level == held.level and Coverage().monochrome().contrast == held.contrast


def test_full_colour_spans_every_hue_in_every_frame_inside_the_gamut():
    cover = Coverage().full_colour()
    assert cover.tint == 0.0 and cover.saturation[0] == pytest.approx(stimulus.gamut_saturation(0.5))
    frame = Stimulus(seed=3, coverage=cover, **SMALL).frame(5).astype(np.float64) / 255
    y = frame @ np.array([stimulus.KR, 1 - stimulus.KR - stimulus.KB, stimulus.KB])
    cb, cr = (frame[..., 2] - y) / (2 * (1 - stimulus.KB)), (frame[..., 0] - y) / (2 * (1 - stimulus.KR))
    hues = np.angle(cb + 1j * cr)
    assert np.histogram(hues, bins=8, range=(-math.pi, math.pi))[0].min() > 0.08 * hues.size
    assert abs(cb.mean()) < 0.02 and abs(cr.mean()) < 0.02
    assert np.hypot(cb, cr).max() > 0.2
    clipped = ((frame <= 0) | (frame >= 1)).any(axis=-1).mean()
    assert clipped < 0.05


def test_the_gamut_saturation_meets_the_tightest_primary_and_mirrors_about_mid_grey():
    sat = stimulus.gamut_saturation(0.5)
    assert sat / 2 * 2 * (1 - stimulus.KB) == pytest.approx(0.5)
    assert stimulus.gamut_saturation(0.3) == pytest.approx(stimulus.gamut_saturation(0.7))


def test_structured_period_and_key():
    stim = Stimulus(seed=7, shot_frames=18, structured=3, phase=3, **SMALL)
    key = stim.key()
    assert key["family"] == "structured-v1"
    assert key["phases"] == {
        "settle": [0, 3],
        "still": [3, 6],
        "forward": [6, 10],
        "reverse": [10, 15],
        "decay": [15, 18],
    }
    assert key["stimulus"]["structured"] == 3 and key["stimulus"]["phase"] == 3
    legacy = Stimulus(seed=7, **SMALL).key()
    assert set(legacy) == {"stimulus"} and not {"structured", "phase"} & legacy["stimulus"].keys()
    with pytest.raises(ValueError, match="structured"):
        Stimulus(seed=7, shot_frames=10, structured=3, phase=3, **SMALL)


def test_structured_motion_retraces_then_cuts_and_repeats():
    stim = Stimulus(seed=7, shot_frames=17, structured=3, phase=3, **SMALL)
    frames = list(stim.frames(0, 17))
    assert np.array_equal(frames[0], stim.frame(17))
    assert np.array_equal(frames[-1], stim.frame(-1))
    assert not np.array_equal(
        frames[0], Stimulus(seed=8, shot_frames=17, structured=3, phase=3, **SMALL).frame(0)
    )
    for i, frame in enumerate(frames):
        flow = stim.flow(i)
        following = stim.frame(i + 1)
        if i in (13, 16):
            assert np.isnan(flow).all() and not np.array_equal(frame, following)
        else:
            dx = int(flow[0, 0, 0])
            assert np.sign(dx) == (1 if 5 <= i < 9 else -1 if 9 <= i < 13 else 0)
            assert np.array_equal(np.roll(frame, dx, axis=1), following)
    assert np.array_equal(frames[5], frames[13])
    ti = np.diff(np.asarray(frames[5:14], dtype=float), axis=0).std(axis=(1, 2, 3))
    assert np.ptp(ti[:4]) > 0 and np.allclose(ti[:4], ti[4:][::-1])


def test_structured_chart_colour_pair_preserves_luma():
    spec = {"seed": 8, "shot_frames": 18, "structured": 3, "phase": 3, **SMALL}
    bw = Stimulus(**spec, coverage=Coverage().monochrome())
    full = Stimulus(**spec, coverage=Coverage().full_colour())
    for index in (0, 8, 12, 17):
        grey, colour = bw.frame(index), full.frame(index)
        assert np.all(grey == grey[..., :1]) and np.any(colour != colour[..., :1])
        luma = colour @ np.array([stimulus.KR, 1 - stimulus.KR - stimulus.KB, stimulus.KB])
        assert np.max(np.abs(luma - grey[..., 0])) <= 1


@pytest.mark.parametrize("shot", [0, 8])
def test_fixed_shot_repeats_exact_legacy_frames_and_motion(shot):
    options = {"seed": 4, "shot_frames": 45, "coverage": Coverage().full_colour(), **SMALL}
    original = Stimulus(**options)
    fixed = Stimulus(**options, repeat_shot=shot)
    assert "repeat_shot" not in original.key()["stimulus"]
    assert fixed.shot(1) == original.shot(shot)
    for i in (0, 17, 44):
        np.testing.assert_array_equal(fixed.frame(45 + i), original.frame(45 * shot + i))
        np.testing.assert_array_equal(fixed.flow(i), original.flow(45 * shot + i))
    with pytest.raises(ValueError, match="repeat-shot"):
        Stimulus(**options, repeat_shot=-1)
