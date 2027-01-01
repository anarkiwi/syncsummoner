"""A recording decoded once, segment by segment, to what judging reads, and kept beside it."""

# pylint: disable=missing-function-docstring

import shutil
import subprocess

import numpy as np
import pytest

from syncsummoner.probe import decoded as D

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")

SPEC = D.Spec(survival=(16, 9), calibration=(8, 6))


def test_indexed_raster_matches_ffmpeg_scanout_and_caches_only_unique_effect_frames(tmp_path):
    from fractions import Fraction

    from syncsummoner import raster
    from syncsummoner.probe import effects

    path = tmp_path / "clip.ssr"
    rng = np.random.default_rng(25)
    tiles = rng.integers(0, 65536, (2, 400, 768), dtype=np.uint16)
    records = [(0, 23), (0, 23), (1, 767), (0, 0), (1, 767)]
    raster.write(path, tiles, records, lead=2, tail=1, strip_rows=8)
    clip = raster.Raster(path)
    reference = tmp_path / "expanded.nut"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb565le",
            "-s",
            "768x408",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-c:v",
            "copy",
            str(reference),
        ],
        input=b"".join(f.tobytes() for f in clip.frames()),
        check=True,
    )
    expected = D.decode(reference, SPEC, workers=1)
    got = D.features(path, SPEC)
    for key in ("codes", "luma", "small"):
        np.testing.assert_array_equal(getattr(got, key), expected[key])
    assert D.calibration_colour(path, SPEC) == D.calibration_colour(reference, SPEC)
    np.testing.assert_allclose(got.times, np.arange(5) / 30)
    done = []
    segment = D.segment(
        path, SPEC, start_s=Fraction(1, 30), count=2, width=768, ffmpeg="ffmpeg", done=done.append
    )
    assert done == [2]
    for key, value in segment.items():
        np.testing.assert_array_equal(value, getattr(got, key)[1:3])
    opts = {"width": 768, "height": 408, "strip_px": 8}
    frames = effects.clip_frames(path, **opts)
    assert len(frames) == len(records)
    assert np.load(frames.filename, mmap_mode="r").shape[0] == 3
    rgb = np.stack(list(effects.decode(reference, **opts)))
    np.testing.assert_array_equal(frames[:], rgb)
    np.testing.assert_array_equal(list(effects.decode(path, **opts, ffmpeg="unavailable")), rgb)
    with pytest.raises(ValueError, match="strip"):
        D.decode(path, D.Spec(strip_px=4))
    with pytest.raises(ValueError, match="16-bit"):
        D.decode(path, D.Spec(bits=8))
    with pytest.raises(ValueError, match="dimensions"):
        effects.clip_frames(path, width=640, height=408, strip_px=8)


def test_raster_refuses_bad_indices_and_preserves_the_previous_recipe(tmp_path):
    from syncsummoner import raster

    path = tmp_path / "reference.ssr"
    tiles = np.zeros((1, 4, 68), np.uint16)

    def publish(records, lead=0):
        raster.write(path, tiles, records, lead=lead, tail=0, strip_rows=2)

    publish([(0, 0)])
    valid = path.read_bytes()
    with pytest.raises(ValueError, match="header"):
        publish([(0, 0)], lead=1)
    with pytest.raises(ValueError, match="frame"):
        publish([(0, 68)])
    with pytest.raises(ValueError, match="format"):
        publish([(0, 0)], lead=-1)
    assert path.read_bytes() == valid
    damaged = bytearray(valid)
    damaged[raster.HEADER.size] = 1
    for data, reason in [(valid[:4], "header"), (valid[:-1], "length"), (damaged, "frame")]:
        path.write_bytes(data)
        with pytest.raises(ValueError, match=reason):
            raster.Raster(path)
