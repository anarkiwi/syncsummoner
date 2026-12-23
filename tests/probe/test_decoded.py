"""A recording decoded once, segment by segment, to what judging reads, and kept beside it."""

# pylint: disable=missing-function-docstring

import logging
import shutil
import subprocess

import numpy as np
import pytest

from syncsummoner.device.v4l2rec import FRAME, sidecar
from syncsummoner.probe import decoded as D
from syncsummoner.probe.patterns import burn_timecode

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")

SPEC = D.Spec(survival=(16, 9), calibration=(8, 6))


def encode(path, n, *, codec=("-c:v", "ffv1"), fps=30):
    rng = np.random.default_rng(n)
    plates = rng.uniform(0.1, 0.9, (n, 40, 96, 3)).astype(np.float32)
    frames = np.stack([burn_timecode(p, i, bits=16, strip_px=8) for i, p in enumerate(plates)])
    argv = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "96x40"]
    argv += ["-r", str(fps), "-i", "pipe:0", *codec, str(path)]
    subprocess.run(argv, input=(frames * 255).astype(np.uint8).tobytes(), check=True)
    return path


@pytest.mark.parametrize(
    "codec",
    [("-c:v", "ffv1"), ("-c:v", "mjpeg", "-q:v", "2"), ("-c:v", "libx264", "-g", "7", "-bf", "2")],
    ids=["ffv1", "mjpeg", "h264-gop"],
)
def test_segments_decoded_side_by_side_join_into_the_single_decode(tmp_path, codec):
    path = encode(tmp_path / "rec.mkv", 40, codec=codec)
    whole = D.decode(path, SPEC, workers=1)
    split = D.decode(path, SPEC, workers=5)
    assert whole["codes"].tolist() == list(range(40))
    assert np.allclose(whole["times"], np.arange(40) / 30, atol=1e-3)
    for key, value in whole.items():
        assert np.array_equal(split[key], value), key
    assert whole["luma"].shape == (40, 9, 16) and whole["small"].shape == (40, 3, 6, 8)
    assert "log" not in whole


def test_keyframe_segments_cover_the_recording_once():
    key = np.zeros(20, dtype=bool)
    key[[0, 5, 10, 15]] = True
    assert D.segments(key, 4).tolist() == [0, 5, 10, 15, 20]
    assert D.segments(key, 2).tolist() == [0, 10, 20]
    assert D.segments(np.ones(5, dtype=bool), 9).tolist() == [0, 1, 2, 3, 4, 5]
    assert D.segments(key, 1).tolist() == [0, 20]


def test_ffprobe_is_found_beside_ffmpeg():
    assert D.ffprobe_for("ffmpeg") == "ffprobe"
    assert D.ffprobe_for("/opt/ff/bin/ffmpeg") == "/opt/ff/bin/ffprobe"


def test_a_recording_is_decoded_once_then_read_from_its_cache(tmp_path, monkeypatch):
    path = encode(tmp_path / "rec.mkv", 12)
    log = np.zeros(12, dtype=FRAME)
    log["sequence"] = np.arange(12)
    sidecar(path).write_bytes(log.tobytes())
    first = D.features(path, SPEC, workers=2)
    assert D.cache_path(path).is_file() and first.log["sequence"].tolist() == list(range(12))
    monkeypatch.setattr(D, "decode", lambda *a, **k: pytest.fail("decoded twice"))
    again = D.features(path, SPEC)
    assert again.key == first.key and len(again) == 12
    assert again.cached and first.cached and again.nbytes >= first.nbytes > 0
    assert np.array_equal(again.luma, first.luma) and np.array_equal(again.small, first.small)
    assert again.log["sequence"].tolist() == list(range(12)) and np.array_equal(again.times, first.times)
    path.touch()
    assert D.features(path, SPEC).key == first.key, "a recording rewritten unchanged is matched by its hash"


@pytest.mark.parametrize("change", ["content", "spec", "log"])
def test_a_cache_no_longer_matching_is_decoded_afresh(tmp_path, change):
    path = encode(tmp_path / "rec.mkv", 12)
    D.features(path, SPEC)
    spec = SPEC
    if change == "content":
        encode(path, 13)
    elif change == "spec":
        spec = D.Spec(survival=(8, 4), calibration=(8, 6))
    else:
        sidecar(path).write_bytes(np.zeros(12, dtype=FRAME).tobytes())
    found = D.features(path, spec)
    assert len(found) == (13 if change == "content" else 12)
    assert found.luma.shape[1:] == spec.survival[::-1]


def test_an_unreadable_cache_is_said_and_replaced(tmp_path, caplog):
    path = encode(tmp_path / "rec.mkv", 6)
    D.cache_path(path).write_bytes(b"not a cache")
    with caplog.at_level(logging.WARNING, logger="syncsummoner"):
        assert len(D.features(path, SPEC)) == 6
    assert "unreadable feature cache" in caplog.text
    assert len(D.features(path, SPEC)) == 6


def test_a_cache_that_cannot_be_written_is_said_and_skipped(tmp_path, monkeypatch, caplog):
    path = encode(tmp_path / "rec.mkv", 6)

    replace = D.os.replace

    def refuse(src, dst):
        if dst == D.cache_path(path):
            raise OSError("read-only")
        return replace(src, dst)

    monkeypatch.setattr(D.os, "replace", refuse)
    with caplog.at_level(logging.WARNING, logger="syncsummoner"):
        assert len(D.features(path, SPEC)) == 6
    assert "features not cached: read-only" in caplog.text
    assert not D.cache_path(path).exists() and not list(tmp_path.glob("*.partial"))
    assert len(D.features(path, SPEC, store=False)) == 6


def test_frames_the_packets_do_not_account_for_are_said(tmp_path, monkeypatch, caplog):
    path = encode(tmp_path / "rec.mkv", 6)
    probed = D.packets(path)
    monkeypatch.setattr(
        D, "packets", lambda *a, **k: (np.r_[probed[0], 999], np.r_[probed[1], True], *probed[2:])
    )
    with caplog.at_level(logging.WARNING, logger="syncsummoner"):
        assert D.decode(path, SPEC, workers=1)["codes"].size == 6
    assert "6 frames decoded from 7 packets" in caplog.text


def test_a_segment_ffmpeg_cannot_decode_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="failed with exit"):
        D.segment(
            tmp_path / "missing.mkv",
            SPEC,
            start_s=None,
            count=1,
            width=96,
            ffmpeg="ffmpeg",
            done=lambda n: None,
        )


def test_a_recording_with_no_video_is_an_error(tmp_path, monkeypatch):
    path = encode(tmp_path / "rec.mkv", 2)
    monkeypatch.setattr(D, "packets", lambda *a, **k: (np.zeros(0, np.int64), np.zeros(0, bool), 1, 96))
    with pytest.raises(RuntimeError, match="no video packets"):
        D.decode(path, SPEC)


def test_the_spec_of_a_render_config_takes_its_strip():
    config = type("Config", (), {"strip_px": 4, "bits": 12})()
    assert D.Spec.of(config) == D.Spec(strip_px=4, bits=12)
    assert D.Spec.of(config).token()["schema"] == D.SCHEMA


def test_a_deduplicated_take_decodes_to_the_old_takes_features_capture_for_capture(tmp_path):
    # pylint: disable=no-member
    import cv2  # pylint: disable=import-outside-toplevel

    from syncsummoner.probe import dedupe  # pylint: disable=import-outside-toplevel
    from tests import takes  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(3)
    shown = np.repeat(np.arange(12), rng.integers(1, 4, 12))
    plates = rng.uniform(0.1, 0.9, (12, 40, 96, 3)).astype(np.float32)
    jpegs = [
        cv2.imencode(".jpg", (burn_timecode(p, i, bits=16, strip_px=8) * 255).astype(np.uint8))[1].tobytes()
        for i, p in enumerate(plates)
    ]
    old = takes.old(tmp_path / "old.mkv", [jpegs[i] for i in shown])
    new = tmp_path / "new.mkv"
    shutil.copy(old, new)
    shutil.copy(sidecar(old), sidecar(new))
    assert dedupe.dedupe(new).status == "deduplicated"
    before = D.decode(old, SPEC, workers=1)
    assert before["codes"].tolist() == shown.tolist()
    for workers in (1, 4):
        after = D.decode(new, SPEC, workers=workers)
        assert after.keys() == before.keys()
        for key, value in before.items():
            assert np.array_equal(after[key], value), key


@pytest.mark.parametrize(
    "codec, full, space",
    [(("-c:v", "ffv1"), False, "unknown"), (("-c:v", "mjpeg", "-pix_fmt", "yuvj420p"), True, "bt470bg")],
    ids=["rgb", "full-range-yuv"],
)
def test_the_calibration_colour_is_read_as_the_decode_converts_it(tmp_path, codec, full, space):
    """ffmpeg scales RGB to studio swing and keeps a YUV stream's own range."""
    clip = encode(tmp_path / "clip.mkv", 3, codec=codec)
    assert D.calibration_colour(clip, SPEC) == (full, space)
    with pytest.raises(RuntimeError, match="cannot read the colour"):
        D.calibration_colour(tmp_path / "missing.mkv", SPEC)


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
