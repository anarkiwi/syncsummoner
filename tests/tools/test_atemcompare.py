"""Timecode alignment and native pixel differences from synthetic, lossless clips."""

# pylint: disable=missing-function-docstring

import json
import shutil
import subprocess

import numpy as np
import pytest

from syncsummoner.raster import timecode_row
from tests import takes
from tools import atemcompare as tool


def test_unreadable_boundaries_wrap_and_ambiguous_codes():
    codes = np.array([65535, 0, 0, 2, -1, 4, 3, 4], dtype=np.int32)
    report, ids = tool.timeline(codes, 16)
    assert ids == {65535: 0, 0: 1, 2: 3, 3: 6}
    assert report["repeats"] == report["gap_events"] == report["skipped_ids"] == 1
    assert report["backward_steps"] == report["unreadable"] == report["ambiguous_ids"] == 1
    limited, ids = tool.timeline(codes, 16, frames=3)
    assert ids == {0: 1, 2: 3}
    assert limited["missing_ids"] == 1 and limited["outside_range"] == 4


def clip(path, ids, bias=0):
    frames = np.zeros((len(ids), 32, 68, 3), np.uint8)
    for image, code in zip(frames, ids):
        if code is not None:
            image[:-8] = 40 + code * 10 + bias
            image[-8:] = (timecode_row(code, 68) * np.float32(255)).astype(np.uint8)[None, :, None]
    cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-s", "68x32", "-pix_fmt", "rgb24"]
    cmd += ["-r", "25", "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(path)]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    return str(path)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_misaligned_capture_reports_timing_and_excludes_strip(tmp_path, capsys):
    srt = clip(tmp_path / "srt.mkv", [None, 0, 1, 1, 3, 4], 10)
    ref = clip(tmp_path / "ref.mkv", [0, 1, 2, 3, 4])
    tool.main([srt, "--frames", "5"])
    stats = json.loads(capsys.readouterr().out)["srt"]
    assert stats["decoded"] == 6 and stats["distinct_ids"] == 4 and stats["span_ms"] == 200
    assert stats["repeats"] == stats["skipped_ids"] == stats["missing_ids"] == stats["unreadable"] == 1
    output = tmp_path / "report.json"
    tool.main([srt, ref, "--samples", "2", "--out", str(output)])
    result = json.loads(output.read_text())["comparison"]
    assert result["matched"] == 4 and result["scored"] == 2
    assert [v["id"] for v in result["per_id"]] == [0, 4]
    assert result["srt_minus_reference_ms"] == {"min": 40, "median": 40, "max": 40}
    assert result["rgb_bias"] == [10, 10, 10] and result["rgb_peak_error"] == result["rgb_mae"] == 10
    assert result["psnr_db"] == pytest.approx(28.1308, abs=0.001)
    assert result["ssim"] < 1 and result["delta_e_2000"] > 0
    tool.main([ref, ref])
    result = json.loads(capsys.readouterr().out)["comparison"]
    assert result["scored"] == 5 and result["psnr_db"] is None
    assert result["rgb_mae"] == result["delta_e_2000"] == 0 and result["ssim"] == 1


def test_no_overlap_and_nonmonotonic_pairs():
    def fake(positions, width=68):
        return tool.Video(None, (width, 32), np.arange(2, dtype=np.float32), positions, {})

    left = fake({0: 0, 1: 1})
    opts = {"strip_px": 8, "samples": None}
    assert tool.compare(left, fake({2: 0}), **opts) == {"matched": 0, "scored": 0}
    with pytest.raises(ValueError, match="different video sizes"):
        tool.compare(left, fake({0: 0}, 70), **opts)
    with pytest.raises(ValueError, match="conflicting order"):
        tool.compare(left, fake({0: 1, 1: 0}), **opts)


@pytest.mark.parametrize("args", [["--samples", "0"], ["--bits", "2", "--frames", "5"]])
def test_invalid_limits(args):
    with pytest.raises(SystemExit):
        tool.main(["srt.mkv", *args])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_usb_sidecar_restores_duplicated_captures(tmp_path):
    path = takes.recorded(tmp_path / "usb.mkv", takes.jpegs([1, 1, 3, 4, 4]))
    video = tool.scan(path, strip_px=4, bits=8, frames=None)
    assert video.report["decoded"] == 5
    assert video.report["v4l2"].pop("max_driver_interval_ns") is not None
    assert video.report["v4l2"] == {"driver_skips": 0, "error_flags": 0, "identical_repeats": 2}


def test_registration():
    ref = np.random.default_rng(9).integers(0, 256, (32, 64, 3), dtype=np.uint8)
    out = np.roll(ref, (2, -3), axis=(0, 1))
    offset = tool.displacement(out, ref)
    assert offset == (2, -3)
    left, right = tool.overlap(out, ref, offset)
    assert left.shape == (30, 61, 3)
    np.testing.assert_array_equal(left, right)
    with pytest.raises(ValueError, match="textured"):
        tool.displacement(ref, np.zeros_like(ref))
    report, _ = tool.timeline(np.array([1, -1, 1], np.int32), 16, 4)
    assert report["interior_repeats"] == 0
