"""Known beat alignment, control reordering, support and undefined statistics."""

# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest

from syncsummoner.compose.features import AudioFeatures, Section
from syncsummoner.compose.temporal_audio import audio_report


def _track(n=8):
    t = np.arange(n, dtype=float)
    strength = np.random.default_rng(5).permutation(n).astype(float)
    return AudioFeatures(
        sr=44100,
        duration=float(n),
        rate=1,
        tempo=60,
        times=t,
        beats=t,
        downbeats=t[::2],
        tempo_curve=np.full(n, 60),
        onset_strength=strength,
        onset_ic=n - strength,
        bands=np.zeros((4, n)),
        sections=(Section(0, n, "A"),),
    )


def test_alignment_separates_beats_from_phrase_preserving_controls():
    audio = _track()
    report = audio_report(audio, audio.times, audio.onset_strength)
    json.dumps(report, allow_nan=False)
    score = report["alignment"]["onset_strength"]
    assert score["correlation"] == pytest.approx(1)
    assert score["paired_beats"] == 8
    assert score["circular"]["count"] == 7
    assert score["circular"]["mean"] == pytest.approx(-1 / 7)
    assert score["phrase_permutation"]["count"] == 23
    assert score["phrase_permutation"]["fraction_at_least_observed"] == 0
    assert report["alignment"]["onset_ic"]["correlation"] == pytest.approx(-1)


def test_pooling_excludes_missing_frames_and_never_extends_the_track():
    times = np.array([0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0])
    bits = np.array([2.0, np.nan, 8.0, np.nan, np.nan, 1.0, 3.0, 100.0])
    report = audio_report(_track(), times, bits)
    json.dumps(report, allow_nan=False)
    assert report["beats"][0]["coverage"] == 0.5
    assert report["bars"][0]["mean_bits"] == 5
    assert report["phrases"][0]["valid"] == 2
    assert report["beats"][1]["mean_bits"] == 8
    assert report["bars"][1]["coverage"] == 0
    assert report["bars"][3]["coverage"] is None
    assert report["alignment"]["onset_ic"]["paired_beats"] == 3


@pytest.mark.parametrize("times", [np.array([]), np.arange(8.0) + 8.0, np.arange(8.0)])
def test_empty_overlap_and_constant_surprise_are_undefined(times):
    report = audio_report(_track(), times, np.full(times.shape, 0.1))
    json.dumps(report, allow_nan=False)
    assert report["alignment"]["onset_strength"]["correlation"] is None


def test_long_tracks_have_reproducible_bounded_controls():
    audio = _track(512)
    report = audio_report(audio, audio.times, audio.onset_ic)
    assert report == audio_report(audio, audio.times, audio.onset_ic)
    score = report["alignment"]["onset_ic"]
    assert 0 < score["phrase_permutation"]["count"] < len(audio.downbeats)
    assert 0 < score["circular"]["count"] < len(audio.beats)


def test_clock_must_increase():
    with pytest.raises(ValueError, match="times"):
        audio_report(_track(), [0, 0], [1, 2])
