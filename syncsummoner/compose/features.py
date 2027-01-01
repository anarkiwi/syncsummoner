"""Audio and video feature extraction driving the composer.

Beats, downbeats, tempo curve, onset strength, four band envelopes for the CV
inputs, self-similarity segmentation, and information content over the onset
sequence. librosa is optional; scipy fallbacks cover every function.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pyvidaesthetics as aesthetics
from pyvidaesthetics import audio as audio_metrics
from pyvidaesthetics.audio import AudioFeatures
from pyvidaesthetics.audio import (  # pylint: disable=unused-import
    band_spectrogram,
    beat_track,
    downbeat_times,
    information_content,
    phrase_bars,
    phrases,
    tempo_curve,
    tempo_period,
)
from pyvidaesthetics.levels import chroma_rms
from pyvidaesthetics.segmentation import Section, segment  # pylint: disable=unused-import
from pyvidaesthetics.segmentation import novelty, self_similarity  # pylint: disable=unused-import
from scipy import signal
from scipy.io import wavfile

from syncsummoner.progress import LOG, stage, track

try:
    import librosa
    from soundfile import LibsndfileError
except ImportError:
    librosa = None
    LibsndfileError = RuntimeError

EPS = 1e-12
CV_BANDS = ((20.0, 120.0), (120.0, 600.0), (600.0, 3000.0), (3000.0, 12000.0))


@dataclass(frozen=True, eq=False)
class VideoFeatures:
    """Source footage statistics: the arrangement responds to the footage, not only the music."""

    fps: float
    n_frames: int
    shot_boundaries: np.ndarray
    motion_energy: np.ndarray
    luma: np.ndarray
    #: Per-frame RMS chroma per axis (:func:`~pyvidaesthetics.levels.chroma_rms`).
    chroma: np.ndarray
    #: ITU-T P.910 spatial and temporal information per frame, at the size takes are judged at.
    si: np.ndarray | None = None
    ti: np.ndarray | None = None

    @property
    def duration(self) -> float:
        """Footage length in seconds."""
        return self.n_frames / self.fps if self.fps > 0 else 0.0


@dataclass(frozen=True, eq=False)
class Features:
    """Everything the planner reads about one track and its source footage."""

    audio: AudioFeatures | None
    video: VideoFeatures | None

    @property
    def duration(self) -> float:
        """Length both media cover: a render can be no longer than its shorter input."""
        spans = [f.duration for f in (self.audio, self.video) if f is not None and f.duration > 0]
        return min(spans) if spans else 0.0


def ffmpeg_decode(path: str | Path, *, sr: int, ffmpeg: str = "ffmpeg") -> np.ndarray:
    """Decode anything ffmpeg can read to mono float32 at ``sr``."""
    from pyvidcapturectl.recorder import require_ffmpeg  # pylint: disable=import-outside-toplevel

    cmd = [require_ffmpeg(ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr)]
    proc = subprocess.run([*cmd, "-f", "f32le", "-"], capture_output=True, check=False)
    if proc.returncode:
        raise ValueError(f"ffmpeg could not decode {path}: {proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)


def load_audio(path: str | Path, *, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Read an audio file to mono float32 at ``sr``.

    librosa (libsndfile) reads what it can; anything else, AAC in .m4a/.mp4
    among it, is decoded by ffmpeg.
    """
    if librosa is not None:
        try:
            y, out_sr = librosa.load(str(path), sr=sr, mono=True)
        except LibsndfileError:
            return ffmpeg_decode(path, sr=sr), int(sr)
        return np.asarray(y, dtype=np.float32), int(out_sr)
    try:
        native_sr, data = wavfile.read(str(path))
    except ValueError:
        return ffmpeg_decode(path, sr=sr), int(sr)
    y = np.asarray(data, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if np.issubdtype(np.asarray(data).dtype, np.integer):
        y = y / float(np.iinfo(np.asarray(data).dtype).max)
    if native_sr != sr:
        g = np.gcd(int(native_sr), int(sr))
        y = signal.resample_poly(y, sr // g, native_sr // g)
    return y.astype(np.float32), int(sr)


def _onset_backend():
    return None if librosa is None else librosa.onset.onset_strength


def onset_strength(y: np.ndarray, sr: int, *, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Half-wave rectified spectral flux over log-compressed bands, normalized to unit peak."""
    return audio_metrics.onset_strength(y, sr, n_fft=n_fft, hop=hop, backend=_onset_backend())


def band_envelopes(
    y: np.ndarray, sr: int, *, bands: Sequence[tuple[float, float]] = CV_BANDS, smooth_hz: float = 20.0
) -> np.ndarray:
    """Rectified, low-passed envelopes of four bands, one row per device CV input."""
    out = np.zeros((len(bands), y.size), dtype=np.float32)
    smooth = signal.butter(2, min(smooth_hz, 0.4 * sr), btype="low", fs=sr, output="sos")
    for i, (lo, hi) in enumerate(bands):
        sos = signal.butter(4, (lo, min(hi, 0.45 * sr)), btype="band", fs=sr, output="sos")
        env = signal.sosfilt(smooth, np.abs(signal.sosfilt(sos, y)))
        out[i] = env / (env.max() + EPS)
    return out


def write_cv_wav(path: str | Path, bands: np.ndarray, sr: int) -> None:
    """Write band envelopes as an interleaved WAV for the device's audio/CV inputs."""
    wavfile.write(str(path), int(sr), (np.clip(bands.T, -1.0, 1.0) * 32767).astype(np.int16))


def analyze_audio(
    y: np.ndarray,
    sr: int,
    *,
    rng: np.random.Generator,
    hop: int = 512,
    n_fft: int = 2048,
    meter: int = 4,
    order: int = 3,
    **segment_kw: Any,
) -> AudioFeatures:
    """Full audio analysis: beats, downbeats, tempo curve, sections, CV envelopes, onset surprisal."""
    return audio_metrics.analyze_audio(
        y,
        sr,
        rng=rng,
        hop=hop,
        n_fft=n_fft,
        meter=meter,
        order=order,
        bands=band_envelopes(y, sr),
        backend=_onset_backend(),
        **segment_kw,
    )


def _information(frame: np.ndarray, prev: np.ndarray | None) -> tuple[np.ndarray, float, float]:
    """A frame at survival size, with its SI and its TI against the previous one."""
    # pylint: disable=no-member
    import cv2

    from syncsummoner.device.recorder import INSPECT_SIZE

    small = cv2.resize(np.asarray(frame, np.float32), INSPECT_SIZE, interpolation=cv2.INTER_AREA)
    ti = aesthetics.temporal_information(prev, small) if prev is not None else np.nan
    return small, aesthetics.spatial_information(small), float(ti)


def _video_features(
    diff: np.ndarray,
    *,
    fps: float,
    n_frames: int,
    luma: np.ndarray,
    chroma: np.ndarray,
    shot_sigma: float,
    si: np.ndarray | None = None,
    ti: np.ndarray | None = None,
) -> VideoFeatures:
    """Assemble features from per-frame series, so a stack and a stream agree exactly."""
    peaks, _ = signal.find_peaks(diff, prominence=shot_sigma * (diff.std() + EPS)) if diff.size else ([], {})
    return VideoFeatures(
        fps=float(fps),
        n_frames=int(n_frames),
        shot_boundaries=np.asarray(peaks, dtype=np.int64) + 1,
        motion_energy=np.concatenate((diff[:1], diff)) if diff.size else np.zeros(n_frames),
        luma=luma,
        chroma=chroma,
        si=si,
        ti=ti,
    )


def analyze_frames(frames: np.ndarray, *, fps: float, shot_sigma: float = 3.0) -> VideoFeatures:
    """Shot boundaries, motion energy and level statistics from an RGB float32 frame stack."""
    x = np.asarray(frames, dtype=np.float32)
    plane = x.mean(axis=3)
    diff = np.abs(np.diff(plane, axis=0)).mean(axis=(1, 2)) if x.shape[0] > 1 else np.zeros(0)
    si, ti, prev = [], [], None
    for frame in x:
        prev, *measured = _information(frame, prev)
        si.append(measured[0])
        ti.append(measured[1])
    return _video_features(
        diff,
        fps=fps,
        n_frames=x.shape[0],
        luma=plane.mean(axis=(1, 2)),
        chroma=np.array([chroma_rms(frame) for frame in x], np.float32),
        shot_sigma=shot_sigma,
        si=np.asarray(si, np.float64),
        ti=np.asarray(ti, np.float64),
    )


def read_frames(path: str | Path, *, max_frames: int | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(fps, rgb)`` per frame as float32 in ``[0, 1]``; OpenCV's BGR stops at this boundary."""
    # pylint: disable=no-member
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    sent = 0
    try:
        while max_frames is None or sent < max_frames:
            ok, bgr = cap.read()
            if not ok:
                return
            sent += 1
            yield fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    finally:
        cap.release()


def read_video(path: str | Path, *, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Decode a whole video to an RGB float32 frame stack, holding every frame at once."""
    fps, frames = 30.0, []
    for fps, frame in read_frames(path, max_frames=max_frames):
        frames.append(frame)
    stack = np.stack(frames) if frames else np.zeros((0, 1, 1, 3), np.float32)
    return stack, float(fps)


def analyze_video(
    path: str | Path, *, max_frames: int | None = None, shot_sigma: float = 3.0
) -> VideoFeatures:
    """Stream a clip into :class:`VideoFeatures`, holding one frame rather than the clip.

    Every feature is a per-frame scalar or a difference against the frame before
    it, so the working set is independent of clip length apart from the output.
    """
    fps, count, prev, small = 30.0, 0, None, None
    luma, chroma, diff, si, ti = [], [], [], [], []
    for fps, frame in track(read_frames(path, max_frames=max_frames), desc="reading", unit="frame"):
        count += 1
        plane = frame.mean(axis=2)
        luma.append(plane.mean())
        chroma.append(chroma_rms(frame))
        if prev is not None:
            diff.append(np.abs(plane - prev).mean())
        prev = plane
        small, *measured = _information(frame, small)
        si.append(measured[0])
        ti.append(measured[1])
    return _video_features(
        np.asarray(diff, np.float32),
        fps=fps,
        n_frames=count,
        luma=np.asarray(luma, np.float32),
        chroma=np.asarray(chroma, np.float32),
        shot_sigma=shot_sigma,
        si=np.asarray(si, np.float64),
        ti=np.asarray(ti, np.float64),
    )


def analyze(
    video_path: str | Path | None,
    audio_path: str | Path | None,
    *,
    rng: np.random.Generator,
    sr: int = 22050,
    max_frames: int | None = None,
    **audio_kw: Any,
) -> Features:
    """Analyze a source clip and its audio track into the planner's input structure."""
    audio = None
    if audio_path is not None:
        with stage("analyzing audio", path=str(audio_path)) as done:
            y, out_sr = load_audio(audio_path, sr=sr)
            audio = analyze_audio(y, out_sr, rng=rng, **audio_kw)
            done.update(
                seconds=f"{audio.duration:.1f}",
                bpm=f"{audio.tempo:.1f}",
                sections=len(audio.sections),
            )
    video = None
    if video_path is not None:
        with stage("analyzing video", path=str(video_path)) as done:
            video = analyze_video(video_path, max_frames=max_frames)
            done.update(
                seconds=f"{video.duration:.1f}",
                fps=f"{video.fps:.2f}",
                shots=int(video.shot_boundaries.size),
            )
    features = Features(audio=audio, video=video)
    LOG.info("render length is %.1fs, the shorter of what was given", features.duration)
    return features
