"""Chroma order through the chain per program load: a still whose U follows x and V follows y, captured back.

Usage (rig image): python tools/chromaphase.py OUT.jsonl PROGRAM[:SLOT] ...; each argument is one load
with the link dropped, SLOT a toggle set on after it (a Bypass). The MJPEG is decoded to Y, U, V with no
exchange.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from syncsummoner.device.link import Link
from syncsummoner.device.playout import LoopPlayer
from syncsummoner.device.recorder import MJPEG, RAW_422, Recorder
from syncsummoner.device.session import Session
from syncsummoner.device.stored import captures
from syncsummoner.device.transport import Transport

HOST, W, H, FPS = "pi@videopi.finf", 1920, 1080, 30.0
SW, SH = 96, 54
M = np.array([[0.2126, 0.7152, 0.0722], [-0.1146, -0.3854, 0.5], [0.5, -0.4542, -0.0458]])
M601 = np.array([[0.299, 0.587, 0.114], [-0.169, -0.331, 0.5], [0.5, -0.419, -0.081]])


def still():
    """The shown still as RGB in 0..1: mid luma, U rising along x and V rising along y."""
    u = np.linspace(-0.3, 0.3, W, dtype=np.float32)[None, :].repeat(H, 0)
    v = np.linspace(-0.3, 0.3, H, dtype=np.float32)[:, None].repeat(W, 1)
    yuv = np.stack([np.full((H, W), 0.5, np.float32), u, v], -1)
    return np.clip(yuv @ np.linalg.inv(M).T, 0, 1)


def planes(path):
    """The capture's last frame as Y, U, V planes at SW x SH."""
    with captures(path, from_end_s=0.5) as source:
        argv = ["ffmpeg", "-loglevel", "error", *source, "-frames:v", "1", "-vf", f"scale={SW}:{SH}"]
        argv += ["-f", "rawvideo", "-pix_fmt", "yuv444p", "pipe:1"]
        data = subprocess.run(argv, capture_output=True, check=False).stdout
    return np.frombuffer(data, np.uint8)[: 3 * SW * SH].reshape(3, SH, SW).astype(float)


def corr(a, b):
    """Pearson correlation of two arrays."""
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def fits(yuv, shown):
    """Luma and chroma correlation of the capture with the shown still under each channel-order hypothesis."""
    small = shown.astype(np.float32).reshape(SH, H // SH, SW, W // SW, 3).mean(axis=(1, 3))
    found = {}
    for order, rgb in (("rgb", small), ("bgr", small[..., ::-1])):
        p = rgb @ M601.T
        for pair, (u, v) in (("uv", (p[..., 1], p[..., 2])), ("vu", (p[..., 2], p[..., 1]))):
            found[f"{order}-{pair}"] = [
                round(corr(yuv[0], p[..., 0]), 3),
                round(corr(yuv[1], u), 3),
                round(corr(yuv[2], v), 3),
            ]
    return found


def main(out, loads):
    """Show the still through each load, capture it back and append one JSON row per load to ``out``."""
    frame = still()[..., ::-1] if os.environ.get("PRESWAP") else still()
    ref_u = np.linspace(-1, 1, SW)[None, :].repeat(SH, 0)
    ref_v = np.linspace(-1, 1, SH)[:, None].repeat(SW, 1)
    transport = Transport.open()
    link, player = Link(HOST), LoopPlayer(HOST, width=W, height=H)
    recorder = Recorder(
        "/dev/video0", width=W, height=H, fps=FPS, mode=RAW_422 if os.environ.get("RAW") else MJPEG
    )
    session = Session(transport)
    try:
        with open(out, "a", encoding="utf-8") as log:
            for k, load in enumerate(tqdm(loads, file=sys.stderr)):
                program, _, slot = load.partition(":")
                session.load_program(program, link=link)
                if slot:
                    session.set_params({int(slot): True})
                player.show(frame, fps=10)
                time.sleep(2.0)
                with tempfile.TemporaryDirectory() as scratch:
                    probe = Path(scratch) / "probe.mkv"
                    with recorder.recording(probe, seconds=2.0):
                        time.sleep(2.0)
                    yuv = planes(probe)
                player.stop()
                row = {
                    "k": k,
                    "t": time.strftime("%H:%M:%S"),
                    "load": load,
                    "straight": (corr(yuv[1], ref_u) + corr(yuv[2], ref_v)) / 2,
                    "exchanged": (corr(yuv[1], ref_v) + corr(yuv[2], ref_u)) / 2,
                    "y_mean": float(yuv[0].mean()),
                    "fits": fits(yuv, frame),
                    "video_status": transport.video_status().raw,
                }
                np.save(f"{out}.{k}.npy", yuv)
                row["order"] = "straight" if row["straight"] > row["exchanged"] else "exchanged"
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(
                    k,
                    load,
                    row["order"],
                    round(row["straight"], 3),
                    round(row["exchanged"], 3),
                    row["fits"],
                    flush=True,
                )
    finally:
        transport.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
