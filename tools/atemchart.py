"""Generate a numbered 1080p30 capture qualification clip."""

import argparse
from pathlib import Path
import subprocess
import numpy as np
from tqdm import tqdm
from pyvidcapturectl.clips import TIMECODE_X264
from pyvidcapturectl.patterns import generate
from pyvidcapturectl.timecode import timecode_row

SHOTS = (
    "smpte_bars",
    "luma_ramp",
    "chroma_ramp",
    "checker",
    "zoneplate",
    "siemens_star",
    "motion_ball",
    "flashes",
    "scroll",
    "noise",
)
FPS = 30


def frames(width=1920, height=1080, hold=90, strip=8):
    """Yield RGB24 stimulus frames with Gray-coded source indices."""
    rng = np.random.default_rng(1)
    for shot, name in enumerate(SHOTS):
        still = None
        for tick in range(hold):
            if name == "checker":
                if still is None:
                    rows, cols = np.ogrid[:height, :width]
                    still = np.repeat((((rows ^ cols) & 1) * 255).astype(np.uint8)[:, :, None], 3, axis=2)
                picture = still
            elif name == "flashes":
                picture = np.full((height, width, 3), 255 if tick % FPS == 0 else 0, dtype=np.uint8)
            elif name == "noise":
                picture = np.repeat(
                    rng.integers(0, 256, (height // 4, width // 4, 1), dtype=np.uint8), 4, axis=0
                )
                picture = np.repeat(np.repeat(picture, 4, axis=1), 3, axis=2)
            else:
                if still is None or name == "motion_ball":
                    image = generate(
                        "zoneplate" if name == "scroll" else name,
                        width=width,
                        height=height,
                        frame_index=tick,
                        rng=rng,
                    )
                    still = np.rint(image * np.float32(255)).astype(np.uint8)
                picture = np.roll(still, tick * 4, axis=1) if name == "scroll" else still
            data = picture.copy()
            data[-strip:] = (timecode_row(shot * hold + tick, width, bits=16) * 255).astype(np.uint8)[:, None]
            yield data


def main():
    """Write a deterministic test clip using the rig's normal encoder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "30",
        "-i",
        "pipe:0",
        *TIMECODE_X264,
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for frame in tqdm(frames(), total=len(SHOTS) * 90, unit="frame"):
            encoder.stdin.write(frame.data)
    if encoder.returncode:
        raise RuntimeError("Chart encoding failed")


if __name__ == "__main__":
    main()
