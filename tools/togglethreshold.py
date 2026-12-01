"""How the firmware reads intermediate CC values on a toggle slot: readback and picture per raw value.

    python tools/togglethreshold.py PROGRAM SLOT [--state P=V ...] [--out FILE]

Raw 14-bit CCs bypass pyvmancer's boolean coercion; a coarse grid is refined by bisection on the picture.
"""

import argparse
import json
import subprocess
import threading
import time

import numpy as np
import pyvmancer as vm
from tqdm import tqdm

W, H = 160, 90


class Grabber:
    """The card's latest frames, as small luma, from one ffmpeg kept open."""

    def __init__(self, device="/dev/video0"):
        argv = [
            "ffmpeg",
            "-loglevel",
            "quiet",
            "-f",
            "v4l2",
            "-input_format",
            "mjpeg",
            "-video_size",
            "1920x1080",
            "-i",
            device,
            "-vf",
            f"scale={W}:{H}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE)  # pylint: disable=consider-using-with
        self.count, self.last = 0, None
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            buf = self.proc.stdout.read(W * H)
            if len(buf) < W * H:
                return
            with self.lock:
                self.last, self.count = np.frombuffer(buf, np.uint8).astype(np.float32), self.count + 1

    def after(self, frames):
        """The mean of ``frames`` captures taken after now."""
        with self.lock:
            seen = self.count
        got = []
        while len(got) < frames:
            time.sleep(0.005)
            with self.lock:
                if self.count > seen:
                    got.append(self.last.copy())
                    seen = self.count
        return np.mean(got, axis=0)

    def close(self):
        """Stop ffmpeg."""
        self.proc.terminate()


def main():
    """Sweep one toggle slot and print where its picture and readback change."""
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("slot", type=int)
    ap.add_argument("--state", action="append", default=[], help="P=V written before the sweep")
    ap.add_argument("--settle-s", type=float, default=0.3)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--out")
    args = ap.parse_args()
    dev = vm.Videomancer.open()
    midi, shell = dev.midi, dev.shell
    dev.load_program(args.program)
    names = {p.index + 1: n for n, p in dev.parameters(refresh=True).items()}
    grab = Grabber()
    grab.after(30)

    def raw(slot, value):
        midi._send(*midi._cc_messages(slot, int(value)))  # pylint: disable=protected-access

    def probe(value):
        raw(args.slot, value)
        time.sleep(args.settle_s)
        return shell.modulation_status(), grab.after(args.frames)

    for item in args.state:
        p, v = (int(x) for x in item.split("="))
        raw(p, v)
    time.sleep(1.0)
    _, off = probe(0)
    _, on = probe(1023)
    rows = []

    def record(value):
        status, pic = probe(value)
        d_off, d_on = float(np.abs(pic - off).mean()), float(np.abs(pic - on).mean())
        rows.append({"value": int(value), "status": status, "to_off": d_off, "to_on": d_on})
        return d_on < d_off

    grid = np.r_[np.arange(0, 1024, 32), 1023]
    reads = {int(v): record(v) for v in tqdm(grid, desc="grid")}
    flips = [int(a) for a, b in zip(grid[:-1], grid[1:]) if reads[int(a)] != reads[int(b)]]
    edges = []
    for a in tqdm(flips, desc="bisect"):
        lo, hi = a, int(grid[int(np.searchsorted(grid, a)) + 1])
        low = reads[lo]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if record(mid) == low else (lo, mid)
        edges.append([lo, hi])
    raw(args.slot, 0)
    grab.close()
    said = {
        "program": args.program,
        "slot": args.slot,
        "name": names.get(args.slot),
        "state": args.state,
        "picture_span": float(np.abs(on - off).mean()),
        "edges": edges,
        "rows": rows,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(said, fh, indent=1, default=str)
    print(json.dumps({k: said[k] for k in ("program", "slot", "name", "picture_span", "edges")}))
    for r in rows:
        print(
            r["value"], round(r["to_off"], 2), round(r["to_on"], 2), r["status"]["modulators"][args.slot - 1]
        )


if __name__ == "__main__":
    main()
