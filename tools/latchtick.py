"""Whether the device's readback changes only when its field_count steps, and where CCs latch.

usage: python -P tools/latchtick.py <param 1-12> <value a> <value b> <seconds> <out.npz>
Polls field_count and readback alternately on the one serial shell, whose replies keep command
order, while a thread toggles ``param`` over MIDI; a change with one field count either side is off the tick.
"""

import sys
import threading
import time

import numpy as np
from pyvmancer.device import open_midi, open_shell
from tqdm import tqdm

EVENT = np.dtype([("t0_ns", "<i8"), ("t1_ns", "<i8"), ("kind", "<i8"), ("value", "<i8")])
TICK, READ, SEND = 0, 1, 2


def run(param: int, values: tuple[int, int], seconds: float) -> tuple[np.ndarray, int]:
    """The interleaved events, and the parameter's value before the run (restored after)."""
    shell = open_shell(prefer="tty")
    midi = open_midi()
    start = int(shell.modulation_status()["modulators"][param - 1]["o"])
    events: list[tuple[int, int, int, int]] = []
    stop = threading.Event()

    def toggle() -> None:
        rng = np.random.default_rng(0)
        k = 0
        while not stop.wait(float(rng.uniform(0.2, 0.4))):
            t0 = time.monotonic_ns()
            midi.set_param(param, values[k % 2])
            events.append((t0, time.monotonic_ns(), SEND, values[k % 2]))
            k += 1

    sender = threading.Thread(target=toggle, daemon=True)
    sender.start()
    end = time.monotonic() + seconds
    with tqdm(total=round(seconds), unit="s") as progress:
        while (left := end - time.monotonic()) > 0:
            t0 = time.monotonic_ns()
            field = int(shell.command("transport", "status").json()["field_count"])
            events.append((t0, time.monotonic_ns(), TICK, field))
            t0 = time.monotonic_ns()
            o = int(shell.modulation_status()["modulators"][param - 1]["o"])
            events.append((t0, time.monotonic_ns(), READ, o))
            progress.n = round(seconds - left)
            progress.refresh()
    stop.set()
    sender.join()
    midi.set_param(param, start)
    return np.array(sorted(events), dtype=EVENT), start


def judge(events: np.ndarray) -> dict:
    """Readback changes off the tick, and each write's latch window in ticks after its floor tick."""
    serial = events[events["kind"] != SEND]
    assert np.all(serial["t0_ns"][1:] >= serial["t1_ns"][:-1]), "serial replies overlap"
    ticks, reads = serial[serial["kind"] == TICK], serial[serial["kind"] == READ]
    after = np.searchsorted(ticks["t0_ns"], reads["t1_ns"])
    before = np.searchsorted(ticks["t1_ns"], reads["t0_ns"]) - 1
    ok = (before >= 0) & (after < ticks.size)
    changed = np.flatnonzero(np.diff(reads["value"]) != 0) + 1
    changed = changed[ok[changed] & ok[changed - 1]]
    off_tick = int(np.count_nonzero(ticks["value"][before[changed - 1]] == ticks["value"][after[changed]]))
    sends = events[events["kind"] == SEND]
    sends = sends[sends["t1_ns"] < reads["t0_ns"][-1]]
    floor = ticks["value"][np.searchsorted(ticks["t1_ns"], sends["t0_ns"]) - 1] + 1
    at = np.searchsorted(reads["t0_ns"][changed], sends["t0_ns"])
    sends, floor, k = sends[at < changed.size], floor[at < changed.size], changed[at[at < changed.size]]
    lo = ticks["value"][before[k - 1]] + 1 - floor
    hi = ticks["value"][after[k]] - floor
    return {
        "writes": int(sends.size),
        "changes": int(changed.size),
        "off_tick": off_tick,
        "ticks_per_s": float((ticks["value"][-1] - ticks["value"][0]) / (np.ptp(ticks["t0_ns"]) / 1e9)),
        "latch_lo_minus_floor": dict(zip(*map(np.ndarray.tolist, np.unique(lo, return_counts=True)))),
        "latch_hi_minus_floor": dict(zip(*map(np.ndarray.tolist, np.unique(hi, return_counts=True)))),
    }


if __name__ == "__main__":
    p, a, b, secs, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    ev, was = run(p, (a, b), secs)
    np.savez(out, events=ev, start=was)
    print(judge(ev))
