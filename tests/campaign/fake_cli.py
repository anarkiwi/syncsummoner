"""A stand-in ``syncsummoner`` that writes the files each archiving step leaves, misbehaving on cue.

``FAKE_SPEC`` names a JSON file of cues; counters of cues already spent live beside it,
and every invocation is appended to calls.jsonl there.
"""

import json
import os
import re
import signal
import sys
import time
from pathlib import Path

SPEC = Path(os.environ["FAKE_SPEC"])
CUES = json.loads(SPEC.read_text(encoding="utf-8"))


def slug(name: str) -> str:
    """The fake's file stem for a program."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def spend(cue: str, name: str) -> bool:
    """Whether ``cue`` still has uses left for ``name``, using one."""
    left = int(CUES.get(cue, {}).get(name, 0))
    count = SPEC.parent / f"{cue}-{slug(name)}.count"
    used = int(count.read_text(encoding="utf-8")) if count.exists() else 0
    if used >= left:
        return False
    count.write_text(str(used + 1))
    return True


def option(argv: list, flag: str, default=None):
    """The value after ``flag``."""
    return argv[argv.index(flag) + 1] if flag in argv else default


def plan_of(path: str) -> dict:
    """A plan file's contents."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def take(plan_path: str, k: int) -> Path:
    """Take ``k`` of a plan."""
    path = Path(plan_path)
    return path.parent / f"take-{path.stem.removeprefix('sweep-')}-{k:02d}.mkv"


def regions(argv: list) -> int:
    """Write a plan with the cued number of takes."""
    name, workers = argv[3], int(option(argv, "--workers"))
    if name in CUES.get("plan_fail", []) or workers > CUES.get("plan_fail_above", {}).get(name, 99):
        os.kill(os.getpid(), signal.SIGKILL)
    if name in CUES.get("plan_nothing", []):
        print("nothing to plan")
        return 0
    n = int(CUES.get("takes", {}).get(name, 2))
    chunks = [{"frames": 30} for _ in range(n)]
    said = {
        "program": name,
        "source": option(argv, "--source"),
        "chunks": chunks,
        "regions": {"rig_s": n + 2.0},
    }
    takes = Path(option(argv, "--takes"))
    takes.mkdir(parents=True, exist_ok=True)
    (takes / f"sweep-{slug(name)}.json").write_text(json.dumps(said))
    print(f"planned {name}: {n} takes")
    return 0


def capture(argv: list) -> int:
    """Record an attempt for each take, faulted or hanging on cue."""
    plan_path = argv[argv.index("capture") + 1]
    name = plan_of(plan_path)["program"]
    attempt = int(option(argv, "--attempt"))
    chunk = option(argv, "--chunk")
    ks = [int(chunk)] if chunk is not None else range(len(plan_of(plan_path)["chunks"]))
    if spend("capture_hang", name):
        time.sleep(60)
    fault = spend("capture_faults", name)
    only = CUES.get("fault_chunk", {}).get(name)
    for k in ks:
        path = take(plan_path, k)
        path.write_bytes(b"take")
        meta = Path(f"{path}.meta.json")
        records = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        faulted = fault and only in (None, k)
        records[f"attempt-{attempt}"] = {"fault": "FakeFault: cued"} if faulted else {"program": name}
        meta.write_text(json.dumps(records), encoding="utf-8")
    return 2 if fault else 0


def collect(argv: list) -> int:
    """Rows for a take; with a hold, its evidence too unless a verdict failure is cued."""
    plan_path = argv[argv.index("collect") + 1]
    path = take(plan_path, int(option(argv, "--chunk")))
    held = option(argv, "--hold")
    if held and spend("verdict_fail", plan_of(plan_path)["program"]):
        return 1
    Path(f"{path}.rows.parquet").write_bytes(b"rows")
    if held:
        Path(f"{path}.evidence.json").write_text(json.dumps({"settle": {"source": held}}), encoding="utf-8")
    return 0


def hold(argv: list) -> int:
    """A hold record named for the first take's program."""
    first = Path(argv[argv.index("hold") + 1]).name
    out = Path(option(argv, "--out"))
    out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"^take-(.*)-\d\d\.mkv$", r"\1", first)
    (out / f"hold-{stem}.json").write_text("{}")
    return 0


def commit(argv: list) -> int:
    """The program's archive record."""
    out = Path(option(argv, "--archive"))
    out.mkdir(parents=True, exist_ok=True)
    (out / Path(argv[argv.index("commit") + 1]).name.removeprefix("sweep-")).write_text("{}")
    return 0


def refit(argv: list) -> int:
    """The program's profile."""
    out = Path(option(argv, "--out"))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug(option(argv, '--program'))}.yaml").write_text("fit: 1\n")
    return 0


def cover(argv: list) -> int:
    """A cover on stdout, unless a failure is cued."""
    if argv[2] in CUES.get("cover_fail", []):
        return 1
    print(json.dumps({"cover": argv[2]}))
    return 0


STEPS = {
    "cover": cover,
    "doctor": lambda _: int(CUES.get("doctor_rc", 0)),
    "regions": regions,
    "capture": capture,
    "collect": collect,
    "hold": hold,
    "commit": commit,
    "refit": refit,
    "effects": lambda _: int(CUES.get("effects_rc", 0)),
}


def main(argv: list) -> int:
    """Log the call and dispatch on its first known subcommand word."""
    with (SPEC.parent / "calls.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    word = next(a for a in argv if a in STEPS)
    return STEPS[word](argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
