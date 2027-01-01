"""Record one numbered Pi playout through an ATEM on the local control LAN."""

import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import subprocess
import time
from tqdm import tqdm
from pyatemctl.ethernet import Ethernet
from pyatemctl.receiver import listener, local_address
from pyatemctl.switcher import Switcher
from pyavermedia.recorder import Recorder

DIRECTORY = "/dev/shm/syncsummoner"


def play_command(name, seconds):
    """Bound the last-frame hold and let kmsplay finalize its flip log on SIGTERM."""
    if not re.fullmatch("[A-Za-z0-9_-]+", name) or seconds < 1:
        raise ValueError("Use an alphanumeric run name and positive clip duration")
    player = [
        "timeout",
        "--preserve-status",
        "-k",
        "3",
        str(seconds + 6),
        "./kmsplay",
        "--clip",
        "atem-chart.mkv",
        "--fps",
        "30",
        "--width",
        "1920",
        "--height",
        "1080",
        "--preroll-s",
        "2",
        "--flips",
        name + ".flips",
        "--status",
        name + ".json",
    ]
    limits = "sudo -n prlimit --rtprio=20 --memlock=unlimited --pid $$"
    return f"cd {DIRECTORY} && {limits} && exec {shlex.join(player)}"


def run_chart(args, name):
    """Play the chart once and retain a verified flip log."""
    command = play_command(name, args.seconds)
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "--", args.pi, command],
        stdin=subprocess.DEVNULL,
        timeout=args.seconds + 18,
        check=True,
    )
    for suffix in ("json", "flips"):
        subprocess.run(
            ["scp", "--", f"{args.pi}:{DIRECTORY}/{name}.{suffix}", str(args.out)], check=True, timeout=30
        )
    status = json.loads((args.out / f"{name}.json").read_text())
    print(json.dumps(status), flush=True)
    if not status.get("locked") or not status.get("ended") or status.get("flips") != args.seconds * 30:
        raise RuntimeError("Playout incomplete or unlocked")


def playout(args):
    """Optionally exercise signal loss and recovery around a processed take."""
    if not args.cycle:
        run_chart(args, args.out.name)
        return
    from syncsummoner.device.transport import Transport
    from syncsummoner.device.link import Link

    source = Link(args.pi)
    device = Transport.open(stall=25)
    try:
        if device.program_payload()["name"] != "Passthru":
            raise RuntimeError("Cycle requires Passthru as the initial program")
        try:
            for program in ("Colorbars", "Derez"):
                device.load_program(program, hold=source.quiet)
                print(program, device.video_status(), flush=True)
            run_chart(args, args.out.name + "-effect")
        finally:
            device.load_program("Passthru", hold=source.quiet)
            print("Passthru", device.video_status(), flush=True)
        run_chart(args, args.out.name + "-recovered")
    finally:
        device.close()


def record(args, unit, srt, duration):
    """Keep UDP control serviced until FFmpeg has closed its file."""
    with ExitStack() as stack:
        if args.usb:
            recorder = Recorder(args.usb, width=1920, height=1080, fps=30)
            stack.enter_context(recorder.recording(args.out / "usb.mkv", settle_s=0))
        worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        player = worker.submit(playout, args)
        start = time.monotonic()
        with tqdm(total=duration, desc="Trial", unit="s") as progress:
            while srt.poll() is None:
                unit.receive()
                if player.done():
                    player.result()
                elapsed = int(time.monotonic() - start)
                progress.update(min(duration, elapsed) - progress.n)
                if elapsed > duration + 15:
                    raise TimeoutError("Capture timeout")
        if srt.returncode or not player.done():
            raise RuntimeError("Receiver failed or exited before playout ended")
        player.result()


def trial(args):
    """Start both receivers before the player, retaining capture and flip logs."""
    target = args.out
    play_command(target.name, args.seconds)
    duration = 2 * args.seconds + 60 if args.cycle else args.seconds + 12
    target.mkdir()
    address = local_address(args.host)
    with Ethernet(args.host) as link:
        unit = Switcher(link)
        state = unit.sync()
        if state.get("upstream_key", True) or state.get("downstream_key", True):
            raise RuntimeError("Disable on-air keyers for a clean feed")
        if state.get("video_mode") != "1080p30" or state.get("black") or state.get("program") != args.input:
            raise RuntimeError("Select the intended program source and 1080p30, with fade to black off")
        with (
            listener(address, args.port, target / "srt.mkv", duration) as srt,
            unit.local_stream(address, args.port, bitrate=args.bitrate),
        ):
            record(args, unit, srt, duration)


def main():
    """Parse the rig options and run a paired trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--input", type=int, default=1)
    parser.add_argument("--pi", default="pi@videopi")
    parser.add_argument("--usb")
    parser.add_argument(
        "--cycle", action="store_true", help="change Videomancer programs and return to Passthru"
    )
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--bitrate", type=int, default=9000000)
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("out", type=Path)
    trial(parser.parse_args())


if __name__ == "__main__":
    main()
