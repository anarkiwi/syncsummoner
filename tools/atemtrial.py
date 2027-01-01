"""Record one numbered Pi playout through an ATEM on the local control LAN."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
from pyvidcapturectl import Session
from pyvidcapturectl.atem import Recorder as AtemRecorder
from pyvidcapturectl.recorder import Recorder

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


def trial(args):
    """Keep both recorders open across the entire playout."""
    play_command(args.out.name, args.seconds)
    sources = {"srt": AtemRecorder(args.host, port=args.port, bitrate=args.bitrate, input_source=args.input)}
    if args.usb:
        sources["usb"] = Recorder(args.usb, width=1920, height=1080, fps=30)
    with Session(sources, args.out) as session, session.take(args.out.name):
        playout(args)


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
