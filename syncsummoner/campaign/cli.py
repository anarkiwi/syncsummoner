"""``probe campaign run|status``: the single-instance lock, the dry run and the status report."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any, Iterable

from syncsummoner.campaign.config import (
    BAD_CONFIG,
    COMPLETE,
    LOCKED,
    Abort,
    Config,
    ConfigError,
    load_config,
    write_atomic,
)
from syncsummoner.campaign.runner import Campaign, capture_order


def lock_path(cfg: Config) -> Path:
    """The single-instance lock."""
    return cfg.root / "lock"


def holder(cfg: Config) -> str:
    """The pid the pid file names, else ``?``."""
    try:
        return (cfg.root / "campaign.pid").read_text(encoding="utf-8").strip() or "?"
    except OSError:
        return "?"


def take_lock(cfg: Config) -> Any:
    """Hold the campaign's lock for this process's life; ``None`` if another holds it."""
    cfg.root.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path(cfg), "a+", encoding="utf-8")  # pylint: disable=consider-using-with
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    write_atomic(cfg.root / "campaign.pid", f"{os.getpid()}\n")
    return handle


def alive(cfg: Config) -> bool:
    """Some process holds the campaign's lock."""
    if not lock_path(cfg).exists():
        return False
    with open(lock_path(cfg), encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


def foreign_runners(cfg: Config) -> list[str]:
    """Live processes named by the configured pid files of other runners."""
    found = []
    for name in cfg["foreign_pid_files"]:
        path = cfg.resolve(name, cfg.root)
        try:
            pids = [int(p) for p in path.read_text(encoding="utf-8").split()]
        except (OSError, ValueError):
            continue
        for pid in pids:
            try:
                cmdline = (
                    Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                )
            except OSError:
                continue
            if pid != os.getpid():
                found.append(f"pid {pid} from {path} ({cmdline.strip()[:120]})")
    return found


def dry_run(cfg: Config, out: Any = None) -> dict:
    """Print each program x archive's next step from the files, touching nothing; the counts."""
    out = out or sys.stdout
    campaign = Campaign(cfg)
    covers = cfg.resolve(cfg["covers"])
    counts: dict[str, dict[str, int]] = {}
    for item in campaign.items:
        if item.excluded:
            step = "excluded"
        else:
            plan = campaign.index.find(item.archive, item.name)
            if plan is not None:
                step = plan.next_step()
            elif not (covers / f"{item.ident}.json").is_file():
                step = "cover"
            else:
                step = "plan"
        row = counts.setdefault(item.archive.name, {})
        row[step] = row.get(step, 0) + 1
        if step not in ("done", "excluded"):
            print(f"{item.archive.name}\t{item.name}\t{step}", file=out)
    archives = [a for a, _ in cfg.archives]
    order = list(
        dict.fromkeys(
            it.archive.name for it in capture_order(campaign.items, archives, campaign.current_clip())
        )
    )
    for name, row in counts.items():
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in sorted(row.items())), file=out)
    print(f"capture order: {' then '.join(order)}", file=out)
    return counts


def run_cmd(args: argparse.Namespace) -> int:
    """``campaign run``."""
    try:
        cfg = load_config(args.config)
        if args.dry_run:
            dry_run(cfg)
            return COMPLETE
        held = take_lock(cfg)
        if held is None:
            print(f"campaign already running: pid {holder(cfg)} holds {lock_path(cfg)}", file=sys.stderr)
            return LOCKED
        others = foreign_runners(cfg)
        if others:
            print(f"another runner is live: {'; '.join(others)}", file=sys.stderr)
            return LOCKED
        campaign = Campaign(cfg)
    except (ConfigError, OSError, ValueError, KeyError) as err:
        print(f"campaign: {err}", file=sys.stderr)
        return BAD_CONFIG

    def terminate(signum: int, _frame: Any) -> None:
        raise Abort(f"terminated by signal {signum}")

    signal.signal(signal.SIGTERM, terminate)
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signal.signal(signal.SIGHUP, terminate)
    code = campaign.run()
    held.close()
    return code


def status_cmd(args: argparse.Namespace) -> int:
    """``campaign status``: status.json and whether the runner holds the lock; 0 if it is running."""
    try:
        cfg = load_config(args.config)
    except ConfigError as err:
        print(f"campaign: {err}", file=sys.stderr)
        return BAD_CONFIG
    running = alive(cfg)
    try:
        said = json.loads((cfg.root / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        said = {}
    print(f"runner: {'running, pid ' + holder(cfg) if running else 'not running'}")
    for key in ("phase", "updated", "current", "progress", "last_error"):
        if said.get(key):
            print(f"{key}: {said[key]}")
    for name, row in said.get("archives", {}).items():
        print(
            f"{name}: {row.get('archived', 0)} archived, {len(row.get('failed', {}))} failed, "
            f"{row.get('remaining', 0)} remaining, {len(row.get('excluded', []))} excluded"
        )
    return 0 if running else 1


def add_parser(probe_sub: Any) -> None:
    """The ``probe campaign`` command and its ``run`` and ``status`` subcommands."""
    cmd = probe_sub.add_parser("campaign", help="run an archive campaign unattended to its end")
    fill(cmd)


def fill(cmd: argparse.ArgumentParser) -> None:
    """Add ``run`` and ``status`` to ``cmd``."""
    sub = cmd.add_subparsers(dest="campaign_cmd", required=True)
    run = sub.add_parser("run", help="cover, plan, capture, judge and fit every program, then effects")
    run.add_argument("config", help="the campaign.json")
    run.add_argument("--dry-run", action="store_true", help="print each program's next step, touch nothing")
    run.set_defaults(func=run_cmd)
    status = sub.add_parser("status", help="the runner's status and whether it is alive")
    status.add_argument("config", help="the campaign.json")
    status.set_defaults(func=status_cmd)


def main(argv: Iterable[str] | None = None) -> int:
    """Standalone entry point, for a host with no dependencies installed."""
    parser = argparse.ArgumentParser(prog="campaign", description=__doc__)
    fill(parser)
    args = parser.parse_args(None if argv is None else list(argv))
    return args.func(args)
