"""Each step as its own process, under a watchdog, and the bounded pool CPU steps share."""

from __future__ import annotations

import heapq
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import gateburner as gb

from syncsummoner.campaign.config import Abort, Config, now
from syncsummoner.probe.environment import REGISTRY_ENV
from syncsummoner.program.library import ENV as LIBRARY_ENV

#: The pool slot a CPU step's thread runs in, which picks the CPUs it is pinned to.
SLOT = threading.local()


@dataclass
class Result:
    """How a step's process ended."""

    rc: int
    timed_out: bool = False
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        """It exited 0 inside its time."""
        return self.rc == 0 and not self.timed_out

    def describe(self) -> str:
        """``exit N`` or ``timed out after S s``."""
        return f"timed out after {self.seconds:.0f} s" if self.timed_out else f"exit {self.rc}"


class Launcher:
    """Turns a ``syncsummoner`` argument list into a process beside the runner, and finds the rig's holders.

    CPU steps run under ``nice`` pinned to their pool slot's ``job_cpus`` CPUs; rig steps run as they are.
    """

    def __init__(self, cfg: Config, proc: Path = Path("/proc")):
        self.cfg = cfg
        self.spec = cfg["launcher"]
        self.proc = proc

    def env(self, archive: Path | None, rig: bool) -> dict[str, str]:
        """The environment every step runs with, over this process's own."""
        cfg = self.cfg
        out = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
        if cfg.raw.get("code"):
            out["PYTHONPATH"] = str(cfg.resolve(cfg["code"]))
        if cfg.raw.get("release"):
            release = cfg.resolve(cfg["release"])
            out[LIBRARY_ENV["card"]] = str(release / "card" / "programs")
            out[LIBRARY_ENV["firmware"]] = str(release / "firmware")
        if cfg.raw.get("registry"):
            registry = cfg.resolve(cfg["registry"])
            out[REGISTRY_ENV] = str(registry)
            shared = registry.parent
            out["SYNCSUMMONER_PROGRAM_CACHE"] = str(shared / "program-cache")
            out[LIBRARY_ENV["sdk"]] = str(shared / "upstream" / "videomancer-sdk")
            out[LIBRARY_ENV["community"]] = str(shared / "upstream" / "videomancer-community-programs")
        if not rig:
            out["NUMBA_CACHE_DIR"] = "/tmp/numba"
        if archive is not None and not rig:
            out["SYNCSUMMONER_TIMECODE_CACHE"] = str(archive / "clip" / ".timecode-cache")
        out.update({k: str(v) for k, v in self.spec.get("env", {}).items()})
        return {**os.environ, **out}

    def cwd(self) -> str | None:
        """Where steps run: the frozen code directory, when one is set."""
        return str(self.cfg.resolve(self.cfg["code"])) if self.cfg.raw.get("code") else None

    def argv(self, args: list[str], *, rig: bool) -> list[str]:
        """The command for one step."""
        command = [*self.spec.get("command", [sys.executable, "-P", "-m", "syncsummoner.cli"]), *args]
        if rig:
            return command
        return ["taskset", "-c", ",".join(map(str, self.cpus())), "nice", "-n", "10", *command]

    def cpus(self) -> list[int]:
        """The ``job_cpus`` CPUs a CPU step on this thread's pool slot may use, slots side by side."""
        mine = sorted(os.sched_getaffinity(0))
        n = min(int(self.cfg["job_cpus"]), len(mine))
        first = getattr(SLOT, "index", 0) * n
        return sorted(mine[(first + k) % len(mine)] for k in range(n))

    def rig_holders(self) -> list[str]:
        """Processes not of this runner holding one of the rig's devices open, as ``pid (command)``."""
        rig = [str(d) for d in self.cfg["rig_devices"]]
        mine = own_tree(self.proc, os.getpid())
        holders = []
        for fds in sorted(self.proc.glob("[0-9]*/fd")):
            pid = int(fds.parent.name)
            if pid in mine:
                continue
            try:
                held = {os.readlink(fd) for fd in fds.iterdir()}
            except OSError:
                continue
            if any(h == d or h.startswith(d.rstrip("/") + "/") for h in held for d in rig):
                holders.append(f"{pid} ({(cmdline(self.proc, pid) or '?')[:120]})")
        return holders


def cmdline(proc: Path, pid: int) -> str | None:
    """A live process's command line, None when there is no such process."""
    try:
        return (
            (proc / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        )
    except OSError:
        return None


def own_tree(proc: Path, root: int) -> set[int]:
    """``root`` and every process descended from it."""
    parent = {}
    for stat in proc.glob("[0-9]*/stat"):
        try:
            parent[int(stat.parent.name)] = int(stat.read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    tree, grew = {root}, True
    while grew:
        more = {pid for pid, up in parent.items() if up in tree} - tree
        tree |= more
        grew = bool(more)
    return tree


class Steps:
    """Runs each step as a process under a watchdog, its output appended to a log."""

    def __init__(self, launcher: Launcher):
        self.launcher = launcher
        self.live: dict[int, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self.stopping = threading.Event()

    def run(
        self,
        args: list[str],
        log: Path,
        timeout: float,
        *,
        rig: bool = False,
        archive: Path | None = None,
        stdout: Path | None = None,
    ) -> Result:
        """Run one step to its end or its timeout, killing it on the timeout."""
        if self.stopping.is_set():
            raise Abort("stopping")
        argv = self.launcher.argv(args, rig=rig)
        log.parent.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        with log.open("a", encoding="utf-8") as err, stdout.open("w") if stdout else log.open("a") as out:
            err.write(f"{now()} $ {' '.join(args)}\n")
            err.flush()
            proc = subprocess.Popen(  # pylint: disable=consider-using-with
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
                env=self.launcher.env(archive, rig),
                cwd=self.launcher.cwd(),
            )
            with self._lock:
                self.live[proc.pid] = proc
            try:
                rc = proc.wait(timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                self._kill(proc)
                rc, timed_out = proc.wait(), True
            except BaseException:
                self._kill(proc)
                raise
            finally:
                with self._lock:
                    self.live.pop(proc.pid, None)
            took = time.monotonic() - start
            err.write(f"{now()} {Result(rc, timed_out, took).describe()} in {took:.0f} s\n")
        return Result(rc, timed_out, took)

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def stop(self) -> None:
        """Kill every running step and start no more."""
        self.stopping.set()
        with self._lock:
            live = list(self.live.values())
        for proc in live:
            self._kill(proc)


class Pool:
    """CPU steps on a bounded number of threads, each started only with memory to spare.

    Lower priority numbers run first; a task waits for memory only while another task runs.
    """

    def __init__(self, jobs: int, mem_bytes: float, available: Callable[[], float]):
        self.mem_bytes, self.available = mem_bytes, available
        self.tasks: list[tuple[int, int, Callable[[], None]]] = []
        self.running = 0
        self.changed = threading.Condition()
        self._seq = 0
        self._closed = False
        self.executor = gb.ThreadPoolExecutor(max(1, jobs), label=lambda _, args, kw: f"slot {args[0]}")
        self.slots = [self.executor.submit(self._work, slot) for slot in range(max(1, jobs))]

    def submit(self, priority: int, task: Callable[[], None]) -> None:
        """Queue ``task``."""
        with self.changed:
            self._seq += 1
            heapq.heappush(self.tasks, (priority, self._seq, task))
            self.changed.notify_all()

    def busy(self) -> bool:
        """Some task is queued or running."""
        with self.changed:
            return bool(self.tasks) or self.running > 0

    def close(self, drop: bool = False) -> None:
        """Let the threads end once the queue is empty, or now if ``drop``."""
        with self.changed:
            if drop:
                self.tasks.clear()
            self._closed = True
            self.changed.notify_all()
        self.executor.shutdown()
        for slot in self.slots:
            slot.result()

    def _work(self, slot: int) -> None:
        SLOT.index = slot
        while True:
            with self.changed:
                while not self.tasks and not self._closed:
                    self.changed.wait()
                if not self.tasks:
                    return
                while self.running and self.available() < self.mem_bytes and self.tasks:
                    self.changed.wait(30)
                if not self.tasks:
                    continue
                priority, sequence, task = heapq.heappop(self.tasks)
                self.running += 1
            try:
                gb.progress(f"task {sequence} priority {priority}")
                task()
            finally:
                gb.progress("idle")
                with self.changed:
                    self.running -= 1
                    self.changed.notify_all()
