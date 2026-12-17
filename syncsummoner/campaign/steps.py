"""Each step as its own process, under a watchdog, and the bounded pool CPU steps share."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from syncsummoner.campaign.config import Abort, Config, ConfigError, now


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
    """Turns a ``syncsummoner`` argument list into a command, locally or in a container."""

    prefix = "ss-campaign"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.spec = cfg["launcher"]

    def env(self, archive: Path | None, rig: bool) -> dict[str, str]:
        """The environment every step runs with."""
        cfg = self.cfg
        out = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
        if cfg.raw.get("release"):
            release = cfg.resolve(cfg["release"])
            out["SYNCSUMMONER_CARD"] = str(release / "card" / "programs")
            out["SYNCSUMMONER_FIRMWARE"] = str(release / "firmware")
        if cfg.raw.get("registry"):
            registry = cfg.resolve(cfg["registry"])
            out["SYNCSUMMONER_ENVIRONMENTS"] = str(registry)
            shared = registry.parent
            out["SYNCSUMMONER_PROGRAM_CACHE"] = str(shared / "program-cache")
            out["SYNCSUMMONER_SDK"] = str(shared / "upstream" / "videomancer-sdk")
            out["SYNCSUMMONER_COMMUNITY"] = str(shared / "upstream" / "videomancer-community-programs")
        if not rig:
            out["NUMBA_CACHE_DIR"] = "/tmp/numba"
        if archive is not None and not rig:
            out["SYNCSUMMONER_TIMECODE_CACHE"] = str(archive / "clip" / ".timecode-cache")
        out.update({k: str(v) for k, v in self.spec.get("env", {}).items()})
        return out

    def argv(self, args: list[str], *, rig: bool, archive: Path | None, name: str) -> list[str]:
        """The command for one step."""
        env = self.env(archive, rig)
        if self.spec["kind"] == "local":
            return [*self.spec.get("command", [sys.executable, "-m", "syncsummoner.cli"]), *args]
        return self._docker(args, env, rig=rig, name=name)

    def popen_env(self) -> dict[str, str] | None:
        """The environment the launched process itself gets."""
        if self.spec["kind"] != "local":
            return None
        return {**os.environ, **self.env(None, False)}

    def _docker(self, args: list[str], env: dict[str, str], *, rig: bool, name: str) -> list[str]:
        code = self.cfg.raw.get("code")
        if not code:
            raise ConfigError("code: the frozen code directory is not set")
        code = str(self.cfg.resolve(code))
        user = self.spec.get("user") or f"{os.getuid()}:{os.getgid()}"
        cmd = ["docker", "run", "--rm", "-i", "--name", name, "--user", user, "-e", "HOME=/tmp"]
        for key, value in {**env, "PYTHONPATH": code}.items():
            cmd += ["-e", f"{key}={value}"]
        for mount in self.spec["mounts"]:
            cmd += ["-v", f"{mount}:{mount}"]
        image = self.spec["image"]
        if not rig:
            cmd[2:2] = ["--cpus", str(self.cfg["job_cpus"])]
            cmd += ["-w", code, "--entrypoint", "/venv/bin/python", image, "-P", "-m", "syncsummoner.cli"]
            return ["nice", "-n", "10", *cmd, *args]
        agent = str(self.cfg.resolve(self.cfg["ssh_agent"]))
        cmd += [
            "-e",
            "SSH_AUTH_SOCK=/ss/agent.sock",
            "-v",
            f"{agent}:/ss",
            "-v",
            f"{agent}/passwd:/etc/passwd:ro",
        ]
        cmd += ["-w", code, "--network", "host"]
        for device in self.spec["devices"]:
            cmd += ["--device", device]
        for group in self.spec["groups"]:
            cmd += ["--group-add", group]
        script = (
            "mkdir -p /tmp/.ssh && cp /ss/config /tmp/.ssh/config 2>/dev/null; "
            'exec /venv/bin/python -P -m syncsummoner.cli "$@"'
        )
        return [*cmd, "--entrypoint", "sh", image, "-c", script, "rig", *args]

    def kill(self, name: str) -> None:
        """Remove a step's container, if it runs in one."""
        if self.spec["kind"] == "docker":
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False, timeout=120)

    def rig_holders(self) -> list[str]:
        """Running containers that hold one of the rig's devices."""
        if self.spec["kind"] != "docker":
            return []
        ids = subprocess.run(
            ["docker", "ps", "-q"], capture_output=True, text=True, check=False, timeout=120
        ).stdout.split()
        if not ids:
            return []
        shown = subprocess.run(
            [
                "docker",
                "inspect",
                "-f",
                "{{.Name}}|{{range .HostConfig.Devices}}{{.PathOnHost}},{{end}}",
                *ids,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        ).stdout
        rig = set(self.spec["devices"])
        holders = []
        for line in shown.splitlines():
            container, _, devices = line.partition("|")
            if rig & set(filter(None, devices.split(","))):
                holders.append(container.lstrip("/"))
        return holders


class Steps:
    """Runs each step as a process under a watchdog, its output appended to a log."""

    def __init__(self, launcher: Launcher):
        self.launcher = launcher
        self.live: dict[str, subprocess.Popen] = {}
        self._count = 0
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
        with self._lock:
            self._count += 1
            name = f"{Launcher.prefix}-{os.getpid()}-{self._count}"
        argv = self.launcher.argv(args, rig=rig, archive=archive, name=name)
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
                env=self.launcher.popen_env(),
            )
            with self._lock:
                self.live[name] = proc
            try:
                rc = proc.wait(timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                self._kill(name, proc)
                rc, timed_out = proc.wait(), True
            except BaseException:
                self._kill(name, proc)
                raise
            finally:
                with self._lock:
                    self.live.pop(name, None)
            took = time.monotonic() - start
            err.write(f"{now()} {Result(rc, timed_out, took).describe()} in {took:.0f} s\n")
        return Result(rc, timed_out, took)

    def _kill(self, name: str, proc: subprocess.Popen) -> None:
        try:
            self.launcher.kill(name)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def stop(self) -> None:
        """Kill every running step and start no more."""
        self.stopping.set()
        with self._lock:
            live = list(self.live.items())
        for name, proc in live:
            self._kill(name, proc)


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
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(max(jobs, 1))]
        for thread in self.threads:
            thread.start()

    def submit(self, priority: int, task: Callable[[], None]) -> None:
        """Queue ``task``."""
        with self.changed:
            self._seq += 1
            self.tasks.append((priority, self._seq, task))
            self.tasks.sort(key=lambda t: t[:2])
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
        for thread in self.threads:
            thread.join()

    def _work(self) -> None:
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
                task = self.tasks.pop(0)[2]
                self.running += 1
            try:
                task()
            finally:
                with self.changed:
                    self.running -= 1
                    self.changed.notify_all()


def mem_available() -> float:
    """Bytes the kernel reports available, or infinity where it cannot be read."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) * 1024
    except OSError:
        pass
    return float("inf")
