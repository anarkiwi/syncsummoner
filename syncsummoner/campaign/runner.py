"""The campaign runner: CPU steps in a bounded pool, rig steps one at a time, nothing waiting on a person."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from syncsummoner import naming
from syncsummoner.campaign.config import (
    ABORTED,
    COMPLETE,
    FAILED,
    Abort,
    Config,
    now,
    read_programs,
)
from syncsummoner.campaign.plan import Plan, PlanIndex, file_fault, shelve
from syncsummoner.campaign.steps import Launcher, Pool, Result, Steps
from syncsummoner.probe.store import atomic_write
from syncsummoner.program.observe import memory_limit


@dataclass
class Item:
    """One program on one archive."""

    name: str
    ident: str
    archive: Path
    clip: Path
    excluded: bool = False
    plan: Plan | None = None
    state: str = "pending"
    reason: str = ""

    @property
    def label(self) -> str:
        """How the logs name it."""
        return f"{self.archive.name} {self.name}"


def write_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` so a reader sees the old or the new file, never a part."""
    atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def capture_order(items: list[Item], archives: list[Path], current: Path | None) -> list[Item]:
    """Items grouped by archive, the archive whose clip the Pi holds first, then campaign order."""
    rank = {a: i for i, a in enumerate(archives)}
    if current in rank:
        rank[current] = -1
    return sorted(items, key=lambda it: rank[it.archive])


class Campaign:
    """One run of a campaign, from the files its steps left to every program archived or failed."""

    def __init__(self, cfg: Config, launcher: Launcher | None = None, *, available=memory_limit):
        self.cfg = cfg
        self.launcher = launcher or Launcher(cfg)
        self.steps = Steps(self.launcher)
        self.available = available
        self.archives = cfg.archives
        self.index = PlanIndex(cfg["fps"])
        self.logs = cfg.root / "logs"
        self.items = self._items()
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.phase, self.current, self.last_error = "starting", "", ""
        self.started = time.time()
        self.rig_done_s = 0.0
        self.archived = 0
        self.fresh: set[Path] = set()
        self.streak: list[Item] = []
        self.doctored = False
        self.cover_locks: dict[str, threading.Lock] = {}
        self.cover_failed: dict[str, str] = {}
        self.pool: Pool | None = None
        self.effects: dict[str, str] = {}

    def _items(self) -> list[Item]:
        exclude = set(self.cfg["exclude"])
        programs = read_programs(self.cfg)
        return [
            Item(name, ident, root, clip, excluded=name in exclude or ident in exclude)
            for root, clip in self.archives
            for name, ident in programs
        ]

    def timeout(self, key: str) -> float:
        """A configured step bound in seconds."""
        return float(self.cfg["timeouts"][key])

    def log(self, line: str) -> None:
        """One stamped line to the campaign log and stderr."""
        stamped = f"{now()} {line}"
        with self.lock:
            self.logs.mkdir(parents=True, exist_ok=True)
            with (self.logs / "campaign.log").open("a", encoding="utf-8") as handle:
                handle.write(stamped + "\n")
        print(stamped, file=sys.stderr, flush=True)

    def counts(self) -> dict[str, dict[str, Any]]:
        """Archived, failed and remaining programs per archive."""
        out: dict[str, dict[str, Any]] = {}
        for item in self.items:
            row = out.setdefault(
                item.archive.name, {"archived": 0, "failed": {}, "excluded": [], "remaining": 0}
            )
            if item.excluded:
                row["excluded"].append(item.name)
            elif item.state == "done":
                row["archived"] += 1
            elif item.state == "failed":
                row["failed"][item.name] = item.reason
            else:
                row["remaining"] += 1
        for name, said in self.effects.items():
            out.setdefault(name, {})["effects"] = said
        return out

    def progress(self) -> str:
        """Counts, rate and ETA as one line."""
        live = [it for it in self.items if not it.excluded]
        done = sum(it.state == "done" for it in live)
        failed = sum(it.state == "failed" for it in live)
        elapsed = time.time() - self.started
        left_s = sum(it.plan.seconds(list(range(len(it.plan.frames)))) for it in live if self._to_capture(it))
        rate = self.archived / elapsed * 3600 if elapsed > 0 else 0.0
        eta = left_s * elapsed / self.rig_done_s / 3600 if self.rig_done_s else float("nan")
        return (
            f"{done}/{len(live)} archived ({100 * done / max(len(live), 1):.0f}%), {failed} failed, "
            f"{rate:.1f} programs/h, {left_s / 3600:.1f} rig h planned left, "
            f"{elapsed / 3600:.2f} h elapsed, ETA {eta:.1f} h"
        )

    def _to_capture(self, item: Item) -> bool:
        return item.plan is not None and item.state in ("pending", "planned")

    def status(self) -> dict:
        """What status.json says."""
        with self.lock:
            return {
                "pid": os.getpid(),
                "updated": now(),
                "phase": self.phase,
                "current": self.current,
                "last_error": self.last_error,
                "progress": self.progress(),
                "archives": self.counts(),
            }

    def write_status(self) -> None:
        """Rewrite status.json atomically."""
        with self.lock:
            write_text(self.cfg.root / "status.json", json.dumps(self.status(), indent=1) + "\n")

    def doing(self, what: str) -> None:
        """Note the step under way."""
        with self.lock:
            self.current = what
        self.write_status()

    def fail(self, item: Item, reason: str) -> None:
        """Record ``item`` as failed for this pass, or as remaining when the runner is stopping."""
        if self.steps.stopping.is_set():
            item.state = "pending"
            return
        with self.wake:
            item.state, item.reason = "failed", reason
            self.last_error = f"{item.label}: {reason}"
            self.wake.notify_all()
        self.log(f"FAILED {item.label}: {reason}")
        self.write_status()

    def finish(self, item: Item) -> None:
        """Record ``item`` as archived."""
        with self.wake:
            item.state = "done"
            self.archived += 1
            self.fresh.add(item.archive)
            self.wake.notify_all()
        self.log(f"archived {item.label}; {self.progress()}")
        self.write_status()

    def cover(self, item: Item) -> bool:
        """Make the program's cover once for every archive, retrying once."""
        path = self.cfg.resolve(self.cfg["covers"]) / f"{item.ident}.json"
        with self.lock:
            guard = self.cover_locks.setdefault(item.ident, threading.Lock())
        with guard:
            if path.is_file() and path.stat().st_size:
                return True
            if item.ident in self.cover_failed:
                self.fail(item, self.cover_failed[item.ident])
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.tmp")
            for attempt in (1, 2):
                self.doing(f"cover {item.name} attempt {attempt}")
                result = self.steps.run(
                    ["program", "cover", item.ident, "--json"],
                    self.logs / f"cover-{item.ident}.log",
                    self.timeout("cover_s"),
                    stdout=tmp,
                )
                if result.ok and tmp.is_file() and tmp.stat().st_size:
                    os.replace(tmp, path)
                    self.log(f"cover {item.name}: made in {result.seconds:.0f} s")
                    return True
            self.cover_failed[item.ident] = (
                f"cover: {result.describe()}, see {self.logs}/cover-{item.ident}.log"
            )
            self.fail(item, self.cover_failed[item.ident])
            return False

    def plan(self, item: Item) -> bool:
        """Plan the program's region sweep into the archive, retrying once with fewer workers."""
        cover = self.cfg.resolve(self.cfg["covers"]) / f"{item.ident}.json"
        log = item.archive / "logs" / f"plan-{item.ident}.log"
        workers = int(self.cfg["plan_workers"])
        for attempt in (1, 2):
            self.doing(f"plan {item.label} with {workers} workers")
            args = ["probe", "sweep", "regions", item.name, "--cover", str(cover), "--source", str(item.clip)]
            args += ["--takes", str(item.archive / "takes"), "--seed", str(self.cfg["seed"])]
            args += ["--workers", str(workers), "--settings", str(self.cfg["plan_settings"])]
            result = self.steps.run(args, log, self.timeout("plan_s"), archive=item.archive)
            plan = self.index.find(item.archive, item.name, rescan=True) if result.ok else None
            if plan is not None:
                lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
                said = lines[-2] if len(lines) > 1 else ""
                (item.archive / "logs" / f"plan-{item.ident}.done").write_text(said + "\n", encoding="utf-8")
                self.log(f"planned {item.label} in {result.seconds:.0f} s, {len(plan.frames)} takes")
                with self.wake:
                    item.plan, item.state = plan, "planned"
                    self.wake.notify_all()
                return True
            why = result.describe() if not result.ok else "no plan written"
            self.log(f"plan {item.label} attempt {attempt}: {why}")
            workers = max(1, workers // 2)
        self.fail(item, f"plan: {why}, see {log}")
        return False

    def prepare(self, item: Item) -> None:
        """Cover and plan ``item`` as a pool task."""
        try:
            if self.cover(item):
                self.plan(item)
        except Exception as err:
            self.fail(item, f"prepare: {err!r}")

    def judge(self, item: Item) -> None:
        """Collect, hold, collect with the hold, commit, refit and mark done, each step skipped once done."""
        try:
            with open(item.archive / "logs" / ".judge.lock", "w", encoding="utf-8") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                reason = self._judge(item)
        except Exception as err:
            reason = f"judge: {err!r}"
        if reason:
            self.fail(item, reason)
        else:
            self.finish(item)

    def _judge(self, item: Item) -> str:
        plan = item.plan
        assert plan is not None
        out = item.archive / "logs" / f"{plan.slug}-judge.log"
        root = item.archive
        workers = str(self.cfg["judge_workers"])
        ks = range(len(plan.frames))
        collect = ["probe", "sweep", "collect", str(plan.path), "--workers", workers]

        def step(what: str, args: list[str], timeout: str) -> Result:
            self.doing(f"{what} {item.label}")
            result = self.steps.run(args, out, self.timeout(timeout), archive=root)
            self.log(f"{item.label}: {what}, {result.describe()}")
            return result

        for k in ks:
            if not Path(f"{plan.take(k)}.rows.parquet").is_file():
                result = step(f"collect take {k + 1}", [*collect, "--chunk", str(k)], "collect_s")
                if result.timed_out:
                    return f"collect take {k + 1}: {result.describe()}, see {out}"
        if not plan.hold.is_file():
            takes = [str(plan.take(k)) for k in ks]
            args = ["probe", "hold", *takes, "--source", plan.source, "--out", str(root / "holds")]
            result = step("hold", [*args, "--workers", workers], "hold_s")
            if not plan.hold.is_file():
                return f"hold: {result.describe()}, no record, see {out}"
        for k in ks:
            if not plan.settled_by_hold(k):
                result = step(
                    f"collect take {k + 1} with its hold",
                    [*collect, "--chunk", str(k), "--hold", str(plan.hold)],
                    "collect_s",
                )
                if not result.ok:
                    file_fault(
                        root, plan.program, k, f"verdict not ok with {plan.hold.name}: {result.describe()}"
                    )
                    shelve(plan, k, plan.last(k))
                    return f"take {k + 1} not ok with its hold ({result.describe()}), shelved for recapture"
        if not plan.committed.is_file():
            result = step(
                "commit",
                ["probe", "sweep", "commit", str(plan.path), "--archive", str(root / "archive")],
                "commit_s",
            )
            if not plan.committed.is_file():
                return f"commit: {result.describe()}, see {out}"
        if not plan.profile.is_file():
            args = ["probe", "refit", "--program", plan.program, "--archive", str(root / "archive")]
            args += ["--holds", str(root / "holds"), "--out", str(root / "profiles-each"), "--decode", "cpu"]
            result = step("refit", [*args, "--jobs", workers], "refit_s")
            if not plan.profile.is_file():
                return f"refit: {result.describe()}, no profile, see {out}"
        plan.done.touch()
        return ""

    def check_rig(self, plan: Plan, ks: list[int]) -> None:
        """Abort unless the disk keeps its floor after this session and no other process holds the rig."""
        need = plan.seconds(ks) * float(self.cfg["rate_bytes_s"])
        free = shutil.disk_usage(plan.root).free
        if free - need < float(self.cfg["floor_bytes"]):
            raise Abort(
                f"disk: {free / 1e9:.0f} GB free at {plan.root}, {plan.program} needs {need / 1e9:.0f} GB "
                f"and the floor is {float(self.cfg['floor_bytes']) / 1e9:.0f} GB"
            )
        holders = self.launcher.rig_holders()
        if holders:
            raise Abort(f"rig busy: {', '.join(self.cfg['rig_devices'])} held by pid {'; '.join(holders)}")

    def session(self, plan: Plan, ks: list[int], attempt: int) -> list[int]:
        """Capture ``ks`` at ``attempt``, every take as one session or each alone; the takes that faulted."""
        alone = len(ks) != len(plan.frames)
        faulted = []
        for group in [[k] for k in ks] if alone else [ks]:
            self.check_rig(plan, group)
            chunk = ["--chunk", str(group[0])] if alone else []
            args = ["--stall", str(self.cfg["stall"]), "probe", "sweep", "capture", str(plan.path), *chunk]
            args += ["--attempt", str(attempt), "--source-host", self.cfg["source_host"]]
            out = plan.root / "logs" / f"{plan.slug}-capture-{'-'.join(map(str, group))}-{attempt}.log"
            planned = plan.seconds(group)
            timeout = planned * self.timeout("capture_factor") + self.timeout("capture_margin_s")
            self.doing(
                f"capture {plan.root.name} {plan.program} takes {[k + 1 for k in group]} attempt {attempt}"
            )
            result = self.steps.run(args, out, timeout, rig=True, archive=plan.root)
            with self.lock:
                self.rig_done_s += planned
            for k in group:
                said = plan.attempts(k).get(naming.attempt_key(attempt))
                if result.timed_out:
                    fault = f"capture {result.describe()}"
                elif said is None:
                    fault = f"no record, {result.describe()}"
                else:
                    fault = said.get("fault")
                take = f"{plan.root.name} {plan.program} take {k + 1}/{len(plan.frames)}"
                if fault:
                    faulted.append(k)
                    self.log(f"{take} attempt {attempt}: {fault}")
                else:
                    self.log(f"{take} captured")
        return faulted

    def capture(self, item: Item) -> str:
        """Capture every take not yet captured, each faulted take again up to the attempt limit; why not."""
        plan = item.plan
        assert plan is not None
        ks = plan.uncaptured()
        if not ks:
            return ""
        for k in ks:
            if plan.take(k).exists():
                shelve(plan, k, plan.last(k))
        attempt = 1 + max(plan.last(k) for k in ks)
        for _ in range(int(self.cfg["attempts"])):
            faulted = self.session(plan, ks, attempt)
            for k in faulted:
                shelve(plan, k, attempt)
            if not faulted:
                return ""
            ks, attempt = faulted, attempt + 1
        last = attempt - 1
        for k in ks:
            file_fault(item.archive, plan.program, k, plan.fault(k, last, "?"))
        said = plan.fault(ks[0], last, "no record")
        return f"capture: take {ks[0] + 1} faulted {self.cfg['attempts']} times, last: {said[:200]}"

    def rig_outcome(self, item: Item, reason: str) -> None:
        """Count a capture's outcome toward the consecutive-failure policy; abort when it is spent.

        A full streak runs the rig self-check; a second full streak with no capture between stops the run.
        """
        if not reason:
            self.streak, self.doctored = [], False
            return
        self.fail(item, reason)
        self.streak.append(item)
        if len(self.streak) < int(self.cfg["streak"]):
            return
        if self.doctored:
            raise Abort(
                f"capture keeps failing after the rig self-check passed: {len(self.streak)} programs "
                f"in a row, last {item.label}: {reason}"
            )
        self.log(f"{len(self.streak)} programs in a row failed capture; running the rig self-check")
        self.doing("rig self-check")
        args = [
            "device",
            "doctor",
            "--fix",
            "--format",
            self.cfg["format"],
            "--source-host",
            self.cfg["source_host"],
        ]
        result = self.steps.run(args, self.logs / "doctor.log", self.timeout("doctor_s"), rig=True)
        if not result.ok:
            raise Abort(
                f"rig self-check failed ({result.describe()}, see {self.logs}/doctor.log) after "
                f"{len(self.streak)} programs in a row failed capture, last {item.label}: {reason}"
            )
        self.log("rig self-check passed; retrying the programs that failed")
        with self.wake:
            for again in self.streak:
                again.state, again.reason = "planned", ""
        self.streak, self.doctored = [], True

    def current_clip(self) -> Path | None:
        """The archive whose clip the Pi last played, as the campaign recorded it."""
        try:
            return Path((self.logs / "clip").read_text(encoding="utf-8").strip())
        except OSError:
            return None

    def next_ready(self, todo: list[Item]) -> Item | None:
        """The next planned item on the Pi's clip, else on the next clip once its own work is all ready."""
        current = self.current_clip()
        ordered = capture_order(todo, [a for a, _ in self.archives], current)
        live = [it for it in ordered if it.state in ("pending", "planned")]
        if not live:
            return None
        first = live[0].archive
        for item in live:
            if item.state == "planned":
                if item.archive != first and current == first and self.pool and self.pool.busy():
                    return None
                return item
        return None

    def run_pass(self, todo: list[Item]) -> None:
        """Take ``todo`` as far as it goes: CPU steps in the pool, capture serially here."""
        pool = Pool(int(self.cfg["cpu_jobs"]), float(self.cfg["cpu_mem_bytes"]), self.available)
        self.pool = pool
        self.cover_failed.clear()
        archives = [a for a, _ in self.archives]
        try:
            for item in capture_order(todo, archives, self.current_clip()):
                item.state, item.reason = "pending", ""
                item.plan = self.index.find(item.archive, item.name)
                if item.plan is None:
                    pool.submit(1, lambda it=item: self.prepare(it))
                elif item.plan.done.exists():
                    item.state = "done"
                elif not item.plan.uncaptured():
                    item.state = "judging"
                    pool.submit(0, lambda it=item: self.judge(it))
                else:
                    item.state = "planned"
            while True:
                with self.wake:
                    item = self.next_ready(todo)
                    if item is None:
                        if not any(it.state in ("pending", "planned") for it in todo):
                            break
                        self.wake.wait(5)
                        continue
                    item.state = "capturing"
                self.write_status()
                reason = self.capture(item)
                (self.logs / "clip").write_text(f"{item.archive}\n", encoding="utf-8")
                self.rig_outcome(item, reason)
                if not reason:
                    with self.wake:
                        item.state = "judging"
                    pool.submit(0, lambda it=item: self.judge(it))
            pool.close()
        except BaseException:
            self.steps.stop()
            pool.close(drop=True)
            raise

    def run_effects(self) -> None:
        """Measure the effects of each archive that archived a program since they were last measured."""
        for root, _ in self.archives:
            done = sorted(
                it.plan.slug for it in self.items if it.archive == root and it.state == "done" and it.plan
            )
            if not done:
                continue
            digest = hashlib.sha256("\n".join(done).encode()).hexdigest()
            marker = root / "logs" / "effects.done"
            if (
                root not in self.fresh
                and marker.is_file()
                and marker.read_text(encoding="utf-8").strip() == digest
            ):
                self.effects[root.name] = "ok"
                continue
            self.doing(f"effects {root.name}")
            args = [
                "probe",
                "effects",
                "--archive",
                str(root / "archive"),
                "--profiles",
                str(root / "profiles-each"),
            ]
            args += ["--jobs", str(self.cfg["effects_jobs"])]
            result = self.steps.run(
                args, root / "logs" / "effects.log", self.timeout("effects_s"), archive=root
            )
            self.log(f"effects {root.name}: {result.describe()}")
            if result.ok:
                marker.write_text(digest + "\n", encoding="utf-8")
                self.effects[root.name] = "ok"
            else:
                self.effects[root.name] = f"failed: {result.describe()}, see {root}/logs/effects.log"

    def heartbeat(self, stop: threading.Event) -> None:
        """Log progress and rewrite the status every ``heartbeat_s`` until ``stop``."""
        while not stop.wait(float(self.cfg["heartbeat_s"])):
            self.log(f"progress: {self.progress()}; now {self.current}")
            self.write_status()

    def run(self) -> int:
        """Run every pass, the retry pass and the effects; the exit code."""
        live = [it for it in self.items if not it.excluded]
        self.log(f"campaign {self.cfg.path} pid {os.getpid()}: {len(live)} programs x archives")
        stop = threading.Event()
        beat = threading.Thread(target=self.heartbeat, args=(stop,), daemon=True)
        beat.start()
        reason = ""
        try:
            self.phase = "archiving"
            self.run_pass(live)
            failed = [it for it in live if it.state == "failed"]
            if failed:
                self.phase = "retrying"
                self.log(f"retry pass over {len(failed)} failed programs")
                self.run_pass(failed)
            self.phase = "effects"
            self.run_effects()
        except Abort as err:
            reason = str(err)
        except Exception as err:
            reason = f"runner error: {err!r}"
            self.log(traceback.format_exc())
        finally:
            stop.set()
        return self.conclude(reason)

    def conclude(self, reason: str) -> int:
        """Write the summary, log its table and return the exit code."""
        counts = self.counts()
        failed = any(row["failed"] or row["remaining"] for row in counts.values())
        failed = failed or any(v != "ok" for v in self.effects.values())
        code = ABORTED if reason else FAILED if failed else COMPLETE
        with self.lock:
            self.phase = "aborted" if reason else "finished"
            self.current, self.last_error = "", reason or self.last_error
        summary = {"finished": now(), "exit": code, "reason": reason, "archives": counts}
        write_text(self.cfg.root / "summary.json", json.dumps(summary, indent=1) + "\n")
        self.write_status()
        for line in table(summary).splitlines():
            self.log(line)
        if reason:
            self.log(f"ABORTED: {reason}")
        return code


def table(summary: dict) -> str:
    """The summary as a human table: counts per archive, then each failure with its reason."""
    lines = [f"{'archive':<28}{'archived':>9}{'failed':>8}{'remaining':>10}{'excluded':>9}  effects"]
    for name, row in summary["archives"].items():
        lines.append(
            f"{name:<28}{row.get('archived', 0):>9}{len(row.get('failed', {})):>8}"
            f"{row.get('remaining', 0):>10}{len(row.get('excluded', [])):>9}  {row.get('effects', '-')}"
        )
    for name, row in summary["archives"].items():
        for program, why in row.get("failed", {}).items():
            lines.append(f"failed {name} {program}: {why}")
    lines.append(f"exit {summary['exit']}" + (f": {summary['reason']}" if summary.get("reason") else ""))
    return "\n".join(lines)
