"""The campaign runner against a fake syncsummoner: resumable, single, bounded and never waiting."""

# pylint: disable=missing-function-docstring,missing-class-docstring

import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from syncsummoner.campaign import cli, config, runner, steps
from syncsummoner.campaign.plan import Plan, PlanIndex
from syncsummoner.campaign.runner import Campaign, Item, capture_order

FAKE = Path(__file__).with_name("fake_cli.py")
PROGRAMS = (("Alpha", "com.x.alpha"), ("beta/Two", "com.y.two"), ("Gone", "com.x.gone"))


def make(tmp_path, cues=None, archives=("colour", "bw"), programs=PROGRAMS, **given):
    """A campaign directory with its programs, archives and clips, the fake answering every step."""
    root = tmp_path / "camp"
    (root / "cover").mkdir(parents=True)
    (root / "programs.tsv").write_text("".join(f"{n}\t{i}\n" for n, i in programs))
    spec = tmp_path / "fake" / "cues.json"
    spec.parent.mkdir()
    spec.write_text(json.dumps(cues or {}))
    for kind in archives:
        clip = tmp_path / f"archive-{kind}" / "clip"
        clip.mkdir(parents=True)
        (clip / f"{kind}.mkv").write_bytes(b"clip")
    raw = {
        "programs": "programs.tsv",
        "covers": "cover",
        "archives": [{"dir": f"../archive-{k}", "clip": f"clip/{k}.mkv"} for k in archives],
        "exclude": ["Gone"],
        "floor_bytes": 0,
        "heartbeat_s": 3600,
        "launcher": {
            "kind": "local",
            "command": [sys.executable, str(FAKE)],
            "env": {"FAKE_SPEC": str(spec)},
        },
        **given,
    }
    (root / "campaign.json").write_text(json.dumps(raw))
    return root / "campaign.json"


def calls(tmp_path):
    """Every fake invocation so far."""
    path = tmp_path / "fake" / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run(path):
    """One run of the campaign at ``path``; its exit code and summary."""
    cfg = config.load_config(path)
    code = Campaign(cfg).run()
    return code, json.loads((cfg.root / "summary.json").read_text())


def named(found, word):
    """The invocations naming ``word``."""
    return [c for c in found if word in c]


def test_runs_every_program_to_done_then_a_second_run_does_nothing(tmp_path):
    path = make(tmp_path)
    code, summary = run(path)
    assert code == config.COMPLETE
    for kind in ("colour", "bw"):
        row = summary["archives"][f"archive-{kind}"]
        assert row == {"archived": 2, "failed": {}, "excluded": ["Gone"], "remaining": 0, "effects": "ok"}
        logs = tmp_path / f"archive-{kind}" / "logs"
        assert (logs / "done-Alpha").exists() and (logs / "done-beta_Two").exists()
        assert (logs / "plan-com.y.two.done").exists()
    first = calls(tmp_path)
    assert len(named(first, "cover")) == 2
    assert not [c for c in first if "Gone" in c or "com.x.gone" in c]
    assert len(named(first, "effects")) == 2
    status = json.loads((path.parent / "status.json").read_text())
    assert status["phase"] == "finished" and status["pid"] == os.getpid()
    assert run(path)[0] == config.COMPLETE
    assert calls(tmp_path) == first


def test_resumes_from_the_files_each_step_left(tmp_path):
    path = make(tmp_path, archives=("colour",))
    (path.parent / "cover" / "com.x.alpha.json").write_text('{"made": "before"}')
    assert run(path)[0] == config.COMPLETE
    assert [c[2] for c in named(calls(tmp_path), "cover")] == ["com.y.two"]
    archive = tmp_path / "archive-colour"
    (archive / "logs" / "done-Alpha").unlink()
    (archive / "profiles-each" / "Alpha.yaml").unlink()
    before = len(calls(tmp_path))
    assert run(path)[0] == config.COMPLETE
    again = calls(tmp_path)[before:]
    assert [c[1] for c in again] == ["refit", "effects"]


def test_faulted_takes_are_captured_again_whole_then_alone_until_they_hold(tmp_path):
    path = make(
        tmp_path,
        {"capture_faults": {"Alpha": 2, "beta/Two": 1}, "fault_chunk": {"Alpha": 1}},
        archives=("colour",),
    )
    assert run(path)[0] == config.COMPLETE
    takes = tmp_path / "archive-colour" / "takes"
    alpha, beta = Plan(takes / "sweep-Alpha.json", 30.0), Plan(takes / "sweep-beta_Two.json", 30.0)
    assert sorted(alpha.attempts(0)) == ["attempt-1"]
    assert sorted(alpha.attempts(1)) == ["attempt-1", "attempt-2", "attempt-3"]
    assert sorted(beta.attempts(0)) == sorted(beta.attempts(1)) == ["attempt-1", "attempt-2"]
    shelved = sorted(p.name for p in (tmp_path / "archive-colour").glob("failed-*/*"))
    assert shelved == ["Alpha-01-1", "Alpha-01-2", "beta_Two-00-1", "beta_Two-01-1"]
    sessions: dict = {}
    for c in named(calls(tmp_path), "capture"):
        sessions.setdefault(Path(c[5]).stem, []).append(c[6:8] if "--chunk" in c else [])
    assert sessions == {"sweep-Alpha": [[], ["--chunk", "1"], ["--chunk", "1"]], "sweep-beta_Two": [[], []]}


def test_a_program_out_of_attempts_fails_and_the_campaign_goes_on(tmp_path):
    path = make(tmp_path, {"capture_faults": {"Alpha": 99}}, attempts=2, streak=9)
    code, summary = run(path)
    assert code == config.FAILED
    for kind in ("colour", "bw"):
        row = summary["archives"][f"archive-{kind}"]
        assert row["archived"] == 1 and "faulted 2 times" in row["failed"]["Alpha"]
    sessions = [c for c in named(calls(tmp_path), "capture") if "sweep-Alpha.json" in c[5]]
    assert len(sessions) == 2 * 2 * 2
    faults = (tmp_path / "archive-bw" / "logs" / "faults.tsv").read_text().splitlines()
    assert len(faults) == 2 * 2 and all("\tAlpha\t" in f for f in faults)


def test_consecutive_failures_run_the_doctor_and_a_failing_doctor_stops_the_run(tmp_path):
    cues = {"capture_faults": {"Alpha": 99, "beta/Two": 99}, "doctor_rc": 1}
    path = make(tmp_path, cues, archives=("colour",), attempts=1, streak=2)
    code, summary = run(path)
    assert code == config.ABORTED
    assert summary["reason"].startswith("rig self-check failed (exit 1")
    doctor = named(calls(tmp_path), "doctor")
    assert doctor == [["device", "doctor", "--fix", "--format", "1080p30", "--source-host", "pi@videopi"]]
    assert json.loads((path.parent / "status.json").read_text())["phase"] == "aborted"


def test_failures_that_go_on_after_a_passing_doctor_stop_the_run(tmp_path):
    path = make(
        tmp_path,
        {"capture_faults": {"Alpha": 99, "beta/Two": 99}},
        archives=("colour",),
        attempts=1,
        streak=2,
    )
    code, summary = run(path)
    assert code == config.ABORTED
    assert "keeps failing after the rig self-check passed" in summary["reason"]


def test_one_program_failing_after_a_passing_doctor_does_not_stop_the_run(tmp_path):
    programs = (
        ("Alpha", "com.x.alpha"),
        ("beta/Two", "com.y.two"),
        ("Gamma", "com.x.gamma"),
        ("Gone", "com.x.gone"),
    )
    cues = {"capture_faults": {"Alpha": 1, "beta/Two": 1, "Gamma": 99}}
    path = make(tmp_path, cues, archives=("colour",), programs=programs, attempts=1, streak=2)
    code, summary = run(path)
    assert code == config.FAILED
    assert set(summary["archives"]["archive-colour"]["failed"]) == {"Gamma"}
    assert summary["archives"]["archive-colour"]["archived"] == 2
    assert named(calls(tmp_path), "doctor")


def test_a_passing_doctor_retries_the_programs_that_failed(tmp_path):
    cues = {"capture_faults": {"Alpha": 1, "beta/Two": 1}}
    path = make(tmp_path, cues, archives=("colour",), attempts=1, streak=2)
    assert run(path)[0] == config.COMPLETE
    assert len(named(calls(tmp_path), "doctor")) == 1


def test_a_hung_capture_is_killed_and_counted_as_a_failed_attempt(tmp_path):
    timeouts = {"capture_factor": 0, "capture_margin_s": 3}
    path = make(tmp_path, {"capture_hang": {"Alpha": 1}}, archives=("colour",), timeouts=timeouts)
    start = time.monotonic()
    assert run(path)[0] == config.COMPLETE
    assert time.monotonic() - start < 40
    log = (tmp_path / "archive-colour" / "logs" / "Alpha-capture-0-1-1.log").read_text()
    assert "timed out after" in log
    plan = Plan(tmp_path / "archive-colour" / "takes" / "sweep-Alpha.json", 30.0)
    assert "attempt-2" in plan.attempts(0)


def test_a_killed_plan_is_retried_once_with_fewer_workers_then_failed(tmp_path):
    cues = {"plan_fail_above": {"Alpha": 1}, "plan_fail": ["beta/Two"]}
    path = make(tmp_path, cues, archives=("colour",), plan_workers=2)
    code, summary = run(path)
    assert code == config.FAILED
    row = summary["archives"]["archive-colour"]
    assert row["archived"] == 1 and row["failed"]["beta/Two"].startswith("plan: exit -9")
    workers = {}
    for c in named(calls(tmp_path), "regions"):
        workers.setdefault(c[3], []).append(c[c.index("--workers") + 1])
    assert workers == {"Alpha": ["2", "1"], "beta/Two": ["2", "1", "2", "1"]}


def test_a_plan_that_writes_nothing_fails_as_such(tmp_path):
    path = make(tmp_path, {"plan_nothing": ["Alpha"]}, archives=("colour",))
    assert "no plan written" in run(path)[1]["archives"]["archive-colour"]["failed"]["Alpha"]


def test_a_failed_cover_fails_the_program_on_every_archive_once(tmp_path):
    code, summary = run(make(tmp_path, {"cover_fail": ["com.x.alpha"]}))
    assert code == config.FAILED
    assert all(row["failed"]["Alpha"].startswith("cover: exit 1") for row in summary["archives"].values())
    assert len([c for c in named(calls(tmp_path), "cover") if "com.x.alpha" in c]) == 2 * 2


def test_a_take_not_ok_with_its_hold_is_shelved_and_recaptured_on_the_retry_pass(tmp_path):
    path = make(tmp_path, {"verdict_fail": {"Alpha": 1}}, archives=("colour",))
    assert run(path)[0] == config.COMPLETE
    archive = tmp_path / "archive-colour"
    assert "verdict not ok" in (archive / "logs" / "faults.tsv").read_text()
    plan = Plan(archive / "takes" / "sweep-Alpha.json", 30.0)
    assert sorted(plan.attempts(0)) == ["attempt-1", "attempt-2"]


def test_a_disk_below_its_floor_stops_the_run_without_waiting(tmp_path):
    code, summary = run(make(tmp_path, floor_bytes=1e30))
    assert code == config.ABORTED and summary["reason"].startswith("disk: ")
    assert not named(calls(tmp_path), "capture")


def test_a_rig_held_by_another_container_stops_the_run(tmp_path):
    cfg = config.load_config(make(tmp_path))

    class Held(steps.Launcher):
        def rig_holders(self):
            return ["other-pipeline"]

    assert Campaign(cfg, Held(cfg)).run() == config.ABORTED
    said = json.loads((cfg.root / "summary.json").read_text())
    assert said["reason"] == "rig busy: held by container other-pipeline"


def test_failing_effects_fail_the_run(tmp_path):
    code, summary = run(make(tmp_path, {"effects_rc": 3}, archives=("colour",)))
    assert code == config.FAILED
    assert summary["archives"]["archive-colour"]["effects"].startswith("failed: exit 3")


def test_capture_runs_the_clip_the_pi_holds_first_and_changes_clip_once(tmp_path):
    path = make(tmp_path)
    (path.parent / "logs").mkdir()
    (path.parent / "logs" / "clip").write_text(str(tmp_path / "archive-bw") + "\n")
    assert run(path)[0] == config.COMPLETE
    order = [Path(c[5]).parent.parent.name for c in named(calls(tmp_path), "capture")]
    assert order == ["archive-bw"] * 2 + ["archive-colour"] * 2
    assert (path.parent / "logs" / "clip").read_text().strip() == str(tmp_path / "archive-colour")


def test_capture_order_puts_the_current_clip_first_and_keeps_the_rest_in_order():
    archives = [Path("/a"), Path("/b"), Path("/c")]
    items = [Item(n, n, a, a / "clip") for a in archives for n in ("x", "y")]
    assert [it.archive.name for it in capture_order(items, archives, Path("/c"))] == list("ccaabb")
    assert [it.archive.name for it in capture_order(items, archives, None)] == list("aabbcc")


def test_status_json_is_always_whole_while_it_is_rewritten(tmp_path):
    cfg = config.load_config(make(tmp_path))
    campaign = Campaign(cfg)
    campaign.write_status()
    status = cfg.root / "status.json"
    seen, stop = [], threading.Event()

    def read():
        while not stop.is_set():
            seen.append(json.loads(status.read_text())["pid"])

    reader = threading.Thread(target=read)
    reader.start()
    for k in range(300):
        campaign.doing(f"step {k}")
    stop.set()
    reader.join()
    assert seen and set(seen) == {os.getpid()}
    assert json.loads(status.read_text())["current"] == "step 299"
    assert [p.name for p in cfg.root.iterdir() if p.name.endswith(".tmp")] == []


def test_a_second_instance_exits_at_once_naming_the_holder(tmp_path, capsys):
    path = make(tmp_path)
    cfg = config.load_config(path)
    held = cli.take_lock(cfg)
    assert (cfg.root / "campaign.pid").read_text() == f"{os.getpid()}\n"
    assert cli.main(["run", str(path)]) == config.LOCKED
    assert f"campaign already running: pid {os.getpid()} holds" in capsys.readouterr().err
    assert cli.main(["status", str(path)]) == 0
    assert f"runner: running, pid {os.getpid()}" in capsys.readouterr().out
    held.close()
    assert cli.main(["status", str(path)]) == 1
    assert "runner: not running" in capsys.readouterr().out
    assert not calls(tmp_path)


def test_a_live_runner_named_in_a_foreign_pid_file_is_refused(tmp_path, capsys):
    other = subprocess.Popen(["sleep", "30"])  # pylint: disable=consider-using-with
    try:
        path = make(tmp_path, foreign_pid_files=["logs/pipeline.pid"])
        (path.parent / "logs").mkdir()
        (path.parent / "logs" / "pipeline.pid").write_text(f"{other.pid}\n999999999\n")
        assert cli.main(["run", str(path)]) == config.LOCKED
        assert f"pid {other.pid} from" in capsys.readouterr().err
    finally:
        other.kill()
        other.wait()


def test_run_through_the_command_reports_status_and_exits_zero(tmp_path, capsys):
    path = make(tmp_path, archives=("colour",))
    assert cli.main(["run", str(path)]) == config.COMPLETE
    assert cli.main(["status", str(path)]) == 1
    out = capsys.readouterr().out
    assert "phase: finished" in out and "archive-colour: 2 archived, 0 failed, 0 remaining, 1 excluded" in out


def test_the_dry_run_names_each_next_step_and_touches_nothing(tmp_path, capsys):
    path = make(tmp_path, {"capture_faults": {"beta/Two": 99}}, archives=("colour",), attempts=1, streak=9)
    run(path)
    archive = tmp_path / "archive-colour"
    (archive / "profiles-each" / "Alpha.yaml").unlink()
    (archive / "logs" / "done-Alpha").unlink()
    before = sorted((p, p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))
    assert cli.main(["run", str(path), "--dry-run"]) == config.COMPLETE
    out = capsys.readouterr().out
    assert "archive-colour\tAlpha\trefit" in out and "archive-colour\tbeta/Two\tcapture" in out
    assert "archive-colour: capture 1, excluded 1, refit 1" in out
    assert sorted((p, p.stat().st_mtime_ns) for p in tmp_path.rglob("*")) == before


def test_the_dry_run_names_the_steps_before_a_plan(tmp_path):
    path = make(tmp_path, archives=("colour",))
    (path.parent / "cover" / "com.x.alpha.json").write_text("{}")
    assert cli.dry_run(config.load_config(path), out=io.StringIO()) == {
        "archive-colour": {"plan": 1, "cover": 1, "excluded": 1}
    }


def test_a_bad_config_is_refused(tmp_path, capsys):
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps({"programs": "p.tsv"}))
    assert cli.main(["run", str(path)]) == config.BAD_CONFIG
    assert "missing covers, archives" in capsys.readouterr().err
    assert cli.main(["status", str(tmp_path / "absent.json")]) == config.BAD_CONFIG


def test_sigterm_stops_the_run_kills_its_step_and_leaves_it_resumable(tmp_path):
    path = make(tmp_path, {"capture_hang": {"Alpha": 1}}, archives=("colour",))
    env = {**os.environ, "PYTHONPATH": str(Path(config.__file__).parents[2])}
    proc = subprocess.Popen(  # pylint: disable=consider-using-with
        [sys.executable, "-m", "syncsummoner.campaign", "run", str(path)], env=env, stderr=subprocess.DEVNULL
    )
    status = path.parent / "status.json"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if status.exists() and json.loads(status.read_text())["current"].startswith("capture"):
            break
        time.sleep(0.2)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=30) == config.ABORTED
    said = json.loads((path.parent / "summary.json").read_text())
    assert said["reason"] == f"terminated by signal {int(signal.SIGTERM)}"
    assert run(path)[0] == config.COMPLETE


def test_the_docker_launcher_runs_rig_steps_with_the_devices_and_cpu_steps_bounded(tmp_path):
    path = make(tmp_path, release="rel", registry="reg/environments.json", ssh_agent="agent", code="code")
    raw = json.loads(path.read_text())
    raw["launcher"] = {"image": "img:tag", "env": {"EXTRA": 1}}
    path.write_text(json.dumps(raw))
    cfg = config.load_config(path)
    launch = steps.Launcher(cfg)
    base = path.parent
    archive = tmp_path / "archive-bw"
    rig = launch.argv(["probe", "x"], rig=True, archive=archive, name="n1")
    assert rig[:6] == ["docker", "run", "--rm", "-i", "--name", "n1"]
    assert rig[rig.index("--entrypoint") + 1 : rig.index("--entrypoint") + 3] == ["sh", "img:tag"]
    assert rig[-2:] == ["probe", "x"] and "--device" in rig and f"{base}/agent:/ss" in rig
    assert f"SYNCSUMMONER_CARD={base}/rel/card/programs" in rig
    assert f"SYNCSUMMONER_SDK={base}/reg/upstream/videomancer-sdk" in rig and "EXTRA=1" in rig
    assert not [a for a in rig if a.startswith("SYNCSUMMONER_TIMECODE_CACHE")]
    cpu = launch.argv(["probe", "y"], rig=False, archive=archive, name="n2")
    assert cpu[:3] == ["nice", "-n", "10"] and cpu[cpu.index("--cpus") + 1] == "8"
    assert "--device" not in cpu and f"SYNCSUMMONER_TIMECODE_CACHE={archive}/clip/.timecode-cache" in cpu
    assert "NUMBA_CACHE_DIR=/tmp/numba" in cpu and "NUMBA_CACHE_DIR=/tmp/numba" not in rig
    assert cpu[-5:] == ["-P", "-m", "syncsummoner.cli", "probe", "y"] and f"PYTHONPATH={base}/code" in cpu
    raw.pop("code")
    path.write_text(json.dumps(raw))
    with pytest.raises(config.ConfigError, match="frozen code"):
        steps.Launcher(config.load_config(path)).argv([], rig=False, archive=None, name="n")


def test_the_docker_launcher_names_containers_holding_the_rig(tmp_path, monkeypatch):
    raw_path = make(tmp_path)
    raw = json.loads(raw_path.read_text())
    raw["launcher"] = {}
    raw_path.write_text(json.dumps(raw))
    launch = steps.Launcher(config.load_config(raw_path))
    said = []

    def fake(argv, **_):
        said.append(argv)
        out = {"ps": "a1\nb2\n", "inspect": "/rigged|/dev/ttyACM0,/dev/snd,\n/cpu|\n", "rm": ""}[argv[1]]
        return subprocess.CompletedProcess(argv, 0, stdout=out)

    monkeypatch.setattr(steps.subprocess, "run", fake)
    assert launch.rig_holders() == ["rigged"]
    launch.kill("n9")
    assert said[-1] == ["docker", "rm", "-f", "n9"]
    monkeypatch.setattr(
        steps.subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 0, stdout="")
    )
    assert not launch.rig_holders()


def test_the_pool_starts_one_task_at_a_time_while_memory_is_short():
    for available, expect in ((lambda: 0.0, 1), (lambda: float("inf"), 3)):
        spans: list = []
        pool = steps.Pool(3, 1e9, available)
        for _ in range(6):
            pool.submit(
                1, lambda into=spans: into.append((time.monotonic(), time.sleep(0.05), time.monotonic()))
            )
        pool.close()
        edges = sorted([(s[0], 1) for s in spans] + [(s[2], -1) for s in spans])
        overlap = max(sum(e[1] for e in edges[: i + 1]) for i in range(len(edges)))
        assert len(spans) == 6 and overlap == expect


def test_mem_available_reads_the_kernel_figure():
    assert steps.mem_available() > 0


def test_the_plan_index_finds_new_plans_only_on_a_rescan(tmp_path):
    takes = tmp_path / "a" / "takes"
    takes.mkdir(parents=True)
    (takes / "sweep-bad.json").write_text("not json")
    index = PlanIndex(30.0)
    assert index.find(tmp_path / "a", "P") is None
    said = {"program": "P", "source": "s", "chunks": [{"frames": 60}], "regions": {"rig_s": 5.0}}
    (takes / "sweep-P.json").write_text(json.dumps(said))
    assert index.find(tmp_path / "a", "P") is None
    plan = index.find(tmp_path / "a", "P", rescan=True)
    assert plan.slug == "P" and plan.seconds([0]) == pytest.approx(5.0) and plan.next_step() == "capture"


def test_the_runner_imports_nothing_beyond_the_standard_library():
    probe = (
        "import sys, syncsummoner.campaign.cli; "
        "heavy = {'numpy', 'yaml', 'tqdm', 'pyvmancer', 'scipy'}; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & heavy))"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_the_syncsummoner_command_reaches_the_campaign(tmp_path, capsys):
    from syncsummoner import cli as top

    path = make(tmp_path)
    assert top.main(["probe", "campaign", "status", str(path)]) == 1
    assert "runner: not running" in capsys.readouterr().out


def test_the_summary_table_lists_each_failure_with_its_reason():
    summary = {
        "exit": 3,
        "reason": "disk: full",
        "archives": {"a": {"archived": 1, "failed": {"P": "capture: no"}, "remaining": 2, "excluded": ["X"]}},
    }
    lines = runner.table(summary).splitlines()
    assert lines[1].split() == ["a", "1", "1", "2", "1", "-"]
    assert lines[2:] == ["failed a P: capture: no", "exit 3: disk: full"]
