# Archive campaigns

One command takes every program in a list to an archived, fitted profile on every archive,
and ends with a summary and an exit code. It never waits for a person: anything it cannot
recover from ends the run with a one-line reason, and running it again resumes from the files
each step left.

```sh
$CODE/tools/campaign.sh run campaign.json       # start the runner detached in the image
$CODE/tools/campaign.sh status campaign.json    # status.json, and whether it runs
$CODE/tools/campaign.sh dry-run campaign.json   # each program's next step; touches nothing
$CODE/tools/campaign.sh logs campaign.json      # follow the runner's log
$CODE/tools/campaign.sh stop campaign.json      # SIGTERM: running steps are killed, the run ends resumable
```

`$CODE` is a frozen checkout of this repository (`git archive` of a merged commit), named by
`code` in the campaign file. `campaign.sh` runs the runner in the project's image
(`launcher.image`) as rig commands run: as `launcher.user`, with `PYTHONPATH` and the working
directory at `code`, the rig's devices and groups, the Pi's ssh agent from `ssh_agent`, host
networking and the host's process table, and `/scratch` mounted (`MOUNTS`, `RIG_DEVICES`,
`RIG_GROUPS` and `IMAGE` override these). The container is named `ss-campaign-<campaign
directory>`. Inside it the same commands are `python -m syncsummoner.campaign run|status` or
`syncsummoner probe campaign run|status`.

## What it does

For each program x archive, each step skipped once its file exists:

| step | command | leaves |
|---|---|---|
| cover (once per program) | `program cover ID --json` | `<covers>/ID.json` |
| plan | `probe sweep regions` | `<archive>/takes/sweep-<slug>.json`, `logs/plan-ID.done` |
| capture (rig) | `probe sweep capture --attempt N` | each take and its `.meta.json` |
| collect, hold, collect with the hold | `probe sweep collect`, `probe hold` | `.rows.parquet`, `holds/`, `.evidence.json` |
| commit, refit | `probe sweep commit`, `probe refit` | `archive/<slug>.json`, `profiles-each/<slug>.yaml` |
| done | | `logs/done-<slug>` |

Then one retry pass over the programs that failed, `probe effects` for each archive that
archived anything since its effects were last measured, and the summary.

Every step is its own `syncsummoner` process in the runner's container, in its own process
group, under a watchdog: a capture gets its planned rig time x `capture_factor` +
`capture_margin_s`, every other step a fixed bound in `timeouts`. A step that overruns has its
process group killed and counts as a failed attempt.

Capture is strictly serial, ordered so the archive whose clip the Pi last played
(`logs/clip`) goes first and the clip changes once. Covers, plans and judging run in a pool of
`cpu_jobs` threads; a CPU step starts only with `cpu_mem_bytes` available, unless it would be
the only one running. Each CPU step runs under `nice` pinned to `job_cpus` CPUs of its own
(`taskset`), the pool's slots side by side.

## Failure policy

| failure | what happens |
|---|---|
| a take faults | it is shelved to `failed-<date>/` and captured again, alone if the others held, up to `attempts` sessions |
| a program runs out of attempts | recorded as failed in `faults.tsv` and the summary; the campaign goes on |
| `streak` programs in a row fail capture | `device doctor --fix`; if it passes, those programs are captured again |
| the doctor fails, or another `streak` programs in a row fail with no capture between | the run ends, exit 3 |
| a plan step fails or is killed | retried once with half the workers, then the program is failed |
| a cover fails | retried once, then the program is failed on every archive |
| a take is not ok with its hold | shelved and recorded; the retry pass captures it again |
| the disk would fall below `floor_bytes` after a session | the run ends, exit 3 |
| a process not of this run holds one of `rig_devices` open (seen in the host's process table for processes of the runner's user, as rig commands run) | the run ends, exit 3 |
| SIGTERM or SIGHUP | running steps are killed, the run ends, exit 3 |

Exit codes: 0 every program not excluded is archived and every archive's effects measured;
1 the run finished with failures (listed); 2 the campaign file is unusable; 3 the run ended
early (reason in `summary.json`); 4 another runner holds the lock or a live pid is named in
`foreign_pid_files`.

## Files

In the campaign directory (`dir`, default the directory of `campaign.json`):

- `lock`: an exclusive `flock`, held for the runner's life; `campaign.pid` holds its pid.
- `status.json`: phase, current step, last error, progress, and archived / failed / remaining
  per archive; rewritten atomically on every change and every `heartbeat_s`.
- `summary.json`: written at the end, with every failure and its reason; the same table is
  the last lines of `logs/campaign.log`.
- `logs/campaign.log`: one line per step with counts, rate and ETA.

Step output goes where the archive's own steps put it: `<archive>/logs/plan-ID.log`,
`<slug>-capture-<takes>-<attempt>.log`, `<slug>-judge.log`, `effects.log`.

## The campaign file

Paths are relative to the file. Only `programs`, `covers` and `archives` are required.

```json
{
  "release": "../releases/1.0.2-p1.0.15-c1.2.0",
  "registry": "/path/to/captures/environments.json",
  "programs": "programs.tsv",
  "exclude": ["lzx/Roll Shutter"],
  "covers": "cover",
  "archives": [
    {"dir": "../archive-e2-colour", "clip": "clip/synthetic-4-colour.mkv"},
    {"dir": "../archive-e2-bw", "clip": "clip/synthetic-4-bw.mkv"}
  ],
  "source_host": "pi@videopi",
  "code": "code-<sha>",
  "ssh_agent": "../releases/1.0.2/.ssh-agent",
  "launcher": {"image": "syncsummoner:upgrade", "user": "3001:3001"},
  "foreign_pid_files": ["logs/pipeline.pid"]
}
```

| key | default | meaning |
|---|---|---|
| `programs` | | `name<TAB>id` per line |
| `exclude` | `[]` | program names or ids left out, never counted as failed |
| `covers` | | directory of `ID.json` covers, shared by every archive |
| `archives` | | each `dir` and its `clip` (relative to `dir`) |
| `release` | | sets `SYNCSUMMONER_CARD` and `SYNCSUMMONER_FIRMWARE` |
| `registry` | | sets `SYNCSUMMONER_ENVIRONMENTS`; its directory holds `program-cache` and `upstream/` |
| `code` | | the frozen code the runner and every step run (`PYTHONPATH`, working directory) |
| `ssh_agent` | | directory with `agent.sock`, `config` and `passwd` for the Pi, mounted by `campaign.sh` |
| `source_host`, `format`, `stall` | `pi@videopi`, `1080p30`, `40` | as `probe sweep capture` and `device doctor` take them |
| `attempts`, `streak` | `3`, `3` | capture sessions per take; failed programs in a row before the doctor |
| `floor_bytes`, `rate_bytes_s` | `500e9`, `44.9e6` | free space kept after a session's planned bytes |
| `cpu_jobs`, `cpu_mem_bytes`, `job_cpus` | `2`, `8e9`, `8` | CPU steps at once, memory each needs to start, CPUs each is pinned to |
| `plan_workers`, `plan_settings`, `seed` | `2`, `64`, `1014583970` | `probe sweep regions` arguments |
| `judge_workers`, `effects_jobs` | `8`, `2` | collect, hold and refit workers; `probe effects --jobs` |
| `timeouts` | see `DEFAULTS` in `syncsummoner/campaign/config.py` | step bounds in seconds |
| `rig_devices` | `/dev/video0`, `/dev/ttyACM0`, `/dev/snd` | devices a capture needs; another process holding one stops the run |
| `launcher` | | `image` (default `syncsummoner:upgrade`) and `user` (default the caller's) for `campaign.sh`; `env` added to every step's environment; `command` in place of this Python's `-P -m syncsummoner.cli` |
| `foreign_pid_files` | `[]` | pid files of other runners; a live one stops the run before it starts |
| `heartbeat_s` | `300` | progress line and status rewrite while a step runs |

## Taking over from another runner

Stop the other runner, let its rig container end (`docker ps`), then start the campaign.
A campaign file written for the earlier runner works as it is: `launcher.kind`, `mounts`,
`devices` and `groups` are no longer read.
The campaign resumes from the files, shelving any take the other runner left faulted.
