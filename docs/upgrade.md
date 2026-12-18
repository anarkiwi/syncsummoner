# Upgrading firmware and programs

The steps to move the rig to a new firmware, official program library and community
library while keeping every archive that still holds. Run them in order. Each step either
passes or stops with the command that fixes it. `ss` is the `docker run` alias from
[workflow.md](workflow.md#the-image).

## Why most archives survive an upgrade

An archive is keyed on **content × environment class** ([workflow.md](workflow.md#archive-keys)):

- **content**: the digest of the bitstreams the device loads at the session format, plus the
  parts of the declaration that reach the picture (core, processing delay, timings, each
  control's id, mode and range). Names, versions, categories, descriptions and presets are not
  part of it, so a library release that only retags programs changes nothing.
- **environment class**: a group of (firmware, format, settings digest) environments
  certified to give the same pictures (`probe.environment`, `environments.json`).

The bitstream is not the only thing in the video path. The firmware programs the HDMI
receiver and transmitter, turns control values into the words the program reads, generates
modulation, picks the bitstream, and writes the timing registers. So a new firmware joins the
old class only when `probe certify` shows it gives the same pictures. After that, only programs
whose content changed, and new ones, are archived.

## Variables

```sh
export SYNCSUMMONER_ENVIRONMENTS=captures/environments.json   # the registry; keep it with the archives
ARCHIVES="captures/archive-bw captures/archive-colour"         # archive roots (certify takes these)
CLASS=E1                                                       # the class those archives are keyed in
OLD=captures/releases/<current>                                # the release the rig runs now
NEW=captures/releases/<target>                                 # where step 1 puts the new one
FORMAT=1080p30
```

`captures/releases/<label>/` holds one release: `card/programs/` (the exact card mirror),
`firmware/*.uf2`, `downloads/`, `release.json`, and `sources.txt` (the `--sources` value for
that release). The paths in `sources.txt` are written relative to the `--into` given, so run
every step from the repository root.

If `$OLD` does not exist yet, fetch the release the rig runs now into it. For example, for
the rc.9 rig:

```sh
ss upgrade fetch --firmware 1.0.2-rc.9 --programs 1.0.12 --community 1.1.1 --prereleases --into $OLD
```

Check that `$OLD/card/programs` matches the offline card copy (`ss program diff` of the two
reports every program identical) before any step relies on it.

## 0. Once: key the existing archives on content

Do this only if some archives still carry `key_kind: name_firmware`, i.e. they were recorded
before content keys existed. It is safe to re-run: records already rekeyed show `already`.

```sh
(cd captures && tar -czf archive-sidecars-$(date +%Y%m%d).tgz archive-*/archive/*.json)
REKEY="--archive captures/archive-bw/archive --archive captures/archive-colour/archive \
  --sources $(cat $OLD/sources.txt) --format $FORMAT --settings captures/firmware/settings-<firmware>.json"
ss probe rekey $REKEY --dry-run     # every row resolved
ss probe rekey $REKEY
```

It only rewrites key fields; frames are not touched. Exit 1 means a program would not
resolve. Fix the sources; do not hand-edit the record.

## 1. Fetch the new release (offline)

```sh
ss upgrade fetch --firmware latest --programs latest --community latest --into $NEW
```

Picks stable releases only (add `--prereleases` to include release candidates). Checks every
download's sha256 against the published `.sha256`, or GitHub's own asset digest when there is
none (`sha256_source` in `release.json`), and refuses an asset with neither. Builds the card
mirror and its manifest, and writes `release.json` and `sources.txt`. A re-run reuses verified
downloads. Read the release notes of each tag in `release.json` for anything about the
HDMI path, control curves, modulation or timing. Certification tests those, but a note
there tells you which canary to watch.

## 2. See what changed (offline, seconds)

```sh
ss program diff "$(cat $OLD/sources.txt)" "$(cat $NEW/sources.txt)" --format $FORMAT
ss upgrade plan --archive captures/archive-bw/archive --archive captures/archive-colour/archive \
  --sources "$(cat $NEW/sources.txt)" --class $CLASS --format $FORMAT
```

`program diff` labels each program identical, bitstream changed, declaration changed, new, gone
or unresolved. `upgrade plan` gives the work left if certification passes: the programs to
archive, and those that cannot run at `$FORMAT` (not archivable). Stop at any `unresolved`.

## 3. Flash and install (rig)

```sh
vmancer firmware upgrade <version> --yes               # the firmware version in $NEW/release.json
ss upgrade install $NEW --old-card $OLD/card/programs  # dry run: uploads, unchanged, prunes
ss upgrade install $NEW --old-card $OLD/card/programs --prune --yes
# power cycle the device: the program index is built at boot
ss upgrade verify $NEW                                 # firmware, program list, file sizes
```

The dry run is offline: JSON listing each upload and why, plus what `--prune` would remove.
With `--yes` it also uploads any file whose size on the card disagrees, prunes from the card's
own listing (only `.vmprog` files and the author directories they leave empty), and sends the
manifest last. It never skips a file because its size matches the new one. A dropped link is
reopened and a write the device refuses is sent again, each a few times; past that it stops with
"re-run to resume". Re-running is safe.

`upgrade verify` is read-only. It checks the firmware version string exactly, the device's
program list against the mirror manifest, and every file's size on the card (sizes only: the
device's own hash is unreliable). It exits 1 with JSON naming what is missing, unexpected or
the wrong size. Rerun `install` for those files.

From here the tools read the new release:

```sh
export SYNCSUMMONER_CARD=$NEW/card/programs SYNCSUMMONER_FIRMWARE=$NEW/firmware
```

## 4. Bring-up (rig, minutes)

```sh
ss device doctor --loop --format $FORMAT
ss lockcheck source.mkv --seconds 30 --source-host pi@videopi
```

Both must pass before certifying ([rig.md](rig.md#bring-up-checks)). Check that Vid Route Mode
and HDMI Output Mode came through the flash: they are part of the settings digest, so a
changed setting is a new environment.

## 5. Certify (rig, about two hours)

```sh
ss probe certify select $(printf -- '--archive %s ' $ARCHIVES) -o $NEW/battery.json
ss probe certify capture $NEW/battery.json --out $NEW/certify --source-host pi@videopi
ss probe certify capture $NEW/battery.json --out $NEW/certify-run2 --source-host pi@videopi
ss probe certify compare $NEW/certify --run $NEW/certify-run2 $(printf -- '--archive %s ' $ARCHIVES) \
  --profiles captures/profiles --jobs 4 -o $NEW/certify/report.json
ss probe certify admit $NEW/certify/report.json --class $CLASS
```

The battery is captured twice, into two directories, as two independent `capture` runs.
`compare` judges each canary on what the archive is used for, its effects: each run's takes
are committed into a scratch archive under `<run>/effects/<archive>/` (`--work DIR` puts them
under `DIR/<run name>/` instead), keyed in a scratch registry founded there, and measured as
`probe effects` measures the archive, into a copy of the program's profile. Re-running
`compare` reuses what it already committed and measured.

Per canary and per measure, intensity and colour, over the settings the archived profile and
a run share:

- distance: the median over settings of |archived - run|; the best run's counts;
- noise: the largest such median between two runs (0 with one run);
- tolerance: the larger of twice the noise and 5% of the archived p10-p90 spread.

A canary passes when the best run is within tolerance on both measures, and when a run
measured at least 80% of the archived settings. Spearman's rho per run and the safety flags
that flip (blank, static, flashing, red flashing) are reported and do not gate. The pixel
comparison against the archived takes is kept in the report as information: a firmware that
changes the video chain changes pixels without changing effects. Passthru, and a canary whose
profile holds no effects for its clip, are reported as `informational` and do not gate.

- **Passes**: the new environment joins `$CLASS` in the registry, with the report recorded as
  its certificate. Go to step 6.
- **One canary fails and the report blames that program alone (`program:<name>`)**: capture it
  again (`capture ... --program NAME --again`), then compare and admit again.
- **A channel fails**: the firmware changed the pictures. `affected` lists the archives in
  doubt; a failing Passthru puts every one in doubt. A class cannot be partly joined. Found a
  new class (`--found-environment` on the next archive run) and archive in full under it
  with one campaign ([campaign.md](campaign.md)), about a day of rig time for both clips and a
  further six hours of effects. Alternatively, go back
  (step 8) and report the change upstream.

Modulation (channel 3) is not certified while no archived take drives it. A score that
modulates needs its own check.

## 6. Archive the difference (rig, a few minutes a take)

```sh
ss upgrade plan --archive captures/archive-bw/archive --archive captures/archive-colour/archive \
  --sources "$(cat $NEW/sources.txt)" --class $CLASS --format $FORMAT --out $NEW/programs.tsv
```

Archive `$NEW/programs.tsv` on every archive with one campaign ([campaign.md](campaign.md)):
it covers, plans, captures, judges, refits and measures effects, and ends with a summary.
Run `ss probe doctor ARCHIVE` before starting and before each resume. To name and refit a
whole archive afterwards:

```sh
ss probe names --archive ARCHIVE/archive
ss probe refit --archive ARCHIVE/archive --holds ARCHIVE/holds --out ARCHIVE/profiles-each
ss probe effects --archive ARCHIVE/archive --profiles ARCHIVE/profiles-each
```

Running `upgrade plan` again should then list nothing to archive.

## 7. Record it

- `docs/hardware.md` rig table: firmware and programs installed.
- Each archive README: one line naming the release labels, the certify report, and the
  programs archived for the upgrade.
- Keep `$NEW/release.json`, `$NEW/certify/report.json` and `environments.json` with the
  captures; the registry entry points at the report.

## 8. Going back

```sh
vmancer firmware upgrade <old version> --force --yes
ss upgrade install $OLD --old-card $NEW/card/programs --prune --yes   # then power cycle
ss upgrade verify $OLD
export SYNCSUMMONER_CARD=$OLD/card/programs SYNCSUMMONER_FIRMWARE=$OLD/firmware
```

The old environment is still in its class, so its archives hold. Read the release notes
before going back: presets saved on a newer firmware may be unreadable on the older one.

## Time

| Step | Where | Time |
| --- | --- | --- |
| 0 rekey | CPU | minutes, once |
| 1–2 fetch, diff, plan | CPU | minutes |
| 3 flash, install, verify | rig | under an hour |
| 4 bring-up | rig | minutes |
| 5 certify | rig | about two hours |
| 6 archive the difference | rig, then CPU | a few minutes a take, two takes a program; then refit and effects |
