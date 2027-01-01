# syncsummoner

Automated characterization of the LZX Videomancer, and generative offline video
processing driven by measured device behaviour plus musical structure.

Probes the instrument to build a per-program profile of what every parameter
actually does, then composes and renders against that profile rather than
against guesswork.

## Install

```sh
pip install syncsummoner            # full harness
pip install "syncsummoner[audio]"   # adds librosa for audio features
```

Install the perceptual metrics library on its own for offline analysis.

```sh
pip install pyvidaesthetics
pyvidaesthetics score clip.mp4
pyvidaesthetics flash clip.mp4
```

## Use

```sh
syncsummoner device list | ping | programs
syncsummoner device atem status --host HOST
syncsummoner device programs --active   # current folder only, avoids switching authors on firmware 1.0.4
syncsummoner device doctor [--format 1080p30] [--loop] [--fix]   # rig diagnostics, JSON report
syncsummoner manifest /media/card/programs [--write]   # rebuild manifest.json from the .vmprog files
syncsummoner lockcheck source.mkv [--program NAME]   # check the locked frame clock end to end, exit 1 unless exact

syncsummoner program list   # programs on the card copy and firmware images
syncsummoner program show NAME [--state initial|PRESET|v1,..,v12] [--set P=V] \
                     [--timing ID] [--source rtl|bitstream] [--json]   # declared parameters, live bits and gates
syncsummoner program step NAME P A B [--state ...]   # can one step of P from A to B change the picture
syncsummoner program diff OLD.uf2,OLD.zip,CARD NEW.uf2,NEW.zip,CARD [--json]   # what a release changes, by content

syncsummoner probe run --program all --plan oat,sobol,tongue --out profiles/
syncsummoner probe sim --program blur --image zoneplate.png
syncsummoner probe archive --out archive/ [--found-environment]   # native frames for every program, resumable
syncsummoner probe rekey --archive archive/ --sources FW.uf2,LIB.zip --settings EXPORT.json [--dry-run]
syncsummoner upgrade fetch --into upgrade/ [--firmware V] [--programs V] [--community V]   # verified releases, card mirror
syncsummoner upgrade install upgrade/ [--old-card CARD] [--prune] [--yes]   # upload changed files by content
syncsummoner upgrade verify upgrade/   # firmware, program list and file sizes on the device, exit 1 on mismatch
syncsummoner upgrade plan --archive archive/ --sources NEW.uf2,NEW.zip --class E1 [--out programs.tsv]
syncsummoner probe hold takes/take-*.mkv --source clip.mkv --out holds/   # each program's settle and hold
syncsummoner probe sweep plan|capture|collect|commit ...   # an archive on real footage as locked takes
syncsummoner probe names --archive archive/   # add each program's program info to its archive
syncsummoner probe refit --archive archive/ --out profiles/   # profiles from the archive, no device
syncsummoner probe effects --archive archive/ --profiles profiles/   # each setting's intensity and safety
syncsummoner probe certify select|capture|compare|admit ...   # admit a new firmware to an archive's environment class

syncsummoner profile show | diff | atlas --program bitcrush_displace

syncsummoner analyze clip.mp4 --audio track.wav -o features.json

syncsummoner compose clip.mp4 --audio track.wav --profiles profiles/ \
                     --follow 0.5 --intensity 0,1 -o score.yaml   # measured safe settings, bar by bar
syncsummoner score show score.yaml --profiles profiles/   # what each layer drives, flagged

syncsummoner audition score.yaml --source clip.mp4 --audio track.wav --seconds 30 -o audition.mp4
syncsummoner render score.yaml --source clip.mp4 --audio track.wav \
                    --fade 1.5 -o final.mp4   # cut by the score's own cut plan
syncsummoner check score.yaml --source timecoded.mkv --takes takes/ [--splice cut.mp4]   # dead or flashing picture per take
syncsummoner check score.yaml --source timecoded.mkv --master cut.mp4   # the same, on a splice
syncsummoner screen final.mp4                              # harmful flashing, the render's last gate
syncsummoner judge takes/take-*.mkv --source timecoded.mkv [--score score.yaml] [--jobs 2]   # offline: lock, evidence, picture, bars; steps judged by the program model
```

Every command logs each stage and its elapsed time to stderr (`-v` for detail,
`-q` for warnings and errors) and draws a progress bar where the work is countable; stdout
carries only what was written. A render is the length both inputs cover, muxes
the track back in, and fades up from black and silence and back down.
[docs/workflow.md](docs/workflow.md) is the whole thing end to end, on the rig,
through `docker run`.

## Offline workers

Gateburner schedules archive refits, effect measurements, program analyses,
gating, take checks, judging, temporal analysis and parallel decoding.
Use `judge --temporal auto` for CUDA when available with the `gpu` extra,
or select `cpu` or `cuda` explicitly. Each pipeline and worker pool prints a
`gateburner status DIRECTORY` command to stderr, including with `-q`.
Use `gateburner explain DIRECTORY` for stage rates, memory and failures. Profiles live
under `.gateburner/` in the working directory and can be removed after the
run. In Docker, use a writable working directory and `/venv/bin/gateburner`.

## Layout

| Package | Role |
| --- | --- |
| `syncsummoner.program` | each program's declared parameters, and their liveness from its VHDL or bitstream |
| `syncsummoner.device` | pyvmancer transport, session discipline, capture, playout |
| `syncsummoner.probe` | stimulus battery, sweep plans, runner, frame archive, offline replay, GHDL simulation, profile fitting |
| `syncsummoner.compose` | audio and video features, gesture vocabulary, planner, score IR, render |
| [pyvidcapturectl](https://github.com/anarkiwi/pyvidcapturectl) | capture, patterns, timecode, frame synchronization, recovery and deduplication |
| [pyvidaesthetics](https://github.com/anarkiwi/pyvidaesthetics) | perceptual metrics, flash analysis, novelty detection, audio analysis and response scoring |

## Docs

- [docs/workflow.md](docs/workflow.md) — worked example: clip and track in, finished render out
- [docs/design.md](docs/design.md) — the design being realized; §11 effect intensity and safety
- [Program diagnostics](docs/program-diagnostics.md) — compare firmware and program identities and inspect failed takes
- [docs/temporal.md](docs/temporal.md) — temporal measurements, paired capture pilot and predictive evaluation
- [docs/program-model.md](docs/program-model.md) — each program's parameters from its `.vmprog`, and which are live from its HDL
- [docs/hardware.md](docs/hardware.md) — measured rig behaviour and its consequences
- [docs/evidence.md](docs/evidence.md) — frame-locked parameter writes and the per-take proof they landed
- [docs/judging.md](docs/judging.md) — judging finished takes offline from one decode per recording
- [docs/contracts.md](docs/contracts.md) — normative cross-package signatures
- [docs/rig.md](docs/rig.md) — wiring, permissions, and bring-up
- [docs/campaign.md](docs/campaign.md) — one unattended command archiving every program on every archive
- [docs/upgrade.md](docs/upgrade.md) — playbook: new firmware and program libraries, keeping the archives that hold

## Development

```sh
docker pull anarkiwi/syncsummoner                          # the released image
docker build --target runtime -t anarkiwi/syncsummoner .   # the working tree over it
docker build --target lint .
docker build --target test -t syncsummoner-test . && docker run --rm syncsummoner-test
docker build --target test-aesthetics -t ss-aes . && docker run --rm ss-aes
docker build -f Dockerfile.gpu -t syncsummoner:gpu .        # Vulkan archive decoding (docs/workflow.md)
```

The `test-aesthetics` target checks the legacy metrics imports and CLI without device dependencies.

The `runtime`, `lint` and `test` images build on the `hdl` target, which carries
the HDL tools and upstream sources the program model reads.

Pushing a `v*` tag runs the test target and publishes `runtime` to Docker Hub as
`anarkiwi/syncsummoner`; it needs the `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`
repository secrets.

## License

Apache-2.0
