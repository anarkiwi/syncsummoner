# Judging a take

A finished take is judged from its files alone: the recording, its `.v4l2` frame
log, its `.lock.npz` flip log and its `.wire.npz` wire record. No device is
opened, so one process can capture the next take while another judges the last.

```sh
syncsummoner judge takes/take-*.mkv --source timecoded.mkv \
    [--score score.yaml] [--jobs 2] [--workers N] [--no-model]
```

Each take gets, beside it:

| File | What |
| --- | --- |
| `<take>.picked.npy` | per clip frame, the capture showing it |
| `<take>.evidence.json` | every write sent, landed, read back and acted upon ([evidence.md](evidence.md)) |
| `<take>.schedule.json` | the parameters the take could not show, and the steps a sweep needs |
| `<take>.check.json` | with `--score`, every bar judged against the clip, as a render's take check |
| `<take>.meta.json` | under `judged`: the lock, evidence and picture outcome |
| `<take>.features.npz` | the decode everything above was read from |

Exit 2 when a take does not lock, 1 when its evidence or check fails, else 0.
`syncsummoner evidence` is the same command.

## One decode per recording

`syncsummoner.probe.decoded.features(path, spec)` decodes a recording once to,
per capture: its presentation time, its strip code, survival-size (160x90) luma
and calibration-size (96x54) planar YUV, plus the frame log. Attribution,
evidence, the picture check, the take check and lockcheck's tear check all read
this; nothing decodes a recording twice. The played clip is decoded the same way,
once per clip.

The decode keeps the full-resolution strip rows: each branch of the one filter
graph crops before it converts, so the strip is read exactly as the capture
stored it and no branch converts the whole frame. The body is area-scaled, and
MJPEG `-lowres` is not used: its DCT-domain reduction gives different samples
from an area scale, and the strip needs every row.

The MJPEG decoder runs on one core, so the recording is cut at keyframes (every
frame of an MJPEG take, every GOP of an H.264 clip) into one segment per core.
Each segment is seeked exactly (`-copyts -ss`), decoded by its own single-threaded
ffmpeg, and keeps only the captures timed before the next segment starts; the
joined times are checked against the demuxer's own packet times. The strip codes
are read in numpy over blocks of captures as each segment streams. On a 16-core
host this out-runs NVDEC's MJPEG decode, which also scales differently from
swscale's area filter.

The result sits in `<recording>.features.npz`, keyed by the SHA-256 of the
recording and its frame log (taken while the decode runs), the feature schema
version and the spec. The size and modification time it was hashed at let an
untouched recording skip rehashing; a changed one is rehashed, and decoded afresh
only if its bytes changed. A cache that cannot be written is skipped with a warning.

## Parallel judging

`--jobs N` judges N takes at once, each in its own process, the cores shared
between their decoders (`--workers` overrides) and BLAS held to two threads per
process. Gateburner streams decoded takes into the assessment stage after
decoding the source once. Workers reopen cached features and receive uncached
arrays through shared memory. Each take keeps its position in the command line.
The coordinator pairs the resulting attribution and evidence with the same
decoded features for temporal analysis before committing the judgement.
Use `gateburner explain DIRECTORY` on the run directory containing `job.json`
to see admission limits, measured peaks, queue times and throughput.
Judging next to a capture takes cores from it; run the judge under `nice` there.

## Certifying against an archive

`probe certify compare` gates on each canary's effects ([upgrade.md](upgrade.md#5-certify-rig-about-two-hours));
the pixel comparison below is reported beside them as information. It compares each canary's takes with
the archived takes of the same plan, both read from their rows and their one decode. A clip frame shown under one setpoint in both is compared on
its calibration-size YUV (the last capture showing it on each side), as each plane's mean absolute
difference in 8-bit levels. Each side is read in its clip's channel order by its own lead-in verdict
(`<take>.chroma.json`); where either lead-in could not judge one, a black-and-white clip's, the certify
side is also read with its chroma pair exchanged and the order differing less over the take is kept,
since an exchange is the session's packing ([hardware.md](hardware.md#a-programs-422-packing-can-come-back-exchanged)).
Passthru is never read exchanged.

The noise floor comes from the archive itself, measured by `select`: every take whose program has no
dry control shows its lead-in through Passthru until its load begins, and each such capture is compared
with the archive's Passthru take's capture of the same clip frame, over `--floor-takes` sessions per
archive. On the 1.0.2-rc.9 archives a third of those frames are byte-identical and the rest differ by one
level on scattered samples: no frame's plane differs by more than 0.13 levels in luma or 0.15 in chroma.

A setting matches when the 10th percentile of its frames' differences is within, on every plane, four
times the floor's worst frame, and never less than 0.5 levels. The chain's noise is per frame and
sporadic, while a firmware that changes what a setting shows changes every frame under it; a program
that magnifies the input's one-level noise (a threshold, a posterize) does so only on the frames the
noise touched, which the low quantile passes over. A setting needs 5 frames in both takes to be
judged, and a canary passes only when it judged 80% of its archived settings and every one matched.
`python -m tools.certifydrill battery.json drill/ --fault F` stands archived takes in for certify takes,
faulted, to try the criterion without the rig: a one-level luma lift, a full to studio range squeeze and
an exchanged chroma pair each fail every canary, and one-level noise on half the captures passes.

The report names, per channel, the elements that failed: one a failing canary exercises and no passing
canary does. A failing canary all of whose elements a passing one clears fails on its own program,
counted under bitstream selection, and puts only that program in doubt. A program whose picture
depends on state a load does not reset cannot repeat in any session, and fails this way.

## Temporal measurements

```sh
syncsummoner judge take.mkv --source timecoded.mkv --temporal auto
syncsummoner judge take.mkv --source timecoded.mkv --temporal cpu
syncsummoner judge take.mkv --source timecoded.mkv --temporal cuda
```

With `auto`, Gateburner selects CUDA when CuPy can use a device and CPU
otherwise. Explicit `cuda` requires a working device. The CPU stage processes
independent frame ranges. The CUDA pipeline gathers distinct input frames on
the host, then uploads them once per partition for all six lags. Gateburner
splits partitions to fit available memory. The Python API
`multiscale_changes(..., budget=gateburner.Cost(host=..., gpu=...))` accepts
byte limits for per-run workspaces. Caller-owned arrays, the final result
and decoder subprocesses need separate headroom.

The optional output `<take>.temporal.npz` uses the same attribution and cached
96×54 YUV as evidence. Version 2 records source and take content keys, source
frame numbers, capture indices, clock ambiguity, a per-frame validity mask
and whether the saved chroma verdict required an exchange. Without a verdict
the recording's own plane order is used.

`changes[frame, signal, plane]` gives the spatial mean absolute first difference
in 8-bit levels. Signals in order are source, output and the signed output
minus source image. Planes are Y, U and V. The first frame and transitions
touching an ambiguous or driver-flagged frame have NaN changes. Use the
validity mask before aggregation. A moving geometric transform can move the
residual even when its controls are constant. The residual measures change
in the transform's effect, without claiming that a control caused it.

Version 2 keeps the frame differences in `changes`. It adds `spans` of
1, 2, 4, 8, 16 and 32 source frames and stores the remaining five in
`longer[frame, lag_index, signal, plane]`. A gap, signal loss or capture
error anywhere in a span invalidates it. `breaks` marks run starts.
`times` are source presentation seconds including any lead. `landings`
has bit p−1 set for a write to parameter p and −1 for uncertain intervals.
`program`, `source_seed` (empty if unknown) and `evidence_ok` support
[split checks and prediction](temporal.md#held-out-prediction).
Regenerate version 1 sidecars from the recordings before evaluation.

The standalone `syncsummoner.aesthetics.temporal.temporal_changes` also accepts
a frame span and batch size. CPU and CUDA use signed differences and integer
reductions before division. CUDA requires the `gpu` extra and a compatible
NVIDIA driver. Use one process per GPU to amortize initialization and avoid
duplicate contexts. Vulkan decoding remains independent of CUDA analysis.

## Interpreting lockcheck

A driver error in the clip or a frame with multiple possible clock numberings
fails exact lock. Inspect program latency and the recorded clock candidates
before drawing conclusions from a processed strip. A program can change its
strip independently of the source clock.

On Passthru, each top and middle band is compared to its source and the two
neighbours after a global affine luma fit. For each candidate use either direct
mean absolute error or the worse of the two errors after subtracting each
neighbour's capture bias. This lets both adjacent frames corroborate a stable
spatial bias. A candidate must lie inside half the minimum source separation,
so the equal-radius error regions for own and adjacent bands are disjoint.
If both hypotheses qualify under different bias models, or neither qualifies,
the band is inconclusive. A check with no distinguishable bands on a clip
with interior frames cannot establish tear-free playback. Always report coverage
with the tear count. Fades and repeated frames can leave many bands untested.

Build the NVIDIA runtime with CUDA temporal analysis enabled and run on an attached GPU.

```sh
docker build -f Dockerfile.gpu --build-arg TEMPORAL_CUDA=1 -t syncsummoner:temporal .
docker run --rm --gpus all -v "$PWD:/work" syncsummoner:temporal judge take.mkv --source timecoded.mkv --temporal cuda
```

## Structured chart motion

For a `structured-v1` stimulus the judge selects one attributed capture per
clip frame and inspects each shot from the start of forward motion through
the end of reverse motion. A shot with incomplete motion, an ambiguous or
flagged capture, or an internal capture discontinuity gets a null entry in
`judged.motion_windows`. Each measured entry includes picture counts,
correlation, frozen and usable. Check the picture count to distinguish a
uniform field from a held image. The take requires a strict majority of
measured windows usable and a majority of measured frames carrying a
picture. No measured windows means unusable. The test measures output
activity. Input tracking and persistence need separate checks.

### Paired classifier study

Install the development dependencies including `pystoneburner`. Label each
take's expected usability independently of the classifier. Supply a JSON
object keyed by recording ID, with paths relative to the manifest.

```json
{
  "example": {
    "take": "takes/example.mkv",
    "stimulus": "chart.ssr.stimulus.json",
    "usable": true
  }
}
```

Use the recording's feature, lock, V4L2 and temporal sidecars from
`judge --temporal auto`. Each recording must contain whole shots and
continuous valid attribution. Set `bits` on the case for strip widths
other than 16. Use a fresh private output directory on local storage.

```sh
python -m tools.motionstudy cases.json build/motion --workers 3
stoneburner --db build/motion/study.sqlite show STUDY_ID
```

The study loads each recording's cached luma once and selects the aligned
frames once. The default runs detectors sequentially. With `--workers`
above one, up to three Gateburner threads share those inputs and reuse
one pool across recordings. Allow memory for each detector's working
arrays. Each case still evaluates all three classifiers for paired evidence.

The command prints the study ID and development decisions. Each recording
is one unit with three protected cases covering the labelled take, a held
frame and a uniform field. The study freezes these controls and source file
digests before replay. Missing controls invalidate the comparison even when
both arms omit them. The baseline samples every fourth capture
through the tail. The aligned arm checks all selected frames together.
The phases arm checks each motion interval. Stoneburner records gains and
losses separately and blocks nomination on any case regression.
Development nominations require independent confirmation before promotion.
