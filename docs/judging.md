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
process. The clip is decoded first, once, so no two jobs decode it side by side.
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
