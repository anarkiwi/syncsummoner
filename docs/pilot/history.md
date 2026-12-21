# Controlled history on native charts

## Protocol

We used the [native chart workflow](playout.md) on a Raspberry Pi 4
Model B driving Videomancer firmware 1.0.2, E2, at 1080p30. Each of
Feedback, Teletect PixSort, Pinwheel, YUV Amplifier and Passthru ran
three separate loads per block. The [control vectors](memory.csv) use
the previous pilot's setting numbers.

A load presents three predecessor–target pairs. Target 2 always sees
seed 4. Predecessors 0, 1 and 5 rotate between loads so each appears
once before every target position. Passthru uses 1, 3 and 5 to avoid
duplicate vectors. In block 1 the predecessor also sees seed 4. In block
2 it sees seed 17. This changes chart placement, colour and motion
together. The target and lead sections have identical scanout words across
blocks. We verified the recipes' tile data, shifts and timecode indices.
Block order was fixed, so a between-block difference can include drift.

Each presentation lasts 90 frames. The first 14 cover control writes and
settling. The chart then holds still for 16 frames, moves for 44 frames
including a reversal, and cuts to its inverse for 16 frames. The production
scorer checks flashes across the complete attributed run. It evaluates
intensity, blank and static on the moving interval.
[Exposure rows](predecessors.csv) give the start and exclusive end relative
to each presentation. The six lag columns give mean absolute output luma
change in digital levels on frames 14–89 at 96 × 54. CUDA computes the
differences with history reset before each window.

## Playback cost

On the capture host, one cold invocation per format with six CPUs allocated
to Docker, seed 4 and the same 540 body frames, 1,398 lead frames and 1,354
tail frames gave the following results. Times include CLI and container
startup. The video uses moving-noise leads and H.264. The raster repeats
the chart through its leads. This comparison measures the two workflows,
including that difference.

| Source | Host preparation | File bytes |
|---|---:|---:|
| Video | 111.576 s | 208,730,650 |
| Native chart | 2.063 s | 8,259,332 |

The first chart was transferred before compression was enabled. Its
compressed size measured locally was 367,244 bytes. The two-seed chart
used 16,492,292 bytes on disk and sent 722,897 payload bytes to the Pi
on its first load. Player installation and SSH overhead are separate.

## Reading the contrasts

For each seed and program, arrange the nine target luma sequences as
three loads by three positions. For each pixel and frame, subtract the
grand mean from each predecessor mean, each position mean and each load
mean. These three effects are orthogonal in the balanced design. The
residual is the observation minus the grand mean and those three effects.
[Phase contrasts](contrasts.csv) report the root mean square of each
component in 8-bit luma levels. The squared components sum to the total
mean squared deviation. The residual includes interactions and recording
variation. A single square per condition gives no independent repeat of
each cell.

## Hardware checks

All 30 accepted takes passed collection and doctor. They covered 16,200
attributed body frames and 1,254 scheduled writes. No body frames were
missing or ambiguous, and no writes were late or misapplied. All 36,202
logged flips met cadence within their link segments. Each three-load group
had distinct recording hashes and matched source, content and environment
identities. The second block's remaining 14 transfers sent zero recipe
bytes. All six YUV Amplifier takes needed the detected chroma correction.

The third YUV Amplifier load in block 1 missed setup before its first
scheduled write. It was excluded and retried with 1,398 lead frames
instead of 105. This changes warm-up time for that observation. The
final Passthru doctor findings matched the preflight baseline.

All 3,240 attributed Passthru pictures had their expected strip codes.
Mean absolute luma error on interior frames against the expected picture
was 9.51 and 9.06 levels for blocks 1 and 2. Either adjacent picture
scored about 19.86 and 19.26 respectively. This is an end-to-end
1080p30 playback test. It does not establish the maximum frame rate.

## Findings

All 90 target presentations passed screening. Among the 90 predecessor
presentations, YUV Amplifier setting 0 tripped blank and static in all six
appearances. Every other predecessor passed.

Mean absolute luma difference between blocks, pairing each target with
the same load index, position and control history, in digital levels:

| Program | Still | Motion | Decay |
|---|---:|---:|---:|
| Feedback | 1.943 | 2.108 | 1.487 |
| Teletect PixSort | 0.007 | 0.008 | 0.007 |
| Pinwheel | 0.199 | 0.177 | 0.205 |
| YUV Amplifier | 0.005 | 0.007 | 0.007 |
| Passthru | 0.007 | 0.007 | 0.010 |

Feedback varies most. Its moving target intensity stayed between 0.25405
and 0.25450. In the two blocks the predecessor components were 1.469
and 1.469 levels RMS during motion, close to residuals of 1.451 and
1.466. The experiment gives little evidence that preceding parameters
alone explain the variation. A repeated, reversed block order would help
separate the input change from drift.

The [moving-noise test](memory.md) flagged Feedback setting 2 for
flashing on two of four presentations. None of its 18 chart targets did.
The tests differ in input and schedule. Retain the prior exclusion for
that stimulus. Use native charts to measure controlled transitions and
keep a separate moving-texture validation before admitting settings to
composition. Defer a full library sweep. Next test whether a predictor
using control and image history improves on persistence and source-only
prediction on held-out loads and motion families.
