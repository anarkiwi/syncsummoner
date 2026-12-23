# Temporal analysis and the next capture campaign

## Current contract

The single-scale predictor scores each symbol using only earlier occurrences.
The marginal has a half-count per symbol. Each longer history adds its own
counts to one observation distributed as the shorter history predicts.
Quantization uses fixed edges. Visual input is mean absolute RGB change with
logarithmic digital-level bins. Audio uses equal bins of the unit-peak onset
envelope. The envelope and beat tracking still use the complete track.
`SurprisalModel.fit` remains available for separate training and evaluation.
The standalone aggregate assigns surprise zero weight by default. An artist
can explicitly weight it. The planner still uses onset strength and temporal
information by default.

[Judging](judging.md#temporal-measurements) produces source-aligned measurements.
[Planner targets](planner-targets.md) accept additional profile dimensions.

## Structured stimulus pilot

Read the [six-program hardware results](pilot/results.md) before scheduling a library capture.

Keep E2 as the baseline. Its one-texture design gives each setting a
different motion history. The optional `structured-v1` chart repeats one
trajectory per setting. It combines overlapping silhouettes, a ramp, flat
fields, bars and fine checks. Integer strides vary with the seed and the
chart wraps horizontally. The colour pair shares the same BT.709 luma
target. Encoding and rounding can introduce small differences.

For 1080p30, [native Pi playback](pilot/playout.md) generates the chart
and its strip on the Pi from a compact raster recipe. It also supports
varying only the input immediately before a repeated target.

Generate two clips with the same seed and period. Use the rig's recorded
stall guard or pass `--stall` before `probe` on both timecode commands.

```sh
for colour in bw full; do
  syncsummoner probe timecode --synthetic 4 --colour "$colour" \
    --structured 30 --phase-frames 15 --shot-frames 106 --periods 24 \
    --out "chart-$colour.mkv"
done
syncsummoner probe pair chart-bw.mkv chart-full.mkv > pair.json
```

`probe pair` checks the two records, timestamps, strip codes and decoded
chroma. It reports mean absolute luma differences in 8-bit levels at the
analysis resolution, excluding the strips and both leads.

| Half-open frame span in this example | Purpose |
| --- | --- |
| 0–30 | Apply writes and allow the program to settle |
| 30–45 | Hold a still input |
| 45–68 | Start moving with varying speed |
| 68–91 | Reverse and retrace the path |
| 91–106 | Cut to an inverted chart and observe decay on a still input |

`--structured` reserves the write and settle guard. Allow at least 13
frames plus the largest measured settle in the pilot. Set `--phase-frames`
to cover the response you want to observe after the cut. Add twice that
duration and the guard to the desired number of moving frames to obtain
`--shot-frames`. Keep at least the existing motion window. The motion
interval must contain at least six frames. Use whole periods. The moving
noise leads remain available for clock recovery.

Use [sweep regions](workflow.md) with the same cover, settings count, seed
and predecessor order for each clip. Use separate take and archive directories.
Each setting starts on a period boundary. Replay and effects require a
complete motion window. Flash checks include the surrounding contiguous
frames. Phase boundaries and chart identity travel with the plan, archive
and profile. Use the exact key printed by `probe effects` with
`compose --kind` to select pilot results. Automatic selection keeps using
the baseline profiles.

## Before expanding the capture campaign

1. Include Passthru and geometric, colour, threshold, sorting and feedback
   programs. Counterbalance stimulus order across repeats.
2. Repeat the paired runs with a held-out seed. Treat the forward and
   reversed trajectories as dependent observations.
3. Check the decay interval covers the observed response. Increase the
   interval and shot length together if needed.
4. Compare the paired settings to E2 on the same programs.
5. Predict setting ranks on withheld real footage using the baseline alone
   and then both stimuli. Compare paired rank error, reproducible new live
   parameter responses, false responses on model-proven no-ops, and usable
   observations per capture hour. Resample whole programs and clips for
   uncertainty. Expand only where benefits repeat on held-out material.
   An improvement in strip readability alone does not establish transfer.

## Matched motion for parameter discovery

Use a fixed shot for paired controls. Keep seed, shot length and zero-based
shot index constant. This repeats the E2 trajectory with moving padding and
stores results under a distinct `fixed-v1` identity.

```sh
syncsummoner --stall 25 probe timecode --synthetic 4 --repeat-shot 8 \
  --shot-frames 45 --colour full --periods 24 --out fixed.mkv
```

## Held-out prediction

Generate [v2 sidecars](judging.md#temporal-measurements) with
`judge --temporal auto`, `judge --temporal cpu` or `judge --temporal cuda`. Run
`syncsummoner temporal split.json --bins 8 --order 3 > scores.json`.
Paths are relative to the manifest. For example, use two different programs
recorded on separate sources with the following manifest.

```json
{
  "train": [{"take": "a.mkv.temporal.npz"}],
  "test": [{
    "take": "b.mkv.temporal.npz",
    "segments": [{"start": 0, "stop": 900, "clip": "scene-b", "seed": 6}],
    "source_cuts": [196], "settings": [60], "edits": [512]
  }]
}
```

Frame numbers start at zero in the clip body. Segments exclude their stop.
Omit segments to use the whole body. Each take appears once. Programs, clip
IDs and seeds must be disjoint across folds by default. Source content keys supply
default clip IDs. For compilations, label **every** segment with a stable
clip ID and any synthetic seed, even across encodes. The evaluator checks
declared IDs, recorded seeds and overlapping frame numbers on identical
sources. It cannot identify unlabelled excerpts or hidden device state.

Each lag predicts the mean across YUV planes of absolute output change.
Training midranks define the bins, with ties kept together. Compare bits per
event within the same target and fold. Lower values indicate better prediction.
The marginal uses half a count per bin. Each expert uses its longest observed
suffix with the same smoothing, backing off on unseen contexts. History adds
past output, source adds the known current input change, and control adds
the current parameter write mask. The mask omits direction and magnitude.
For the one-frame target, multiscale adds longer changes ending one frame
earlier. The short mixture starts with equal weights on the first four
experts. The full mixture includes multiscale. Both update weights by
likelihood after each prediction, keeping training counts frozen.

Gaps, segment starts, uncertain landings and edit boundaries reset histories
and mixture weights. Source cuts, settings and landings remain scoreable.
Each label reports marked and scored counts. An edit has no crossing score.
An optional test field `"audio": "track.wav"` pools full-mixture bits into
beats, bars and phrases and reports onset correlations against rotations
and phrase reorderings. Align audio zero to source PTS zero, including leads.
Check coverage before interpreting those descriptive comparisons.

See the [hardware evaluation](pilot/temporal.md). Musical preference still
requires blinded paired renders before changing planning weights.

## Direct motion forecasts

Run `syncsummoner temporal manifest.json` with a top-level `horizons` list
to measure future motion in 8-bit levels. A horizon of 16 predicts the
change from frame t+15 to t+16 given output through t. A span of 16
measures change between two frames 16 apart. The bits, order, bins and
audio analysis above apply only when horizons are absent.

```json
{
  "train": [{"take": "load-a.mkv.temporal.npz"}],
  "test": [{"take": "load-b.mkv.temporal.npz", "settings": [90, 180]}],
  "horizons": [1, 2, 4, 8, 16, 32, 64, 128],
  "split": "loads",
  "period": 180
}
```

All splits require distinct recordings and matching spans. The default
`strict` enforces the program and stimulus exclusions above. Three options
study one program at a time. Use `stimuli` for disjoint clips and seeds,
`loads` for repeated inputs, or `settings` for disjoint nominal control
vectors across all selected frames, including intermediate writes.

Each horizon fits separate regression trees on training takes. Compare
`source` (known input changes ending at the target), `history` (output
changes ending at t) and `combined` (both). The `planned` model adds
scheduled controls to source and `full` adds them to combined. Controls
include both endpoint states, absolute movement at the target and total
absolute movement over the interval per slot. The initial load and signed
scheduled deltas reconstruct these states without future arrival times.
If any trace lacks the plan, both models are omitted and the settings
split is unavailable.

The `adaptive` prediction chooses the lowest cumulative absolute error
separately for each program load, uninterrupted run and horizon. At origin
t, only forecasts whose targets have arrived by t contribute. Ties prefer
persistence, then planned, full and history in that order. Without a plan,
source and combined replace planned and full. Each take reports selection
counts in `adaptive_choices` and the number of forecasts made before any
feedback in `cold_events`. These start with persistence. The trees remain
frozen and the selector has no effect on planning.

Add `"initialize": true` to a direct forecast manifest to select a
starting expert per horizon. Each inner fold holds out one training
program for `strict`, or one training recording for a single-program
split. The inner split measures transfer across those groups. It can
reuse stimuli and settings within the training set. Eligible recordings
have equal weight within each group and each group has equal weight.
The lowest mean absolute error wins, with the same tie order as adaptive.
With fewer than two eligible groups, persistence starts and `folds` is zero.

The `initial` field reports the winning expert and inner errors. The
`selected` forecast uses that expert throughout, fitted on the complete
training set. The `initialized` forecast uses it only until a result
arrives in each run, then follows the same resolved losses as `adaptive`.
The per-take `cold` metrics isolate this interval. The original
`adaptive_choices` counts always describe the persistence-start baseline.

Compare MAE and RMSE against the training mean and the last observed
one-frame motion. Optional `period` adds the latest observable motion at
the target phase of a known loop. All models share eligible targets within
a horizon. Histories and predictions cannot cross a reset. The
`across_settings` subset crosses a marked setting boundary in (t, t+h].
Unmarked changes count as `within_settings`. See the
[held-out recording study](pilot/horizons.md).

## Adaptive expert weights

The same report includes `switching` at each lag and `short_switching`
for the one-frame target. Each uses the same experts and training counts
as its corresponding mixture. Before eligible event t, starting at zero,
the adaptive predictor retains t/(t+1) of the previous posterior and
distributes the remaining mass uniformly over experts. This lets an expert
recover after a long stretch of poor predictions. Gaps restart t. The
share decreases over time, so a very late switch may take longer to track.

When audio is supplied, compare `switching_audio` with `audio` on the same
beat grid. Neither report changes planner weights. See the
[hardware comparison](pilot/temporal.md#adaptive-prediction).

## Repeatability before composition

For a history-dependent program, record the same sweep under separate
program loads. Keep the clip, schedule, firmware and rig settings fixed.
Commit each run to a separate archive. Use the first as the profile source
and supply the others to `probe effects`. For example, with a colour E2 sweep

```sh
program=czartroniks/Feedback
syncsummoner probe refit --archive first/archive --holds holds \
  --program "$program" --out profiles
syncsummoner probe effects --program "$program" --profiles profiles \
  --archive first/archive --repeat-archive second/archive
syncsummoner compose source.mkv --audio track.flac --profiles profiles \
  --kind colour --require-repeat "$program" -o score.yaml
```

Repeat `--repeat-archive` for more independent runs. For fixed or structured
stimuli pass the exact reported kind to `compose --kind`. Use a current
refit to record the archive key. A program key or firmware change invalidates
checked effects on refit. A single-run effects command cannot overwrite a
checked entry. Use distinct profiles for independent experiments.

The checker verifies program key, environment, format and source digest,
rejects reused recording files, and matches setpoint IDs, parameter vectors
and consecutive source windows. Ambiguous assignments fail the comparison.
Distinct file digests cannot prove independent hardware loads. Keep the
capture logs. A missing or mismatched exposure requires a corrected sweep.

The primary measurements and safety summary stay intact. Read
`repeatability.accepted` for the eligible setpoint count. Failure records
identify the zero-based run, setpoint and flags. Any blank, static, flashing
or red-flashing exposure excludes **all** occurrences of its parameter
vector in that entry. A complete comparison with no survivors stores the
exclusions and exits unsuccessfully. The per-setting report includes the
intensity range and the span of within-run midranks divided by the number
of settings minus one, zero for a singleton. Inspect rank movement separately.
Acceptance certifies consistent picture checks on these exposures only.

Checked entries always exclude rejected settings before computing planner
quantiles. Repeat `--require-repeat` for each full program name or use
`--require-repeat all` to exclude unverified profiles. Programs without a
checked entry for the chosen stimulus are then unavailable for that request.
Other programs keep their usual eligibility. The requirement selects
eligible programs without forcing any particular one into the score.

### Screening installed programs

For HD HDMI, generate a [program history report](program-model.md#screening-for-video-feedback)
from the release used for capture. Supply it when composing.

```sh
syncsummoner program history --jobs 8 > history.json
syncsummoner compose source.mkv --audio track.flac --profiles profiles \
  --repeat-audit history.json --format 1080p30 -o score.yaml
```

The planner requires checked effects for programs with recursive video
memory, failed analyses and missing rows. Explicit `--require-repeat`
requests still apply. The audit compares the HD program content and the
refitted profile's environment class against its archive key. A mismatch
stops composition. Profiles without class metadata require repeats until
refitted from a content-keyed archive. A partial audit leaves all omitted
programs subject to the repeat requirement.

Use this option for HD HDMI only. For another route, or to cover effects
with register-only history and nonrecursive delays, name those programs
explicitly or require repeats for all. Without the audit the existing
selection rules still apply.
