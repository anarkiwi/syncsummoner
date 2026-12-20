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

## Proposed multiscale experiment

Keep source cuts, parameter landings, setting transitions and edits as distinct
event labels. Extract YUV change over multiple lags within valid runs. Align
to presentation times and pool into beats, bars and phrases with coverage
reported for each window. Train quantizers on the training split only.

Compare marginal, suffix-history, source-conditioned and source-plus-control
predictors by held-out bits per event. Split by program, stimulus seed and
source clip before cutting windows. Compare audiovisual alignment against
circular shifts and phrase permutations. Use blinded paired render preferences
to evaluate musical response separately from predictive accuracy. Only then
add validated targets to the planner. Keep technical gates independent.
