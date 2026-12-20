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

## Capture decision before predictive modelling

Keep E2 as the baseline. The existing one-texture design isolates motion and
chroma but gives each setting a different motion history. A single observation
cannot isolate a setting-by-content interaction. A full replacement campaign
would repeat that problem if each setting again saw only one shot.

Pilot a second stimulus on paired settings before expanding to the library.

1. Use the same settings, predecessor states, hold rules, motion paths and seeds
   on both stimuli. Counterbalance order across repeats. Include Passthru and
   representatives of geometric, colour, threshold, sorting and feedback programs.
2. Keep the original moving texture. Add a periodic tile of large overlapping
   objects with sharp edges, smooth ramps, flat fields and fine texture. Give
   both upper bands distinctive motion. Keep matched monochrome and colour
   versions and a separate held-out seed. Preserve identical luma as far as
   gamut allows and record the measured luma differences.
3. Repeat a common motion sequence across settings. Put a still interval,
   onset, reversal and hard cut in separate labelled phases after settling.
   Measure decay until the program's observed hold covers the response.
   Keep static phases out of follow and static-output tests. Do not shorten
   the existing motion window to fit the new phases.
4. Version stimulus identity and phase boundaries in the archive and profile.
   The current bw/colour profile keys alone cannot distinguish two stimulus
   families. Keep pilot profiles in separate directories until that changes.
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
