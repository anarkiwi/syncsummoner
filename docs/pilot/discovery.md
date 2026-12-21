# Does motion prediction improve parameter discovery?

**Keep scrambled Sobol sampling as the default.** With eight observations
and eight additional captures, the guided batch left more of the measured
motion range uncovered on all three programs. Reversing the comparison
changed the winner on Pinwheel. The extra model complexity has no consistent
benefit here. The experiment leaves the sampler and planner unchanged.

## Forward replay

Mean absolute distances in digital levels. Each cell lists Sobol / guided.
Lower coverage and repeat errors are better. Higher diversity and novelty
indicate more spread, which can also result from instability.

| Program | Motion coverage error | Motion diversity | Motion novelty | Motion repeat error | Spatial coverage error |
|---|---:|---:|---:|---:|---:|
| Feedback | 2.158 / 2.555 | 9.970 / 7.148 | 7.025 / 4.563 | 2.714 / 0.208 | 10.670 / 9.737 |
| Pinwheel | 1.443 / 1.745 | 11.607 / 9.881 | 3.900 / 3.533 | 0.041 / 0.021 | 11.396 / 13.192 |
| Isotherm | 0.609 / 0.806 | 6.410 / 5.940 | 1.610 / 0.996 | 0.003 / 0.003 | 2.739 / 3.167 |

On Feedback, two of the eight Sobol additions failed spatial identification
on reload. All eight guided additions matched. Both methods identified
every motion addition on each program. The [full measurements](discovery.csv)
include a follow-up replay swapping first and repeat loads. It calibrates
on the opposite end of the sequence and shares recordings with the forward
test. Guided motion coverage error there was 2.134 versus 2.064 on Feedback,
1.176 versus 1.427 on Pinwheel and 0.666 versus 0.570 on Isotherm.

## Capture and replay

Generate a [native chart](playout.md) at 1080p30 with seed 67, full colour,
32 identical 90-frame periods, 14 guard frames and 16-frame phases.
For each program use `regions.design` with seed 71 on all sorted control
IDs with program-derived representatives, excluding proven bypass values.
Use the first [memory pilot](memory.csv) state as the base. This tests
the Sobol design within one pool per program. It does not allocate across
regimes. Load each program twice and play the second sweep in reverse
setting order. Both sweeps use the same chart. Doctor checked all 2,880
Passthru codes with zero errors. The seven accepted recordings had 20,160
valid body frames with no ambiguous landings.

Save [temporal sidecars](../temporal.md) for both loads. Replay the same
16-setting budget against the complete recorded pool.

```sh
syncsummoner discovery first.mkv.temporal.npz repeat.mkv.temporal.npz \
  --period 90 --guard 14 --prefix 8 --count 8
```

The command assumes the first recording is in design order. It verifies
matched control vectors, stable controls after the guard, repeated input
motion and complete response windows. Addition indices are zero-based in
the first recording. Swap the filenames to reproduce the reverse replay.

Both strategies see the first eight settings. Sobol uses the next eight.
Guidance fits a multi-output ExtraTrees regressor with random state zero
to those eight control vectors and their response traces. For each
remaining vector it predicts the full settled trajectory from controls
alone. A single-leaf average from one regression tree would duplicate a
calibration response, giving no separation for selection. The ensemble
can interpolate. Choose the prediction farthest from its nearest measured
response, then update minimum distances with that prediction and repeat.
Ties preserve candidate order. Only the shared prefix supplies observed
responses for selection.

Motion uses frame offsets 46 through 89, leaving the longest span of 32
entirely after the guard. Each vector contains the YUV-averaged absolute
changes in output and output-minus-source at each phase and each of the
six spans. Spatial evaluation is a separate pilot check that never enters
selection. For each aligned, chroma-corrected 96 × 54 output frame at
the same offsets, average each YUV plane into 8 × 6 blocks. Flatten the
sequence and pass the resulting setting rows to `discovery.score` after
aligning the repeat by vector. The CLI reports motion metrics only.

- **Diversity** averages pairwise distances among the 16 repeat responses.
- **Novelty** averages each repeat addition's distance to the nearest
  first-load calibration response.
- **Coverage error** averages the distance from every repeat response
  in the pool to the closest of the 16 first-load responses.
- **Repeat error** compares the eight additions to their own reloads.
- **Identified** counts additions whose reload is strictly closer to its
  own original response than to any other selected original.

This is a replay of full sweeps. Unselected settings still occurred on
hardware and can affect later frames. Reversing order measures sensitivity
to history as well as reload noise. These distances do not measure visual
appeal or enforce output safety. A useful follow-up is to test whether
repeating uncertain Sobol discoveries improves reliability on recursive
effects before spending more captures on a new search strategy.

See the [selective repeat study](repeats.md) for reload priorities and a four-load audit.
