# Multiscale prediction on hardware

Keep surprise experimental. The mixture benefited from longer history on
short clips. On a separate continuous E2 recording, output history alone
predicted just as well. Prediction accuracy does not establish aesthetic
value or identify the best setting.

## One-frame prediction

Mean bits per eligible transition, lower is better. The two mixtures differ
only by inclusion of the multiscale expert. See [model and split rules](../temporal.md#held-out-prediction).

| Test | Events | Marginal | History | Source | Control | Multiscale | Short mixture | Full mixture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chart seed 5 | 8,640 | 3.000 | 2.164 | 1.844 | 1.896 | 1.963 | 1.666 | 1.602 |
| Film | 7,040 | 3.000 | 2.683 | 2.702 | 2.724 | 2.828 | 2.187 | 2.088 |
| YUV Amplifier E2 | 2,879 | 3.000 | 2.215 | 3.560 | 3.522 | 3.222 | 2.216 | 2.216 |

For each of the five effects in the [pilot](results.md), train on the other
four programs' seed 4 chart, E2 and fixed noise. Test only on the excluded
program's seed 5 chart or its two film excerpts. Use eight bins and order
three. Reset at each exposure and include transitions during settling.
Each program contributes 32 exposures per test, 55 frames for the chart
and 45 for film. Score all within-exposure transitions. The full mixture
improved four of five folds in each test. Feedback lost ground on both.
The exposures were interleaved on the rig. Hidden device history may cross
boundaries. The same panel informed the choice of smoothing, so these are
exploratory comparisons.

Separately, train on all five seed 5 charts and score a continuous archived
seed 4 colour E2 sweep of YUV Amplifier. All 634 writes were attributed.
On the 632 frames with one or more landings, control scored 3.673 against
3.760 for history. The full mixture also scored 3.760 there. Its weights
can concentrate on a single expert during a long run. Evaluate adaptation
across sustained changes of regime before using the mixture for planning.
The legacy v8 master recordings lacked the timing evidence for this test.

## GPU measurement

On an RTX 5080 the six-lag measurement of 7,840 aligned Pinwheel frames
(96×54 YUV) took 0.577 s on CPU, 0.535 s on first CUDA use and 0.040 s
on warm CUDA. Arrays matched exactly. These single-run timings include
host transfers and exclude decode, attribution and prediction. Use one
long-lived judging process per GPU. The kernel shares input uploads across
lags and reduces all three signals in one pass per plane and frame pair.

## Fresh Feedback check

A 1080p30 capture on firmware 1.0.2 with local Feedback 1.0.1
(bitstream `16a9943014d80569`) attributed all 8,192 body frames and
606 control writes. No body gaps, ambiguous picks or late writes occurred.
The decoder reported an unattributed run outside the body. The sweep
verdict and take doctor passed. The rig returned to its Passthru baseline.

Generate the matched input with

```sh
syncsummoner --stall 25 probe timecode --synthetic 6 --structured 74 \
  --phase-frames 60 --shot-frames 256 --periods 32 --colour full --out reset.mkv
```

Use [settings](settings.csv) 2–5. Within each 256-frame block start
with controls `[512,512,512,512,k,256,0,0,0,0,0,0]` for k = 0 or 1023.
In the common-history condition set k to 1023 at frame 30 if needed.
Schedule the target at 60. For rounds j = 0…3 and settings i + 2
(i = 0…3), let v = (i + j) mod 4. Its low bit selects the higher k,
its high bit selects common history. Repeat the sequence in reverse.
Keep frames 74–255. All 5,824 matched their target and no scored
exposure triggered the reduced-resolution flash screen.

Mean absolute differences in 8-bit luma at 96×54 compare starting states
within each pass, or passes within each starting state. Average equally
across settings. Only two passes were recorded.

| Interval | Different starts | Repeat | Different starts after common history | Repeat after common history |
| --- | ---: | ---: | ---: | ---: |
| First 15 still frames | 1.359 | 1.348 | 1.314 | 1.339 |
| Motion | 1.843 | 1.854 | 1.825 | 1.852 |
| Last 15 post-cut frames | 1.097 | 1.100 | 1.140 | 1.162 |
| Whole scored exposure | 1.460 | 1.466 | 1.453 | 1.475 |

There is no clear benefit to the extra common interval. Minimum gain does
not guarantee a reset. With the source static after frame 196, mean absolute
frame-to-frame luma change over the final 15 frames was 0.18 and 0.24
for the Zoom pair, 2.20 and 1.43 for the Rotate pair. Persistent motion can
be intrinsic to the effect. Keep the history and motion measurements.
Test independent reloads on the original film before interpreting the
earlier ranking disagreement as a memory effect.

Using the four other pilot effects' seed 4 training clips and resetting
at each block start gave 8,160 one-frame transitions, including settling.
History scored 1.127 bits, short mixture 1.024 and full mixture 1.025.
On the 32 cuts alone, knowing source change reduced history's 2.912 to
0.364. On 575 scored landing frames the control expert scored 3.033
against 3.625 for source alone. Keep cuts and writes separate in reports.
