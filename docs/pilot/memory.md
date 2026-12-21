# Does video memory predict repeat failures?

## Design

Two effects per [structural class](temporal.md) and a Passthru control ran on
Videomancer firmware 1.0.2, E2, HDMI 1080p30. Each load played the same six
settings twice in order. A and B are separate loads. Feedback reuses the
previous pair of recordings, rescored here. The other six programs have new
pairs. Passthru has four distinct vectors across six slots and is excluded
from effect counts.

The fixed-v1 clip uses seed 4, full colour, shot 8, 45 frames per shot,
24 periods. Each exposure holds one vector for two periods. Use the twelve
control values in [memory.csv](memory.csv) in row order with one frame of
settle and a 14-frame guard. YUV Amplifier uses the first six vectors from
its E2 colour sweep. The other panels come from the [stimulus pilot](settings.csv).

* Score the longest consecutive attributed run with the production effect
  scorer. CSV start and exclusive stop are relative to the exposure.
  A flag on any presentation excludes that vector from repeat acceptance.
* Also score frames [14, 90) for a common comparison window. At 96 × 54,
  compare corresponding luma samples by mean absolute difference in code
  levels. Compute temporal differences on GPU at six lags within each
  window. The lag columns measure motion inside one presentation.
* Within-load comparisons pair passes 1 and 2 for each load. Between-load
  comparisons pair A and B for each pass. Each gives twelve pairs per
  program. The CSV places each difference on the later row of its pair.

## Results

Of 36 effect vectors, 30 passed all four presentations, five were flagged
every time and one varied. The first pass alone found all six affected vectors
on both loads. The second pass revealed the intermittent case. Reloading
added no new flagged vectors in this panel.

| Program | Memory | Flagged presentations / 24 | Within-load luma | Between-load luma |
|---|---|---:|---:|---:|
| Feedback | Recursive | 10 | 4.505 | 4.428 |
| Teletect PixSort | Recursive | 0 | 0.906 | 0.218 |
| Pinwheel | Buffered | 0 | 0.680 | 0.655 |
| YUV Phaser | Buffered | 0 | 0.198 | 0.093 |
| Isotherm | None detected | 0 | 0.183 | 0.030 |
| YUV Amplifier | None detected | 12 | 0.055 | 0.050 |
| Passthru | Control | 0 | 0.134 | 0.091 |

Feedback setting 2 tripped flashing on pass 1 of both loads. Setting 3
always tripped static and 4 always tripped flashing. The shorter window
lost five flashing flags, including both on setting 2. Feedback's matched
intensity ordering stayed identical across all four passes. YUV Amplifier
settings 0 and 3 consistently tripped blank and static, and 4 tripped static.
Those are output flags on attributed video, with no capture loss.

Passthru's mean absolute matched intensity difference within a load was
0.000004, yet its mean absolute rank shift was 2.5 places among six slots
(using midranks). Report absolute errors alongside rank for near ties.

## Capture checks

The twelve new takes passed doctor and collection for all 12,960 body frames
and 664 scheduled writes. No body frame was missing or ambiguous. Both
loads of YUV Phaser and YUV Amplifier required the channel correction
detected in the dry lead-in. Recording hashes differed across loads with
matching content keys, environment and stimulus. The clip SHA-256 was
`acc5bbd20782f066a69ac845ff08b40961805b70e6414e4bb2265db619c85964`.

YUV Phaser B missed setup before its first scheduled write. The failed
attempt contributed no observations. The [retry](../evidence.md) used
798 encoded lead frames instead of 105. The body schedule stayed fixed.
All scored runs spanned 79–89 frames and included the common window.

## Decision

Keep full-run flags and withhold a vector flagged on any presentation.
Use the common window for prediction comparisons. Keep structural screening
as an opt-in sampling aid. Two deliberately selected effects per class and
one shot cannot justify recapturing all 97 candidates or estimating a
class failure rate.

Next, vary predecessor and pass order for Feedback setting 2 with PixSort
and Passthru controls. Fixed order confounds history with pass position.
Compare a predictor using source motion and past output at lags 1–32
against source-only and persistence baselines. Reset history at gaps,
hold out complete loads and shots, and report per-lag errors by program.
Use a second shot before drawing conclusions about generalization.

The [controlled history experiment](history.md) rotates predecessor
settings and holds the target chart constant across input histories.
