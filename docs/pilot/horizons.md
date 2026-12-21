# How far ahead can we predict motion?

Keep persistence as the short-term benchmark and test source plus scheduled
controls at longer horizons. Adding output history helped on a new synthetic
sequence for Feedback but hurt on film and on unfamiliar settings. These
results do not justify changing planner weights or recapturing the library.

## Results

Mean absolute error in 8-bit levels for one-frame output change at the
forecast endpoint. Lower is better. Planned uses the known source and
nominal controls. Full also sees output history.

| Test | Frames ahead | Persistence | Seasonal | Source | Planned | Full |
|---|---:|---:|---:|---:|---:|---:|
| Chart rotation | 16 | 6.873 | 2.892 | 2.298 | 0.095 | 0.168 |
| New settings | 1 | 1.344 | 1.757 | 2.077 | 1.936 | 3.588 |
| New settings | 16 | 2.073 | 1.774 | 2.082 | 1.503 | 1.613 |
| New settings | 128 | 2.705 | 2.304 | 2.245 | 1.710 | 2.951 |
| Feedback film | 16 | 2.507 | — | 2.872 | 2.820 | 2.907 |
| Feedback film | 128 | 3.850 | — | 3.057 | 2.988 | 3.773 |
| Feedback seed 6 | 16 | 1.748 | — | 1.740 | 1.586 | 1.472 |
| Feedback seed 6 | 128 | 3.223 | — | 1.789 | 1.867 | 1.694 |

[All horizons and baselines](horizons.csv) average take-level MAEs equally
within each group and horizon. Each row has equal event counts per take.
`take_folds` counts test appearances, including reuse across folds. Overlapping
windows and repeated loads make these observations dependent.

## Protocol

Regenerated temporal features from 47 existing recordings (41,672 body
frames) and ran 57 [direct forecast](../temporal.md#direct-motion-forecasts)
manifests with horizons 1, 2, 4, 8, 16, 32, 64 and 128. Each fit uses a
single scikit-learn regression tree with default parameters and random
state zero. Treat results as exploratory. We selected trees after a linear
fit extrapolated poorly on the held-out settings. Trees average observed
responses in each leaf, bounding predictions by training values.

- **chart** uses the [counterbalanced pilot](history.md) for Feedback,
  Pinwheel, Teletect PixSort and YUV Amplifier. Per program hold out the
  same rotation in both blocks, train on the other four loads and repeat
  for each rotation. The 180-frame period covers predecessor and target.
  Both blocks share seed 4 and familiar settings. A repeated pattern lets
  the model identify phase and learn the response for a particular frame.
- **fixed** adds Isotherm and YUV Phaser. For each program train on load A
  and test B, then reverse. The identical 45-frame source loop and six
  90-frame settings repeat twice. Passthru is separate in both experiments.
- **novel** uses the six fixed effects. Train on the first three settings
  of one load and test the last three of the other. Reverse both load roles
  and setting halves independently. After excluding the first 14 frames
  of each block, the half-open segments are [14,270) and [554,810) versus
  [284,540) and [824,1080). The settings split verifies exact vector
  separation. Use period 45 for fixed and novel.
- **film_seen** and **reset_seen** train on all six Feedback chart loads
  and test two continuous film loads or one 8,192-frame seed 6 recording
  respectively. **film_strict** and **reset_strict** instead train on the
  other three chart effects, excluding Feedback. No period is supplied.
  Mark settings every 90 frames except on the variable seed 6 schedule,
  where no boundaries are labelled.

The aggregate hides program differences. On novel Feedback settings the
average across horizons was 5.488 for planned versus 3.401 for persistence.
For seed 6 at 16 frames, excluding Feedback from training raised full
error from 1.472 to 2.539. Freeze these comparisons before testing fresh
programs, settings and clips. Report errors by program and setting transition
before using predicted motion to select parameters.

## Adaptive selection on fresh hardware captures

We froze the above baselines and tested a per-load selector that follows
the lowest cumulative absolute error. See [selection rules](../temporal.md#direct-motion-forecasts)
and [all results](adaptive.csv). The 57 original folds reproduced the
published baseline scores. The selector reduced error on novel settings
at one frame from 1.344 for persistence to 1.052. At 128 frames all 4,608
eligible forecasts there were issued before any feedback was available.

Seven new 1080p30 loads used a [native chart](playout.md) with target seed
31 and predecessor seed 37. Each had six 90-frame slots, guard 14, phase
length 16 and setting indices 0, 2, 1, 2, 5, 2 from the memory pilot.
Passthru used 1, 2, 3, 2, 5, 2. The Pi reused the cached recipe after
the first load. Doctor matched all 540 Passthru codes. Mean luma error
was 9.38 against the expected frame and 19.55 against either neighbour.
YUV Amplifier and YUV Phaser required automatic chroma exchange. All
3,780 body frames passed validity checks with no ambiguous landings.

Each fold used period 180 and scored 359 endpoints per load per horizon.
The first four effects from the chart experiment each trained on their
own six earlier loads (`fresh_seen`). Isotherm and YUV Phaser each used
all 24 earlier effect loads as training data (`fresh_unseen`). Both were
absent from those fits, though present in the original fixed study.
Passthru was evaluated separately against its six earlier loads.

| Fresh chart | Ahead | Persistence | Planned | Full | Adaptive |
|---|---:|---:|---:|---:|---:|
| Familiar effects | 1 | 4.111 | 0.764 | 0.760 | 0.789 |
| Familiar effects | 16 | 6.981 | 0.653 | 0.814 | 1.026 |
| Familiar effects | 128 | 8.522 | 0.782 | 0.981 | 3.644 |
| Held-out effects | 1 | 3.937 | 3.757 | 2.181 | 2.300 |
| Held-out effects | 16 | 6.220 | 3.718 | 3.440 | 3.629 |
| Held-out effects | 128 | 7.928 | 3.455 | 3.440 | 5.630 |

Full beat adaptive on average at every horizon for the held-out effects.
At 128 frames, 128 of 359 choices per take defaulted to persistence.
These short loads penalize cold starts. Only two effects were held out,
with one schedule each. Keep selection experimental. Next compare a
starting predictor chosen on training loads alone against persistence
on longer, independently seeded recordings before using it in planning.

## Training-informed starts on longer charts

Enable [training-only initialization](../temporal.md#direct-motion-forecasts)
to compare two policies against persistence-start adaptation. The
`selected` policy keeps the expert chosen by inner validation throughout
the run. The `initialized` policy uses that expert until the first
forecast has resolved, then adapts. [Results for all horizons](initialized.csv)
give equal weight to each test appearance. The last column lists the
distinct starting experts across the contributing folds. All 64 previous
manifests retained their published adaptive MAEs. Single-training-load
folds, including novel settings, fall back to persistence.

### Live test

We crossed two target/predecessor seed pairs (41/43 and 53/55) with two
orders of the six memory pilot settings. Each load used 24 slots of 90
frames with a 14-frame guard and 16-frame motion phases. Each six-slot
block visits each setting once. The orders below index settings from zero.

| Order | Block 1 | Block 2 | Block 3 | Block 4 |
|---|---|---|---|---|
| A | 2 1 0 4 3 5 | 1 4 2 5 0 3 | 4 5 1 3 2 0 | 5 3 4 0 1 2 |
| B | 1 0 2 5 3 4 | 0 5 1 4 2 3 | 5 4 0 3 1 2 | 4 3 5 2 0 1 |

Each effect had four new recordings. Feedback trained on its six original
chart loads with one load held out per inner fold. Isotherm used strict
transfer from the 24 original chart loads of four other effects with
one program held out per inner fold. Passthru used order A on both charts
and its six original training loads. All evaluations used period 180.

One Isotherm setup missed the write deadline and succeeded with the full
lead-in. The first seed 41 Passthru capture lost 14 frames despite zero
missed Pi flips. We excluded both failed attempts and repeated the same
conditions. Doctor matched all 4,320 reference codes on the accepted
Passthru pair. GPU feature extraction and evidence checks covered 21,600
valid body frames with no ambiguous landings.

### Error at 128 frames ahead

Prefixes of the same take share observations. The first 128 of 359, 899
or 1,979 eligible forecasts per take lack feedback. Each prefix therefore
contains the same cold-start predictions.

| Effect | Body frames | Adaptive | Selected | Initialized | Full |
|---|---:|---:|---:|---:|---:|
| Feedback | 540 | 2.433 | 1.616 | 1.642 | 1.537 |
| Feedback | 1,080 | 2.416 | 2.143 | 2.100 | 2.054 |
| Feedback | 2,160 | 1.846 | 1.744 | 1.702 | 1.681 |
| Isotherm | 540 | 5.624 | 3.657 | 3.814 | 3.657 |
| Isotherm | 1,080 | 4.461 | 3.675 | 3.738 | 3.675 |
| Isotherm | 2,160 | 3.884 | 3.527 | 3.556 | 3.527 |

Initialization reduced error on all eight effect recordings at this
horizon. The benefit shrinks as resolved forecasts accumulate. At 16
frames on Isotherm, initialization slightly increased error from 4.350
to 4.358. Full had the lowest average error at 128 frames on both
effects. Keep it as a fixed comparator. This test varied setting order
and imagery and used only two effects. It cannot establish an optimal
capture length or generalization to arbitrary new control vectors.
Retain short charts for screening and reserve longer recordings for
testing sustained behavior before a library-wide campaign.

See the [equal-budget parameter discovery replay](discovery.md) for a test of motion-guided sampling.
