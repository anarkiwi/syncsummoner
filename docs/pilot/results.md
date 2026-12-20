# Paired stimulus pilot

**Keep the E2 library.** For parameter discovery, repeat the same input across
a control pair. For ranking visual intensity, test a supplementary chart on
selected programs. The pilot gives little support for a library-wide recapture.

[Settings and controls](settings.csv) · [Intensity and flags by exposure](intensity.csv) · [Chart generation](../temporal.md#structured-stimulus-pilot)

## Predicting settings on held-out footage

Lower mean absolute rank error is better. The combined score gives E2 half
the weight and the two charts one quarter each.

| Program | E2 | Fixed noise | Both charts | Combined |
| --- | ---: | ---: | ---: | ---: |
| Isotherm | 0.330 | 0.321 | 0.201 | 0.263 |
| Pinwheel | 0.232 | 0.241 | 0.241 | 0.196 |
| YUV Phaser | 0.241 | 0.321 | 0.219 | 0.201 |
| czartroniks/Feedback | 0.304 | 0.304 | 0.371 | 0.330 |
| teletect/Teletect PixSort | 0.188 | 0.196 | 0.290 | 0.223 |
| **Mean** | **0.259** | **0.277** | **0.264** | **0.243** |

Combining the measurements reduced error by 6.2% overall, equivalent
to 0.11 rank positions out of seven. The gain was larger on the colour
excerpt (0.264 to 0.237) than on the near-monochrome excerpt (0.254
to 0.248). Leaving one program out at a time gave improvements from
0.003 to 0.029. Three wins and two losses give an exploratory two-sided
sign test p-value of 1.0. Five programs and two related excerpts are too
few to establish a general improvement.

E2 plus either single seed at equal weight scored 0.247 and 0.246.
Replacing the chart with another noise exposure scored 0.271. The
combined predictor improved ranking by colour difference (0.284 to
0.247) and worsened ranking by structural difference (0.255 to 0.277).
A single score hides that distinction.

Repeatability also depended on content. Mean absolute between-round
rank error was 0.043 for colour E2 and 0.014 for either colour chart.
For monochrome it was 0.029 for E2 and 0.064 and 0.050 for the charts.
Feedback alone had 0.393 repeat error on the near-monochrome excerpt.
Test a common history reset and longer decay windows before using
Feedback rankings.

## Detecting control responses

Different E2 shots can mimic a change even when the control has no effect.
For each contrast, average the signed intensity change over the two
rounds, then take its absolute value. Average the resulting magnitudes
over the control pairs and then equally across variants in a family.

| Input | Mean apparent change on four Passthru controls | Mean across six expected no-ops | Separation AUC |
| --- | ---: | ---: | ---: |
| E2 varying by setting | 0.021915 | 0.017843 | 0.546 |
| Fixed E2 shot | 0.000050 | 0.000075 | 0.907 |
| Repeated chart | 0.000032 | 0.000077 | 0.940 |

AUC counts how often one of the 18 intended changes exceeds one of the
six expected no-ops within a stimulus, counting ties as half. The other
two negative controls were Isotherm contour width within one quantized
bin and Feedback blend within one key mode. These are hypotheses from
control usage, especially for stateful Feedback. The six pairs are
concentrated in three programs. Active controls can be gated or produce
little change on a particular input. This comparison cannot certify
new live parameters.

For example, the two colour charts showed a reproducible YUV Phaser
V Flip change of +0.041 and +0.038. The fixed colour noise change was
below 0.0001 and the colour excerpt showed −0.002. Conversely, PixSort
threshold changed intensity by −0.008 on fixed colour noise and −0.004
on the colour excerpt, with little response on the colour charts.
Matching content helps isolate responses. Predicting their direction
on different footage remains harder.

## Capture cost and checks

Each colour treatment takes 45 frames for noise or 55 for a chart.
At 30 fps this gives a theoretical 2,400 or 1,964 settings per hour
before loads and recording overhead. Adding both charts to E2 costs
155 frames per setting per treatment, 3.44 times the original playout.
Start with the existing measurements and one additional chart where colour
response matters. Validate on independent footage before scaling.

All six accepted sessions recovered 7,840 frames each. There were no
missed flips, ambiguous frames, driver errors or signal losses. All 382
scheduled changes landed without a late or missing write. One earlier
Pinwheel attempt stopped before measurement when the offset arrived too
late. The remaining runs used the available 800-frame lead-in by extending
the clock acquisition allowance for this experiment. YUV Phaser's dry
lead-in identified exchanged chroma and the decoder corrected it. The
rig returned to Passthru and its doctor comparison was unchanged.

Of 960 scored windows, 930 passed the effect gates. YUV Phaser triggered
10 flash flags on monochrome charts. Feedback triggered 14 flash flags,
including eight on the held-out excerpts, and six static flags, five
of which also flagged blank. Treat the recordings as potentially flashing.
The primary analysis includes flagged observations. Restricting comparison
to settings passing every window retained 33 of the 40 effect settings
and gave 0.242 for E2 and 0.211 combined.

## What was tested

Videopi played one 1080p30 panel through Videomancer firmware 1.0.2.
Each program saw eight states twice. The four adjacent pairs each varied
one control. Each block held one setting for 490 frames. The ten exposures
rotated by one place per setting and ran in reverse order on the second
pass. The setting sequence was unchanged. This balances early and late
positions within a block. It cannot eliminate state carried across cuts.

| Exposure | Frames | Scored interval, zero-based and end exclusive |
| --- | ---: | --- |
| E2 noise, seed 4, shot indexed by setting | 45 | [14, 45) |
| Fixed noise, same E2 shot 8 for every setting | 45 | [14, 45) |
| Structured chart, seed 4 or 5 | 55 | [19, 50) |
| Each held-out excerpt | 45 | [14, 45) |

Each synthetic exposure ran in monochrome and colour. The chart used
14 guard frames and five each for stillness and post-cut decay. The noise
came from the archived E2 clips. All stimuli passed through the same
timecoded H.264 encode. The noise had an additional prior encode in its
archive, while the charts were generated directly. The held-out excerpts
were 45 frames beginning
at frame 5000 of the near-monochrome v8 source and frame 9600 of the
colour v8 master. These are related materials. The second already
contains effects. Neither represents a collection of independent films.

The measurement uses the project's [effect intensity](../design.md#11-effect-intensity-and-safety)
at 480 × 268 after cropping the strip. Each scored interval requires all
31 frames attributed under the intended state, without clock ambiguity
or driver errors. The flash and static flags here concern these intervals
only. They do not certify playback of the surrounding footage.

Within each program and round, rank the eight settings separately for
each stimulus. Match monochrome to the first excerpt and colour to the
second. Average absolute rank differences divided by seven, weighting
programs, excerpts and rounds equally. Ties share a midrank. Combinations
rank their weighted sums again. Passthru provides negative controls and
does not contribute to prediction error.

The round-zero exposure order starts with E2 monochrome, chart 4 colour,
fixed monochrome, chart 5 colour, film A, E2 colour, chart 4 monochrome,
fixed colour, chart 5 monochrome and film B. Rotate left by the zero-based
setting index. Both rounds use the same assignment of shots to settings.
Flag columns in the intensity table list the affected exposures.

Local program references at capture time are shown below. These identify
the host files and do not attest to the bytes on the FPGA.

| Program | Version | Content digest |
| --- | --- | --- |
| Isotherm | 1.0.1 | `6cb4d44402fe1741` |
| Pinwheel | 1.0.3 | `e230255ea56375b3` |
| YUV Phaser | 1.0.1 | `9d101a0eeb94c829` |
| Feedback | 1.0.1 | `a85bcbe9830701ee` |
| Teletect PixSort | 0.4.3 | `fe6e656a3a77cd4b` |
| Passthru | 1.0.1 | `88229f98506aec85` |
