# Which settings benefit from repeat capture?

Keep the single Sobol pass as the default. Pinwheel benefited from
selective repeats on this chart, particularly when two recordings were
already available. Feedback was sensitive to which load supplied the
reference. Isotherm already had very small errors. These results do not
support scheduling a second sweep across the library.

## Select settings

Use the [discovery chart protocol](discovery.md) with one distinct
control vector per slot. The tool returns zero-based indices in the
first recording, highest priority first. Ties keep input order.

```sh
syncsummoner repeats A.temporal.npz --period 90 --guard 14 --count 8
syncsummoner repeats A.temporal.npz --second B.temporal.npz --period 90 --guard 14 --count 8
```

- **Isolation** ranks each response by its mean absolute distance to its
  nearest other response on the first load. A rare response can be stable.
  This is a hypothesis about where repeats might help.
- **Disagreement** ranks by mean absolute difference between two loads of
  the same setting after aligning by the complete control vector.

Both use settled motion and source-relative changes over six spans.
`extra_slots` gives the cost of bringing selected settings to three
observations. The command recommends settings and leaves the device,
capture schedule and stored profiles unchanged.

## Audit against an independent load

Supply enough full recordings to reach four in total. The last one is
reserved for evaluation. Only A, or A and the explicit second load B,
can affect the priority order.

```sh
syncsummoner repeats A.temporal.npz --period 90 --guard 14 --count 8 \
  --audit B.temporal.npz C.temporal.npz D.temporal.npz
syncsummoner repeats A.temporal.npz --second B.temporal.npz \
  --period 90 --guard 14 --count 8 --audit C.temporal.npz D.temporal.npz
```

The baseline estimate is A alone or the mean of A and B. Each selected
setting uses the componentwise median of A, B and C. The reported error
is the mean absolute difference from D over **all** settings. Uniform
selection has an exact expected error. Each setting is included with
probability count divided by pool size, so its expected error is the
corresponding weighted average of its baseline and median errors.
The `all` comparator uses the median for every setting. Improved and
worsened counts refer to the selected settings only.

## Live pilot

The two original [discovery](discovery.md) sweeps were A and B. Two
fresh loads per program used the same 32 settings in separate permutations
from NumPy default_rng seeds 2 and 3 for C and D. The Pi replayed chart
67. Passthru missed its initial setup deadline and passed with the full
lead-in on retry. Doctor verified 2,880 reference codes. All seven
accepted new recordings passed temporal checks across 20,160 body frames.

Motion MAE in digital levels, lower is better. Each row compares eight
selected settings with eight chosen uniformly. The slot total includes
the initial sweep or sweeps and excludes evaluation. Repeating every
setting to three observations costs 96 slots.

| Program | Priority | Slots | Baseline | Uniform | Selective | All |
|---|---|---:|---:|---:|---:|---:|
| Feedback | Isolation | 48 | 0.4537 | 0.5104 | 0.5546 | 0.6808 |
| Pinwheel | Isolation | 48 | 0.0441 | 0.0382 | 0.0356 | 0.0204 |
| Isotherm | Isolation | 48 | 0.00200 | 0.00206 | 0.00207 | 0.00225 |
| Feedback | Disagreement | 72 | 0.5040 | 0.5482 | 0.6864 | 0.6808 |
| Pinwheel | Disagreement | 72 | 0.0273 | 0.0256 | 0.0240 | 0.0204 |
| Isotherm | Disagreement | 72 | 0.00193 | 0.00201 | 0.00207 | 0.00225 |

On Feedback, isolation improved six settings. Errors on settings 14 and
29 increased from 5.505 and 0.349 to 9.364 and 1.522, outweighing those
gains. A median can hide a response that depends on previous controls.

[All results](repeats.csv) include budgets of 4, 8 and 16 settings and
the separate spatial check from the discovery study. Order 0123 is the
primary comparison. Other rows rotate the same four loads through the
roles and share observations. For Pinwheel, disagreement beat uniform
selection in both domains for all four rotations at all three budgets.
The absolute differences were small. Only three programs and one chart
were tested. Replaying subsets of complete sweeps preserves intervening
settings, so a short physical repeat sequence could behave differently.
The next useful check on Feedback is to hold the target and stimulus
constant and vary only the predecessor of settings 14 and 29.
