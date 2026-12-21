# Native chart playback and controlled history sweeps

Use a structured chart for repeated, phase-aligned motion at 1080p30.
The host builds two RGB565 images per seed and a small table of shifts.
The Raspberry Pi player reads the recipe into memory and builds each scanout
frame in its read-ahead thread. It wraps each row and writes the Gray-coded
strip using the absolute source frame, including when starting inside a span.
No video encoder, decoder or intermediate movie is used for this path.

## Generate a controlled pair

```sh
syncsummoner --stall 45 probe timecode --synthetic 4 --colour full \
  --structured 14 --phase-frames 16 --shot-frames 90 --periods 6 --out same.ssr
syncsummoner --stall 45 probe timecode --synthetic 4 --colour full \
  --structured 14 --phase-frames 16 --shot-frames 90 --periods 6 \
  --predecessor-seed 17 --out varied.ssr
```

The first period of each pair is the predecessor. The second is the
target. Both runs present identical target pixels and identical lead
sections. Each chart repeats through its leads, with the base seed used
outside the body. The strip wraps at 16 bits. Give the guard at least
13 frames plus the measured settle. The example allows one frame of settle.

Keep each `.ssr.stimulus.json` beside its recipe. The player checks the
remote digest, sends gzip-compressed chunks only on a miss and verifies
the expanded file. The Pi caches one recipe in tmpfs separately from the
last video. The player binary and control traffic are separate. Host analysis
scales only distinct tile/shift pairs and indexes those pictures by frame.
The reference is exact at the RGB565 scanout boundary. HDMI conversion,
sampling and capture compression can all affect recorded pixels.

To check a paired monochrome and colour stimulus with `probe pair`, generate
both recipes with the same timing and seeds. The check requires identical
tile and shift schedules. An RGB565 word counts as neutral if some 8-bit
grayscale value encodes to that word. Rounding the 5-bit red and blue and
6-bit green separately can introduce chroma after decoding.

Use `.mkv` for film, moving noise, fixed texture shots, other frame rates
or comparisons requiring the original encoded stimulus. Native charts have
different quantization and lead imagery. Keep those profiles separate.

## Balance the parameter history

Start from a sweep plan with measured settle and distinct control vectors.
Choose a target setpoint and at least two predecessors. Generate exactly two
periods per predecessor. For each chart, create separate plans with the same
setpoint numbers and order.

```sh
syncsummoner probe sweep predecessors original.json --source same.ssr \
  --takes same --target 2 --predecessors 0 1 5
syncsummoner probe sweep predecessors original.json --source varied.ssr \
  --takes varied --target 2 --predecessors 0 1 5
```

Each `load-N` directory contains one ordinary sweep plan. Run
[the capture and collection workflow](../workflow.md) separately on each
plan and use one archive per load and condition. The three rows play
`0 2 1 2 5 2`, `1 2 5 2 0 2` and `5 2 0 2 1 2`. Every predecessor occurs
once in each position. The profiles have intentionally different setpoint
orders. Compare by vector and phase. The identical-order repeat gate
requires its own matched captures.

## Verify the display path

Record a Passthru sweep on each recipe and keep the lock, V4L2 and
attempt sidecars. After collection, run the offline check on the recording.

```sh
syncsummoner device doctor --reference same.ssr --takes same/load-0/take-Passthru-00.mkv
```

Doctor checks the recorded recipe digest when available and reads the strip
of every attributed body picture. Missing or incorrect codes fail the check.
For interior frames, the mean absolute luma error at 96 × 54 must be smaller
against the expected source than against either adjacent frame. This checks
aggregate timing and cannot distinguish identical pictures during a hold.
Use the standard `--takes` checks for effects that transform the picture.
