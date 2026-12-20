# Additional effect targets

Pass optional per-bar quantiles to `syncsummoner.compose.planner.search` in Python.
For example, favour colour departure and preserve luma structure throughout a score.

```python
edges = planner.bar_edges(features.audio.downbeats, features.duration or features.audio.duration)
bars = len(edges) - 1
score = planner.search(profiles, features, targets={"colour": [1.0] * bars, "structure": [0.0] * bars})
```

Each dimension contributes its absolute quantile error alongside the intensity
curve, with equal weight. Ranks pool all safe settings for the selected stimulus.
Every selected dimension must be a finite scalar on every safe setting.
Use `output_ti` for measured motion on that stimulus. It includes source motion.
The requested curves are stored in score metadata under `targets`.
Omitting them keeps the intensity-only objective and score format.

The CLI reads the same mapping with `compose --targets goals.json`.
For a four-bar piece, a colour build with a steady structure target looks like this.

```json
{"colour": [0, 0.25, 0.5, 1], "structure": [0.1, 0.1, 0.1, 0.1]}
```

The nearest setting is found once per program and bar. The route keeps the
cheapest two predecessor programs per run, since the only forbidden transition
is staying on the same program. This takes linear time in programs per run.
A future cost that depends on both endpoints will need a different recurrence.
