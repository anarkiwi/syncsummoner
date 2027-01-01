# Interface contracts

Normative signatures shared across packages. Changing anything here is a
coordinated change; changing `aesthetics` is a version bump.

## Conventions

| Kind | Type |
| --- | --- |
| Frame | `np.ndarray (H, W, 3) float32` in `[0, 1]`, **RGB** |
| Frame stack | `np.ndarray (T, H, W, 3) float32` in `[0, 1]`, RGB |
| Audio | `np.ndarray (samples,) float32` plus `sr: int` |
| Scalar series | `np.ndarray (T,) float32` |
| Randomness | `np.random.Generator` passed by the caller |

OpenCV decodes BGR. Convert at the boundary. `aesthetics` never sees BGR.

`pyavermedia.capture` decodes the card’s uncompressed `YUYV` 4:2:2 frames.
See [hardware.md](hardware.md) for the recording formats.

## `pyvidcapturectl`

Capture 0.1.2 provides the frame clock, strip anchors, loop attribution,
registration and capture diagnostics. Its [offline decoder](https://github.com/anarkiwi/pyvidcapturectl/blob/main/docs/analysis.md)
stores integer presentation nanoseconds in schema 2 feature caches. Older
caches rebuild from the original recording and its sidecar on first use.
Syncsummoner adapts indexed rasters and classifies program styles.
Syncsummoner supplies trusted intervals from the wire log and stores the resulting
picks with its take. Keep absolute timestamps in integer nanoseconds. The clock
fit uses float32 offsets around an integer baseline. Recompute picks from the
original logs when comparing frame boundaries across versions. Seeded 1/f noise
also uses float32 samples, so keep archived stimuli for exact replay.

See the [synchronization guide](https://github.com/anarkiwi/pyvidcapturectl/blob/main/docs/synchronization.md)
for the evidence required by each alignment method.

## `pyvidaesthetics`

The compatibility path `syncsummoner.aesthetics` resolves to the same exported types.
Analyzer 0.5.1 supplies matched controls, settling windows, response fitting,
forecasts and synthetic motion. The float32 renderer includes its version in
stimulus keys. Keep archived source clips for exact replay and record the
analyzer version when comparing fitted profiles. Forecasting uses the
`forecast` extra. The isolated aesthetics installation excludes it.

```python
gabor_bank(*, n_orientations=4, n_scales=5, ksize=31) -> np.ndarray      # (S, O, ksize, ksize) float32
gabor_energy(frame, *, bank=None, n_orientations=4, n_scales=5) -> ChannelEnergy

@dataclass(frozen=True)
class ChannelEnergy:
    energy: np.ndarray        # (n_scales, n_orientations) float32, sums to 1
    concentration: float      # normalized Herfindahl of energy; 1.0 == all in one cell ("mud")
    peak: tuple[int, int]     # (scale, orientation) argmax

spectral_stats(frame) -> SpectralStats
@dataclass(frozen=True)
class SpectralStats:
    slope: float              # log-log radial power slope; natural scenes ~ -1.0..-1.4
    r2: float                 # goodness of the linear fit
    fractal_dimension: float  # (7 + 2*slope)/2 clamped to [1, 2]; preference peaks ~1.3-1.5

level_stats(frame) -> LevelStats
@dataclass(frozen=True)
class LevelStats:
    luma_mean: float
    luma_std: float
    chroma_mean: float        # mean sqrt(u^2+v^2) in YUV
    chroma_std: float
    clip_frac: float          # fraction of samples at 0.0 or 1.0
    illegal_frac: float       # fraction outside broadcast-legal 16/255..235/255
    colourfulness: float      # Hasler-Susstrunk

passthrough_distance(source, output) -> float   # 0.0 == identical; does this program do anything

motion_stats(prev, curr) -> MotionStats
@dataclass(frozen=True)
class MotionStats:
    framediff_energy: float
    flow_magnitude: float     # mean |flow|, px/frame
    flow_coherence: float     # |mean(flow)| / mean(|flow|); 1.0 == rigid translation

analyze_dynamics(series, *, fps) -> DynamicsResult
@dataclass(frozen=True)
class DynamicsResult:
    period_frames: float | None
    periodicity_strength: float   # peak autocorrelation outside lag 0, in [0, 1]
    winding_number: float | None  # cycles per frame, relative to fps
    stability: StabilityClass

class StabilityClass(enum.Enum):
    STATIC = "static"
    PERIODIC = "periodic"
    QUASIPERIODIC = "quasiperiodic"
    CHAOTIC = "chaotic"

winding_number(series, *, fps) -> float | None

information_content(series, *, rng, order=3, n_bins=16, edges=None) -> np.ndarray   # (T,) float32, -log2 P
entropy_rate(series, *, rng, order=3, n_bins=16) -> float
class SurprisalModel:
    def __init__(self, *, order=3, n_bins=16, rng): ...
    def fit(self, series) -> "SurprisalModel": ...
    def information_content(self, series) -> np.ndarray: ...

av_correlation(visual, audio_strength, *, visual_fps, audio_fps, max_lag_s=0.5) -> SyncResult
@dataclass(frozen=True)
class SyncResult:
    lag_s: float              # >0 means visual lags audio
    correlation: float

describe_clip(frames, *, fps, rng, source=None) -> ClipDescriptor
score_clip(descriptor, weights=None) -> float
@dataclass(frozen=True)
class ClipDescriptor:
    analyzer_version: str
    n_frames: int
    fps: float
    channel_energy: np.ndarray    # (n_scales, n_orientations) mean over frames
    concentration: float
    spectral_slope: float
    fractal_dimension: float
    levels: LevelStats            # means over frames
    motion: MotionStats           # means over frames
    dynamics: DynamicsResult
    information_content: np.ndarray  # (T,)
    passthrough_distance: float | None
```

`ScoreWeights` is a frozen dataclass of float weights with a documented default
instance; `score_clip` is a pure weighted aggregate over `ClipDescriptor`.

## `syncsummoner.device`

```python
class Transport:                     # wraps pyvmancer; the only module that imports it
    @classmethod
    def open(cls, *, serial=None, report=LOG.info, stall=None) -> "Transport": ...   # PortBusyError if the tty is held
    def programs(self) -> list[str]: ...
    def program_info(self, name=None) -> ProgramInfo: ...
    def load_program(self, name, hold=None) -> None: ...   # hold() brackets only the load command
    def set_param(self, index: int, value: float | bool) -> None: ...   # index 1..12
    def program_state(self) -> np.ndarray: ...   # (12,) int, 0..1023 combined
    def video_status(self) -> VideoStatus: ...
    def set_video_timing(self, timing: str) -> None: ...
    def transport_play(self) / transport_stop(self) / set_bpm(bpm) -> None: ...
    def close(self) -> None: ...

class Session:                       # settle timing, write rate limiting, state cache
    def __init__(self, transport, *, cc_budget_hz=CC_BUDGET_HZ): ...  # open-loop writes per second, no monitor to ack them
    def set_params(self, values: Mapping[int, float | bool]) -> None: ...  # one write per 1/cc_budget_hz, cached
    def park(self) -> None: ...      # drive every parameter to a known reference
    def load_program(self, name, *, park=True, link=None) -> None: ...  # returns once the device runs it
    def working_point(self, info, *, exclude=()) -> dict[int, float | bool]: ...
    def ensure_live(self, capture, *, require_motion=True) -> None: ...  # resyncs, then raises

class Capture:                       # long-lived; never reopened per sample
    def __init__(self, device="/dev/video0", *, width=720, height=576, fps=50): ...
    def __enter__ / __exit__
    def read(self) -> np.ndarray | None      # RGB float32 (H, W, 3)
    def wait_for_lock(self, timeout_s=10.0) -> bool   # a structured() frame arrives
    def wait_for_content(self, timeout_s=15.0) -> bool   # frames arrive AND move

class Recorder:                      # ffmpeg owns the card; the host touches no frame
    def __init__(self, device="/dev/video0", *, width, height, fps, mode=MJPEG, copyts=False): ...
    def command(self, path, *, seconds=None) -> list[str]     # -t is unusable under copyts
    def recording(self, path, *, seconds=None) -> ContextManager   # records for the block
    def timestamps(self, path) -> np.ndarray   # per-frame CLOCK_MONOTONIC capture times
inspect_luma(frames, *, start=0, every=4) -> TakeReport   # inspect_take over decoded luma
inspect_take(path) -> TakeReport   # picture/uniform counts, luma range, motion; .mostly_picture (load), .usable (render), .ever_structured (archive), .frozen
held(frames) -> (motion, frozen)   # consecutive-difference correlation; -1/2 for one picture plus noise
settle(recorder, transport, *, program, timing, timeout_s, probe_path) -> TakeReport  # transmitting() first, then the first probe with frames; SignalLostError / BlankTakeError
require_signal(transport, *, program, timing, when) -> VideoStatus   # brackets every pass; raises SignalLostError
transmitting(status, timing) -> bool | None   # hdmi_tx driving at the session timing; None when unreported

class Link:                          # the HDMI link out of the stimulus source host
    def down(self) / up(self) -> str: ...
    def quiet(self) -> ContextManager["Link"]: ...   # held down for a program load command
```

`ParamSpec` / `ProgramProfile` and the measurement record schema live in
`syncsummoner/device/profile.py` and are the serialization contract for
`profiles/`. `ParamSpec.measured` carries the measured value of each metric in
`fit.PROXY_METRICS` at every visited setpoint, parallel to `values`; the compose
proxy reads its objective back out of it rather than inferring it. A profile
written before those curves existed loads with `measured == {}` and composes off
the older inferences.

`ParamSpec.kind` (`boolean`, `quantized` with `steps` levels, `continuous`, `unused`)
is the program's own declaration: the `control_mode` and `value_labels` of its
`.vmprog` config payload, and nothing else. No slot index and no label carries a
meaning of its own. `ProgramInfo.from_json(data, declared)` takes the device's labels
from `data` and every kind from `declared` (a `program.ProgramConfig`); a slot
`declared` leaves out is `unused`. `Transport.program_info()` looks the declaration
up by device name in the default `program.Library` and raises
`device.declared.UndeclaredProgramError` when no single `.vmprog` declares the
program. `Session.working_point(info)` is each declared slot's initial value in
device units. `Transport.program_payload()` is the
unparsed `program info` reply, which `FrameArchive.commit(program_info=...)` and
`FrameArchive.annotate(...)` store under `archive.PROGRAM_INFO` in the archive
metadata, and `names.archived_specs(meta)` turns back into specs for a refit.

## `syncsummoner.program`

```python
Library.default() -> Library   # card copy, firmware .uf2, SDK and community sources, from SYNCSUMMONER_{CARD,FIRMWARE,SDK,COMMUNITY}
Library.find(name) -> Program  # device name, bare built-in name or program id; KeyError unless exactly one
model(name, library=None, *, config="hd_hdmi", source=None) -> ProgramModel   # source: "rtl" | "bitstream"
ProgramModel.params -> tuple[ParamDecl, ...]          # as declared
ProgramModel.field(pid) -> Field                      # the register bits the control lands in
ProgramModel.resolution() -> dict[int, tuple[int, ...]]   # bits read at all, every register free
ProgramModel.live(state=None, timing=None, *, gates=True) -> dict[int, Liveness]   # .live_bits, .gated_by
ProgramModel.step_matters(state, pid, a, b, timing=None) -> Step   # .matters: True | False | None, .how
ProgramModel.schedule(state=None, timing=None) -> dict[int, np.ndarray]   # one value per distinguishable setting
parse_state(model, spec, overrides=()) -> np.ndarray   # "initial", a preset name, or 12 values
predict.predict(model, start, plan, timing=None) -> dict[int, Prediction]   # .verdict live | dead | untested
Prediction.check(moved) -> str   # "contradiction: ..." when predicted dead but moved
```

`state` is twelve manual values; `None` is the declared initial values.
`Step.matters` is `False` by proof, `True` by a concrete witness, and `None` when
neither was found; `.how` says which. [program-model.md](program-model.md) describes the
method.

## `syncsummoner.probe`

```python
patterns.generate(name, *, width, height, frame_index=0, rng) -> frame
patterns.with_state_index(frame, index, *, bits=8, strip_px=8) -> frame   # gray-code edge strip
patterns.read_state_index(frame, *, bits=8, strip_px=8) -> int | None
patterns.crop_strip(frame, *, strip_px=8) -> frame

plans.oat(spec) -> Iterator[dict[int, float | bool]]
plans.sobol(spec, *, n, rng) -> Iterator[dict[int, float | bool]]
plans.tongue_raster(spec, pair, *, n) -> Iterator[dict[int, float | bool]]
plans.hysteresis(spec, index, *, n) -> Iterator[dict[int, float | bool]]

runner.run_plan(session, capture, plan, *, program, analyzer) -> list[MeasurementRecord]
fit.fit_profile(records, *, specs=None) -> ProgramProfile
fit.PROXY_METRICS: tuple[str, ...]        # kept per setpoint on ParamSpec.measured

behaviour.dwells(rows) -> list[Dwell]           # the native stream positions each fit reads
behaviour.behaviour(dwells, frames, *, loop, seed) -> Behaviour   # frames: position -> native
# Behaviour is (registered, pointwise): what a refit can only read off the frames.
# style is not per-program - it is a band over the whole library, from
# style.measured_styles(pointwise_by_program, labelled).

archive.FrameArchive(directory).scratch(program) -> Path        # record here, commit is a rename
FrameArchive.commit(program, key, video, rows, *, width, height, fps, ..., environment=None) -> dict
FrameArchive.has(program, key, stimulus=None) / .reader(program, key) / .dark(program, key)  # key.matches(meta)
archive.recorded_firmware(meta) -> str   # environment's firmware, else a name_firmware key's (or key_previous's)

store.ProgramKey.content_env(program, content, class_id) -> ProgramKey   # kind CONTENT_ENV
ProgramKey.matches(stored_meta) -> bool   # CONTENT_ENV: kind and material; other kinds: digest
store.content_material(content, class_id) -> "content:<digest>/env:<class id>"

program.content.content_digest(package, *, timing) -> str
program.content.resolve(library, name, *, timing, program_id=None) -> Resolved   # raises ContentError
program.content.supports(config, timing) -> bool
program.content.diff(old_library, new_library, *, timing) -> list[dict]
program.library.Library.of(paths) -> Library   # .uf2, .zip, card directory; .every keeps every copy

Transport.settings() -> list[{"k", "t", "v"}]   # the device's settings export, read back from the card
keying.session_keys(programs, *, environment, registry, library, found=False, settings=None,
                    reason="", program_ids=None) -> SessionKeys   # .key(program), .record()
keying.from_device(transport, programs, args, *, reason) -> SessionKeys
FrameReader.stream(*, start=0, count=None, width=None) -> Iterator[rgb24]  # ffmpeg scales
FrameReader.passes(*, width=None, native=()) -> Iterator[(scaled, full | None)]  # one decode

replay.replay(archive, *, analyzer, programs=None, jobs=None) -> dict[str, Replayed]   # a worker per program
replay.replay_program(archive, program, *, analyzer, loop) -> Replayed   # records, profile, behaviour, notes
replay.setpoints(reader, *, width) -> Iterator[(setpoint, params, frames)]   # GAP rows dropped

harvest.sweep_vectors(info, cover) -> list[dict]   # the model cover's full states, one parameter stepped at a time
harvest.sweep(session, base, vectors, *, config) -> list[Window]   # when each setpoint was held, and the state before it
harvest.attribute(times, windows, program, *, base) -> list[FrameRow]   # frame -> setpoint
harvest.harvest(archive, *, open_transport, recorder, player=None, link=None,
                programs=None, config=HarvestConfig(), plan=model_cover, session_factory=Session,
                retry_dark=False, keying=None) -> HarvestReport   # dark = no frame ever structured
# keying(transport, names) -> SessionKeys; None keys on name and firmware
harvest.control(session, recorder, transport, *, config) -> str   # Passthru control: "" only on a picture
harvest.rig_fault(session, recorder, transport, *, config) -> str   # "" unless gone, wrong route or a black Passthru
recorder.require_route(transport, *, program, route) -> int | None   # RouteError unless Vid Route Mode reads route
HarvestReport.summary() -> list[str]   # totals, each failed program with its error, the fault
```

## `syncsummoner.compose`

```python
features.analyze(video_path, audio_path, *, rng) -> Features
vocabulary.GESTURES: dict[str, Gesture]
planner.search(profiles, features, *, curve=Curve(), fps, seed) -> Score   # measured safe settings, one a bar
planner.Curve(follow, low, high, bars, quicken, passes, kind)   # design.md §12
planner.plan_automation(score, profiles, *, fps, gates) -> dict[int, Automation]   # what the render plays
render.device_programs() -> Offered                 # names the attached device offers, .authors enumerated
render.unknown_programs(programs, available) -> list[str]   # named but not offered; None checks nothing
# render_cuts lists again once when a name is missing, then raises UnknownProgramError
# before the first pass with both listings (count, authors, sample, near names), so
# firmware that moved under the archive costs no rig time.
# render_played: a load probe or take with no picture runs the Passthru control first;
# a failed control raises RigFaultError, a passing one reloads and retries the pass
# PASS_RETRIES times before BlankTakeError "the program outputs no picture".
score.Score  # timeline IR, YAML round-trip
render.render(score, source, out, *, passes=1) -> None
render.Rig(session, capture, playout, link=None)   # link is dropped across every program change
locktake.frame_plan(auto, *, fps, early_bias_s) -> PLAN array   # (target frame, param, value), first frame at or after t - bias, one per slot and frame
locktake.schedule(plan, state=None) -> PLAN array   # last write per (frame, slot), none repeating its slot's value
wire.Echoes()   # monitor receipts as acks: wait(want, since_ns) -> echo ns, or None once overdue
wire.Sender(write, *, echoes=None, encode=None)   # with echoes, one write in flight; an overdue one resent once, its row in resent()
wire.Poller(shell, *, interval_s, echoes=None)   # feeds echoes every reply; polls back to back while a write waits
wire.echoed(sends, receipts, reads, cc_map, *, read_errors=None) -> (n, 2) ns   # when the device took each write; NaN unechoed
evidence.landed(plan, sends, ticks, times, delta, seen=None, *, echo=None, resent=None) -> Landed   # landed = realized frame
evidence.realized(rows, start, frames) -> (frames, 12)   # the state each clip frame actually held
locktake.locked_take(rig, recorder, out, *, program, seconds, config, plan, working, load) -> Record  # every write sent for its frame
locktake.take_evidence(take, *, program, clip, config, names=None, predict=True, found=None, features=None, source=None) -> evidence.Evidence   # the three links; steps judged by the program model; .ok is the hard check
judge.judge_take(take, *, clip, config, program=None, score=None, source=None, features=None, predict=True, workers=None) -> judge.Judged   # one attribution handed to evidence, picture and take check
decoded.features(path, spec=Spec(), *, workers=None, ffmpeg="ffmpeg", store=True) -> decoded.Features   # one decode per recording, cached beside it (docs/judging.md)
evidence.send_time(frames, ticks, times, delta) -> ns   # half a frame before the instant each frame's write must precede
```
