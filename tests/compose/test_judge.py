"""A finished take judged offline: one decode and one attribution handed to every judgement."""

# pylint: disable=missing-function-docstring

import json
import types

import numpy as np
import pytest

from syncsummoner import naming
from syncsummoner.compose import judge as J
from syncsummoner.compose import locktake
from syncsummoner.compose.evidence import LANDED
from syncsummoner.compose import takecheck as T
from syncsummoner.compose.cut import Cut
from syncsummoner.compose.score import Layer, Score, Section
from syncsummoner.device.recorder import TakeReport
from syncsummoner.probe import decoded

CONFIG = types.SimpleNamespace(strip_px=8, bits=16, ffmpeg="ffmpeg")
SCORE = Score(
    duration=4.0,
    fps=30.0,
    sections=[Section(0.0, 2.0, "A"), Section(2.0, 4.0, "B")],
    layers=[Layer("Other", 0, []), Layer("Teletext", 1, [])],
)


class Proof:
    """Evidence that holds, as far as judging reads it."""

    ok = True
    program = "test"
    loaded = {"ok": True, "want": [512] * 12}
    landed = types.SimpleNamespace(rows=np.empty(0, LANDED))

    def lines(self):
        return ["proven"]

    def schedule(self):
        return []

    def to_json(self):
        return '{"ok": true}'


@pytest.fixture(name="stubbed")
def stubbed_fixture(monkeypatch):
    seen = {"decoded": [], "check": None}
    luma = np.arange(20, dtype=np.uint8).reshape(20, 1, 1).repeat(4, axis=1)
    found = types.SimpleNamespace(
        picked=np.array([5, 7, 9]),
        per_frame=2,
        first_capture=4,
        summary=lambda: "3/3 clip frames attributed",
    )

    def features(path, spec, **kw):
        seen["decoded"].append((str(path), spec, kw.get("workers")))
        return decoded.Features({"luma": luma, "codes": np.zeros(20, np.int64)}, str(path))

    def evidence(take, **kw):
        seen["evidence"] = (str(take), kw)
        return Proof()

    def check(score, cuts, takes, clip, **kw):
        seen["check"] = (score, cuts, dict(takes), clip, kw)
        return T.CheckReport(cuts=list(cuts))

    monkeypatch.setattr(J.decoded, "features", features)
    monkeypatch.setattr(J, "attribute_take", lambda take, **kw: seen.update(attributed=kw) or found)
    monkeypatch.setattr(locktake, "take_evidence", evidence)
    monkeypatch.setattr(J, "check_takes", check)
    monkeypatch.setattr(
        J, "inspect_luma", lambda frames, start: seen.update(start=start) or TakeReport(frames=3)
    )
    return seen, found


def test_a_take_is_decoded_attributed_and_proven_once(tmp_path, stubbed):
    seen, found = stubbed
    take = tmp_path / "take.mkv"
    judged = J.judge_take(take, clip="clip.mkv", config=CONFIG, program="Teletext", workers=3)
    assert [(p, w) for p, _, w in seen["decoded"]] == [(str(take), 3), ("clip.mkv", 3)]
    assert seen["attributed"]["features"].key == str(take)
    _, kw = seen["evidence"]
    assert kw["found"] is found and kw["features"].key == str(take) and kw["source"].key == "clip.mkv"
    assert seen["start"] == 4 and seen["check"] is None and judged.check is None
    assert json.loads(naming.evidence_path(take).read_text(encoding="utf-8")) == {"ok": True}
    assert not J.check_path(take).exists()
    assert judged.lines() == [
        "3/3 clip frames attributed",
        "proven",
        f"Teletext: picture {TakeReport(frames=3)}",
    ]


def test_a_take_judged_with_its_score_is_checked_on_every_section(tmp_path, stubbed, monkeypatch):
    seen, found = stubbed
    take = tmp_path / "take.mkv"
    monkeypatch.setattr("syncsummoner.device.wire.load_wire", lambda path: {"program": np.array("Teletext")})
    source = decoded.Features({}, "given")
    judged = J.judge_take(take, clip="clip.mkv", config=CONFIG, score=SCORE, source=source)
    assert judged.program == "Teletext" and len(seen["decoded"]) == 1
    played, cuts, takes, clip, kw = seen["check"]
    assert [layer.program for layer in played.layers] == ["Teletext"]
    assert cuts == [Cut(0.0, 2.0, "Teletext"), Cut(2.0, 4.0, "Teletext")]
    assert takes == {"Teletext": take} and clip == "clip.mkv"
    assert kw["attributions"]["Teletext"] is found.picked and kw["source"] is source
    assert json.loads(J.check_path(take).read_text(encoding="utf-8")) == {"lines": [], "failed": []}


def test_one_program_plays_its_own_layer_or_the_first():
    played, cuts = J.one_program(SCORE, "Pinwheel")
    assert played.layers[0].program == "Pinwheel" and played.layers[0].index == 0
    bare, whole = J.one_program(Score(duration=3.0, fps=30.0), "Pinwheel")
    assert bare.layers[0].gestures == [] and whole == [Cut(0.0, 3.0, "Pinwheel")]
    assert len(cuts) == 2


def test_temporal_sidecar_uses_the_attributed_source_and_corrects_chroma(tmp_path, stubbed, monkeypatch):
    _, found = stubbed
    found.source_offset = 2
    found.ambiguity = np.zeros(10, dtype=int)
    found.ambiguity[9] = 1
    take = tmp_path / "take.mkv"
    src = np.zeros((6, 3, 1, 1), np.uint8)
    src[3, 1] = 110
    out = np.zeros((10, 3, 1, 1), np.uint8)
    out[7, 2] = 110
    monkeypatch.setattr(J.chroma, "exchanged", lambda _: True)
    clip = tmp_path / "chart.ssr"
    clip.with_suffix(".ssr.stimulus.json").write_text(
        json.dumps({"stimulus": {"seed": 4}, "raster": {"predecessor_seed": 0}}), encoding="utf-8"
    )
    J.judge_take(
        take,
        clip=clip,
        config=CONFIG,
        program="test",
        temporal="cpu",
        source=decoded.Features({"small": src, "times": np.arange(6) / 30}, "source"),
        features=decoded.Features({"small": out, "luma": out[:, 0]}, "output"),
    )
    with np.load(f"{take}.temporal.npz") as result:
        np.testing.assert_array_equal(result["source_frame"], [2, 3, 4])
        assert str(result["source_seed"]) == "4" and str(result["predecessor_seed"]) == "0"
        np.testing.assert_array_equal(result["initial"], [512] * 12)
        np.testing.assert_array_equal(result["planned"], np.zeros((3, 12)))
        np.testing.assert_array_equal(result["capture"], [5, 7, 9])
        np.testing.assert_array_equal(np.asarray(result["changes"])[1, 2], 0)
        np.testing.assert_array_equal(np.asarray(result["changes"])[1, 1], [0, 110, 0])
        assert np.isnan(np.asarray(result["changes"])[2]).all()


def test_landing_codes():
    rows = np.zeros(4, dtype=LANDED)
    rows["first"] = [2, 2, 3, 6]
    rows["last"] = [2, 2, 4, np.iinfo(np.int64).max]
    rows["param"] = [1, 12, 2, 3]
    np.testing.assert_array_equal(J.landing_codes(rows, 8), [0, 0, 2049, -1, -1, 0, -1, -1])


def test_planned_controls_are_causal_even_for_overlapping_and_out_of_order_writes():
    proof = Proof()
    rows = np.zeros(7, dtype=LANDED)
    rows["target"] = [3, 0, 0, -1, 0, 2, 4]
    rows["param"] = [1, 1, 12, 1, 1, 12, 1]
    rows["value"] = [100, 0, 1023, 234, 345, 10, 234]
    rows["sent"] = -1
    proof.landed = types.SimpleNamespace(rows=rows)
    planned = J.planned_controls(proof, 4)["planned"]
    assert planned.dtype == np.int64
    expected = np.zeros((4, 12), dtype=np.int64)
    expected[0, 0], expected[0, 11] = -167, 511
    expected[2, 11], expected[3, 0] = -1013, -245
    np.testing.assert_array_equal(planned, expected)
    rows["landed"], rows["sent"], rows["wire"] = 1, 1, 0
    np.testing.assert_array_equal(J.planned_controls(proof, 4)["planned"], expected)
    rows["param"][0] = 0
    with pytest.raises(J.EvidenceError):
        J.planned_controls(proof, 4)
    proof.loaded = {"ok": False}
    assert not J.planned_controls(proof, 4)


class Aligned:
    """Known frame ownership for parallel sidecar tests."""

    source_offset = 0
    ambiguity = None
    per_frame = 1
    picked = np.arange(257)

    def __init__(self, take):
        self.take = take

    def record(self):
        return {"take": self.take}


def _configure_aligned(_verbosity):
    def judge(take, *, clip, features, source, temporal, **_options):
        assert temporal is None
        assert features.key == take and source.key == clip
        return types.SimpleNamespace(
            found=Aligned(take), proof=Proof(), check=None, report=TakeReport(frames=257), lines=list
        )

    J.judge_take = judge


def test_parallel_temporal_uses_each_take_and_keeps_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    takes = ["still.mkv", "changing.mkv"]
    times = np.arange(257) / 30
    small = np.zeros((len(times), 3, 1, 1), np.uint8)

    def decode(path, *_args, **_kwargs):
        planes = small.copy()
        if path == takes[1]:
            planes[1::2] = 255
        return decoded.Features({"times": times, "small": planes}, path)

    monkeypatch.setattr(J, "configure", _configure_aligned)
    monkeypatch.setattr(decoded, "features", decode)
    options = {
        "config": CONFIG,
        "source": "source",
        "score": None,
        "program": "test",
        "predict": False,
        "temporal": "auto",
    }
    results = J.judge_takes(takes, options, jobs=2)
    assert [report["frame_line"]["take"] for report in results] == takes
    for take, result, change in zip(takes, results, (0, 255)):
        assert result["lock"] == "ok"
        with np.load(f"{take}.temporal.npz") as stored:
            assert str(stored["take_key"]) == take
            np.testing.assert_array_equal(np.asarray(stored["changes"])[1:, 1:], change)


def test_structured_judge_uses_clip_frames_only(tmp_path, stubbed):
    from syncsummoner.compose.stimulus import Stimulus

    _, found = stubbed
    clip = tmp_path / "source.ssr"
    record = Stimulus(1, 32, 32, shot_frames=10, structured=2, phase=1).key()
    (tmp_path / "source.ssr.stimulus.json").write_text(json.dumps(record), encoding="utf8")
    found.picked = np.arange(0, 20, 2)
    found.ambiguity = None
    judged = J.judge_take(tmp_path / "test.mkv", clip=clip, config=CONFIG, program="Teletext")
    assert judged.report.frames == 6 and len(judged.windows) == 1
    assert judged.report.picture == 0
