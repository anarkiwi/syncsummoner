"""Equal-budget motion discovery on two independent loads."""

# pylint: disable=missing-function-docstring

import json

import numpy as np
import pytest

from syncsummoner import cli
from syncsummoner.compose.discovery import compare, propose, score


def _take(root, name, order, **extra):
    levels = np.repeat(order, 6)
    n = len(levels)
    controls = np.zeros((n, 12), int)
    controls[:, 0] = levels
    changes = np.zeros((n, 3, 3))
    changes[:, 1:] = levels[:, None, None]
    fields = {
        "version": 2,
        "program": "echo",
        "source_key": "chart",
        "take_key": name,
        "evidence_ok": True,
        "times": np.arange(n) / 30,
        "source_frame": np.arange(n),
        "valid": np.ones(n, bool),
        "spans": [1, 2],
        "breaks": np.zeros(n, bool),
        "landings": np.zeros(n, int),
        "initial": controls[0],
        "planned": np.diff(controls, axis=0, prepend=controls[:1]),
        "changes": changes,
        "longer": changes[:, None],
    }
    path = root / (name + ".npz")
    np.savez(path, **(fields | extra))
    return path


def test_repeat_alignment_and_budget(tmp_path, capsys):
    order = [0, 100, 1, 2, 50, 60]
    a = _take(tmp_path, "a", order)
    b = _take(tmp_path, "b", order[::-1])
    assert (
        cli.main(
            ["discovery", str(a), str(b), "--period", "6", "--guard", "1", "--prefix", "2", "--count", "2"]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["sobol"]["additions"] == [2, 3]
    assert report["guided"]["repeat_error"] == 0
    assert report["guided"]["identified"] == 2
    assert len(set(report["guided"]["additions"])) == 2
    assert report["guided"]["coverage_error"] < report["sobol"]["coverage_error"]
    assert report["guided"]["novelty"] > report["sobol"]["novelty"]


def test_independent_scoring():
    repeat = np.array([[0, 0], [4, 4], [1, 3], [2, 4]])
    first = repeat.copy()
    first[2] += 2
    metrics = score(first, repeat, 2, np.array([2]))
    assert metrics["novelty"] == 2
    assert metrics["repeat_error"] == 2
    assert metrics["coverage_error"] == 0.75
    assert metrics["identified"] == 0
    assert metrics["diversity"] == pytest.approx(8 / 3)


def test_tied_predictions_preserve_candidate_order():
    states = np.arange(6)[:, None]
    assert propose(states, np.zeros((2, 2)), 3).tolist() == [2, 3, 4]
    with pytest.raises(ValueError, match="distinct"):
        propose(states * 0, np.ones((2, 2)), 1)
    with pytest.raises(ValueError, match="candidate"):
        propose(states, np.ones((2, 2)), 5)


def test_reject_incomparable_loads(tmp_path):
    order = [0, 1, 2, 3]
    a = _take(tmp_path, "a", order)

    def run(b, guard=1, count=1):
        return compare(a, b, period=6, guard=guard, prefix=2, count=count)

    b = _take(tmp_path, "b", order)
    with pytest.raises(ValueError, match="distinct takes"):
        run(a)
    with pytest.raises(ValueError, match="complete periods"):
        run(b, guard=4)
    with pytest.raises(ValueError, match="reserve"):
        run(b, count=2)
    with pytest.raises(ValueError, match="settings"):
        run(_take(tmp_path, "mismatch", [0, 1, 2, 4]))
    with pytest.raises(ValueError, match="settle"):
        run(_take(tmp_path, "late", order, landings=np.ones(24, int)))
    with pytest.raises(ValueError, match="repeated"):
        run(_take(tmp_path, "different", order, changes=np.arange(216).reshape(24, 3, 3)))
