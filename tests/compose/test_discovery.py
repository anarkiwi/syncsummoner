"""Equal-budget motion discovery on two independent loads."""

# pylint: disable=missing-function-docstring

import json
from itertools import combinations

import numpy as np
import pytest

from syncsummoner import cli
from syncsummoner.compose.discovery import compare, propose, repeat_errors, repeats, score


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


@pytest.mark.parametrize("paired", [False, True])
def test_selective_error_matches_exhaustive_uniform_budget(paired):

    rng = np.random.default_rng(5)
    a, b, c, test = rng.uniform(size=(4, 6, 9))
    chosen = np.array([1, 3])
    actual = repeat_errors([a, b, c, test], chosen, paired=paired)
    baseline = (a + b) / 2 if paired else a
    expected = np.sort([a, b, c], axis=0)[1]

    def loss(indices):
        predicted = baseline.copy()
        predicted[list(indices)] = expected[list(indices)]
        return np.mean(abs(predicted - test))

    assert actual["selective"] == pytest.approx(loss(chosen))
    assert actual["uniform"] == pytest.approx(np.mean([loss(k) for k in combinations(range(6), 2)]))
    assert actual["all"] == pytest.approx(loss(range(6)))
    assert actual["baseline"] == pytest.approx(loss([]))


def test_repeat_selection_uses_only_available_loads(tmp_path, capsys):
    def take(name, order, response):
        signal = np.repeat([response[i] for i in order], 6)
        changes = np.zeros((24, 3, 3))
        changes[:, 1:] = signal[:, None, None]
        return str(_take(tmp_path, name, order, changes=changes, longer=changes[:, None]))

    first = take("A", [0, 1, 2, 3], [1, 2, 3, 40])
    second = take("B", [3, 2, 1, 0], [1, 70, 3, 40])
    third = take("C", [2, 1, 0, 3], [1, 2, 3, 4])
    test = take("D", [1, 3, 0, 2], [1, 2, 3, 4])
    args = ["repeats", first, "--period", "6", "--guard", "1", "--count", "1"]

    def run(*more):
        assert cli.main([*args, *more]) == 0
        return json.loads(capsys.readouterr().out)

    single = run()
    assert single["indices"] == [3] and single["extra_slots"] == 2
    assert run("--audit", second, third, test)["indices"] == single["indices"]
    paired = run("--second", second, "--audit", third, test)
    assert paired["indices"] == [1] and paired["extra_slots"] == 1
    assert paired["mae"]["improved"] == 1
    assert paired["mae"]["selective"] == 9
    assert paired["mae"]["uniform"] > 9
    assert run("--second", second)["indices"] == [1]


def test_invalid_repeat_audit(tmp_path):
    a, b, c = [_take(tmp_path, k, range(4)) for k in "abc"]

    def run(count, *audit):
        return repeats(a, None, period=6, guard=1, count=count, audit=audit)

    with pytest.raises(ValueError, match="count"):
        run(4)
    with pytest.raises(ValueError, match="four loads"):
        run(1, b, c)
    with pytest.raises(ValueError, match="distinct takes"):
        run(1, b, c, b)
    with pytest.raises(ValueError, match="distinct"):
        repeats(_take(tmp_path, "duplicate", [1, 2, 2]), None, period=6, guard=1, count=1)
