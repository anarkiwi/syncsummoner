"""Batch ordering with skewed tasks."""

from concurrent.futures import Future

from syncsummoner.parallel import ordered


def test_slow_first_job_does_not_block_admission_or_reorder_duplicates():
    """The second slot can finish both remaining jobs while the first is pending."""
    first = Future()
    submitted = []

    def submit(item):
        submitted.append(item)
        if len(submitted) == 1:
            return first
        result = Future()
        result.set_result((item, len(submitted)))
        if len(submitted) == 3:
            first.set_result(("a", 1))
        return result

    assert ordered(submit, ["a", "b", "a"], 2, "batch") == [("a", 1), ("b", 2), ("a", 3)]
