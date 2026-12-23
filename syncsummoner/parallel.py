"""Bounded batch collection for offline jobs that require input order."""

from collections.abc import Callable, Sequence
from concurrent.futures import Future

import gateburner as gb

from syncsummoner.progress import track


def ordered[T, R](submit: Callable[[T], Future[R]], items: Sequence[T], workers: int, desc: str) -> list[R]:
    """Report completions immediately and restore order by position, including duplicate inputs."""
    done = gb.completed(lambda pair: submit(pair[1]), enumerate(items), workers)
    results = [None] * len(items)
    for (index, _), result in track(done, desc=desc, total=len(items)):
        results[index] = result
    return results
