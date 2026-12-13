"""Stage logging and progress bars, so a long run says what it is doing.

Everything here degrades: with no tqdm installed, or output that is not a
terminal, a tracked loop is the loop and a stage is two log lines.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterable, Iterator

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - exercised by the aesthetics-only install
    tqdm = None

LOG = logging.getLogger("syncsummoner")


def configure(verbosity: int = 0, *, stream: Any = None) -> None:
    """Send logs to stderr, at a level chosen by how many times ``-v`` was given."""
    level = {0: logging.INFO, 1: logging.DEBUG}.get(verbosity, logging.DEBUG)
    handler = logging.StreamHandler(sys.stderr if stream is None else stream)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    root = logging.getLogger("syncsummoner")
    root.handlers[:] = [handler]
    root.setLevel(logging.WARNING if verbosity < 0 else level)
    root.propagate = False


def human(seconds: float) -> str:
    """Duration as the largest unit that keeps it readable."""
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


@contextmanager
def stage(message: str, **fields: Any) -> Iterator[dict]:
    """Log a stage starting, and how long it took on the way out.

    The yielded dict is the stage's result line: whatever a caller puts in it is
    reported when the block ends, so the outcome lands beside the elapsed time.
    """
    detail = " ".join(f"{k}={v}" for k, v in fields.items())
    LOG.info("%s%s", message, f" ({detail})" if detail else "")
    result: dict = {}
    start = time.monotonic()
    try:
        yield result
    except BaseException as err:
        LOG.error("%s failed after %s: %s", message, human(time.monotonic() - start), err)
        raise
    done = " ".join(f"{k}={v}" for k, v in result.items())
    LOG.info("%s done in %s%s", message, human(time.monotonic() - start), f": {done}" if done else "")


#: How often a metered wait reports itself when there is no bar to draw.
HEARTBEAT_S = 30.0


class Meter:
    """Progress at an absolute position, for work measured in elapsed time.

    With a terminal it moves a bar; without one it logs a line every
    :data:`HEARTBEAT_S`, so a piped run is not silent for minutes at a time.
    """

    def __init__(self, total: float, *, desc: str, drawn: Any = None):
        self.total, self.desc, self._drawn, self._said = float(total), desc, drawn, 0.0

    def to(self, position: float) -> None:
        """Report having reached ``position`` of the total."""
        position = min(max(position, 0.0), self.total)
        if self._drawn is not None:
            self._drawn.n = position
            self._drawn.refresh()
        elif position - self._said >= HEARTBEAT_S:
            self._said = position
            LOG.info("%s %.0f/%.0fs", self.desc, position, self.total)


@contextmanager
def meter(total: float, *, desc: str, unit: str = "s") -> Iterator[Meter]:
    """A :class:`Meter` for ``total`` units of work, drawn when it can be."""
    drawable = tqdm is not None and sys.stderr.isatty() and LOG.isEnabledFor(logging.INFO)
    drawn = tqdm(total=float(total), desc=desc, unit=unit, leave=False, file=sys.stderr) if drawable else None
    try:
        yield Meter(total, desc=desc, drawn=drawn)
    finally:
        if drawn is not None:
            drawn.close()


def size(count: float) -> str:
    """A byte count in the largest binary unit that keeps it readable."""
    for unit in ("B", "KiB", "MiB"):
        if abs(count) < 1024:
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} GiB"


class Transfer:
    """A ``progress(done, total)`` callback for bytes moved: a bar with its rate, else a heartbeat log."""

    def __init__(self, total: int, *, desc: str, drawn: Any = None):
        self.total, self.desc, self._drawn = int(total), desc, drawn
        self.done = 0
        self._start = self._said = time.monotonic()

    def rate(self) -> float:
        """Bytes per second so far."""
        return self.done / max(time.monotonic() - self._start, 1e-9)

    def __call__(self, done: int, total: int | None = None) -> None:
        self.done = int(done)
        if total:
            self.total = int(total)
        if self._drawn is not None:
            self._drawn.total = self.total
            self._drawn.n = self.done
            self._drawn.refresh()
            return
        now = time.monotonic()
        if now - self._said >= HEARTBEAT_S:
            self._said = now
            LOG.info("%s %s/%s, %s/s", self.desc, size(self.done), size(self.total), size(self.rate()))


@contextmanager
def transfer(total: int, *, desc: str) -> Iterator[Transfer]:
    """A :class:`Transfer` for ``total`` bytes, drawn when it can be, amount and rate logged at the end."""
    drawable = tqdm is not None and sys.stderr.isatty() and LOG.isEnabledFor(logging.INFO)
    drawn = (
        tqdm(
            total=total, desc=desc, unit="B", unit_scale=True, unit_divisor=1024, leave=False, file=sys.stderr
        )
        if drawable
        else None
    )
    moved = Transfer(total, desc=desc, drawn=drawn)
    try:
        yield moved
    finally:
        if drawn is not None:
            drawn.close()
    if moved.done:
        LOG.info("%s: %s at %s/s", desc, size(moved.done), size(moved.rate()))


def track(iterable: Iterable, *, desc: str, total: int | None = None, unit: str = "it") -> Iterable:
    """Wrap a loop in a progress bar when there is a terminal, else log its count and rate as it goes."""
    if not LOG.isEnabledFor(logging.INFO):
        return iterable
    if tqdm is not None and sys.stderr.isatty():
        return tqdm(iterable, desc=desc, total=total, unit=unit, leave=False, file=sys.stderr)
    return _heartbeat(iterable, desc=desc, total=total, unit=unit)


def _heartbeat(iterable: Iterable, *, desc: str, total: int | None, unit: str) -> Iterator:
    start = said = time.monotonic()
    count = 0
    for item in iterable:
        yield item
        count += 1
        now = time.monotonic()
        if now - said >= HEARTBEAT_S:
            said = now
            of = f"/{total}" if total is not None else ""
            LOG.info("%s %d%s %s, %.2f %s/s", desc, count, of, unit, count / (now - start), unit)
