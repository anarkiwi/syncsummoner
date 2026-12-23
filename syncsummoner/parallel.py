"""Worker ownership for offline analysis that can also run as part of a larger job."""

from contextlib import contextmanager
from contextvars import ContextVar

import gateburner as gb

CURRENT: ContextVar[gb.Context | None] = ContextVar("analysis", default=None)


@contextmanager
def analysis(ctx: gb.Context):
    """Keep subordinate program and picture analyses within the current allocation."""
    token = CURRENT.set(ctx)
    try:
        yield
    finally:
        CURRENT.reset(token)
