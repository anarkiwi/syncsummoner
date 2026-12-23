"""Worker ownership during composed analyses."""

import gateburner as gb
import pytest

from syncsummoner.parallel import CURRENT, analysis


def test_failed_analysis_releases_its_worker_context():
    """A failed take must not affect placement of the next take."""
    ctx = gb.Context("cpu")
    with pytest.raises(ValueError):
        with analysis(ctx):
            assert CURRENT.get() is ctx
            raise ValueError
    assert CURRENT.get() is None
