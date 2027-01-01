"""Check legacy package paths against the installed distribution."""

from importlib import import_module
import subprocess
import sys

import pyvidaesthetics as metrics
from syncsummoner import aesthetics


def test_public_api():
    """Keep type identity for old profiles and canonical API calls."""
    assert aesthetics.__version__ == metrics.__version__
    assert "score_clip" in dir(aesthetics)
    assert (
        import_module("syncsummoner.aesthetics.__main__").main
        is import_module("pyvidaesthetics.__main__").main
    )
    for name in metrics.__all__:
        assert getattr(aesthetics, name) is getattr(metrics, name)
    for module in ("safety", "score", "survival", "temporal", "segmentation"):
        assert import_module("syncsummoner.aesthetics." + module) is import_module(
            "pyvidaesthetics." + module
        )


def test_cli():
    """Keep the module entry point usable without a connected device."""
    result = subprocess.check_output(
        [sys.executable, "-m", "syncsummoner.aesthetics", "score", "--help"], text=True, timeout=30
    )
    assert "--max-frames" in result
