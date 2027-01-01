"""Compatibility imports for metrics now provided by pyvidaesthetics."""

from importlib import import_module
import sys

import pyvidaesthetics

# Keep legacy pickle paths and class identities bound to the same module objects.
for _name in (
    "channels",
    "departure",
    "dynamics",
    "flicker",
    "io",
    "levels",
    "motion",
    "prediction",
    "safety",
    "score",
    "segmentation",
    "spectrum",
    "structure",
    "surprisal",
    "survival",
    "sync",
    "temporal",
):
    sys.modules[f"{__name__}.{_name}"] = import_module(f"pyvidaesthetics.{_name}")


def __getattr__(name):
    """Resolve public symbols, version and submodules on the canonical package."""
    return getattr(pyvidaesthetics, name)


def __dir__():
    """Include re-exported names in introspection and completion."""
    return dir(pyvidaesthetics)
