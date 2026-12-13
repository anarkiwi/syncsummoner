"""The device's settings export: ``{"k", "t", "v"}`` entries, key, type and value."""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["settings_entries"]


def settings_entries(exported: Any) -> list[dict[str, Any]]:
    """The ``{"k", "t", "v"}`` entries of a settings export, given whole or as its entry list."""
    entries = exported.get("entries") if isinstance(exported, Mapping) else exported
    if not isinstance(entries, list) or not all(isinstance(e, Mapping) and "k" in e for e in entries):
        raise ValueError("a settings export is a list of {k, t, v} entries, or an object with one as entries")
    return [{"k": int(e["k"]), "t": int(e.get("t", 0)), "v": e.get("v")} for e in entries]
