"""Every test keeps its loads in a record of its own, never the rig's."""

from itertools import count

import pytest

_RECORDS = count()


@pytest.fixture(autouse=True)
def _own_load_record(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("SYNCSUMMONER_RELOCKS", raising=False)
    monkeypatch.setenv(
        "SYNCSUMMONER_LOADS", str(tmp_path_factory.getbasetemp() / f"rig-{next(_RECORDS)}" / "loads.jsonl")
    )
