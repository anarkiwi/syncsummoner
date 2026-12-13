"""Environment registry: settings digests, class membership, founding and joining."""

import json

import pytest

from syncsummoner.probe import environment as envmod
from syncsummoner.probe.environment import Environment, Registry, UnknownEnvironmentError

SETTINGS = [
    {"k": 1, "t": 1, "v": 1},
    {"k": 7, "t": 5, "v": "RGB Bit Rotator"},
    {"k": 17, "t": 1, "v": 64},
    {"k": 19, "t": 5, "v": "lzx"},
]
NOW = 1_700_000_000.0


def test_settings_digest_ignores_volatile_keys_and_order():
    """The last program and author folder, and entry order, leave the digest alone."""
    moved = [dict(e) for e in reversed(SETTINGS)]
    moved[0]["v"] = "boneoh"
    moved[2]["v"] = "Pinwheel"
    assert envmod.settings_digest(moved) == envmod.settings_digest(SETTINGS)


def test_settings_digest_follows_a_video_setting():
    """A setting that can change the picture changes the digest."""
    trimmed = [dict(e, v=65) if e["k"] == 17 else e for e in SETTINGS]
    assert envmod.settings_digest(trimmed) != envmod.settings_digest(SETTINGS)


def test_stable_settings_sorted_and_typed():
    """Entries come back sorted by key, with integer keys and types."""
    out = envmod.stable_settings([{"k": "17", "t": "1", "v": 64}, {"k": 1, "v": 1}])
    assert out == [{"k": 1, "t": 0, "v": 1}, {"k": 17, "t": 1, "v": 64}]


def test_default_path_follows_env(monkeypatch, tmp_path):
    """The registry path comes from the environment variable when set."""
    monkeypatch.delenv(envmod.REGISTRY_ENV, raising=False)
    assert envmod.default_registry_path().name == "environments.json"
    monkeypatch.setenv(envmod.REGISTRY_ENV, str(tmp_path / "r.json"))
    assert envmod.default_registry_path() == tmp_path / "r.json"


def test_found_join_round_trip(tmp_path):
    """A founded class admits a certified environment and survives a save and load."""
    old = Environment.from_device("1.0.2-rc.9", "1080p30", SETTINGS)
    new = Environment.from_device("1.0.2", "1080p30", SETTINGS)
    reg = Registry.load(tmp_path / "environments.json")
    assert reg.classes == {}
    first = reg.found(old, reason="rekey of archive-bw", settings=SETTINGS, now=NOW)
    assert first == "E1"
    assert reg.found(old, reason="again", now=NOW) == "E1"
    with pytest.raises(UnknownEnvironmentError, match="probe certify"):
        reg.require(new)
    assert reg.join(new, "E1", certified_by="certify/report.json", now=NOW) == "E1"
    assert reg.join(new, "E1", certified_by="again", now=NOW) == "E1"
    reg.save()
    back = Registry.load(reg.path)
    assert back.require(new) == "E1"
    members = back.classes["E1"]
    assert [m["firmware"] for m in members] == ["1.0.2-rc.9", "1.0.2"]
    assert members[0]["settings_entries"][-1] == {"k": 17, "t": 1, "v": 64}
    assert members[1]["certified_by"] == "certify/report.json"
    assert members[1]["added"].startswith("2023-11-14")


def test_found_numbers_past_existing_classes(tmp_path):
    """A new class takes the next free number."""
    reg = Registry(tmp_path / "r.json", {"E3": [], "custom": []})
    assert reg.found(Environment("x", "1080p30", "s"), reason="r", now=NOW) == "E4"


def test_join_refuses_unknown_or_other_class(tmp_path):
    """Joining a missing class, or moving a member between classes, is refused."""
    reg = Registry(tmp_path / "r.json")
    env = Environment("1.0.2", "1080p30", "s")
    with pytest.raises(KeyError, match="no class"):
        reg.join(env, "E1", certified_by="r")
    reg.found(env, reason="r", now=NOW)
    reg.found(Environment("other", "1080p30", "s"), reason="r", now=NOW)
    with pytest.raises(ValueError, match="already in class E1"):
        reg.join(env, "E2", certified_by="r")


def test_load_refuses_newer_schema(tmp_path):
    """A registry written by newer code is not trusted."""
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"schema_version": envmod.REGISTRY_SCHEMA_VERSION + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="newer"):
        Registry.load(path)


def test_load_default_path(monkeypatch, tmp_path):
    """With no path, the default registry is read."""
    monkeypatch.setenv(envmod.REGISTRY_ENV, str(tmp_path / "missing.json"))
    assert Registry.load().path == tmp_path / "missing.json"
