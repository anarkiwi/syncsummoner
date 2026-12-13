"""Content and environment keys: matching, the session's keys, and records that carry them."""

# pylint: disable=missing-function-docstring

import argparse
import json
from types import SimpleNamespace

import pytest

from syncsummoner.probe import keying
from syncsummoner.probe.archive import ENVIRONMENT, recorded_firmware
from syncsummoner.probe.environment import Environment, Registry, UnknownEnvironmentError
from syncsummoner.probe.store import KeyKind, ProgramKey, ResultStore, content_material
from syncsummoner.program.content import ContentError
from syncsummoner.program.library import Library
from tests.probe.test_archive import rows, write_archive
from tests.probe.test_harvest import FIRMWARE as HARVEST_FIRMWARE
from tests.probe.test_harvest import Archive as HarvestArchive
from tests.probe.test_harvest import no_ffmpeg  # pylint: disable=unused-import
from tests.probe.test_harvest import run as harvest_run
from tests.probe.test_store import records
from tests.program.conftest import SDK, build, library_zip, needs_sdk

SETTINGS = [{"k": 1, "t": 1, "v": 1}, {"k": 9, "t": 1, "v": 13}, {"k": 17, "t": 1, "v": 64}]
ENV = Environment.from_device("1.0.2-rc.9", "1080p30", SETTINGS)


def test_a_content_key_matches_its_content_and_class_under_any_name():
    key = ProgramKey.content_env("lzx/Shadebob", "abc", "E1")
    assert key.material == content_material("abc", "E1") == "content:abc/env:E1"
    assert key.matches({"key_kind": "content_env", "key_material": "content:abc/env:E1", "key_digest": "x"})
    assert not key.matches({"key_kind": "content_env", "key_material": "content:abc/env:E2"})
    assert not key.matches(
        {"key_kind": "name_firmware", "key_material": key.material, "key_digest": key.digest}
    )
    assert not key.matches(None)
    old = ProgramKey("lzx/Shadebob", "1.0.2-rc.9", KeyKind.NAME_FIRMWARE)
    assert old.matches({"key_digest": old.digest}) and not old.matches({"key_digest": key.digest})


def test_the_boot_count_is_not_part_of_the_environment():
    rebooted = [dict(e, v=14) if e["k"] == 9 else e for e in SETTINGS]
    assert Environment.from_device("1.0.2-rc.9", "1080p30", rebooted) == ENV


def test_a_result_store_entry_is_found_by_content_and_carries_its_environment(tmp_path):
    store = ResultStore(tmp_path, clock=lambda: 0.0)
    key = ProgramKey.content_env("bitcrush", "abc", "E1")
    store.put("bitcrush", key, records("bitcrush"), environment={"class": "E1"})
    assert store.has("bitcrush", ProgramKey.content_env("bitcrush", "abc", "E1"))
    assert not store.has("bitcrush", ProgramKey.content_env("bitcrush", "abc", "E2"))
    assert store.meta("bitcrush")["environment"] == {"class": "E1"}


def test_an_archive_and_a_dark_verdict_are_found_by_content(tmp_path):
    key = ProgramKey.content_env("bitcrush", "abc", "E1")
    record = {**ENV.as_dict(), "class": "E1"}
    archive, _, meta = write_archive(tmp_path, key=key)
    assert ENVIRONMENT not in meta
    scratch = archive.scratch("bitcrush")
    scratch.write_bytes(b"again")
    meta = archive.commit("bitcrush", key, scratch, rows(2), width=32, height=24, environment=record)
    assert meta[ENVIRONMENT] == record and recorded_firmware(meta) == "1.0.2-rc.9"
    assert archive.has("bitcrush", ProgramKey.content_env("bitcrush", "abc", "E1"))
    assert archive.reader("bitcrush", key) is not None
    assert archive.reader("bitcrush", ProgramKey.content_env("bitcrush", "abd", "E1")) is None
    archive.mark_dark("other", key, 0.0)
    verdict = json.loads(archive.dark_path("other").read_text())
    assert verdict["key_kind"] == "content_env" and archive.dark("other", key)
    assert not archive.dark("other", ProgramKey.content_env("other", "abc", "E2"))


def test_the_firmware_an_archive_was_recorded_on():
    assert recorded_firmware({"key_kind": "name_firmware", "key_material": "1.0.1"}) == "1.0.1"
    rekeyed = {"key_kind": "content_env", "key_previous": {"key_kind": "name_firmware", "key_material": "rc"}}
    assert recorded_firmware(rekeyed) == "rc"
    assert recorded_firmware({"key_kind": "binary", "key_material": "beef"}) == "unknown"


def test_settings_files_and_sources(tmp_path):
    (tmp_path / "export.json").write_text(json.dumps({"version": 3, "entries": SETTINGS}))
    (tmp_path / "list.json").write_text(json.dumps(SETTINGS))
    assert keying.read_settings(tmp_path / "export.json") == keying.read_settings(tmp_path / "list.json")
    (tmp_path / "bad.json").write_text(json.dumps({"entries": [{"v": 1}]}))
    with pytest.raises(ValueError, match="k, t, v"):
        keying.read_settings(tmp_path / "bad.json")
    assert keying.library_of(f"{tmp_path},").releases == (tmp_path,)
    assert isinstance(keying.library_of(None), Library)


def test_an_environment_needs_a_class_unless_one_is_founded(tmp_path):
    registry = Registry.load(tmp_path / "environments.json")
    with pytest.raises(UnknownEnvironmentError, match="--found-environment"):
        keying.environment_class(registry, ENV, found=False, settings=SETTINGS, reason="")
    assert keying.environment_class(registry, ENV, found=True, settings=SETTINGS, reason="fresh rig") == "E1"
    assert Registry.load(tmp_path / "environments.json").classes["E1"][0]["certified_by"] == "fresh rig"
    assert keying.environment_class(registry, ENV, found=False, settings=None, reason="") == "E1"


@pytest.fixture(name="sources")
def sources_fixture(tmp_path_factory):
    if not (SDK / "tools").is_dir():
        pytest.skip("Videomancer SDK not installed")
    work = tmp_path_factory.mktemp("sources")
    return library_zip(work / "lib.zip", {"test/tiny.vmprog": build(work / "pkg")})


@needs_sdk
def test_session_keys_resolve_every_program_up_front(sources, tmp_path):
    registry = Registry.load(tmp_path / "environments.json")
    keys = keying.session_keys(
        ["test/Tiny"], environment=ENV, registry=registry, library=Library.of([sources]), found=True
    )
    key = keys.key("test/Tiny")
    assert key.kind is KeyKind.CONTENT_ENV and key.material.endswith("/env:E1")
    assert keys.record() == {**ENV.as_dict(), "class": "E1"}
    with pytest.raises(ContentError, match="1 programs cannot be keyed: 'test/Huge'"):
        keying.session_keys(
            ["test/Tiny", "test/Huge"], environment=ENV, registry=registry, library=Library.of([sources])
        )
    with pytest.raises(ContentError, match="program id"):
        keying.session_keys(
            ["test/Tiny"],
            environment=ENV,
            registry=registry,
            library=Library.of([sources]),
            program_ids={"test/Tiny": "com.other"},
        )


@needs_sdk
def test_keys_from_the_device(sources, tmp_path):
    transport = SimpleNamespace(firmware=lambda: "1.0.2", settings=lambda: SETTINGS)
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", default="1080p30")
    keying.add_args(parser)
    args = parser.parse_args(
        ["--registry", str(tmp_path / "r.json"), "--sources", str(sources), "--found-environment"]
    )
    keys = keying.from_device(transport, ["test/Tiny"], args, reason="probe archive --found-environment")
    assert keys.environment.firmware == "1.0.2" and keys.class_id == "E1"
    args.found_environment = False
    args.registry = str(tmp_path / "empty.json")
    with pytest.raises(UnknownEnvironmentError):
        keying.from_device(transport, ["test/Tiny"], args, reason="")


@pytest.mark.usefixtures("no_ffmpeg")
def test_harvest_keys_on_content_and_class_and_records_the_environment(tmp_path):
    """Given session keys, an archive under the same content and class is reused whatever the firmware."""
    seen = []

    def keyed(transport, names):
        seen.append((transport.firmware(), list(names)))
        return SimpleNamespace(
            key=lambda name: ProgramKey.content_env(name, f"c-{name}", "E1"),
            record=lambda: {"firmware": HARVEST_FIRMWARE, "class": "E1"},
        )

    archive = HarvestArchive(tmp_path, stored=[("Alpha", ProgramKey.content_env("Alpha", "c-Alpha", "E1"))])
    report = harvest_run(archive, keying=keyed)
    assert seen == [(HARVEST_FIRMWARE, ["Alpha", "Beta"])]
    assert [r.cached for r in report.results] == [True, False]
    assert archive.keys["Beta"].material == "content:c-Beta/env:E1"
    assert archive.environments["Beta"] == {"firmware": HARVEST_FIRMWARE, "class": "E1"}
