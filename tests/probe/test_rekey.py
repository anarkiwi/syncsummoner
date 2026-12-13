"""Rekeying name-and-firmware records offline, and planning what an upgrade leaves to archive."""

# pylint: disable=missing-function-docstring

import json

import pytest

from syncsummoner import cli
from syncsummoner.probe import rekey, upgrade
from syncsummoner.probe.environment import Environment, Registry
from syncsummoner.probe.store import KeyKind, ProgramKey
from syncsummoner.program.content import content_digest
from syncsummoner.program.library import Library
from syncsummoner.program.vmprog import read_package
from tests.probe.test_archive import write_archive
from tests.program.conftest import FIXTURES, SDK, build, library_zip

FIRMWARE = "1.0.2-rc.9"
SETTINGS = [{"k": 1, "t": 1, "v": 1}, {"k": 17, "t": 1, "v": 64}]
TOML = (FIXTURES / "tiny" / "tiny.toml").read_text()


@pytest.fixture(name="packages", scope="module")
def packages_fixture(tmp_path_factory):
    if not (SDK / "tools").is_dir():
        pytest.skip("Videomancer SDK not installed")
    work = tmp_path_factory.mktemp("packages")
    return {
        "tiny": build(work / "tiny"),
        "rebuilt": build(work / "rebuilt", bitstreams={"hd_hdmi.bin": b"\4" * 64}),
        "sd_only": build(
            work / "sd",
            TOML.replace('core = "yuv444_30b"', 'core = "yuv444_30b"\nsupported_timings = ["ntsc"]'),
            {"sd_hdmi.bin": b"\5" * 64},
        ),
    }


def old_record(program, **extra):
    key = ProgramKey(program, FIRMWARE, KeyKind.NAME_FIRMWARE)
    return {
        "program": program,
        "key_kind": key.kind.value,
        "key_material": key.material,
        "key_digest": key.digest,
        "frames": 4,
        **extra,
    }


@pytest.fixture(name="rig")
def rig_fixture(packages, tmp_path):
    """An archive directory of old records, the release that was on the device, and its settings."""
    sources = library_zip(tmp_path / "lib.zip", {"test/tiny.vmprog": packages["tiny"]})
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "Tiny.json").write_text(
        json.dumps(old_record("test/Tiny", program_info={"id": "org.syncsummoner.tiny"}, pix_fmt="mjpeg"))
    )
    (archive / "Wrong.json").write_text(json.dumps(old_record("test/Tiny", program_info={"id": "com.other"})))
    (archive / "Gone.json").write_text(json.dumps(old_record("test/Gone")))
    dark = ProgramKey("test/Tiny", FIRMWARE, KeyKind.NAME_FIRMWARE).digest
    (archive / "Tiny.dark.json").write_text(json.dumps({"program": "test/Tiny", "key_digest": dark}))
    (archive / "Lost.dark.json").write_text(json.dumps({"program": "test/Tiny", "key_digest": "0" * 16}))
    (archive / "Store.json").write_text(json.dumps(old_record("test/Tiny", records=3)))
    (archive / "stimulus.json").write_text(json.dumps({"kind": "footage"}))
    (archive / "broken.json").write_text("{")
    (tmp_path / "settings.json").write_text(json.dumps({"version": 3, "entries": SETTINGS}))
    return {"archive": archive, "sources": sources, "settings": tmp_path / "settings.json", "root": tmp_path}


def test_a_plan_resolves_every_record_and_fails_closed(rig, packages):
    registry = Registry.load(rig["root"] / "environments.json")
    planned = rekey.plan(
        [rig["archive"]],
        library=Library.of([rig["sources"]]),
        fmt="1080p30",
        registry=registry,
        settings=SETTINGS,
    )
    by = {p.path.name: p for p in planned}
    assert set(by) == {
        "Tiny.json",
        "Wrong.json",
        "Gone.json",
        "Tiny.dark.json",
        "Lost.dark.json",
        "Store.json",
    }
    digest = content_digest(read_package(packages["tiny"]), timing="1080p30")
    assert by["Tiny.json"].status == "planned" and by["Tiny.json"].content == digest
    assert by["Tiny.json"].class_id == "E1" and by["Tiny.json"].source.endswith(
        "lib.zip!programs/test/tiny.vmprog"
    )
    assert by["Tiny.dark.json"].status == "planned" and by["Store.json"].record == "results"
    assert "program id 'com.other'" in by["Wrong.json"].status
    assert "none of the sources" in by["Gone.json"].status
    assert by["Lost.dark.json"].status == "failed: not keyed on name and firmware"
    assert rekey.summary(planned) == {"planned": 3, "failed": 3}
    assert rekey.table(planned)[0].startswith("program\trecord\told key")
    assert registry.class_of(Environment.from_device(FIRMWARE, "1080p30", SETTINGS)) == "E1"


def test_rekey_rewrites_only_the_key_fields_and_is_idempotent(rig, capsys):
    argv = ["probe", "rekey", "--archive", str(rig["archive"]), "--sources", str(rig["sources"])]
    argv += ["--registry", str(rig["root"] / "environments.json"), "--settings", str(rig["settings"])]
    before = (rig["archive"] / "Tiny.json").read_text()
    assert cli.main(argv + ["--dry-run"]) == 1, "failures exit 1"
    assert (rig["archive"] / "Tiny.json").read_text() == before and not (
        rig["root"] / "environments.json"
    ).exists()
    assert "\tplanned" in capsys.readouterr().out
    assert cli.main(argv) == 1
    meta = json.loads((rig["archive"] / "Tiny.json").read_text())
    old = json.loads(before)
    assert meta["key_previous"] == {k: old[k] for k in ("key_kind", "key_material", "key_digest")}
    assert meta["key_kind"] == "content_env" and meta["key_material"].endswith("/env:E1")
    assert meta["environment"]["firmware"] == FIRMWARE and meta["pix_fmt"] == "mjpeg"
    assert (
        json.loads((rig["archive"] / "Tiny.dark.json").read_text())["key_previous"]["key_material"]
        == FIRMWARE
    )
    assert Registry.load(rig["root"] / "environments.json").classes["E1"][0]["settings_entries"] == SETTINGS
    capsys.readouterr()
    assert cli.main(argv[:-2]) == 1, "the registry's environment for the firmware stands in for --settings"
    out = capsys.readouterr().out
    assert out.count("\talready") == 3 and "\trekeyed" not in out
    assert json.loads((rig["archive"] / "Tiny.json").read_text()) == meta


def test_without_settings_the_registry_must_hold_one_environment(rig):
    registry = Registry.load(rig["root"] / "environments.json")
    planned = rekey.plan(
        [rig["archive"]],
        library=Library.of([rig["sources"]]),
        fmt="1080p30",
        registry=registry,
        settings=None,
    )
    assert "has 0 environments" in {p.path.name: p for p in planned}["Tiny.json"].status


def test_an_upgrade_plan_lists_what_has_no_archive_in_the_class(packages, tmp_path, capsys):
    new = library_zip(
        tmp_path / "new.zip",
        {
            "test/tiny.vmprog": packages["tiny"],
            "other/tiny.vmprog": packages["rebuilt"],
            "dark/tiny.vmprog": packages["tiny"],
            "sd/tiny.vmprog": packages["sd_only"],
        },
    )
    old = library_zip(
        tmp_path / "old.zip", {"test/tiny.vmprog": packages["tiny"], "odd/tiny.vmprog": packages["sd_only"]}
    )
    digest = content_digest(read_package(packages["tiny"]), timing="1080p30")
    archive, _, _ = write_archive(
        tmp_path, program="test/Tiny", key=ProgramKey.content_env("test/Tiny", digest, "E1")
    )
    archive.mark_dark("dark/Tiny", ProgramKey.content_env("dark/Tiny", digest, "E1"), 0.0)
    rows = upgrade.plan(Library.of([new, old]), [archive], class_id="E1", fmt="1080p30")
    status = {r["program"]: r["status"] for r in rows}
    assert status == {
        "test/Tiny": "archived",
        "dark/Tiny": "dark",
        "other/Tiny": "to archive",
        "sd/Tiny": "not archivable",
        "odd/Tiny": "not archivable",
    }
    assert upgrade.program_list(rows) == "other/Tiny\torg.syncsummoner.tiny\n"
    ntsc = {r["program"]: r for r in upgrade.plan(Library.of([new]), [archive], class_id="E1", fmt="ntsc")}
    assert ntsc["sd/Tiny"]["status"] == "to archive" and ntsc["test/Tiny"]["status"] == "unresolved"
    registry = Registry(tmp_path / "environments.json", {"E1": []})
    registry.save()
    out = tmp_path / "programs.tsv"
    argv = ["upgrade", "plan", "--archive", str(archive.directory), "--sources", str(new)]
    argv += ["--registry", str(registry.path), "--class", "E1", "--out", str(out)]
    assert cli.main(argv) == 0
    assert out.read_text() == "other/Tiny\torg.syncsummoner.tiny\n"
    assert "to archive\tother/Tiny" in capsys.readouterr().out
    assert cli.main(argv + ["--json"]) == 0
    assert {r["status"] for r in json.loads(capsys.readouterr().out)} == {
        "archived",
        "dark",
        "to archive",
        "not archivable",
    }
    assert cli.main(argv[:-4] + ["--class", "E9"]) == 1
