"""Content digests of SDK-built packages: what the device loads at a timing, and its declaration."""

# pylint: disable=missing-function-docstring

import json

import pytest

from syncsummoner import cli
from syncsummoner.program import content
from syncsummoner.program.library import Library, release
from syncsummoner.program.vmprog import SectionType, read_package
from tests.program.conftest import FIXTURES, SDK, build, library_zip, needs_sdk
from tests.program.test_library import uf2

TOML = (FIXTURES / "tiny" / "tiny.toml").read_text()
HD = {"hd_hdmi.bin": b"\1" * 64}


def make(tmp_path_factory, toml: str = TOML, bitstreams: dict | None = None) -> bytes:
    """A package from ``toml`` text and raw bitstreams, by the SDK's own tools."""
    return build(tmp_path_factory.mktemp("pkg"), toml, HD if bitstreams is None else bitstreams)


@pytest.fixture(scope="module", name="variants")
def variants_fixture(tmp_path_factory):
    """The tiny program, and variants each changing one thing about it."""
    if not (SDK / "tools").is_dir():
        pytest.skip("Videomancer SDK not installed")
    renamed = (
        TOML.replace('program_version = "1.0.0"', 'program_version = "1.2.0"')
        .replace('description = "Gain', 'description = "Now with gain')
        .replace('name = "Gain"', 'name = "Loud"')
        .replace('name_label = "Bias"', 'name_label = "Offset"')
    )
    return {
        "base": make(tmp_path_factory),
        "renamed": make(tmp_path_factory, renamed),
        "with_sd": make(tmp_path_factory, bitstreams={**HD, "sd_hdmi.bin": b"\2" * 64}),
        "other_sd": make(tmp_path_factory, bitstreams={**HD, "sd_hdmi.bin": b"\3" * 64}),
        "rebuilt": make(tmp_path_factory, bitstreams={"hd_hdmi.bin": b"\4" * 64}),
        "remoded": make(
            tmp_path_factory, TOML.replace('control_mode = "steps_4"', 'control_mode = "steps_8"')
        ),
        "sd_only": make(
            tmp_path_factory,
            TOML.replace('core = "yuv444_30b"', 'core = "yuv444_30b"\nsupported_timings = ["ntsc", "pal"]'),
            {"sd_hdmi.bin": b"\5" * 64},
        ),
    }


def digest(data: bytes, timing: str = "1080p30") -> str:
    return content.content_digest(read_package(data), timing=timing)


@needs_sdk
def test_names_versions_descriptions_and_presets_leave_the_digest_alone(variants):
    assert digest(variants["renamed"]) == digest(variants["base"])
    assert read_package(variants["renamed"]).digest != read_package(variants["base"]).digest


@needs_sdk
def test_a_bitstream_counts_only_at_the_timings_that_load_it(variants):
    assert digest(variants["with_sd"]) == digest(variants["other_sd"]), "1080p30 loads no SD bitstream"
    assert digest(variants["with_sd"], "ntsc") != digest(variants["other_sd"], "ntsc")
    assert digest(variants["rebuilt"]) != digest(variants["base"])


@needs_sdk
def test_a_control_mode_changes_the_declaration(variants):
    base, remoded = read_package(variants["base"]), read_package(variants["remoded"])
    assert content.bitstream_digest(base, "1080p30") == content.bitstream_digest(remoded, "1080p30")
    assert content.declaration_digest(base.config) != content.declaration_digest(remoded.config)
    assert [3, 5, 0, 1023] in content.declaration(base.config)["params"]


@needs_sdk
def test_supported_timings_and_what_is_loaded(variants):
    sd_only, base = read_package(variants["sd_only"]), read_package(variants["base"])
    assert content.supports(sd_only.config, "PAL") and not content.supports(sd_only.config, "1080p30")
    assert content.supports(base.config, "1080p30"), "none declared is every timing"
    assert set(content.selected(sd_only, "ntsc")) == {SectionType.SD_HDMI}
    with pytest.raises(content.ContentError, match="no bitstream for 1080p30"):
        content.bitstream_digest(sd_only, "1080p30")
    with pytest.raises(ValueError, match="unknown timing"):
        content.timing_id("4k")


@needs_sdk
def test_release_files_of_every_kind(variants, tmp_path):
    card = tmp_path / "card" / "test"
    card.mkdir(parents=True)
    (card / "tiny.vmprog").write_bytes(variants["base"])
    zipped = library_zip(tmp_path / "lib.zip", {"test/tiny.vmprog": variants["renamed"]})
    (tmp_path / "fw.uf2").write_bytes(uf2(b"\xff" * 300 + variants["rebuilt"]))
    lib = Library.of([tmp_path / "card", zipped, tmp_path / "fw.uf2"])
    origins = [p.origin for p in lib.every]
    assert origins[0].endswith("tiny.vmprog") and "lib.zip!programs/test/tiny.vmprog" in origins[1]
    assert origins[2].endswith("fw.uf2@0x12c") and lib.every[2].folder == "syncsummoner"
    with pytest.raises(ValueError, match="not a firmware"):
        list(release(tmp_path / "lib.tar"))
    with pytest.raises(FileNotFoundError, match="nowhere.zip"):
        Library.of([tmp_path / "nowhere.zip"])


@needs_sdk
def test_resolution_fails_closed(variants, tmp_path):
    same = library_zip(tmp_path / "a.zip", {"test/tiny.vmprog": variants["base"]})
    copy = library_zip(tmp_path / "b.zip", {"test/tiny.vmprog": variants["renamed"]})
    other = library_zip(tmp_path / "c.zip", {"test/tiny.vmprog": variants["rebuilt"]})
    found = content.resolve(Library.of([same, copy]), "test/Tiny", timing="1080p30")
    assert found.digest == digest(variants["base"]) and found.program_id == "org.syncsummoner.tiny"
    assert found.origin.startswith(str(same))
    with pytest.raises(content.ContentError, match="ambiguous: 2 different programs"):
        content.resolve(Library.of([same, other]), "test/Tiny", timing="1080p30")
    with pytest.raises(content.ContentError, match="in none of the sources"):
        content.resolve(Library.of([same]), "test/Huge", timing="1080p30")
    with pytest.raises(content.ContentError, match="program id 'com.other.tiny' on the device"):
        content.resolve(Library.of([same]), "test/Tiny", timing="1080p30", program_id="com.other.tiny")
    assert content.resolve(Library.of([same]), "Tiny", timing="1080p30", program_id="org.syncsummoner.tiny")


@pytest.fixture(name="releases")
def releases_fixture(variants, tmp_path):
    """An old and a new release: one program each way changed, one gone, one new, one SD-only."""
    old = library_zip(
        tmp_path / "old.zip",
        {
            "a/tiny.vmprog": variants["base"],
            "b/tiny.vmprog": variants["base"],
            "c/tiny.vmprog": variants["base"],
            "d/tiny.vmprog": variants["base"],
        },
    )
    new = library_zip(
        tmp_path / "new.zip",
        {
            "a/tiny.vmprog": variants["renamed"],
            "b/tiny.vmprog": variants["rebuilt"],
            "c/tiny.vmprog": variants["remoded"],
            "e/tiny.vmprog": variants["sd_only"],
        },
    )
    return old, new


@needs_sdk
def test_diff_names_each_kind_of_change(releases):
    rows = content.diff(Library.of([releases[0]]), Library.of([releases[1]]), timing="1080p30")
    status = {r["program"]: r["status"] for r in rows}
    assert status == {
        "a/Tiny": "identical",
        "b/Tiny": "bitstream changed",
        "c/Tiny": "declaration changed",
        "d/Tiny": "gone",
        "e/Tiny": "new",
    }
    assert content.counts(rows)["identical"] == 1
    assert rows[0]["new"]["version"] == "1.2.0" and rows[0]["old"]["version"] == "1.0.0"
    shown = content.diff(Library.of([releases[0]]), Library.of([releases[1]]), timing="ntsc")
    assert {r["program"]: r["status"] for r in shown}["a/Tiny"] == "unresolved"


@needs_sdk
def test_program_diff_command(releases, capsys):
    old, new = map(str, releases)
    assert cli.main(["program", "diff", old, new]) == 0
    out = capsys.readouterr().out
    assert "bitstream changed" in out and "1.0.0 -> 1.2.0" in out and "no bitstream for 1080p30" in out
    assert (
        out.strip().splitlines()[-1] == "bitstream changed=1 declaration changed=1 gone=1 identical=1 new=1"
    )
    assert cli.main(["program", "diff", old, new, "--json", "--format", "ntsc"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["status"] for r in rows} == {"new", "gone", "unresolved"}
