"""Fixtures: the SDK's own tools, the GPL Quilt package and a tiny VHDL design with known gating."""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from syncsummoner.program import hdl
from syncsummoner.program.library import Library, Program
from syncsummoner.program.model import ProgramModel
from syncsummoner.program.vmprog import read_package

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "program"
SDK = Path(os.environ.get("SYNCSUMMONER_SDK", "captures/upstream/videomancer-sdk")).resolve()
#: The last SDK with a ``core_pkg`` and ``program_top`` per core, where the image has one.
SDK_PER_CORE = Path(
    os.environ.get("SYNCSUMMONER_SDK_PER_CORE", "captures/upstream/videomancer-sdk-per-core")
).resolve()

needs_sdk = pytest.mark.skipif(not (SDK / "tools").is_dir(), reason="Videomancer SDK not installed")
needs_hdl = pytest.mark.skipif(not hdl.Tools().available(), reason="HDL tools not installed")


def sdk_tool(*args, cwd):
    """Run one of the SDK's own Python tools."""
    return subprocess.run(
        [sys.executable, *map(str, args)], cwd=cwd, check=True, capture_output=True, text=True
    )


def pack(toml: Path, work: Path, bitstreams: dict[str, bytes]) -> bytes:
    """A package built by the SDK's converter and packer from ``toml`` and raw bitstreams."""
    (work / "bitstreams").mkdir(parents=True, exist_ok=True)
    sdk_tool(
        SDK / "tools/toml-converter/toml_to_config_binary.py",
        toml,
        work / "program_config.bin",
        "-q",
        cwd=work,
    )
    for name, data in bitstreams.items():
        (work / "bitstreams" / name).write_bytes(data)
    sdk_tool(SDK / "tools/vmprog-packer/vmprog_pack.py", work, work / "out.vmprog", "--no-sign", cwd=work)
    return (work / "out.vmprog").read_bytes()


def build(work: Path, toml: str | None = None, bitstreams: dict[str, bytes] | None = None) -> bytes:
    """A package from TOML text (default: the tiny design's) and raw bitstreams, built in ``work``."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "p.toml").write_text((FIXTURES / "tiny" / "tiny.toml").read_text() if toml is None else toml)
    return pack(work / "p.toml", work, {"hd_hdmi.bin": b"\1" * 64} if bitstreams is None else bitstreams)


def library_zip(path: Path, packages: dict[str, bytes]) -> Path:
    """A release zip laid out as the library's, ``programs/<folder>/<file>.vmprog``, with one broken."""
    with zipfile.ZipFile(path, "w") as out:
        out.writestr("programs/", b"")
        for name, data in packages.items():
            out.writestr(f"programs/{name}", data)
        out.writestr("programs/test/broken.vmprog", b"VMPG")
    return path


@pytest.fixture(scope="session", name="quilt_bytes")
def quilt_bytes_fixture():
    """The GPL Quilt package as installed on a card."""
    return (FIXTURES / "quilt" / "quilt.vmprog").read_bytes()


@pytest.fixture(scope="session", name="library")
def library_fixture():
    """A library with only the SDK, for elaboration."""
    return Library(sdk=SDK)


@pytest.fixture(scope="session", name="tiny")
def tiny_fixture(tmp_path_factory, library):
    """The tiny design packed by the SDK tools, modelled from its VHDL."""
    if not (SDK / "tools").is_dir() or not hdl.Tools().available():
        pytest.skip("SDK and HDL tools needed")
    work = tmp_path_factory.mktemp("tiny")
    package = read_package(pack(FIXTURES / "tiny" / "tiny.toml", work, {"hd_hdmi.bin": b"\0" * 64}))
    program = Program(package, "tiny", "test", (FIXTURES / "tiny" / "tiny.vhd",))
    return ProgramModel(program, library, cache=tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="session", name="mixer")
def mixer_fixture(tmp_path_factory, library):
    """A crossfade of the input and its processed form on the fader, with no bypass switch."""
    if not (SDK / "tools").is_dir() or not hdl.Tools().available():
        pytest.skip("SDK and HDL tools needed")
    work = tmp_path_factory.mktemp("mix")
    package = read_package(pack(FIXTURES / "mix" / "mix.toml", work, {"hd_hdmi.bin": b"\0" * 64}))
    program = Program(package, "mix", "test", (FIXTURES / "mix" / "mix.vhd",))
    return ProgramModel(program, library, cache=tmp_path_factory.mktemp("cache"))
