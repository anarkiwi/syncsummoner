"""The SDK core layouts ``program_top`` is elaborated against, and the netlist cache keyed on them."""

# pylint: disable=missing-function-docstring

from pathlib import Path

import pytest

from syncsummoner.program import hdl
from syncsummoner.program.library import Library, Program
from syncsummoner.program.model import ProgramModel
from syncsummoner.program.vmprog import read_package
from tests.program.conftest import FIXTURES, SDK, SDK_PER_CORE, needs_hdl

COMMON = ("serial", "dsp", "utils", "video_stream", "video_timing", "video_sync")


def tree(root: Path, shared: bool) -> Path:
    """A minimal SDK tree with the yuv444_30b core in the shared or the per-core layout."""
    common = root / "fpga" / "common" / "rtl"
    for d in (*COMMON, "core_config"):
        (common / d).mkdir(parents=True)
    for d in COMMON:
        (common / d / f"{d}_b.vhd").write_text(d)
        (common / d / f"{d}_a.vhd").write_text(d)
    (common / "core_config" / "hd_hdmi_pkg.vhd").write_text("hd_hdmi")
    (common / "core_config" / "sd_hdmi_pkg.vhd").write_text("sd_hdmi")
    core = root / "fpga" / "core"
    own = core / "yuv444_30b" / "rtl"
    own.mkdir(parents=True)
    if shared:
        (core / "rtl").mkdir()
        for name in ("core_pkg", "program_top", "core_top"):
            (core / "rtl" / f"{name}.vhd").write_text(name)
        (own / "core_select_pkg.vhd").write_text("yuv")
    else:
        for name in ("core_pkg", "program_top", "core_top"):
            (own / f"{name}.vhd").write_text(name)
    return root


def relative(root: Path, files) -> list[str]:
    return [str(Path(f).relative_to(root)) for f in files]


def test_the_shared_core_is_selected_by_its_core_select_pkg(tmp_path):
    root = tree(tmp_path, shared=True)
    assert relative(root, hdl.core_files(root, "yuv444_30b")) == [
        "fpga/core/rtl/core_pkg.vhd",
        "fpga/core/yuv444_30b/rtl/core_select_pkg.vhd",
        "fpga/core/rtl/program_top.vhd",
    ]


def test_a_per_core_sdk_gives_the_cores_own_package_and_entity(tmp_path):
    root = tree(tmp_path, shared=False)
    assert relative(root, hdl.core_files(root, "yuv444_30b")) == [
        "fpga/core/yuv444_30b/rtl/core_pkg.vhd",
        "fpga/core/yuv444_30b/rtl/program_top.vhd",
    ]


@pytest.mark.parametrize("shared", [True, False])
def test_a_core_the_sdk_does_not_have_is_named(tmp_path, shared):
    root = tree(tmp_path, shared)
    with pytest.raises(hdl.ToolError, match="no core yuv422_20b"):
        hdl.core_files(root, "yuv422_20b")


def test_rtl_files_follow_the_sdk_build_order(tmp_path):
    root = tree(tmp_path, shared=True)
    program = tmp_path / "p.vhd"
    program.write_text("p")
    files = relative(tmp_path, hdl.rtl_files(root, "yuv444_30b", "hd_hdmi", [program]))
    common = [f"fpga/common/rtl/{d}/{d}_{x}.vhd" for d in COMMON for x in "ab"]
    assert files[3:] == ["fpga/common/rtl/core_config/hd_hdmi_pkg.vhd", *common, "p.vhd"]
    assert not any("core_top" in f for f in files)


def test_the_fingerprint_follows_every_files_name_and_content(tmp_path):
    root = tree(tmp_path, shared=True)
    files = hdl.rtl_files(root, "yuv444_30b", "hd_hdmi", [])
    first = hdl.fingerprint(files)
    assert hdl.fingerprint(files) == first
    assert hdl.fingerprint(hdl.rtl_files(root, "yuv444_30b", "sd_hdmi", [])) != first
    (root / "fpga" / "common" / "rtl" / "dsp" / "dsp_a.vhd").write_text("changed")
    assert hdl.fingerprint(files) != first


def quilt(sources=(FIXTURES / "quilt" / "quilt.vhd",)) -> Program:
    return Program(
        read_package((FIXTURES / "quilt" / "quilt.vmprog").read_bytes()), "quilt", "czartroniks", sources
    )


def test_a_netlist_from_source_is_cached_per_sdk_core_and_bitstreams_are_not(tmp_path):
    shared, per_core = tree(tmp_path / "new", shared=True), tree(tmp_path / "old", shared=False)
    core = quilt().package.config.core
    for root in (shared, per_core):
        (root / "fpga" / "core" / core / "rtl").mkdir(parents=True, exist_ok=True)
        for f in ("core_select_pkg", "core_pkg", "program_top"):
            (root / "fpga" / "core" / core / "rtl" / f"{f}.vhd").write_text(f"{root.name} {f}")
    rtl = [
        ProgramModel(quilt(), Library(sdk=r), cache=tmp_path / "c", source="rtl") for r in (shared, per_core)
    ]
    chip = [
        ProgramModel(quilt(), Library(sdk=r), cache=tmp_path / "c", source="bitstream")
        for r in (shared, per_core)
    ]
    assert rtl[0].cache != rtl[1].cache and rtl[0].cache.parent == rtl[1].cache.parent
    assert all(m.cache.name.startswith("rtl-hd_hdmi-") for m in rtl)
    assert chip[0].cache == chip[1].cache and chip[0].cache.name == "bitstream-hd_hdmi"


def test_a_source_netlist_needs_an_sdk(tmp_path):
    with pytest.raises(hdl.ToolError, match="no Videomancer SDK"):
        ProgramModel(quilt(), Library(), cache=tmp_path, source="rtl")


@needs_hdl
@pytest.mark.parametrize("sdk", [SDK, SDK_PER_CORE], ids=["shared-core", "per-core"])
def test_quilt_elaborates_against_either_layout_and_reads_the_same_bits(sdk, tmp_path):
    if not (sdk / "fpga").is_dir():
        pytest.skip(f"no SDK at {sdk}")
    rtl = ProgramModel(quilt(), Library(sdk=sdk), cache=tmp_path, source="rtl")
    want = {1: (8, 9), 2: tuple(range(10)), 3: tuple(range(10)), 4: tuple(range(2, 10)), 5: (6, 7, 8, 9)}
    want |= {6: (8, 9), 12: tuple(range(2, 10))} | {p: (p - 7,) for p in range(7, 12)}
    assert rtl.resolution() == want
