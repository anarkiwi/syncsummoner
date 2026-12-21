"""Video memory classification on synthetic flattened chip netlists."""

# pylint: disable=missing-function-docstring

import json

import pytest

from syncsummoner.program import hdl


def chip(**cells):
    ports = {
        "ADV7611_D[0]": {"direction": "input", "bits": [2]},
        "ADV7513_D[0]": {"direction": "output", "bits": [3]},
        "ADV7611_CLK": {"direction": "input", "bits": [4]},
        "select": {"direction": "input", "bits": [5]},
    }
    module = {"ports": ports, "cells": cells, "netnames": {}}
    return hdl.Netlist({"modules": {"top": module}}, "top")


def ram(write, read, **controls):
    pins = {
        "WDATA": write,
        "RDATA": read,
        "WE": "1",
        "WCLKE": "1",
        "WCLK": 4,
        "RCLK": 4,
        "RE": "1",
        "RCLKE": "1",
        "RADDR": "0",
        "WADDR": "0",
        "MASK": "0",
        **controls,
    }
    return {
        "type": "SB_RAM40_4K",
        "port_directions": {p: "output" if p == "RDATA" else "input" for p in pins},
        "connections": {p: [bit] for p, bit in pins.items()},
    }


def mux(a, b, out):
    return {
        "type": "$mux",
        "port_directions": {"A": "input", "B": "input", "S": "input", "Y": "output"},
        "connections": {"A": [a], "B": [b], "S": [5], "Y": [out]},
    }


@pytest.mark.parametrize("missing", ["ADV7611_D[0]", "ADV7513_D[0]"])
def test_missing_video_port_is_not_a_stateless_verdict(missing):
    net = chip(line=ram(2, 3))
    del net.module["ports"][missing]
    with pytest.raises(hdl.ToolError):
        hdl.memory_paths(net)


@pytest.mark.parametrize("disabled", ["WE", "WCLKE"])
def test_video_addressed_rom_holds_no_input_history(disabled):
    net = chip(lut=ram(2, 3, RADDR=2, **{disabled: "0"}))
    assert hdl.memory_paths(net) == {"status": "none", "buffers": [], "recursive": []}


def test_exclude_cycles_missing_either_end_of_the_video_path():
    net = chip(
        line=ram(2, 6),
        visible=mux(6, 7, 3),
        oscillator=ram(7, 7),
        unused=ram(8, 9),
        accumulate=mux(2, 9, 8),
    )
    assert hdl.memory_paths(net) == {"status": "buffered", "buffers": ["line"], "recursive": []}


def test_only_feedback_memory_is_recursive():
    net = chip(history=ram(6, 7), blend=mux(2, 7, 6), delay=ram(7, 3))
    assert hdl.memory_paths(net) == {
        "status": "recursive",
        "buffers": ["delay", "history"],
        "recursive": ["history"],
    }


def test_feedback_across_two_memories():
    net = chip(second=ram(7, 3), first=ram(6, 7), blend=mux(2, 3, 6))
    assert hdl.memory_paths(net) == {
        "status": "recursive",
        "buffers": ["first", "second"],
        "recursive": ["first", "second"],
    }


def test_video_written_and_read_once_is_buffered():
    assert hdl.memory_paths(chip(line=ram(2, 3))) == {
        "status": "buffered",
        "buffers": ["line"],
        "recursive": [],
    }


def test_data_lanes_do_not_connect_unrelated_paths():
    cell = ram(2, 7)
    cell["connections"].update(WDATA=[2, 7], RDATA=[3, 7], MASK=["0", "0"])
    assert hdl.memory_paths(chip(line=cell))["status"] == "buffered"
    cell["connections"]["MASK"][0] = "1"
    assert hdl.memory_paths(chip(line=cell))["status"] == "none"


def test_ram_modes_route_data_through_shared_columns():
    cell = ram(2, 3)
    cell["connections"].update(WDATA=["0", 2, "0", "0"], RDATA=[3, "0", "0", "0"], MASK=["0"] * 4)
    cell["parameters"] = {"WRITE_MODE": "10", "READ_MODE": "0"}
    assert hdl.memory_paths(chip(line=cell))["buffers"] == ["line"]
    cell["parameters"]["READ_MODE"] = "10"
    assert hdl.memory_paths(chip(line=cell))["buffers"] == []


def test_inventory_reports_uncertainty_for_unreadable_design(monkeypatch, tmp_path, quilt_bytes, capsys):
    from syncsummoner import cli
    from syncsummoner.program.library import Library
    from tests.program.conftest import library_zip

    release = library_zip(tmp_path / "lib.zip", {"czartroniks/quilt.vmprog": quilt_bytes})
    library = Library(sdk=tmp_path, releases=(release,))
    monkeypatch.setattr(Library, "default", lambda: library)

    def missing(*_):
        raise hdl.ToolError("no pin map")

    monkeypatch.setattr(hdl, "chip_netlist", missing)
    assert cli.main(["program", "history"]) == 1
    row = json.loads(capsys.readouterr().out)["programs"][0]
    assert row["status"] == "unknown" and row["error"] == "no pin map"
    monkeypatch.setattr(hdl, "chip_netlist", lambda *_: chip(store=ram(2, 3)))
    assert cli.main(["program", "history", row["program"]]) == 0
    assert json.loads(capsys.readouterr().out)["programs"][0]["status"] == "buffered"
    assert cli.main(["program", "history", row["program"], row["program"]]) == 1
    monkeypatch.setattr(Library, "default", Library)
    assert cli.main(["program", "history"]) == 1
