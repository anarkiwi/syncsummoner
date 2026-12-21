"""Video memory classification on synthetic flattened chip netlists."""

# pylint: disable=missing-function-docstring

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
