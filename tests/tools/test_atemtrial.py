"""Exercise capture orchestration without a switcher or display."""

# pylint: disable=missing-function-docstring
from argparse import Namespace
from unittest.mock import MagicMock, call
import numpy as np
import pytest
from syncsummoner.device.transport import Transport
from syncsummoner.probe.patterns import read_codes
from tools import atemtrial as trial, atemchart as chart


def test_chart():
    pictures = list(chart.frames(width=320, height=180, hold=2))
    strips = np.stack([frame[-8:] for frame in pictures])
    np.testing.assert_array_equal(read_codes(strips / np.float32(255), bits=16), np.arange(20))
    assert pictures[14][0, 0, 0] == 255 and pictures[15][0, 0, 0] == 0


def test_run_chart(tmp_path, monkeypatch):
    args = Namespace(out=tmp_path, pi="pi", seconds=30)
    run = MagicMock()
    monkeypatch.setattr(trial.subprocess, "run", run)
    with pytest.raises(ValueError):
        trial.play_command("a;b", 30)
    status = tmp_path / "test.json"
    status.write_text("{}")
    with pytest.raises(RuntimeError, match="incomplete"):
        trial.run_chart(args, "test")
    status.write_text('{"locked":true,"ended":true,"flips":900}')
    trial.run_chart(args, "test")
    assert "./kmsplay" in run.call_args_list[0].args[0][-1]
    assert run.call_count == 6


def test_cycle(tmp_path, monkeypatch):
    args = Namespace(cycle=True, out=tmp_path, pi="pi")
    device = MagicMock()
    device.program_payload.return_value = {"name": "Passthru"}
    monkeypatch.setattr(Transport, "open", MagicMock(return_value=device))
    run = MagicMock(side_effect=RuntimeError("player"))
    monkeypatch.setattr(trial, "run_chart", run)
    with pytest.raises(RuntimeError, match="player"):
        trial.playout(args)
    assert [c.args[0] for c in device.load_program.call_args_list] == ["Colorbars", "Derez", "Passthru"]
    device.close.assert_called_once()


def test_trial(tmp_path, monkeypatch):
    args = Namespace(
        cycle=False,
        out=tmp_path / "test",
        host="unit",
        port=9000,
        seconds=30,
        input=1,
        usb="cam",
        bitrate=9000000,
    )
    mocks = MagicMock()
    for name in ("Ethernet", "Switcher", "local_address", "listener", "Recorder", "run_chart"):
        monkeypatch.setattr(trial, name, getattr(mocks, name))
    unit = mocks.Switcher.return_value
    state = {
        "upstream_key": True,
        "downstream_key": False,
        "video_mode": "1080p30",
        "program": 1,
        "black": False,
    }
    unit.sync.return_value = state
    with pytest.raises(RuntimeError, match="keyers"):
        trial.trial(args)
    unit.local_stream.assert_not_called()
    state["upstream_key"] = False
    args.out = tmp_path / "paired"
    receiver = mocks.listener.return_value.__enter__.return_value
    receiver.returncode = 0
    receiver.poll.side_effect = [None, 0]
    worker = MagicMock()
    monkeypatch.setattr(trial, "ThreadPoolExecutor", worker)
    pool = worker.return_value.__enter__.return_value
    pool.submit.side_effect = lambda func, arg: (func(arg), MagicMock())[1]
    trial.trial(args)
    mocks.run_chart.assert_called_once_with(args, "paired")
    assert mocks.Recorder.return_value.recording.call_args == call(args.out / "usb.mkv", settle_s=0)
    unit.receive.assert_called_once()
    unit.local_stream.return_value.__exit__.assert_called_once()


def test_cli(monkeypatch, tmp_path):
    path = tmp_path / "chart.mkv"
    monkeypatch.setattr("sys.argv", ["atemchart", str(path)])
    picture = np.zeros((1080, 1920, 3), np.uint8)
    monkeypatch.setattr(chart, "frames", lambda: [picture])
    chart.main()
    assert path.stat().st_size > 0
    monkeypatch.setattr("sys.argv", ["atemtrial", "--host", "switch", "--cycle", str(tmp_path)])
    run = MagicMock()
    monkeypatch.setattr(trial, "trial", run)
    trial.main()
    args = run.call_args.args[0]
    assert args.cycle and args.host == "switch" and args.out == tmp_path
