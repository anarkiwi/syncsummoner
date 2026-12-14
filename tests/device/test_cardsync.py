"""Installing a fetched card by content and verifying the device against it, on a fake card shell."""

# pylint: disable=missing-function-docstring

import json

import pytest
from pyvmancer import device as vm_device
from pyvmancer.errors import VmancerError

from syncsummoner import cli
from syncsummoner.device import cardsync, release
from tests.releases import BLUR, CRUSH, QUILT, FakeCard, github, vmprog

NAMES = ["Blur", "Passthru", "boneoh/RGB Bit Crush", "czartroniks/Quilt"]


@pytest.fixture(name="up")
def fetched(tmp_path):
    release.fetch(tmp_path / "up", opener=github())
    return tmp_path / "up"


@pytest.fixture(name="old")
def old_card(tmp_path):
    """The offline copy as the card held it: blur rewritten in place, quilt absent, an old program."""
    root = tmp_path / "old"
    for rel, data in {
        "lzx/blur.vmprog": BLUR[:-1] + bytes([BLUR[-1] ^ 1]),
        "boneoh/crush.vmprog": CRUSH,
        "gone/retired.vmprog": vmprog("com.gone.retired", "Retired", "gone"),
        "manifest.json": b"{}",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def card_of(old, **kw):
    return FakeCard(
        {p.relative_to(old).as_posix(): p.read_bytes() for p in old.rglob("*") if p.is_file()}, **kw
    )


def test_a_same_size_change_is_uploaded_and_the_manifest_goes_last(up, old):
    steps = cardsync.plan(up / "card" / "programs", old, prune=True)
    assert steps.reasons == {
        "lzx/blur.vmprog": "changed",
        "czartroniks/quilt.vmprog": "new",
        "manifest.json": "manifest",
    }
    assert steps.upload[-1] == "manifest.json" and steps.unchanged == ["boneoh/crush.vmprog"]
    assert steps.prune == ["gone/retired.vmprog"]
    assert steps.summary()["bytes"] == sum(steps.sizes[r] for r in steps.upload)
    assert not cardsync.plan(up / "card" / "programs", old).prune


def test_the_card_listing_adds_what_the_copy_missed_and_names_the_prunes(up, old):
    card = {"lzx/blur.vmprog": len(BLUR), "manifest.json": 2, "other/x.vmprog": 9, "settings.json": 4}
    steps = cardsync.plan(up / "card" / "programs", old, prune=True, card=card)
    assert steps.reasons["boneoh/crush.vmprog"] == "card differs"
    assert steps.prune == ["other/x.vmprog"]


def test_install_lands_every_change_prunes_and_empties(up, old):
    shell = card_of(old)
    mirror = up / "card" / "programs"
    held = cardsync.card_files(shell)
    steps = cardsync.plan(mirror, old, prune=True, card=held)
    result = cardsync.apply(shell, mirror, steps, held=held)
    for rel, path in cardsync.mirror_files(mirror).items():
        assert shell.files[f"sd:/programs/{rel}"] == path.read_bytes()
    assert shell.puts[-1] == "sd:/programs/manifest.json"
    assert shell.removed == ["sd:/programs/gone/retired.vmprog", "sd:/programs/gone"]
    assert "sd:/programs/czartroniks" in shell.dirs
    assert result["link_drops"] == 0 and result["pruned"] == ["gone/retired.vmprog"]


def test_a_dropped_link_reopens_and_resends_the_file_in_flight(up, old):
    shell = card_of(old, drops=1)
    second = shell.share()
    mirror = up / "card" / "programs"
    steps = cardsync.plan(mirror, old)
    result = cardsync.apply(shell, mirror, steps, held=cardsync.card_files(shell), reopen=lambda: second)
    assert result["link_drops"] == 1 and shell.closed
    assert shell.files["sd:/programs/czartroniks/quilt.vmprog"] == QUILT


def test_a_link_that_stays_down_stops_the_install(up, old):
    shell = card_of(old, drops=9)
    steps = cardsync.plan(up / "card" / "programs", old)
    with pytest.raises(cardsync.InstallError, match="re-run to resume"):
        cardsync.apply(
            shell, up / "card" / "programs", steps, held={}, reopen=lambda: card_of(old, drops=9), attempts=3
        )
    with pytest.raises(cardsync.InstallError, match="link lost"):
        cardsync.apply(card_of(old, drops=1), up / "card" / "programs", steps, held={})


def test_a_refused_write_is_sent_again_and_one_that_keeps_failing_stops(up, old):
    mirror = up / "card" / "programs"
    steps = cardsync.plan(mirror, old)
    shell, pauses = card_of(old, refusals=2), []
    result = cardsync.apply(shell, mirror, steps, held=cardsync.card_files(shell), sleep=pauses.append)
    assert result["refused_writes"] == 2 and pauses == [2.0, 2.0] and result["link_drops"] == 0
    for rel, path in cardsync.mirror_files(mirror).items():
        assert shell.files[f"sd:/programs/{rel}"] == path.read_bytes()
    with pytest.raises(cardsync.InstallError, match="refused the write.*re-run to resume"):
        cardsync.apply(card_of(old, refusals=9), mirror, steps, held={}, attempts=3, sleep=pauses.append)


def test_a_short_upload_is_caught_by_stat(up, old):
    steps = cardsync.plan(up / "card" / "programs", old)
    with pytest.raises(cardsync.InstallError, match="card holds"):
        cardsync.apply(card_of(old, short=True), up / "card" / "programs", steps, held={})


def test_the_reopener_waits_for_the_device_to_come_back():
    calls, sleeps = [], []

    def opener(**kw):
        calls.append(kw)
        if len(calls) < 3:
            raise VmancerError("not yet")
        return "shell"

    reopen = cardsync.reopener("SN1", sleep=sleeps.append, open_shell=opener, stall=5)
    assert reopen() == "shell" and calls[-1] == {"serial_number": "SN1", "stall": 5}
    assert sleeps == [3.0, 1.0, 1.0]
    with pytest.raises(cardsync.InstallError, match="did not come back"):
        cardsync.reopener(sleep=sleeps.append, open_shell=opener, attempts=0)()


def installed(up):
    mirror = up / "card" / "programs"
    files = {p.relative_to(mirror).as_posix(): p.read_bytes() for p in mirror.rglob("*") if p.is_file()}
    return FakeCard(files, programs=NAMES)


def test_verify_passes_a_device_running_the_release(up):
    report = cardsync.verify(installed(up), up)
    assert report["ok"] and report["firmware"] == {"expected": "1.0.2", "device": "1.0.2"}
    card = installed(up)
    card.listed = [*NAMES, "teletect/Teletect RamBend"]
    assert cardsync.verify(card, up)["ok"], "a firmware program listed in its author's folder is no stranger"


def test_verify_reports_each_kind_of_mismatch(up):
    card = installed(up)
    card.version_text = "1.0.1"
    card.listed = ["Blur", "Passthru", "boneoh/RGB Bit Crush", "someone/Extra"]
    card.files["sd:/programs/lzx/blur.vmprog"] = b"x"
    del card.files["sd:/programs/czartroniks/quilt.vmprog"]
    report = cardsync.verify(card, up)
    assert not report["ok"]
    assert report["programs"] == {"missing": ["czartroniks/Quilt"], "unexpected": ["someone/Extra"]}
    assert report["files"]["missing"] == ["czartroniks/quilt.vmprog"]
    assert report["files"]["size_mismatch"] == {"lzx/blur.vmprog": {"card": 1, "mirror": len(BLUR)}}


def test_cli_install_is_a_dry_run_without_yes(up, old, monkeypatch, capsys):
    monkeypatch.setattr(vm_device, "open_shell", pytest.fail)
    assert cli.main(["upgrade", "install", str(up), "--old-card", str(old), "--prune"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["upload"], plan["unchanged"], plan["prune"]) == (3, 1, 1)


def test_cli_install_and_verify_on_the_device(up, old, monkeypatch, capsys):
    shell = card_of(old, programs=NAMES)
    monkeypatch.setattr(vm_device, "open_shell", lambda **kw: shell.share())
    monkeypatch.setenv("SYNCSUMMONER_CARD", str(old))
    assert cli.main(["upgrade", "install", str(up), "--yes"]) == 0
    assert json.loads(capsys.readouterr().out)["upload"] == 3
    assert cli.main(["upgrade", "verify", str(up)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    shell.listed.append("someone/Extra")
    assert cli.main(["upgrade", "verify", str(up)]) == 1


def test_cli_install_needs_a_fetched_directory_and_tolerates_no_copy(up, tmp_path, monkeypatch, capsys):
    assert cli.main(["upgrade", "install", str(tmp_path / "nothing")]) == 1
    monkeypatch.delenv("SYNCSUMMONER_CARD", raising=False)
    monkeypatch.chdir(tmp_path)
    assert cardsync.default_card() == tmp_path / "captures" / "card" / "programs"
    assert cli.main(["upgrade", "install", str(up)]) == 0
    assert json.loads(capsys.readouterr().out)["upload"] == 4
