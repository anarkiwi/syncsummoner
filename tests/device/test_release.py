"""Fetching an upgrade's three releases, verified, into a card mirror, against a fake GitHub."""

# pylint: disable=missing-function-docstring

import json
import urllib.error
import urllib.request

import pytest

from syncsummoner import cli
from syncsummoner.device import release
from syncsummoner.program.library import Library
from tests.releases import (
    BLUR,
    COMMUNITY_RELEASES,
    FIRMWARE_RELEASES,
    PUBLISHED,
    QUILT,
    community,
    github,
    official,
    sha,
    vmprog,
)


def test_fetch_lays_out_the_card_both_libraries_install(tmp_path):
    http = github()
    record = release.fetch(tmp_path, opener=http)
    mirror = tmp_path / "card" / "programs"
    assert sorted(p.relative_to(mirror).as_posix() for p in mirror.rglob("*") if p.is_file()) == [
        "boneoh/crush.vmprog",
        "czartroniks/quilt.vmprog",
        "lzx/blur.vmprog",
        "manifest.json",
    ]
    assert (mirror / "lzx" / "blur.vmprog").read_bytes() == BLUR
    listed = json.loads((mirror / "manifest.json").read_text())
    assert listed["version"] == "1.0.14" and listed["created"] == PUBLISHED
    assert [p["file"] for p in listed["programs"]] == [
        "boneoh/crush.vmprog",
        "czartroniks/quilt.vmprog",
        "lzx/blur.vmprog",
    ]
    assert (
        record["firmware"]["tag"] == "videomancer/1.0.2" and record["firmware"]["sha256_source"] == "github"
    )
    assert record["programs"]["sha256_source"].endswith(".zip.sha256")
    assert record["community"]["asset"] == "videomancer-community-programs-rev_b-1.1.3.zip"
    assert record["community"]["sha256"] == sha(community())
    assert record["card"] == {
        "files": 4,
        "programs": 3,
        "bytes": sum(p.stat().st_size for p in mirror.rglob("*.*")),
    }
    assert json.loads((tmp_path / "release.json").read_text()) == record
    sources = (tmp_path / "sources.txt").read_text().strip()
    assert sources == f"{tmp_path}/firmware/videomancer-1.0.2.uf2,{mirror}" == record["sources"]
    names = sorted(p.name for p in Library.of(sources.split(",")).programs)
    assert names == [
        "Passthru",
        "boneoh/RGB Bit Crush",
        "czartroniks/Quilt",
        "lzx/Blur",
        "teletect/Teletect RamBend",
    ]


def test_a_second_fetch_downloads_and_rebuilds_nothing(tmp_path):
    release.fetch(tmp_path, opener=github())
    manifest = tmp_path / "card" / "programs" / "manifest.json"
    stamp = manifest.stat().st_mtime_ns
    again = github()
    release.fetch(tmp_path, opener=again)
    assert not [u for u in again.downloads() if not u.endswith(".sha256")]
    assert manifest.stat().st_mtime_ns == stamp


def test_a_new_library_release_rebuilds_the_mirror(tmp_path):
    release.fetch(tmp_path, opener=github())
    extra = vmprog("com.czartroniks.fray", "Fray", "czartroniks")
    release.fetch(tmp_path, opener=github(others=community(**{"programs/czartroniks/fray.vmprog": extra})))
    assert (tmp_path / "card" / "programs" / "czartroniks" / "fray.vmprog").read_bytes() == extra


def test_latest_is_stable_unless_prereleases_are_asked_for():
    http = github()
    assert release.resolve("firmware", "latest", opener=http).version == "1.0.2"
    assert release.resolve("firmware", "latest", prereleases=True, opener=http).version == "1.0.3-rc.1"
    assert release.resolve("community", "latest", prereleases=True, opener=http).tag == "1.2.0-rc.1"
    assert release.resolve("community", "1.1.3", opener=http).sha256_source.endswith(".zip.sha256")
    with pytest.raises(release.ReleaseError, match="no .* release matches"):
        release.resolve("programs", "9.9.9", opener=http)


def test_a_download_that_misses_its_published_digest_is_refused(tmp_path):
    http = github()
    tampered = bytearray(official())
    tampered[100] ^= 1
    http.routes["https://dl.example/videomancer-program-library-1.0.14.zip"] = bytes(tampered)
    with pytest.raises(release.ReleaseError, match="sha256"):
        release.fetch(tmp_path, opener=http)
    assert not list((tmp_path / "downloads").glob("videomancer-program-library*"))


def test_a_sidecar_that_disagrees_with_github_is_refused():
    http = github()
    http.routes["https://dl.example/videomancer-community-programs-rev_b-1.1.3.zip.sha256"] = (
        f"{'0' * 64}  videomancer-community-programs-rev_b-1.1.3.zip\n".encode()
    )
    with pytest.raises(release.ReleaseError, match="GitHub records"):
        release.resolve("community", "1.1.3", opener=http)


def test_an_asset_with_no_published_digest_is_refused():
    http = github()
    listing = json.loads(http.routes[FIRMWARE_RELEASES])
    for item in listing[1]["assets"]:
        item.pop("digest")
    http.routes[FIRMWARE_RELEASES] = json.dumps(listing).encode()
    with pytest.raises(release.ReleaseError, match="no published sha256"):
        release.resolve("firmware", "1.0.2", opener=http)


def test_a_release_without_the_asset_is_refused():
    http = github()
    listing = json.loads(http.routes[COMMUNITY_RELEASES])
    listing[1]["assets"] = [a for a in listing[1]["assets"] if "rev_b" not in a["name"]]
    http.routes[COMMUNITY_RELEASES] = json.dumps(listing).encode()
    with pytest.raises(release.ReleaseError, match="carries no community asset"):
        release.resolve("community", "1.1.3", opener=http)


def test_a_path_both_libraries_hold_fails_the_mirror(tmp_path):
    http = github(others=community(**{"programs/lzx/blur.vmprog": BLUR}))
    with pytest.raises(release.ReleaseError, match="both hold lzx/blur.vmprog"):
        release.fetch(tmp_path, opener=http)
    assert not (tmp_path / "card" / "programs").exists()


def test_a_manifest_clash_fails_the_mirror_and_keeps_the_last_one(tmp_path):
    release.fetch(tmp_path, opener=github())
    twin = vmprog("com.czartroniks.quilt", "Quilt Two", "czartroniks")
    http = github(others=community(**{"programs/czartroniks/twin.vmprog": twin}))
    with pytest.raises(release.ReleaseError, match="duplicate program_id"):
        release.fetch(tmp_path, opener=http)
    mirror = tmp_path / "card" / "programs"
    assert (mirror / "czartroniks" / "quilt.vmprog").read_bytes() == QUILT
    assert not (mirror / "czartroniks" / "twin.vmprog").exists()
    assert not list(tmp_path.glob("card/.*"))


def test_rate_limits_name_the_token_and_the_token_is_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t0ken")
    http = github()
    http.routes[COMMUNITY_RELEASES] = urllib.error.HTTPError(COMMUNITY_RELEASES, 403, "Forbidden", {}, None)
    with pytest.raises(release.ReleaseError, match="GITHUB_TOKEN"):
        release.fetch(tmp_path, opener=http)
    assert dict(http.seen[0][1])["Authorization"] == "Bearer t0ken"


def test_an_unreachable_api_and_a_malformed_listing_are_errors():
    http = github()
    http.routes[FIRMWARE_RELEASES] = OSError("unreachable")
    with pytest.raises(release.ReleaseError, match="unreachable"):
        release.github_releases("lzxindustries/videomancer-firmware", opener=http)
    http.routes[FIRMWARE_RELEASES] = b"{}"
    with pytest.raises(release.ReleaseError, match="expected a list"):
        release.github_releases("lzxindustries/videomancer-firmware", opener=http)


def test_cli_fetch_writes_the_release(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(urllib.request, "urlopen", github())
    assert cli.main(["upgrade", "fetch", "--into", str(tmp_path / "up"), "--community", "1.1.3"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["community"]["version"] == "1.1.3"
    assert (tmp_path / "up" / "firmware" / "videomancer-1.0.2.uf2").stat().st_size == record["firmware"][
        "size"
    ]
