"""Fetch the firmware, official library and community library of an upgrade, and lay them out as the card.

Each asset is verified against its published sha256 (its ``.sha256`` sidecar, else GitHub's recorded
digest). ``fetch`` writes ``downloads/``, the card mirror ``card/programs/`` with one manifest over both
libraries, ``firmware/``, ``release.json`` and ``sources.txt``; a verified download or mirror is reused.
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from pyvmancer.errors import FirmwareError
from pyvmancer.firmware import (
    FIRMWARE_PRODUCT,
    FIRMWARE_REPO,
    GITHUB_API,
    HTTP_TIMEOUT,
    TOKEN_ENV,
    Asset,
    Release,
    download_asset,
    fetch_bytes,
    inspect_uf2,
    resolve_release,
)
from pyvmancer.library import LIBRARY_PRODUCT, file_digest, parse_checksums

from syncsummoner.device import manifest
from syncsummoner.probe.store import atomic_write
from syncsummoner.progress import LOG, transfer

__all__ = ["COMMUNITY_REPO", "Pick", "ReleaseError", "build_mirror", "fetch", "resolve", "sources_of"]

COMMUNITY_REPO = "lzxindustries/videomancer-community-programs"
COMMUNITY_ASSET = "videomancer-community-programs-rev_b-{version}.zip"
ARCHIVE_ROOT = "programs/"
MANIFEST = "manifest.json"
RELEASE_JSON = "release.json"
SOURCES_TXT = "sources.txt"
CHECKSUMS = "checksums.sha256"

Opener = Callable[..., Any]


class ReleaseError(RuntimeError):
    """A release that cannot be resolved, verified or laid out as a card."""


@dataclass(frozen=True)
class Pick:
    """One resolved release asset and the sha256 it must have."""

    role: str
    repo: str
    tag: str
    version: str
    prerelease: bool
    published: str | None
    asset: str
    url: str
    size: int
    sha256: str
    sha256_source: str

    def summary(self) -> dict[str, Any]:
        """What ``release.json`` records of it."""
        found = asdict(self)
        found.pop("role")
        found.pop("url")
        return found


def _token() -> str | None:
    return next((os.environ[name] for name in TOKEN_ENV if os.environ.get(name)), None)


def github_releases(repo: str, *, opener: Opener | None = None, pages: int = 10) -> list[dict[str, Any]]:
    """Every release object the GitHub API lists for ``repo``, with ``$GITHUB_TOKEN`` if set."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "syncsummoner"}
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    found: list[dict[str, Any]] = []
    for page in range(1, pages + 1):
        url = f"{GITHUB_API}/repos/{repo}/releases?per_page=100&page={page}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with (opener or urllib.request.urlopen)(request, timeout=HTTP_TIMEOUT) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            hint = "; set GITHUB_TOKEN if this is rate limiting" if err.code in (401, 403, 429) else ""
            raise ReleaseError(f"{url}: HTTP {err.code} {err.reason}{hint}") from err
        except OSError as err:
            raise ReleaseError(f"{url}: {err}") from err
        if not isinstance(payload, list):
            raise ReleaseError(f"{url}: expected a list of releases")
        found += payload
        if len(payload) < 100:
            break
    return found


def _asset(release: Release, role: str) -> Asset:
    if role == "firmware":
        asset = release.firmware
    elif role == "programs":
        asset = release.archive
    else:
        name = COMMUNITY_ASSET.format(version=release.version)
        asset = next((a for a in release.assets if a.name == name), None)
    if asset is None:
        raise ReleaseError(f"{release.tag} carries no {role} asset: {[a.name for a in release.assets]}")
    return asset


def _published_digest(release: Release, asset: Asset, raw: dict[str, Any], opener) -> tuple[str, str]:
    """The asset's sha256 from its sidecar, cross-checked with GitHub's own digest; or GitHub's alone."""
    recorded = next((a.get("digest") or "" for a in raw.get("assets", []) if a.get("name") == asset.name), "")
    github = recorded.removeprefix("sha256:").lower() if recorded.startswith("sha256:") else ""
    sidecar = next((a for a in release.assets if a.name in (f"{asset.name}.sha256", CHECKSUMS)), None)
    if sidecar is not None:
        text = fetch_bytes(sidecar, token=_token(), opener=opener).decode("utf-8", "replace")
        listed = parse_checksums(text).get(asset.name)
        if listed:
            if github and github != listed:
                raise ReleaseError(f"{asset.name}: {sidecar.name} says {listed}, GitHub records {github}")
            return listed, sidecar.name
    if github:
        return github, "github"
    raise ReleaseError(f"{release.tag}: no published sha256 for {asset.name}")


def resolve(role: str, spec: str, *, prereleases: bool = False, opener: Opener | None = None) -> Pick:
    """The ``firmware``, ``programs`` or ``community`` release ``spec`` names (``latest``: newest stable)."""
    repo, product = {
        "firmware": (FIRMWARE_REPO, FIRMWARE_PRODUCT),
        "programs": (FIRMWARE_REPO, LIBRARY_PRODUCT),
        "community": (COMMUNITY_REPO, None),
    }[role]
    raw = github_releases(repo, opener=opener)
    if product:
        raw = [r for r in raw if str(r.get("tag_name", "")).startswith(f"{product}/")]
    releases = sorted((Release.from_json(r) for r in raw), key=lambda r: r.sort_key, reverse=True)
    try:
        release = resolve_release(spec, releases=releases, product=product, stable_only=not prereleases)
    except FirmwareError as err:
        raise ReleaseError(f"{repo}: {err}") from err
    asset = _asset(release, role)
    by_tag = {r.get("tag_name"): r for r in raw}
    digest, source = _published_digest(release, asset, by_tag[release.tag], opener)
    return Pick(
        role=role,
        repo=repo,
        tag=release.tag,
        version=release.version,
        prerelease=release.prerelease,
        published=release.published_at,
        asset=asset.name,
        url=asset.url,
        size=asset.size,
        sha256=digest,
        sha256_source=source,
    )


def _validator(pick: Pick) -> Callable[[str], None]:
    def check(path: str) -> None:
        actual = file_digest(path)
        if actual != pick.sha256:
            raise FirmwareError(f"{pick.asset}: sha256 {actual}, published {pick.sha256}")
        if pick.asset.endswith(".uf2"):
            inspect_uf2(path)
            return
        try:
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise FirmwareError(f"{pick.asset}: archive is corrupt")
        except zipfile.BadZipFile as err:
            raise FirmwareError(f"{pick.asset}: not a zip archive") from err

    return check


def download(pick: Pick, directory: Path, *, opener: Opener | None = None) -> Path:
    """The verified asset in ``directory``, reused when already there and valid."""
    with transfer(pick.size, desc=pick.asset) as progress:
        try:
            path = download_asset(
                Asset(pick.asset, pick.url, pick.size),
                str(directory),
                token=_token(),
                opener=opener,
                progress=progress,
                reuse=True,
                validate=_validator(pick),
            )
        except FirmwareError as err:
            raise ReleaseError(str(err)) from err
        if not progress.done:
            LOG.info("%s: verified copy reused", pick.asset)
    return Path(path)


def _members(path: Path) -> dict[str, bytes]:
    """Each ``programs/<author>/<name>.vmprog`` and the ``programs/manifest.json`` of a zip, by card path."""
    found = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.startswith(ARCHIVE_ROOT):
                continue
            rel = PurePosixPath(info.filename[len(ARCHIVE_ROOT) :])
            if rel.as_posix() == MANIFEST or (
                rel.suffix == ".vmprog" and len(rel.parts) == 2 and ".." not in rel.parts
            ):
                found[rel.as_posix()] = archive.read(info)
            else:
                LOG.debug("%s: %s is not card content, left out", path.name, info.filename)
    return found


def build_mirror(
    official: Path, community: Path, dest: Path, *, now: datetime | None = None
) -> manifest.Report:
    """Write ``dest`` as the card's ``programs/``: both libraries and one manifest rebuilt over them.

    The official manifest's own fields are kept and its program list replaced. A path both libraries
    hold, or a clash the manifest rebuild reports, fails the build and leaves ``dest`` as it was.
    """
    lzx, others = _members(official), _members(community)
    others.pop(MANIFEST, None)
    clash = sorted(set(lzx) & set(others))
    if clash:
        raise ReleaseError(f"{official.name} and {community.name} both hold {', '.join(clash)}")
    partial = dest.with_name(f".{dest.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for rel, data in sorted({**lzx, **others}.items()):
        (partial / rel).parent.mkdir(exist_ok=True)
        (partial / rel).write_bytes(data)
    report = manifest.rebuild(partial, now=now)
    for name, files in sorted(report.shared_names.items()):
        LOG.warning("%s is provided by %s", name, ", ".join(files))
    if not report.ok:
        shutil.rmtree(partial, ignore_errors=True)
        raise ReleaseError(f"the card manifest excludes packages: {json.dumps(report.errors, indent=1)}")
    manifest.write(partial, report)
    shutil.rmtree(dest, ignore_errors=True)
    partial.rename(dest)
    return report


def sources_of(into: Path, firmware: str) -> str:
    """The ``--sources`` value of a fetched release: its ``.uf2`` and its card mirror."""
    return f"{into / 'firmware' / firmware},{into / 'card' / 'programs'}"


def _stamp(published: str | None) -> datetime | None:
    if not published:
        return None
    return datetime.fromisoformat(published.replace("Z", "+00:00")).astimezone(timezone.utc)


def _copy(src: Path, dest: Path, digest: str) -> None:
    if dest.exists() and file_digest(str(dest)) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(dest, lambda tmp: shutil.copyfile(src, tmp))


def mirror_stats(mirror: Path) -> dict[str, int]:
    """Files, listed programs and bytes of a card mirror."""
    files = [p for p in mirror.rglob("*") if p.is_file()]
    listed = json.loads((mirror / MANIFEST).read_text())["programs"]
    return {"files": len(files), "programs": len(listed), "bytes": sum(p.stat().st_size for p in files)}


def _built(previous: Path, mirror: Path, digests: dict[str, str]) -> bool:
    if not (previous.exists() and (mirror / MANIFEST).exists()):
        return False
    recorded = json.loads(previous.read_text())
    return all(recorded.get(role, {}).get("sha256") == digest for role, digest in digests.items())


def fetch(
    into: Path,
    *,
    firmware: str = "latest",
    programs: str = "latest",
    community: str = "latest",
    prereleases: bool = False,
    opener: Opener | None = None,
) -> dict[str, Any]:
    """Resolve, download and verify the three releases, and build the card mirror under ``into``."""
    picks = {
        role: resolve(role, spec, prereleases=prereleases, opener=opener)
        for role, spec in (("firmware", firmware), ("programs", programs), ("community", community))
    }
    for pick in picks.values():
        LOG.info("%s: %s %s (sha256 from %s)", pick.role, pick.tag, pick.asset, pick.sha256_source)
    paths = {role: download(pick, into / "downloads", opener=opener) for role, pick in picks.items()}
    mirror = into / "card" / "programs"
    previous = into / RELEASE_JSON
    if _built(previous, mirror, {role: picks[role].sha256 for role in ("programs", "community")}):
        LOG.info("%s already holds this release's card", mirror)
    else:
        build_mirror(paths["programs"], paths["community"], mirror, now=_stamp(picks["programs"].published))
    _copy(paths["firmware"], into / "firmware" / picks["firmware"].asset, picks["firmware"].sha256)
    sources = sources_of(into, picks["firmware"].asset)
    record: dict[str, Any] = {role: pick.summary() for role, pick in picks.items()}
    record["card"] = mirror_stats(mirror)
    record["sources"] = sources
    text = json.dumps(record, indent=1) + "\n"
    atomic_write(previous, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    atomic_write(into / SOURCES_TXT, lambda tmp: tmp.write_text(sources + "\n", encoding="utf-8"))
    return record
