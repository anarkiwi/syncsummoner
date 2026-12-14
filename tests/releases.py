"""A fake GitHub publishing a firmware, an official library and a community library, and a fake card shell."""

# pylint: disable=missing-function-docstring

import hashlib
import io
import json
import posixpath
import struct
import urllib.error
import zipfile

from pyvmancer.errors import ShellError, TransportError, VmancerError

from tests.device.test_manifest import config, package

API = "https://api.github.com/repos"
FIRMWARE_RELEASES = f"{API}/lzxindustries/videomancer-firmware/releases?per_page=100&page=1"
COMMUNITY_RELEASES = f"{API}/lzxindustries/videomancer-community-programs/releases?per_page=100&page=1"
PUBLISHED = "2026-11-30T12:00:00Z"


def vmprog(pid, name, author, *, extra=b"bitstream"):
    return package(config(pid, name, author), extra=extra)


def uf2(image: bytes) -> bytes:
    """A UF2 for the RP2040 family, as ``inspect_uf2`` accepts."""
    chunks = [image[i : i + 256] for i in range(0, len(image), 256)]
    blocks = b""
    for i, chunk in enumerate(chunks):
        head = struct.pack(
            "<8I",
            0x0A324655,
            0x9E5D5157,
            0x2000,
            0x10000000 + 256 * i,
            len(chunk),
            i,
            len(chunks),
            0xE48BFF56,
        )
        blocks += (head + chunk).ljust(508, b"\0") + struct.pack("<I", 0x0AB16F30)
    return blocks


def zipped(members: dict[str, bytes]) -> bytes:
    """A zip of ``members`` whose bytes depend only on them, not on when it was built."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in members.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), data)
    return buf.getvalue()


BUILTIN = vmprog("com.lzxindustries.passthru", "Passthru", "LZX")
BLUR = vmprog("com.lzxindustries.blur", "Blur", "LZX")
CRUSH = vmprog("com.boneoh.crush", "RGB Bit Crush", "boneoh")
QUILT = vmprog("com.czartroniks.quilt", "Quilt", "czartroniks")
RAMBEND = vmprog("com.codex.ram_bend", "Teletect RamBend", "teletect")
FIRMWARE = uf2(b"\xff" * 300 + BUILTIN + b"\xff" * 40 + RAMBEND + b"\xff" * 40)
OFFICIAL_MANIFEST = {
    "format_version": "1.0",
    "version": "1.0.14",
    "product": "videomancer",
    "created": "2026-01-01T00:00:00Z",
    "programs": [{"name": "blur", "file": "lzx/blur.vmprog"}],
}


def official(**extra: bytes) -> bytes:
    members = {
        "programs/lzx/blur.vmprog": BLUR,
        "programs/manifest.json": json.dumps(OFFICIAL_MANIFEST).encode(),
        "README.md": b"readme",
    }
    return zipped({**members, **extra})


def community(**extra: bytes) -> bytes:
    members = {"programs/boneoh/crush.vmprog": CRUSH, "programs/czartroniks/quilt.vmprog": QUILT}
    return zipped({**members, **extra})


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def asset(name, data, *, digest=True):
    found = {"name": name, "browser_download_url": f"https://dl.example/{name}", "size": len(data)}
    if digest:
        found["digest"] = f"sha256:{sha(data)}"
    return found


class Http:
    """``urlopen`` over fixed routes, recording every URL and its headers."""

    def __init__(self):
        self.routes: dict[str, bytes] = {}
        self.seen: list[tuple[str, dict]] = []

    def __call__(self, request, timeout=None):
        del timeout
        self.seen.append((request.full_url, dict(request.header_items())))
        if request.full_url not in self.routes:
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
        body = self.routes[request.full_url]
        if isinstance(body, Exception):
            raise body
        return io.BytesIO(body)

    def downloads(self):
        return [url for url, _ in self.seen if url.startswith("https://dl.example/")]

    def publish(self, listing_url, releases, files):
        self.routes[listing_url] = json.dumps(releases).encode()
        for rel in releases:
            for item in rel["assets"]:
                self.routes[item["browser_download_url"]] = files[item["name"]]


def github(*, firmware=FIRMWARE, lzx=None, others=None):
    """An ``Http`` publishing a stable and a prerelease of each of the three products."""
    lzx = official() if lzx is None else lzx
    others = community() if others is None else others
    http = Http()
    zip_name = "videomancer-program-library-1.0.14.zip"
    rev_b = "videomancer-community-programs-rev_b-1.1.3.zip"
    files = {
        "videomancer-1.0.2.uf2": firmware,
        "videomancer-1.0.3-rc.1.uf2": firmware,
        zip_name: lzx,
        f"{zip_name}.sha256": f"{sha(lzx)}  {zip_name}\n".encode(),
        rev_b: others,
        f"{rev_b}.sha256": f"{sha(others)}  {rev_b}\n".encode(),
        "videomancer-community-programs-rev_b-1.2.0-rc.1.zip": others,
        "videomancer-community-programs-rev_a-1.1.3.zip": others,
    }

    def release(tag, names, *, pre=False, digest=True):
        return {
            "tag_name": tag,
            "prerelease": pre,
            "published_at": PUBLISHED,
            "assets": [asset(n, files[n], digest=digest) for n in names],
        }

    http.publish(
        FIRMWARE_RELEASES,
        [
            release("videomancer/1.0.3-rc.1", ["videomancer-1.0.3-rc.1.uf2"], pre=True),
            release("videomancer/1.0.2", ["videomancer-1.0.2.uf2"]),
            release("programs/1.0.14", [zip_name, f"{zip_name}.sha256"], digest=False),
            {"tag_name": "connect/1.3.18", "prerelease": False, "assets": []},
        ],
        files,
    )
    http.publish(
        COMMUNITY_RELEASES,
        [
            release("1.2.0-rc.1", ["videomancer-community-programs-rev_b-1.2.0-rc.1.zip"], pre=True),
            release("1.1.3", ["videomancer-community-programs-rev_a-1.1.3.zip", rev_b, f"{rev_b}.sha256"]),
        ],
        files,
    )
    return http


class FakeCard:
    """The card's ``sd:/`` over ``fs`` verbs, a firmware version and a program list."""

    def __init__(self, files=None, *, version="1.0.2", programs=(), drops=0, short=False, refusals=0):
        self.files = {f"sd:/programs/{k}": bytes(v) for k, v in (files or {}).items()}
        self.dirs = {"sd:/programs"} | {posixpath.dirname(p) for p in self.files}
        self.version_text, self.listed = version, list(programs)
        self.drops, self.short, self.refusals = drops, short, refusals
        self.puts: list[str] = []
        self.removed: list[str] = []
        self.closed = False

    def share(self):
        """A second shell onto the same card, as a reconnect opens."""
        other = FakeCard(version=self.version_text, programs=self.listed)
        other.files, other.dirs, other.puts, other.removed = self.files, self.dirs, self.puts, self.removed
        return other

    def listdir(self, path):
        if path not in self.dirs:
            raise VmancerError(f"no such directory {path}")
        entries = [
            {"name": posixpath.basename(p), "type": "file", "size": len(data)}
            for p, data in self.files.items()
            if posixpath.dirname(p) == path
        ]
        entries += [
            {"name": posixpath.basename(d), "type": "dir"} for d in self.dirs if posixpath.dirname(d) == path
        ]
        return entries

    def stat(self, path):
        return {"size": len(self.files[path])}

    def put_file(self, path, data):
        if self.refusals:
            self.refusals -= 1
            raise ShellError(1476395015, "write failed rc=0x1C000007 wrote 0/64 at 4096", f"fs put {path}")
        if self.drops:
            self.drops -= 1
            self.files[path] = bytes(data)[:3]
            raise TransportError("EIO")
        self.files[path] = bytes(data)[:-1] if self.short else bytes(data)
        self.puts.append(path)

    def mkdir(self, path):
        if path in self.dirs:
            raise VmancerError("exists")
        self.dirs.add(path)

    def remove(self, path):
        if path in self.dirs:
            self.dirs.remove(path)
        else:
            del self.files[path]
        self.removed.append(path)

    def version(self):
        return self.version_text

    def programs(self):
        return list(self.listed)

    def close(self):
        self.closed = True
