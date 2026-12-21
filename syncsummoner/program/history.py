"""Inventory of structural video feedback in packaged HD HDMI designs."""

from __future__ import annotations

import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from syncsummoner.progress import track
from . import content, hdl
from .library import Library, Program
from .model import PCF, PACKAGE
from .vmprog import SectionType


def inspect(program: Program, sdk: Path) -> dict:
    """Analyse one physical configuration and preserve uncertainty when it cannot be read."""
    row = {"program": program.name, "package": program.package.digest}
    try:
        data = program.package.bitstreams()[SectionType.HD_HDMI]
        row["content"] = content.content_digest(program.package, timing="1080p30")
        row["bitstream"] = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as work:
            net = hdl.chip_netlist(hdl.Tools(), data, sdk / PCF, PACKAGE, Path(work))
            row.update(hdl.memory_paths(net))
    except (content.ContentError, hdl.ToolError, KeyError, OSError, ValueError) as exc:
        row.update(status="unknown", error=str(exc))
    return row


def command(args):
    """Print one JSON inventory, including any failed analyses."""
    library = Library.default()
    programs = [library.find(name) for name in args.names] if args.names else library.programs
    if not programs or not library.sdk:
        raise ValueError("program history needs the SDK and a populated program library")
    if len({p.name for p in programs}) != len(programs):
        raise ValueError("duplicate program names in history request")
    with ThreadPoolExecutor(max_workers=min(args.jobs, hdl.cpus())) as pool:
        rows = list(
            track(
                pool.map(lambda p: inspect(p, library.sdk), programs),
                desc="HDMI memory paths",
                total=len(programs),
                unit="program",
            )
        )
    print(json.dumps({"config": "hd_hdmi", "programs": rows}, indent=2))
    return int(any(row["status"] == "unknown" for row in rows))
