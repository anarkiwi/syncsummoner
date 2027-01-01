"""Indexed RGB565 rasters shared with the Pi's native KMS frame source."""

from __future__ import annotations

import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np
from pyvidcapturectl.timecode import timecode_row

MAGIC = b"SSRAST01"
HEADER = struct.Struct("<8s7I")


class Raster:
    """Read the frame table and map its immutable tiles without expanding the clip."""

    def __init__(self, path: str | Path):
        with open(path, "rb") as file:
            data = file.read(HEADER.size)
            if len(data) != HEADER.size:
                raise ValueError("truncated raster header")
            magic, w, h, rows, lead, count, tiles, tail = HEADER.unpack(data)
            if magic != MAGIC or w < 17 or not 0 < rows < h or lead + tail >= count or not tiles:
                raise ValueError("invalid raster header")
            offset = HEADER.size + count * 8
            if os.fstat(file.fileno()).st_size != offset + tiles * (h - rows) * w * 2:
                raise ValueError("invalid raster length")
            self.records = np.fromfile(file, "<u4", count=count * 2).reshape(count, 2)
            if np.any(self.records >= (tiles, w)):
                raise ValueError("invalid raster frame")
            self.tiles = np.memmap(file, mode="r", dtype="<u2", offset=offset, shape=(tiles, h - rows, w))
        self.width, self.height, self.strip_rows = w, h, rows
        self.lead, self.count, self.tail = lead, count, tail

    def frame(self, index: int) -> np.ndarray:
        """Assemble the exact scanout words including the wrapped absolute body code."""
        tile, shift = self.records[index]
        out = np.empty((self.height, self.width), "<u2")
        out[: -self.strip_rows] = np.roll(self.tiles[tile], -int(shift), axis=1)
        out[-self.strip_rows :] = timecode_row((index - self.lead) & 65535, self.width) * 65535
        return out

    def frames(self):
        """All scanout frames in file order."""
        return (self.frame(i) for i in range(self.count))


def write(path, tiles, records, *, lead, tail, strip_rows):
    """Atomically publish a validated native raster."""
    tiles = np.asarray(tiles)
    records = np.asarray(records)
    n, height, width = tiles.shape
    if (
        records.shape != (len(records), 2)
        or records.dtype.kind not in "ui"
        or np.any(records < 0)
        or np.any(records >= (n, width))
    ):
        raise ValueError("invalid raster frame")
    if tiles.dtype != np.dtype("<u2") or min(lead, tail, strip_rows) < 0:
        raise ValueError("invalid raster format")
    header = HEADER.pack(MAGIC, width, height + strip_rows, strip_rows, lead, len(records), n, tail)
    with NamedTemporaryFile(dir=Path(path).parent, delete=False) as file:
        try:
            file.write(header)
            records.astype("<u4", copy=False).tofile(file)
            tiles.tofile(file)
            file.flush()
            Raster(file.name)
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)
