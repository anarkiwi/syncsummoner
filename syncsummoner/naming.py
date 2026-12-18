"""The names of the files a sweep archive keeps per program, and the program and fault lists beside them.

A take's JSON records (its meta and evidence) are read with :func:`read_record`.

Standard library only: the campaign runner reads an archive with these names on a host with nothing else
installed, while the probe commands write it.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Mapping

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_TAKE = re.compile(r"-(\d+)\.mkv$")


def slug(program: str) -> str:
    """Filesystem-safe stem, disambiguated when characters had to be replaced."""
    safe = _UNSAFE.sub("_", program).strip("._-")
    if safe == program:
        return safe
    return f"{safe or 'program'}-{hashlib.sha256(program.encode('utf-8')).hexdigest()[:8]}"


def plan_path(directory: str | Path, slug_: str) -> Path:
    """Where a program's sweep plan is kept in a takes directory."""
    return Path(directory, f"sweep-{slug_}.json")


def plan_slug(plan: str | Path) -> str:
    """The slug a plan's takes, hold record, profile and done marker are named by."""
    return Path(plan).stem.removeprefix("sweep-")


def take_path(directory: str | Path, slug_: str, chunk: int) -> Path:
    """Where chunk ``chunk`` of a program's sweep is recorded in a takes directory."""
    return Path(directory, f"take-{slug_}-{chunk:02d}.mkv")


def take_chunk(take: str | Path) -> int:
    """The plan chunk a sweep take recorded, from its ``-NN.mkv`` name."""
    found = _TAKE.search(str(take))
    if found is None:
        raise ValueError(f"{take}: not named as a sweep take")
    return int(found.group(1))


def meta_path(take: str | Path) -> Path:
    """Where a take's capture attempts are kept, each under :func:`attempt_key`."""
    return Path(f"{take}.meta.json")


def rows_path(take: str | Path) -> Path:
    """Where a judged sweep take's archive rows are kept."""
    return Path(f"{take}.rows.parquet")


def evidence_path(take: str | Path) -> Path:
    """Where a take's evidence report sits."""
    return Path(f"{take}.evidence.json")


def read_record(path: str | Path) -> dict:
    """A JSON record kept beside a take, empty when none has been written."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def attempt_key(attempt: int) -> str:
    """The key capture attempt ``attempt`` is recorded under in a take's meta."""
    return f"attempt-{attempt}"


def last_attempt(meta: Mapping[str, object]) -> int:
    """The highest capture attempt a take's meta records, 0 for none."""
    return max((int(k.split("-", 1)[1]) for k in meta if k.startswith("attempt-")), default=0)


def hold_path(directory: str | Path, slug_: str) -> Path:
    """Where a program's measured hold is kept in a holds directory."""
    return Path(directory, f"hold-{slug_}.json")


def profile_path(directory: str | Path, slug_: str) -> Path:
    """Where a program's fitted profile is kept in a profiles directory; its measurements share the stem."""
    return Path(directory, f"{slug_}.yaml")


def done_path(archive: str | Path, slug_: str) -> Path:
    """The marker an archive directory's last step leaves for a program."""
    return Path(archive, "logs", f"done-{slug_}")


def faults_path(archive: str | Path) -> Path:
    """An archive directory's log of take faults."""
    return Path(archive, "logs", "faults.tsv")


def fault_line(when: str, program: str, chunk: int, why: str) -> str:
    """One line of :func:`faults_path`."""
    return f"{when}\t{program}\t{chunk}\t{why}\n"


def logged_faults(path: str | Path) -> list[str]:
    """The fault messages a faults log filed: each line's last field after time, program and take."""
    path = Path(path)
    if not path.is_file():
        return []
    rows = (line.split("\t", 3) for line in path.read_text(encoding="utf-8").splitlines())
    return [r[3] for r in rows if len(r) == 4]


def program_list(programs: Iterable[tuple[str, str]]) -> str:
    """Programs to archive as a campaign reads them: ``name<TAB>program id`` per line."""
    return "".join(f"{name}\t{ident}\n" for name, ident in programs)


def read_program_list(text: str) -> list[tuple[str, str]]:
    """``(name, id)`` for each line of a :func:`program_list`, in order, blank lines skipped."""
    out = []
    for line in text.splitlines():
        if line.strip():
            name, ident = line.split("\t")[:2]
            out.append((name.strip(), ident.strip()))
    return out
