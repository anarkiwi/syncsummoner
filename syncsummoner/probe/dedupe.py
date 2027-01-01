"""Legacy imports and CLI for offline recording deduplication."""

from pyvidcapturectl.dedupe import (
    CODECS,
    HEADING,
    Outcome,
    Packets,
    Refused,
    dedupe,
    dedupe_all,
    deduplicate,
    ffprobe_for,
    framemd5s,
    names_of,
    originals,
    packets,
    verify,
)

__all__ = [
    "CODECS",
    "HEADING",
    "Outcome",
    "Packets",
    "Refused",
    "add_parser",
    "dedupe",
    "dedupe_all",
    "deduplicate",
    "ffprobe_for",
    "framemd5s",
    "names_of",
    "originals",
    "packets",
    "verify",
]


def add_parser(probe_sub) -> None:
    """The ``probe dedupe`` command."""
    found = probe_sub.add_parser("dedupe", help="rewrite takes to store each run of identical captures once")
    found.add_argument("takes", nargs="+", help="takes, each with its .v4l2 sidecar")
    found.add_argument("--dry-run", action="store_true", help="report what each would save, writing nothing")
    found.add_argument(
        "--links",
        action="append",
        default=[],
        metavar="DIR",
        help="where a hard-linked take's other names may be, all rewritten together (repeatable)",
    )
    found.add_argument("--ffmpeg", default="ffmpeg")
    found.set_defaults(func=_dedupe_cmd)


def _dedupe_cmd(args) -> int:
    done = dedupe_all(args.takes, links=args.links, dry_run=args.dry_run, ffmpeg=args.ffmpeg)
    return 0 if all(o.status in ("deduplicated", "already", "dry-run") for o in done) else 1
