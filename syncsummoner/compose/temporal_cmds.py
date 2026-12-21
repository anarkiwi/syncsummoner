"""Offline temporal analysis commands."""

import argparse
import json
from pathlib import Path


def _discovery_cmd(args: argparse.Namespace) -> int:
    """Replay a discovery or repeat budget on aligned recordings."""
    from syncsummoner.compose.discovery import compare, repeats

    options = {"period": args.period, "guard": args.guard, "count": args.count}
    if hasattr(args, "prefix"):
        result = compare(args.first, args.repeat, prefix=args.prefix, **options)
    else:
        result = repeats(args.first, args.second, audit=args.audit, **options)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def _temporal_cmd(args: argparse.Namespace) -> int:
    """Evaluate the held-out recordings named by a temporal manifest."""
    from syncsummoner.compose.forecast import evaluate

    result = evaluate(Path(args.manifest), order=args.order, bins=args.bins)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def add_parser(sub):
    """Register commands operating on temporal sidecars."""
    discovery = sub.add_parser("discovery", help="replay guided and Sobol sampling on temporal sidecars")
    discovery.add_argument("first", type=Path, help="Sobol-order take.temporal.npz")
    discovery.add_argument("repeat", type=Path, help="independent load of the same settings")
    discovery.add_argument("--prefix", type=int, required=True, help="shared calibration settings")
    repeats = sub.add_parser("repeats", help="prioritize repeat captures from temporal sidecars")
    repeats.add_argument("first", type=Path, help="initial take.temporal.npz")
    repeats.add_argument("--second", type=Path, help="second load for disagreement ranking")
    repeats.add_argument(
        "--audit", nargs="+", type=Path, default=[], help="remaining loads through the fourth, held-out take"
    )
    for option, help_text in (
        ("period", "frames per setting"),
        ("guard", "frames excluded for control settling"),
        ("count", "number of settings to add or revisit"),
    ):
        for command in (discovery, repeats):
            command.add_argument("--" + option, type=int, required=True, help=help_text)
    for command in (discovery, repeats):
        command.set_defaults(func=_discovery_cmd)

    temporal = sub.add_parser("temporal", help="evaluate multiscale surprise on held-out recordings")
    temporal.add_argument("manifest", help="JSON with disjoint train and test temporal sidecars")
    temporal.add_argument("--order", type=int, default=3, help="maximum output history in observations")
    temporal.add_argument("--bins", type=int, default=8, help="training quantile bins")
    temporal.set_defaults(func=_temporal_cmd)
