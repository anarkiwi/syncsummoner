"""Run the pyvidaesthetics CLI via python -m syncsummoner.aesthetics."""

from pyvidaesthetics.__main__ import _jsonable, _parser, main

__all__ = ["_jsonable", "_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
