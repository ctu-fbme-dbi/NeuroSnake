#!/usr/bin/env python3
"""Emit a dry-run expectation's extra Snakemake argv as NUL-delimited data."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def read_argv(path: Path) -> list[str]:
    payload = json.loads(path.read_text())
    argv = payload.get("snakemake_argv", [])
    if not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
        raise ValueError("snakemake_argv must be a JSON array of strings")
    return argv


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        raise SystemExit("usage: read_expectation_argv.py EXPECTATION_JSON")
    for value in read_argv(Path(arguments[0])):
        sys.stdout.buffer.write(value.encode("utf-8") + b"\0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
