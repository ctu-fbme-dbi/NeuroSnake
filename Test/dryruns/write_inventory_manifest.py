#!/usr/bin/env python3
"""Write baseline-candidate rows from passing dry-run result JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    "scenario",
    "runtime",
    "job_count",
    "inventory_sha256",
    "command_count",
    "command_sha256",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    records = []
    for path in sorted(args.results_dir.glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("status") == "PASS":
            records.append({field: record[field] for field in FIELDS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=FIELDS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
