#!/usr/bin/env python3
"""Record the name, path, sha256 and size of each container image a demo run uses.

Writes a JSON list with one record per image. verify_demo.py checks these
records against the images on disk, so a run documents exactly which images
produced it.

    python demo/record_containers.py --output RUN/containers.json fsl=/path/fsl.sif ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

CHUNK_BYTES = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_records(pairs: list[str]) -> list[dict]:
    """Turn NAME=PATH pairs into records. Any missing image or malformed pair is an error."""
    records: list[dict] = []
    names: set[str] = set()
    # Several names may share one image (the core set): hash each file once.
    digests: dict[Path, str] = {}
    for pair in pairs:
        name, separator, raw_path = pair.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError(f"expected NAME=PATH, got {pair!r}")
        if name in names:
            raise ValueError(f"image name repeated: {name}")
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise ValueError(f"image missing for {name}: {path}")
        names.add(name)
        if path not in digests:
            digests[path] = sha256_file(path)
        records.append(
            {
                "name": name,
                "path": str(path),
                "sha256": digests[path],
                "size_bytes": path.stat().st_size,
            }
        )
    if not records:
        raise ValueError("no images given")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="containers.json to write")
    parser.add_argument("images", nargs="+", metavar="NAME=PATH")
    args = parser.parse_args(argv)

    try:
        records = build_records(args.images)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"[containers] wrote {len(records)} image record(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
