#!/usr/bin/env python3
"""Validate and record provenance for HCP raw or derivative input artifacts."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gradient_count(path):
    rows = [
        line.split() for line in Path(path).read_text().splitlines() if line.strip()
    ]
    if not rows:
        raise ValueError(f"Gradient file is empty: {path}")
    if len(rows) == 1:
        return len(rows[0])
    if len(rows) == 3 and len({len(row) for row in rows}) == 1:
        return len(rows[0])
    if all(len(row) == 3 for row in rows):
        return len(rows)
    raise ValueError(f"Unsupported gradient table shape in {path}")


def validate_hcp_gradients(bvals, bvecs):
    bval_count = gradient_count(bvals)
    bvec_count = gradient_count(bvecs)
    if bval_count != bvec_count:
        raise ValueError(f"HCP bval/bvec count mismatch: {bval_count} != {bvec_count}")
    return bval_count


def validate_hcp_raw_gradients(paths):
    first_count = validate_hcp_gradients(paths["first_bvals"], paths["first_bvecs"])
    reverse_count = validate_hcp_gradients(
        paths["reverse_bvals"], paths["reverse_bvecs"]
    )
    return first_count + reverse_count


def bedpostx_gradient_deviation_status(paths):
    commands = paths.get("commands")
    if commands is None:
        return "not_verifiable_commands_missing"
    text = commands.read_text(errors="replace")
    enabled = "--gradnonlin" in text or re.search(r"(?:^|\s)-g(?:\s|$)", text)
    if enabled:
        return "applied_verified_from_commands"
    return "not_applied_verified_from_commands"


def record_import(
    *,
    kind,
    subject,
    files,
    output,
    source_manifest=None,
    source_fields=None,
    details=None,
):
    paths = {name: Path(path) for name, path in files.items()}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing imported {kind} files: {missing}")
    if kind == "hcp_preprocessed_dwi":
        volume_count = validate_hcp_gradients(paths["bvals"], paths["bvecs"])
    elif kind in {"raw_dwi", "hcp_raw_dwi"}:
        volume_count = validate_hcp_raw_gradients(paths)
    else:
        volume_count = None

    details = dict(details or {})
    if kind == "hcp_bedpostx":
        details["gradient_deviation_modeling"] = bedpostx_gradient_deviation_status(
            paths
        )
        details["gradient_deviation_file_available"] = str("grad_dev" in paths).lower()

    source = {}
    if source_manifest and Path(source_manifest).is_file():
        source = json.loads(Path(source_manifest).read_text())
    source.update(source_fields or {})
    provenance = {
        "kind": kind,
        "subject": str(subject),
        "source": source,
        "details": details,
        "gradient_volume_count": volume_count,
        "files": {
            name: {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for name, path in sorted(paths.items())
        },
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--source-manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--detail", action="append", default=[])
    args = parser.parse_args()

    def pairs(values, *, allow_empty_keys=()):
        result = {}
        for value in values:
            name, separator, path = value.partition("=")
            if not separator or not name or (not path and name not in allow_empty_keys):
                raise ValueError(f"Expected NAME=VALUE, got: {value}")
            result[name] = path
        return result

    record_import(
        kind=args.kind,
        subject=args.subject,
        files=pairs(args.file),
        output=args.output,
        source_manifest=args.source_manifest,
        # A clinical acquisition need not have a published source URI. Preserve
        # that absence explicitly; file paths and other metadata stay nonempty.
        source_fields=pairs(args.source, allow_empty_keys=("source_uri",)),
        details=pairs(args.detail),
    )


if __name__ == "__main__":
    main()
