#!/usr/bin/env python3
"""Attest stable P3 postanalysis inputs/code and exact produced evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


PRE_SCHEMA = "neurosnake.p3-postanalysis-pre-attestation.v1"
FINAL_SCHEMA = "neurosnake.p3-postanalysis-attestation.v1"
IMPLEMENTATION_PATHS = [
    "p3prod/__init__.py",
    "p3prod/analysis.py",
    "p3prod/cli.py",
    "p3prod/constants.py",
    "p3prod/ledger.py",
    "p3prod/masks.py",
    "p3prod/output.py",
    "p3prod/streaming.py",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _selected_record(value: str) -> dict[str, object]:
    role, raw_path = value.split("=", 1)
    candidate = Path(raw_path)
    resolved = candidate.resolve(strict=True)
    if not role or candidate.is_symlink() or not resolved.is_file():
        raise ValueError(f"Invalid postanalysis selected input: {value!r}")
    return {
        "role": role,
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _file_record(path: Path, relative: str) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Attested path is not a regular file: {path}")
    return {
        "path": relative,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _implementation_ledger(root: Path) -> list[dict[str, object]]:
    resolved = root.resolve(strict=True)
    records = [
        _file_record(resolved / relative, relative)
        for relative in IMPLEMENTATION_PATHS
    ]
    observed = sorted(
        path.relative_to(resolved).as_posix()
        for path in (resolved / "p3prod").glob("*.py")
    )
    if observed != IMPLEMENTATION_PATHS:
        raise ValueError("P3 implementation inventory differs from schema v1.")
    return records


def _bundle_ledger(root: Path) -> list[dict[str, object]]:
    resolved = root.resolve(strict=True)
    records = []
    for path in sorted(resolved.rglob("*")):
        if path.name == ".snakemake_timestamp":
            continue
        if path.is_symlink():
            raise ValueError(f"P3 bundle contains a symlink: {path}")
        if path.is_file():
            records.append(
                _file_record(path, path.relative_to(resolved).as_posix())
            )
    if not records:
        raise ValueError("P3 postanalysis bundle is empty.")
    return records


def _ledger(files: list[dict[str, object]]) -> dict[str, object]:
    return {"files": files, "ledger_sha256": _canonical_sha256(files)}


def _write_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pre", "final"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pre-attestation")
    parser.add_argument("--implementation-root", required=True)
    parser.add_argument("--selected-input", action="append", default=[])
    parser.add_argument("--bundle")
    parser.add_argument("--audit-file", action="append", default=[])
    args = parser.parse_args()

    selected = [_selected_record(value) for value in args.selected_input]
    roles = [str(record["role"]) for record in selected]
    if len(roles) != len(set(roles)):
        raise ValueError("Postanalysis selected-input roles must be unique.")
    selected_ledger = _ledger(selected)
    implementation_ledger = _ledger(
        _implementation_ledger(Path(args.implementation_root))
    )
    pre_value = {
        "schema_version": PRE_SCHEMA,
        "selected_inputs": selected_ledger,
        "implementation": implementation_ledger,
    }
    if args.phase == "pre":
        if args.pre_attestation or args.bundle or args.audit_file:
            raise ValueError("Pre receipt cannot consume produced evidence.")
        _write_atomic(Path(args.output), pre_value)
        return 0

    if not args.pre_attestation or not args.bundle:
        raise ValueError("Final receipt requires pre receipt and bundle.")
    pre_path = Path(args.pre_attestation)
    if pre_path.is_symlink() or not pre_path.is_file():
        raise ValueError("Postanalysis pre receipt must be a regular file.")
    if json.loads(pre_path.read_text(encoding="utf-8")) != pre_value:
        raise ValueError("Postanalysis inputs or implementation changed during the job.")
    audit_records = []
    for value in args.audit_file:
        name, raw_path = value.split("=", 1)
        path = Path(raw_path).resolve(strict=True)
        record = _file_record(path, name)
        audit_records.append(record)
    if [record["path"] for record in audit_records] != [
        "union_violations_tck",
        "union_info",
        "midline_violations_tck",
        "midline_info",
    ]:
        raise ValueError("Postanalysis audit evidence order is incompatible.")
    value = {
        "schema_version": FINAL_SCHEMA,
        "selected_inputs": selected_ledger,
        "implementation": implementation_ledger,
        "input_stability": {
            "pre_selected_sha256": selected_ledger["ledger_sha256"],
            "post_selected_sha256": selected_ledger["ledger_sha256"],
            "pre_implementation_sha256": implementation_ledger["ledger_sha256"],
            "post_implementation_sha256": implementation_ledger["ledger_sha256"],
            "identical": True,
        },
        "postanalysis_bundle": _ledger(_bundle_ledger(Path(args.bundle))),
        "native_audit_files": _ledger(audit_records),
    }
    _write_atomic(Path(args.output), value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
