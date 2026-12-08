#!/usr/bin/env python3
"""Atomically attest weighted P3 tckgen inputs, outputs, and RNG identity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


SCHEMA_VERSION = "neurosnake.p3-tckgen-attestation.v1"
PRE_SCHEMA_VERSION = "neurosnake.p3-tckgen-pre-attestation.v1"


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _record(value: str) -> dict[str, object]:
    try:
        role, raw_path = value.split("=", 1)
    except ValueError as exc:
        raise ValueError(f"Attestation file must use role=path: {value!r}") from exc
    if not role or not raw_path:
        raise ValueError(f"Attestation file must use non-empty role=path: {value!r}")
    candidate = Path(raw_path)
    resolved = candidate.resolve(strict=True)
    if candidate.is_symlink() or resolved.is_symlink() or not resolved.is_file():
        raise ValueError(f"Attestation input is not a regular file: {raw_path}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "role": role,
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": digest.hexdigest(),
    }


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
    parser.add_argument("--command-cwd", required=True)
    parser.add_argument("--stochastic-record-json", required=True)
    parser.add_argument("--causal-input", action="append", default=[])
    parser.add_argument("--result-file", action="append", default=[])
    args = parser.parse_args()

    command_cwd = os.path.normpath(args.command_cwd)
    if not os.path.isabs(command_cwd) or command_cwd != args.command_cwd:
        raise ValueError("Attestation command cwd must be canonical absolute.")
    stochastic_record = json.loads(args.stochastic_record_json)
    if not isinstance(stochastic_record, dict):
        raise ValueError("Attestation stochastic record must be a JSON object.")
    causal_inputs = [_record(value) for value in args.causal_input]
    if [record["role"] for record in causal_inputs] != [
        "fod",
        "seed_mif",
        "union_target_mif",
        "midline_mif",
    ]:
        raise ValueError("Attestation causal input roles/order are incompatible.")
    causal_ledger = {
        "files": causal_inputs,
        "ledger_sha256": _canonical_sha256(causal_inputs),
    }
    identity = {
        "command_cwd": command_cwd,
        "stochastic_control": stochastic_record,
    }
    if args.phase == "pre":
        if args.pre_attestation or args.result_file:
            raise ValueError("Pre-attestation cannot consume results or another receipt.")
        _write_atomic(
            Path(args.output),
            {
                "schema_version": PRE_SCHEMA_VERSION,
                **identity,
                "causal_inputs": causal_ledger,
            },
        )
        return 0

    if not args.pre_attestation:
        raise ValueError("Final attestation requires --pre-attestation.")
    pre_path = Path(args.pre_attestation)
    if pre_path.is_symlink() or not pre_path.is_file():
        raise ValueError("Tckgen pre-attestation must be a regular file.")
    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    if pre != {
        "schema_version": PRE_SCHEMA_VERSION,
        **identity,
        "causal_inputs": causal_ledger,
    }:
        raise ValueError("Tckgen causal inputs changed between pre and final receipt.")
    result_files = [_record(value) for value in args.result_file]
    if [record["role"] for record in result_files] != [
        "tck",
        "output_seeds",
        "tck_stats",
    ]:
        raise ValueError("Attestation result roles/order are incompatible.")
    value = {
        "schema_version": SCHEMA_VERSION,
        **identity,
        "causal_inputs": causal_ledger,
        "input_stability": {
            "pre_ledger_sha256": causal_ledger["ledger_sha256"],
            "post_ledger_sha256": causal_ledger["ledger_sha256"],
            "identical": True,
        },
        "result_files": {
            "files": result_files,
            "ledger_sha256": _canonical_sha256(result_files),
        },
    }
    _write_atomic(Path(args.output), value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
