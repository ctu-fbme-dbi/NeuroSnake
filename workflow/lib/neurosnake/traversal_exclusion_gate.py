"""Native MRtrix exclusion gate for traversal post-analysis."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

from p3prod.constants import AnalysisError
from neurosnake.artifact_validation import parse_tckinfo_count


SCHEMA_VERSION = "neurosnake.traversal-native-exclusion-gate.v2"
AUTHORITY = "pinned-container-tckedit-stored-vertex-selection"
EVIDENCE_DIRECTORY_NAME = "native-exclusion-gate"
EXPECTED_FSL_VERSION = "6.0.7.22"
MINIMUM_PTX2_VERSION = "2602.0"
REQUIRED_ARTIFACTS = {
    "container-validation.tsv",
    "input.tckinfo.stdout",
    "input.tckinfo.stderr",
    "native-exclusion-violations.tck",
    "native-exclusion-violations.tckedit.stdout",
    "native-exclusion-violations.tckedit.stderr",
    "native-exclusion-violations.tckinfo.stdout",
    "native-exclusion-violations.tckinfo.stderr",
    "native-commands.json",
}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: str | Path, role: str) -> dict[str, object]:
    candidate = Path(path)
    resolved = candidate.resolve(strict=True)
    if candidate.is_symlink() or resolved.is_symlink() or not resolved.is_file():
        raise AnalysisError(f"native exclusion input is not a regular file: {candidate}")
    return {
        "role": role,
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _version_key(value: str) -> tuple[int, ...]:
    parts = tuple(int(part) for part in re.findall(r"\d+", value))
    if not parts:
        raise AnalysisError(f"version has no numeric components: {value!r}")
    return parts


def _parse_container_validation(
    path: str | Path,
    *,
    container_path: str | Path,
    expected_mrtrix_commit: str,
) -> dict[str, str]:
    candidate = Path(path)
    try:
        with candidate.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
    except OSError as error:
        raise AnalysisError(
            f"container validation is unreadable: {candidate}"
        ) from error
    if len(rows) != 1:
        raise AnalysisError("container validation must contain exactly one row")
    row = rows[0]
    if set(row) != {
        "container",
        "fsl_version",
        "ptx2_version",
        "probtrackx2_gpu",
        "mrtrix_version",
        "status",
    }:
        raise AnalysisError("container validation columns differ")
    try:
        same_container = Path(row["container"]).samefile(container_path)
    except OSError as error:
        raise AnalysisError("container validation path cannot be resolved") from error
    if (
        not same_container
        or row["status"] != "accepted"
        or row["fsl_version"] != EXPECTED_FSL_VERSION
        or _version_key(row["ptx2_version"])
        < _version_key(MINIMUM_PTX2_VERSION)
        or row["mrtrix_version"] != expected_mrtrix_commit
        or not row["probtrackx2_gpu"].startswith("/")
    ):
        raise AnalysisError("container validation values differ from the frozen image")
    return row


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _run_command(
    argv: Sequence[str],
    output_dir: Path,
    label: str,
    *,
    heartbeat_interval_seconds: float = 300.0,
) -> dict[str, object]:
    stdout_path = output_dir / f"{label}.stdout"
    stderr_path = output_dir / f"{label}.stderr"
    started = time.monotonic()
    print(f"[native-gate] {label} starting", file=sys.stderr, flush=True)
    try:
        with (
            stdout_path.open("w", encoding="utf-8") as stdout_handle,
            stderr_path.open("w", encoding="utf-8") as stderr_handle,
        ):
            process = subprocess.Popen(
                list(argv),
                cwd=output_dir,
                stdout=stdout_handle,
                stderr=stderr_handle,
                text=True,
            )
            while True:
                try:
                    returncode = process.wait(
                        timeout=heartbeat_interval_seconds
                    )
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    print(
                        f"[native-gate] {label} active "
                        f"elapsed_seconds={elapsed:.0f}",
                        file=sys.stderr,
                        flush=True,
                    )
    except OSError as error:
        raise AnalysisError(
            f"native exclusion {label} could not start: {error}"
        ) from error
    elapsed_seconds = time.monotonic() - started
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    print(
        f"[native-gate] {label} complete returncode={returncode} "
        f"elapsed_seconds={elapsed_seconds:.3f}",
        file=sys.stderr,
        flush=True,
    )
    record = {
        "label": label,
        "argv": list(argv),
        "returncode": returncode,
        "elapsed_seconds": elapsed_seconds,
        "stdout": stdout_path.name,
        "stderr": stderr_path.name,
    }
    if returncode:
        detail = (stderr or stdout or "no output").strip()
        raise AnalysisError(f"native exclusion {label} failed: {detail[-1000:]}")
    return record


def _artifact_ledger(root: Path) -> list[dict[str, object]]:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise AnalysisError(f"native exclusion evidence contains symlink: {path}")
        if path.is_file() and path.name not in {"gate.json", "failed-gate.json"}:
            records.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return records


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisError(f"invalid native exclusion JSON: {path}") from error


def run_native_exclusion_gate(
    *,
    runtime: str,
    container_path: str | Path,
    container_validation_path: str | Path,
    expected_mrtrix_commit: str,
    tck_path: str | Path,
    exclusion_mask_path: str | Path,
    output_dir: str | Path,
    threads: int = 1,
) -> dict[str, object]:
    """Require zero post-hoc native MRtrix exclusion violations."""

    if not runtime or any(character.isspace() for character in runtime):
        raise AnalysisError("container runtime must be one non-empty token")
    if re.fullmatch(r"[0-9a-f]{40}", expected_mrtrix_commit) is None:
        raise AnalysisError("expected MRtrix commit must be a lowercase SHA")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise AnalysisError("native exclusion threads must be a positive integer")
    destination = Path(output_dir)
    if destination.exists():
        raise AnalysisError(f"native exclusion evidence already exists: {destination}")
    destination.mkdir(parents=True)

    container = Path(container_path).resolve(strict=True)
    tck = Path(tck_path).resolve(strict=True)
    exclusion = Path(exclusion_mask_path).resolve(strict=True)
    validation_source = Path(container_validation_path).resolve(strict=True)
    validation = destination / "container-validation.tsv"
    shutil.copy2(validation_source, validation)
    validation_row = _parse_container_validation(
        validation,
        container_path=container,
        expected_mrtrix_commit=expected_mrtrix_commit,
    )

    violations = destination / "native-exclusion-violations.tck"
    prefix = [runtime, "exec", "--cleanenv", str(container)]
    commands = [
        _run_command(
            [*prefix, "tckinfo", str(tck), "-count"],
            destination,
            "input.tckinfo",
        ),
        _run_command(
            [
                *prefix,
                "tckedit",
                str(tck),
                str(violations),
                "-include",
                str(exclusion),
                "-nthreads",
                str(threads),
                "-force",
            ],
            destination,
            "native-exclusion-violations.tckedit",
        ),
        _run_command(
            [*prefix, "tckinfo", str(violations), "-count"],
            destination,
            "native-exclusion-violations.tckinfo",
        ),
    ]
    _write_json(destination / "native-commands.json", commands)
    input_track_count = parse_tckinfo_count(destination / "input.tckinfo.stdout")
    violation_count = parse_tckinfo_count(
        destination / "native-exclusion-violations.tckinfo.stdout"
    )
    if violation_count != 0:
        failure = {
            "schema_version": SCHEMA_VERSION,
            "status": "failed",
            "authority": AUTHORITY,
            "input_track_count": input_track_count,
            "include_violation_count": violation_count,
        }
        _write_json(destination / "failed-gate.json", failure)
        raise AnalysisError(
            f"native MRtrix exclusion gate found {violation_count} violations"
        )

    record: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed",
        "authority": AUTHORITY,
        "selection_option": "-include",
        "predicate": "stored_path_intersects_producer_exclusion_mask",
        "input_track_count": input_track_count,
        "include_violation_count": violation_count,
        "expected_mrtrix_commit": expected_mrtrix_commit,
        "container_validation": validation_row,
        "execution": {
            "runtime": runtime,
            "container_path": str(container),
            "threads": threads,
        },
        "input_file_ledger": [
            _file_record(tck, "tck"),
            _file_record(exclusion, "exclusion_mask"),
            _file_record(container, "mrtrix_container"),
            _file_record(validation, "container_validation"),
        ],
        "commands": commands,
        "evidence_directory": str(destination.resolve()),
    }
    record["artifact_ledger"] = _artifact_ledger(destination)
    _write_json(destination / "gate.json", record)
    return record


def _record_by_role(records: object) -> dict[str, Mapping[str, object]]:
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise AnalysisError("native exclusion input ledger is invalid")
    by_role = {str(record.get("role")): record for record in records}
    if len(by_role) != len(records):
        raise AnalysisError("native exclusion input ledger has duplicate roles")
    return by_role


def _same_file(left: object, right: object, role: str) -> None:
    try:
        same = Path(str(left)).samefile(str(right))
    except OSError as error:
        raise AnalysisError(f"native exclusion {role} path cannot be resolved") from error
    if not same:
        raise AnalysisError(f"native exclusion {role} path differs")


def validate_native_exclusion_gate(
    record: Mapping[str, object],
    *,
    expected_track_count: int,
    expected_mrtrix_commit: str,
    tck_record: Mapping[str, object],
    exclusion_record: Mapping[str, object],
    producer_container_record: Mapping[str, object],
) -> dict[str, object]:
    """Bind a passed native gate to the exact producer and consumer inputs."""

    if (
        record.get("schema_version") != SCHEMA_VERSION
        or record.get("status") != "passed"
        or record.get("authority") != AUTHORITY
        or record.get("selection_option") != "-include"
        or record.get("predicate")
        != "stored_path_intersects_producer_exclusion_mask"
        or record.get("input_track_count") != expected_track_count
        or record.get("include_violation_count") != 0
        or record.get("expected_mrtrix_commit") != expected_mrtrix_commit
    ):
        raise AnalysisError("native exclusion gate identity or counts differ")
    execution = record.get("execution")
    threads = execution.get("threads") if isinstance(execution, dict) else None
    if (
        not isinstance(execution, dict)
        or not execution.get("runtime")
        or isinstance(threads, bool)
        or not isinstance(threads, int)
        or threads < 1
    ):
        raise AnalysisError("native exclusion execution identity differs")
    roles = _record_by_role(record.get("input_file_ledger"))
    if set(roles) != {
        "tck",
        "exclusion_mask",
        "mrtrix_container",
        "container_validation",
    }:
        raise AnalysisError("native exclusion input role inventory differs")
    for role, expected in (
        ("tck", tck_record),
        ("exclusion_mask", exclusion_record),
        ("mrtrix_container", producer_container_record),
    ):
        observed = roles[role]
        if (
            observed.get("size_bytes") != expected.get("size_bytes")
            or observed.get("sha256") != expected.get("sha256")
        ):
            raise AnalysisError(f"native exclusion {role} hash/size differs")
        _same_file(observed.get("path"), expected.get("path"), role)
    container_validation = record.get("container_validation")
    if (
        not isinstance(container_validation, dict)
        or container_validation.get("mrtrix_version") != expected_mrtrix_commit
        or container_validation.get("status") != "accepted"
    ):
        raise AnalysisError("native exclusion container validation differs")
    _same_file(
        container_validation.get("container"),
        roles["mrtrix_container"].get("path"),
        "validated container",
    )

    root = Path(str(record.get("evidence_directory", "")))
    validate_native_exclusion_gate_directory(root, record)
    commands = record.get("commands")
    if not isinstance(commands, list) or len(commands) != 3:
        raise AnalysisError("native exclusion command ledger differs")
    if _read_json(root / "native-commands.json") != commands:
        raise AnalysisError("native exclusion command JSON differs")
    runtime = str(execution["runtime"])
    container = str(roles["mrtrix_container"]["path"])
    tck = str(roles["tck"]["path"])
    exclusion = str(roles["exclusion_mask"]["path"])
    violations = str(root / "native-exclusion-violations.tck")
    prefix = [runtime, "exec", "--cleanenv", container]
    expected_argv = [
        [*prefix, "tckinfo", tck, "-count"],
        [
            *prefix,
            "tckedit",
            tck,
            violations,
            "-include",
            exclusion,
            "-nthreads",
            str(threads),
            "-force",
        ],
        [*prefix, "tckinfo", violations, "-count"],
    ]
    if any(
        not isinstance(command, dict)
        or command.get("returncode") != 0
        or command.get("argv") != argv
        for command, argv in zip(commands, expected_argv)
    ):
        raise AnalysisError("native exclusion command mechanics differ")
    return dict(record)


def validate_native_exclusion_gate_directory(
    root: str | Path, record: Mapping[str, object]
) -> None:
    """Verify the self-contained native evidence directory and file ledger."""

    input_track_count = record.get("input_track_count")
    expected_mrtrix_commit = record.get("expected_mrtrix_commit")
    execution = record.get("execution")
    threads = execution.get("threads") if isinstance(execution, dict) else None
    validation = record.get("container_validation")
    commands = record.get("commands")
    if (
        record.get("schema_version") != SCHEMA_VERSION
        or record.get("status") != "passed"
        or record.get("authority") != AUTHORITY
        or record.get("selection_option") != "-include"
        or record.get("predicate")
        != "stored_path_intersects_producer_exclusion_mask"
        or isinstance(input_track_count, bool)
        or not isinstance(input_track_count, int)
        or input_track_count < 0
        or record.get("include_violation_count") != 0
        or re.fullmatch(r"[0-9a-f]{40}", str(expected_mrtrix_commit)) is None
        or not isinstance(execution, dict)
        or not isinstance(execution.get("runtime"), str)
        or not execution["runtime"]
        or any(character.isspace() for character in execution["runtime"])
        or isinstance(threads, bool)
        or not isinstance(threads, int)
        or threads < 1
        or not Path(str(execution.get("container_path", ""))).is_absolute()
        or not isinstance(validation, dict)
        or validation.get("fsl_version") != EXPECTED_FSL_VERSION
        or _version_key(str(validation.get("ptx2_version", "")))
        < _version_key(MINIMUM_PTX2_VERSION)
        or validation.get("mrtrix_version") != expected_mrtrix_commit
        or validation.get("status") != "accepted"
        or not str(validation.get("probtrackx2_gpu", "")).startswith("/")
    ):
        raise AnalysisError("native exclusion gate semantics differ")
    if set(_record_by_role(record.get("input_file_ledger"))) != {
        "tck",
        "exclusion_mask",
        "mrtrix_container",
        "container_validation",
    }:
        raise AnalysisError("native exclusion input role inventory differs")
    expected_labels = (
        "input.tckinfo",
        "native-exclusion-violations.tckedit",
        "native-exclusion-violations.tckinfo",
    )
    if (
        not isinstance(commands, list)
        or len(commands) != len(expected_labels)
        or any(
            not isinstance(command, dict)
            or command.get("label") != label
            or command.get("returncode") != 0
            or command.get("stdout") != f"{label}.stdout"
            or command.get("stderr") != f"{label}.stderr"
            for command, label in zip(commands, expected_labels)
        )
    ):
        raise AnalysisError("native exclusion command ledger differs")
    directory = Path(root)
    if directory.is_symlink() or not directory.is_dir():
        raise AnalysisError("native exclusion evidence directory is absent")
    if _read_json(directory / "gate.json") != dict(record):
        raise AnalysisError("native exclusion gate.json differs from the summary")
    expected = record.get("artifact_ledger")
    if not isinstance(expected, list) or expected != _artifact_ledger(directory):
        raise AnalysisError("native exclusion artifact ledger differs")
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    }
    ledger_paths = {
        str(item.get("path")) for item in expected if isinstance(item, dict)
    }
    if ledger_paths != REQUIRED_ARTIFACTS or actual != ledger_paths | {"gate.json"}:
        raise AnalysisError("native exclusion evidence inventory differs")
