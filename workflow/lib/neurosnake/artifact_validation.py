"""Semantic validation receipts for tractography artifacts.

The validators use tool-reported counts and image contents.  File size is
recorded as provenance only and is never used as evidence of scientific output.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from .attempts import RECORD_DIR
from .fsl_provenance import resolve_probtrackx_map_inventory


ARTIFACT_VALIDATION_SCHEMA = "neurosnake.artifact-validation.v1"
_COUNT_RE = re.compile(r"(?:^|\b)count\s*[:=]?\s*(\d+)\b", re.IGNORECASE)


class ArtifactValidationError(ValueError):
    """An artifact failed a stable semantic validation contract."""

    def __init__(self, code: str, message: str, *, details: Any = None) -> None:
        self.code = code
        self.details = details
        super().__init__(f"[{code}] {message}")


def _atomic_json(path: str | Path, value: Mapping[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fchmod(handle.fileno(), 0o660)
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def parse_tckinfo_count(path: str | Path) -> int:
    candidate = Path(path)
    try:
        text = candidate.read_text(encoding="utf-8")
    except OSError as exc:
        raise ArtifactValidationError(
            "ARTIFACT_COUNT_MISMATCH", "tckinfo evidence is unreadable.", details=str(candidate)
        ) from exc
    matches = _COUNT_RE.findall(text)
    if not matches:
        stripped = text.strip()
        if stripped.isdigit():
            return int(stripped)
        raise ArtifactValidationError(
            "ARTIFACT_COUNT_MISMATCH",
            "tckinfo evidence does not contain a streamline count.",
            details={"path": str(candidate), "content": stripped[-500:]},
        )
    return int(matches[-1])


def _seed_count(path: str | Path) -> int:
    candidate = Path(path)
    try:
        handle = candidate.open("r", encoding="utf-8")
    except OSError as exc:
        raise ArtifactValidationError(
            "ARTIFACT_COUNT_MISMATCH", "Accepted-seed ledger is unreadable.", details=str(candidate)
        ) from exc
    count = 0
    try:
        with handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                # MRtrix -output_seeds starts with command-history and column-name
                # comment lines. They describe the ledger; they are not accepted
                # streamline records and must not contribute to count conservation.
                if not line or line.startswith("#"):
                    continue
                tokens = [token for token in re.split(r"[\s,]+", line) if token]
                if len(tokens) < 3:
                    raise ArtifactValidationError(
                        "ARTIFACT_COUNT_MISMATCH",
                        "Accepted-seed ledger contains a malformed row.",
                        details={"path": str(candidate), "line": line_number},
                    )
                try:
                    values = [float(token) for token in tokens]
                except ValueError as exc:
                    raise ArtifactValidationError(
                        "ARTIFACT_COUNT_MISMATCH",
                        "Accepted-seed ledger contains a nonnumeric row.",
                        details={"path": str(candidate), "line": line_number},
                    ) from exc
                if not all(math.isfinite(value) for value in values):
                    raise ArtifactValidationError(
                        "ARTIFACT_COUNT_MISMATCH",
                        "Accepted-seed ledger contains non-finite coordinates.",
                        details={"path": str(candidate), "line": line_number},
                    )
                count += 1
    except UnicodeError as exc:
        raise ArtifactValidationError(
            "ARTIFACT_COUNT_MISMATCH",
            "Accepted-seed ledger is unreadable.",
            details=str(candidate),
        ) from exc
    return count


def validate_mrtrix_group(
    *,
    tck_paths: Sequence[str | Path],
    tckinfo_paths: Sequence[str | Path],
    seed_paths: Sequence[str | Path],
    receipt_path: str | Path,
    identity: Mapping[str, Any],
    allow_individual_zero: bool = True,
    inventory_root: str | Path | None = None,
    inventory_pattern: str = "*.tck",
) -> dict[str, Any]:
    """Validate one configured MRtrix run, possibly containing target TCKs."""

    if not tck_paths or not (
        len(tck_paths) == len(tckinfo_paths) == len(seed_paths)
    ):
        raise ArtifactValidationError(
            "ARTIFACT_INVENTORY_MISMATCH",
            "MRtrix TCK, tckinfo, and accepted-seed inventories differ.",
        )
    expected_tcks = {Path(path).resolve() for path in tck_paths}
    if inventory_root is not None:
        root = Path(inventory_root)
        discovered_tcks = {
            path.resolve()
            for path in root.glob(inventory_pattern)
            if path.is_file()
        }
        if discovered_tcks != expected_tcks:
            raise ArtifactValidationError(
                "ARTIFACT_INVENTORY_MISMATCH",
                "MRtrix run-directory tractogram inventory differs from the configured targets.",
                details={
                    "missing": sorted(str(path) for path in expected_tcks - discovered_tcks),
                    "extra": sorted(str(path) for path in discovered_tcks - expected_tcks),
                },
            )
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    aggregate = 0
    for tck_raw, info_raw, seed_raw in zip(
        tck_paths, tckinfo_paths, seed_paths, strict=True
    ):
        tck = Path(tck_raw)
        if not tck.is_file():
            raise ArtifactValidationError(
                "ARTIFACT_INVENTORY_MISMATCH", "Expected TCK is missing.", details=str(tck)
            )
        count = parse_tckinfo_count(info_raw)
        accepted = _seed_count(seed_raw)
        if count != accepted:
            raise ArtifactValidationError(
                "ARTIFACT_COUNT_MISMATCH",
                "MRtrix streamline and accepted-seed counts differ.",
                details={
                    "tck": str(tck),
                    "streamline_count": count,
                    "accepted_seed_count": accepted,
                },
            )
        if count == 0:
            warnings.append(f"Target tractogram has zero streamlines: {tck.name}")
        aggregate += count
        records.append(
            {
                "tck": str(tck.resolve()),
                "tck_size_bytes": tck.stat().st_size,
                "tckinfo": str(Path(info_raw).resolve()),
                "accepted_seeds": str(Path(seed_raw).resolve()),
                "streamline_count": count,
                "accepted_seed_count": accepted,
            }
        )
    if aggregate <= 0:
        raise ArtifactValidationError(
            "ARTIFACT_SEMANTIC_EMPTY",
            "MRtrix run contains zero aggregate streamlines.",
            details={"records": records},
        )
    if warnings and not allow_individual_zero:
        raise ArtifactValidationError(
            "ARTIFACT_SEMANTIC_EMPTY", warnings[0], details={"records": records}
        )
    receipt = {
        "schema_version": ARTIFACT_VALIDATION_SCHEMA,
        "status": "passed_with_warnings" if warnings else "passed",
        "engine": "mrtrix",
        "identity": dict(identity),
        "inventory": records,
        "metrics": {
            "streamline_count": aggregate,
            "accepted_seed_count": sum(item["accepted_seed_count"] for item in records),
            "target_artifact_count": len(records),
            "zero_target_artifact_count": len(warnings),
        },
        "warnings": warnings,
    }
    _atomic_json(receipt_path, receipt)
    return receipt


def _finite_nonnegative_image(path: str | Path) -> tuple[float, int]:
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise ArtifactValidationError(
            "ARTIFACT_VALIDATION_DEPENDENCY",
            "ProbtrackX semantic validation requires nibabel and NumPy.",
        ) from exc
    candidate = Path(path)
    try:
        data = np.asanyarray(nib.load(candidate).dataobj)
    except Exception as exc:
        raise ArtifactValidationError(
            "ARTIFACT_INVENTORY_MISMATCH", "ProbtrackX image is unreadable.", details=str(candidate)
        ) from exc
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ArtifactValidationError(
            "ARTIFACT_COUNT_MISMATCH",
            "ProbtrackX image contains negative or non-finite values.",
            details=str(candidate),
        )
    return float(data.sum(dtype=np.float64)), int(np.count_nonzero(data))


def _positive_waytotal(path: str | Path) -> float:
    candidate = Path(path)
    try:
        tokens = candidate.read_text(encoding="utf-8").split()
        values = [float(token) for token in tokens]
    except (OSError, ValueError) as exc:
        raise ArtifactValidationError(
            "ARTIFACT_COUNT_MISMATCH", "ProbtrackX waytotal is unreadable or nonnumeric.", details=str(candidate)
        ) from exc
    if not values or not all(math.isfinite(value) and value >= 0 for value in values):
        raise ArtifactValidationError(
            "ARTIFACT_COUNT_MISMATCH", "ProbtrackX waytotal must contain finite nonnegative values.", details=str(candidate)
        )
    total = sum(values)
    if total <= 0:
        raise ArtifactValidationError(
            "ARTIFACT_SEMANTIC_EMPTY", "ProbtrackX waytotal is zero.", details=str(candidate)
        )
    return total


def validate_probtrackx_run(
    *,
    output_seeds_path: str | Path,
    target_list_path: str | Path,
    run_dir: str | Path,
    waytotal_path: str | Path,
    fdt_paths_path: str | Path,
    receipt_path: str | Path,
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate exact ProbtrackX inventory, waytotal, and target-hit signal."""

    try:
        maps = resolve_probtrackx_map_inventory(
            output_seeds_path, target_list_path, run_dir
        )
    except ValueError as exc:
        raise ArtifactValidationError(
            "ARTIFACT_INVENTORY_MISMATCH", str(exc)
        ) from exc
    waytotal = _positive_waytotal(waytotal_path)
    aggregate_signal = 0.0
    aggregate_hits = 0
    map_records: list[dict[str, Any]] = []
    warnings: list[str] = []
    for path in maps:
        signal, hits = _finite_nonnegative_image(path)
        aggregate_signal += signal
        aggregate_hits += hits
        if signal <= 0:
            warnings.append(f"Target map has zero signal: {path.name}")
        map_records.append(
            {
                "path": str(path),
                "signal_sum": signal,
                "target_hit_voxels": hits,
            }
        )
    fdt_signal, fdt_hits = _finite_nonnegative_image(fdt_paths_path)
    if aggregate_signal <= 0 or aggregate_hits <= 0 or fdt_signal <= 0 or fdt_hits <= 0:
        raise ArtifactValidationError(
            "ARTIFACT_SEMANTIC_EMPTY",
            "ProbtrackX run has no aggregate target-hit signal.",
            details={
                "map_signal": aggregate_signal,
                "map_hit_voxels": aggregate_hits,
                "fdt_signal": fdt_signal,
                "fdt_hit_voxels": fdt_hits,
            },
        )
    receipt = {
        "schema_version": ARTIFACT_VALIDATION_SCHEMA,
        "status": "passed_with_warnings" if warnings else "passed",
        "engine": "fsl",
        "identity": dict(identity),
        "inventory": map_records,
        "metrics": {
            "waytotal": waytotal,
            "aggregate_target_signal": aggregate_signal,
            "target_hit_voxels": aggregate_hits,
            "fdt_paths_signal": fdt_signal,
            "fdt_paths_hit_voxels": fdt_hits,
            "target_artifact_count": len(map_records),
            "zero_target_artifact_count": len(warnings),
        },
        "warnings": warnings,
    }
    _atomic_json(receipt_path, receipt)
    return receipt


def collect_artifact_validation(root: str | Path) -> dict[str, Any]:
    """Collect semantic receipts without treating mere file presence as success."""

    base = Path(root)
    records: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    for path in sorted(base.rglob("artifact_validation*.json")) if base.is_dir() else []:
        if RECORD_DIR in path.parts:
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or value.get("schema_version") != ARTIFACT_VALIDATION_SCHEMA:
                raise ValueError("unsupported schema")
            if value.get("status") not in {"passed", "passed_with_warnings"}:
                raise ValueError("receipt is not passing")
            records.append({"path": str(path), **value})
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            invalid.append({"path": str(path), "error": str(exc)})
    return {
        "schema_version": ARTIFACT_VALIDATION_SCHEMA,
        "receipt_count": len(records),
        "invalid_receipt_count": len(invalid),
        "warning_count": sum(len(item.get("warnings") or []) for item in records),
        "engines": {
            engine: sum(item.get("engine") == engine for item in records)
            for engine in ("fsl", "mrtrix")
        },
        "streamline_count": sum(
            int((item.get("metrics") or {}).get("streamline_count", 0))
            for item in records
        ),
        "accepted_seed_count": sum(
            float((item.get("metrics") or {}).get("accepted_seed_count", 0))
            for item in records
        ),
        "probtrackx_waytotal": sum(
            float((item.get("metrics") or {}).get("waytotal", 0))
            for item in records
        ),
        "target_hit_voxels": sum(
            int((item.get("metrics") or {}).get("target_hit_voxels", 0))
            for item in records
        ),
        "invalid": invalid,
        "receipts": records,
    }
