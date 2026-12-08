from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path, PurePosixPath
import numpy as np

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.labels import (  # noqa: E402
    ASSIGNMENT_CONTRACT_VERSION,
    ASSIGNMENT_STATE_CODEBOOK,
    AssignmentPolicy,
    AssignmentState,
    assign_winners,
)
from neurosnake.fsl_provenance import (  # noqa: E402
    build_fsl_identity,
    verify_fsl_probtrackx_receipt,
)
from neurosnake.spatial import GridSpec, require_same_grid  # noqa: E402
from neurosnake.p3_maps import (  # noqa: E402
    P3_BUNDLE_SEAL_FILENAME,
    sha256_file,
    verify_p3_seal_reference,
)
from neurosnake.weighting import (  # noqa: E402
    raw_unit_id,
    validate_weighted_minimum_total_connectivity,
)


TARGET_RECEIPT_SCHEMA_VERSION = "neurosnake-target-parcellation-receipt.v1"
TARGET_PROVENANCE_FILENAME = "target_parcellation_provenance.json"
TARGET_COMPLETE_FILENAME = ".complete"
TARGET_DERIVATION_CONTRACT_VERSION = "neurosnake-target-parcellation-derived-v1"
UPSTREAM_RECEIPT_DIRECTORY = "upstream_receipts"
WEIGHTED_TARGET_MANIFEST_SCHEMA_VERSION = "neurosnake-target-manifest-v3"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SAFE_TARGET_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_TARGET_RESULT_FILENAMES = {
    "{hemisphere}_targets_indexed_voxels.nii.gz",
    "{hemisphere}_target_total_connectivity.nii.gz",
    "{hemisphere}_target_dominant_probability.nii.gz",
    "{hemisphere}_target_second_probability.nii.gz",
    "{hemisphere}_target_margin.nii.gz",
    "{hemisphere}_target_entropy.nii.gz",
    "{hemisphere}_target_assigned_mask.nii.gz",
    "{hemisphere}_target_assignment_state.nii.gz",
    "assignment_state_codebook.json",
    "target_manifest.tsv",
}
_V3_MANIFEST_HEADER = (
    "manifest_schema_version",
    "source_target_id",
    "comparison_target_id",
    "index",
    "hemisphere",
    "compartment",
    "source_mask_path",
    "source_raw_map_path",
    "source_raw_sha256",
    "raw_map_path",
    "probability_map_path",
    "engine",
    "connectivity_weighting",
    "raw_unit",
    "normalization",
    "registration_backend",
    "mode",
    "label_level",
    "assignment_policy_id",
    "assignment_contract_version",
    "tie_policy",
    "tie_tolerance",
    "tie_comparison",
    "minimum_total_connectivity",
    "minimum_dominant_probability",
    "minimum_margin",
    "p3_seal_path",
    "p3_seal_sha256",
)
_PROVENANCE_BASE_FIELDS = {
    "manifest_schema_version",
    "engine",
    "hemisphere",
    "registration_backend",
    "mode",
    "raw_unit",
    "normalization",
    "minimum_total_connectivity",
    "minimum_dominant_probability",
    "minimum_margin",
    "tie_tolerance",
    "tie_policy",
    "tie_comparison",
    "assignment_policy_id",
    "assignment_contract_version",
    "assignment_state_codebook",
    "seed_mask_path",
    "target_count",
}
_PROVENANCE_CURRENT_FIELDS = {
    "connectivity_weighting",
    "artifact_identity",
    "derivation_contract_version",
    "source_inputs_pre",
    "source_inputs_post",
    "source_inputs_stable",
    "result_files",
}


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_json_object(path: Path, *, context: str) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{context} is not a regular file: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {context}: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object: {path}")
    return value


def _require_sha256(value: object, *, context: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid SHA-256 for {context}")
    return value


def _safe_relative_path(value: object, *, context: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid artifact-relative {context}: {value!r}")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or relative.as_posix() != value
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"Invalid artifact-relative {context}: {value!r}")
    return relative


def _verify_result_record(
    record: object,
    *,
    artifact: Path,
    context: str,
) -> tuple[str, Path]:
    if not isinstance(record, dict) or set(record) != {
        "path",
        "size_bytes",
        "sha256",
    }:
        raise ValueError(f"Malformed target-artifact {context} record")
    relative = _safe_relative_path(record.get("path"), context=f"{context} path")
    size = record.get("size_bytes")
    digest = _require_sha256(record.get("sha256"), context=context)
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"Invalid target-artifact size for {context}")
    candidate = artifact.joinpath(*relative.parts)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"Target-artifact result is not a regular file: {candidate}")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(artifact):
        raise ValueError(f"Target-artifact result escapes its root: {candidate}")
    if resolved.stat().st_size != size or sha256_file(resolved) != digest:
        raise ValueError(f"Target-artifact result hash/size mismatch: {candidate}")
    return relative.as_posix(), resolved


def _verify_source_ledger(value: object, *, context: str) -> list[dict[str, object]]:
    if not isinstance(value, dict) or set(value) != {"files", "ledger_sha256"}:
        raise ValueError(f"Malformed target-artifact {context} ledger")
    files = value.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"Empty target-artifact {context} ledger")
    roles = []
    for record in files:
        if not isinstance(record, dict) or set(record) != {
            "role",
            "path",
            "size_bytes",
            "sha256",
        }:
            raise ValueError(f"Malformed target-artifact {context} source record")
        role = record.get("role")
        path = record.get("path")
        size = record.get("size_bytes")
        if (
            not isinstance(role, str)
            or not role
            or not isinstance(path, str)
            or not Path(path).is_absolute()
            or os.path.normpath(path) != path
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
        ):
            raise ValueError(f"Invalid target-artifact {context} source identity")
        _require_sha256(record.get("sha256"), context=f"{context} source")
        roles.append(role)
    if len(roles) != len(set(roles)):
        raise ValueError(f"Duplicate target-artifact {context} source role")
    if value.get("ledger_sha256") != _canonical_sha256(files):
        raise ValueError(f"Target-artifact {context} ledger digest is invalid")
    return files


def _one(rows: list[dict[str, str]], field: str, path: Path) -> str:
    values = {str(row.get(field, "")).strip() for row in rows}
    if len(values) != 1:
        raise ValueError(f"Target manifest mixes {field}: {path}")
    return next(iter(values))


def _finite_row_float(
    rows: list[dict[str, str]],
    field: str,
    path: Path,
    *,
    optional: bool = False,
) -> float | None:
    value = _one(rows, field, path)
    if optional and not value:
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid target-manifest {field}: {path}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite target-manifest {field}: {path}")
    return number


def _target_receipt_identity(artifact: Path, hemisphere: str) -> dict[str, str]:
    if artifact.parent.parent.name != "target_parcellation":
        raise ValueError(
            f"Current target artifact has a non-canonical hierarchy: {artifact}"
        )
    engine = artifact.parent.name
    if engine not in {"fsl", "mrtrix"}:
        raise ValueError(f"Unsupported target-artifact engine: {engine!r}")
    method = _parse_method_id(artifact.name, hemisphere)
    if method is None or method["connectivity_weighting"] not in {
        "unit",
        "path_length",
    }:
        raise ValueError(f"Current target-artifact method identity is invalid: {artifact}")
    weighting = str(method["connectivity_weighting"])
    return {
        "subject": artifact.parents[2].name,
        "hemisphere": hemisphere,
        "engine": engine,
        "registration_backend": str(method["alg"]),
        "mode": str(method["mode"]),
        "connectivity_weighting": weighting,
        "raw_unit": raw_unit_id(engine, weighting),
    }


def _verify_current_target_artifact(
    artifact: Path,
    *,
    hemisphere: str,
    rows: list[dict[str, str]],
    header: tuple[str, ...],
    expected_random_seed: int | None,
) -> dict[str, object]:
    if header != _V3_MANIFEST_HEADER:
        raise ValueError(f"Target manifest v3 header is incompatible: {artifact}")
    identity = _target_receipt_identity(artifact, hemisphere)
    complete_path = artifact / TARGET_COMPLETE_FILENAME
    receipt = _load_json_object(complete_path, context="target-artifact receipt")
    receipt_fields = {
        "schema_version",
        "status",
        "artifact_identity",
        "provenance_path",
        "provenance_size_bytes",
        "provenance_sha256",
        "result_ledger_sha256",
    }
    if identity["engine"] == "fsl":
        receipt_fields.add("random_seed")
    if set(receipt) != receipt_fields:
        raise ValueError("Target-artifact receipt field set is incompatible")
    if (
        receipt.get("schema_version") != TARGET_RECEIPT_SCHEMA_VERSION
        or receipt.get("status") != "complete"
        or receipt.get("artifact_identity") != identity
    ):
        raise ValueError("Target-artifact receipt identity is incompatible")
    if receipt.get("provenance_path") != TARGET_PROVENANCE_FILENAME:
        raise ValueError("Target-artifact receipt provenance path is not canonical")
    provenance_path = artifact / TARGET_PROVENANCE_FILENAME
    provenance_size = receipt.get("provenance_size_bytes")
    provenance_sha256 = _require_sha256(
        receipt.get("provenance_sha256"), context="target provenance"
    )
    if (
        isinstance(provenance_size, bool)
        or not isinstance(provenance_size, int)
        or provenance_size < 0
        or provenance_path.is_symlink()
        or not provenance_path.is_file()
        or provenance_path.stat().st_size != provenance_size
        or sha256_file(provenance_path) != provenance_sha256
    ):
        raise ValueError("Target-artifact provenance hash/size mismatch")
    provenance = _load_json_object(
        provenance_path, context="target-artifact provenance"
    )
    expected_provenance_fields = _PROVENANCE_BASE_FIELDS | _PROVENANCE_CURRENT_FIELDS
    if identity["engine"] == "mrtrix":
        expected_provenance_fields.add("p3_seal")
    else:
        expected_provenance_fields.add("random_seed")
    if set(provenance) != expected_provenance_fields:
        raise ValueError("Target-artifact provenance field set is incompatible")
    if (
        provenance.get("manifest_schema_version")
        != WEIGHTED_TARGET_MANIFEST_SCHEMA_VERSION
        or provenance.get("artifact_identity") != identity
        or provenance.get("engine") != identity["engine"]
        or provenance.get("hemisphere") != identity["hemisphere"]
        or provenance.get("registration_backend")
        != identity["registration_backend"]
        or provenance.get("mode") != identity["mode"]
        or provenance.get("connectivity_weighting")
        != identity["connectivity_weighting"]
        or provenance.get("raw_unit") != identity["raw_unit"]
        or provenance.get("derivation_contract_version")
        != TARGET_DERIVATION_CONTRACT_VERSION
        or provenance.get("source_inputs_stable") is not True
    ):
        raise ValueError("Target-artifact provenance identity is incompatible")
    if identity["engine"] == "fsl" and (
        expected_random_seed is None
        or isinstance(expected_random_seed, bool)
        or not isinstance(expected_random_seed, int)
        or receipt.get("random_seed") != expected_random_seed
        or provenance.get("random_seed") != expected_random_seed
    ):
        raise ValueError(
            "FSL target-artifact random seed differs from expected config"
        )

    pre_files = _verify_source_ledger(
        provenance.get("source_inputs_pre"), context="pre-source"
    )
    _verify_source_ledger(
        provenance.get("source_inputs_post"), context="post-source"
    )
    if provenance.get("source_inputs_pre") != provenance.get("source_inputs_post"):
        raise ValueError("Target-artifact source inputs changed during derivation")
    by_role = {str(record["role"]): record for record in pre_files}

    try:
        indices = [int(row["index"]) for row in rows]
    except (TypeError, ValueError) as exc:
        raise ValueError("Target manifest has invalid indices") from exc
    source_ids = [str(row["source_target_id"]).strip() for row in rows]
    comparison_ids = [str(row["comparison_target_id"]).strip() for row in rows]
    if (
        indices != list(range(1, len(rows) + 1))
        or any(_SAFE_TARGET_RE.fullmatch(value) is None for value in source_ids)
        or len(set(source_ids)) != len(source_ids)
        or any(_SAFE_TARGET_RE.fullmatch(value) is None for value in comparison_ids)
        or len(set(comparison_ids)) != len(comparison_ids)
    ):
        raise ValueError("Target manifest identities or indices are invalid")
    expected_source_roles = [
        "seed_mask",
        *(f"source_raw:{target_id}" for target_id in source_ids),
    ]
    observed_roles = [str(record["role"]) for record in pre_files]
    if observed_roles[: len(expected_source_roles)] != expected_source_roles:
        raise ValueError("Target-artifact source ledger order/roles are incompatible")
    trailing_roles = observed_roles[len(expected_source_roles) :]
    configured_compartments = tuple(
        dict.fromkeys(str(row["compartment"]).strip() for row in rows)
    )
    if any(_SAFE_TARGET_RE.fullmatch(value) is None for value in configured_compartments):
        raise ValueError("Target manifest compartment identities are invalid")
    fsl_receipt_specs: list[tuple[str, str, str, list[int]]] = []
    if identity["engine"] == "mrtrix":
        if trailing_roles != ["p3_seal"]:
            raise ValueError(
                "MRtrix target artifact requires only its final P3 seal evidence"
            )
    elif identity["mode"] == "competitive":
        fsl_receipt_specs = [
            (
                "upstream:fsl_producer_receipt",
                f"{UPSTREAM_RECEIPT_DIRECTORY}/fsl_probtrackx_receipt.json",
                "all",
                list(range(len(rows))),
            )
        ]
    else:
        fsl_receipt_specs = [
            (
                f"upstream:fsl_producer_receipt:{compartment}",
                f"{UPSTREAM_RECEIPT_DIRECTORY}/"
                f"fsl_probtrackx_receipt_{compartment}.json",
                compartment,
                [
                    index
                    for index, row in enumerate(rows)
                    if str(row["compartment"]).strip() == compartment
                ],
            )
            for compartment in configured_compartments
        ]
    if identity["engine"] == "fsl" and trailing_roles != [
        role for role, _, _, _ in fsl_receipt_specs
    ]:
        raise ValueError(
            "FSL target artifact producer-receipt roles/order are incompatible"
        )

    manifest_path = artifact / "target_manifest.tsv"
    expected_result_paths = {
        value.format(hemisphere=hemisphere) for value in _TARGET_RESULT_FILENAMES
    }
    expected_result_paths.update(
        relative for _, relative, _, _ in fsl_receipt_specs
    )
    for row, target_id in zip(rows, source_ids):
        role = f"source_raw:{target_id}"
        record = by_role.get(role)
        if (
            record is None
            or row["source_raw_map_path"] != record["path"]
            or row["source_raw_sha256"] != record["sha256"]
            or row["raw_map_path"] != f"raw/{target_id}.nii.gz"
            or row["probability_map_path"] != f"probability/{target_id}.nii.gz"
        ):
            raise ValueError(f"Target manifest source/result linkage differs: {target_id}")
        expected_result_paths.update(
            {f"raw/{target_id}.nii.gz", f"probability/{target_id}.nii.gz"}
        )
    if (
        _one(rows, "manifest_schema_version", manifest_path)
        != WEIGHTED_TARGET_MANIFEST_SCHEMA_VERSION
        or _one(rows, "hemisphere", manifest_path) != identity["hemisphere"]
        or _one(rows, "engine", manifest_path) != identity["engine"]
        or _one(rows, "registration_backend", manifest_path)
        != identity["registration_backend"]
        or _one(rows, "mode", manifest_path) != identity["mode"]
        or _one(rows, "connectivity_weighting", manifest_path)
        != identity["connectivity_weighting"]
        or _one(rows, "raw_unit", manifest_path) != identity["raw_unit"]
        or _one(rows, "normalization", manifest_path) != "within_voxel_sum"
        or _one(rows, "label_level", manifest_path) != "target"
        or _one(rows, "assignment_policy_id", manifest_path)
        != "neurosnake-target-argmax-abstention-v1"
        or _one(rows, "assignment_contract_version", manifest_path)
        != ASSIGNMENT_CONTRACT_VERSION
        or _one(rows, "tie_policy", manifest_path) != "unassigned"
        or _one(rows, "tie_comparison", manifest_path) != "inclusive"
    ):
        raise ValueError("Target manifest v3 semantic identity is incompatible")
    if provenance.get("target_count") != len(rows):
        raise ValueError("Target-artifact provenance target count differs")
    threshold_fields = (
        ("tie_tolerance", False),
        ("minimum_total_connectivity", False),
        ("minimum_dominant_probability", True),
        ("minimum_margin", True),
    )
    observed_thresholds = {}
    for field, optional in threshold_fields:
        observed_thresholds[field] = _finite_row_float(
            rows, field, manifest_path, optional=optional
        )
        if observed_thresholds[field] != provenance.get(field):
            raise ValueError(f"Target-artifact threshold differs: {field}")
    validate_weighted_minimum_total_connectivity(
        identity["connectivity_weighting"],
        observed_thresholds["minimum_total_connectivity"],
        field="target-manifest minimum_total_connectivity",
    )
    if (
        provenance.get("normalization") != "within_voxel_sum"
        or provenance.get("tie_policy") != "unassigned"
        or provenance.get("tie_comparison") != "inclusive"
        or provenance.get("assignment_policy_id")
        != "neurosnake-target-argmax-abstention-v1"
        or provenance.get("assignment_contract_version")
        != ASSIGNMENT_CONTRACT_VERSION
        or provenance.get("assignment_state_codebook")
        != "assignment_state_codebook.json"
        or provenance.get("seed_mask_path") != by_role["seed_mask"]["path"]
    ):
        raise ValueError("Target-artifact derivation semantics are incompatible")

    result_ledger = provenance.get("result_files")
    if not isinstance(result_ledger, dict) or set(result_ledger) != {
        "files",
        "ledger_sha256",
    }:
        raise ValueError("Target-artifact result ledger is malformed")
    result_records = result_ledger.get("files")
    if not isinstance(result_records, list) or not result_records:
        raise ValueError("Target-artifact result ledger is empty")
    result_paths = []
    result_record_by_path: dict[str, dict[str, object]] = {}
    for index, record in enumerate(result_records):
        relative, _ = _verify_result_record(
            record,
            artifact=artifact,
            context=f"result[{index}]",
        )
        result_paths.append(relative)
        if not isinstance(record, dict):  # guarded by _verify_result_record
            raise AssertionError("unreachable malformed target result record")
        result_record_by_path[relative] = record
    if result_paths != sorted(result_paths) or len(result_paths) != len(
        set(result_paths)
    ):
        raise ValueError("Target-artifact result paths are not sorted and unique")
    result_digest = _require_sha256(
        result_ledger.get("ledger_sha256"), context="target result ledger"
    )
    if (
        result_digest != _canonical_sha256(result_records)
        or receipt.get("result_ledger_sha256") != result_digest
    ):
        raise ValueError("Target-artifact result-ledger digest is invalid")

    for role, relative, scope, selected_indices in fsl_receipt_specs:
        source_record = by_role[role]
        copied_record = result_record_by_path.get(relative)
        copied_receipt = artifact.joinpath(*PurePosixPath(relative).parts)
        if (
            copied_record is None
            or copied_record.get("size_bytes") != source_record["size_bytes"]
            or copied_record.get("sha256") != source_record["sha256"]
        ):
            raise ValueError(
                "Copied FSL producer receipt differs from its source-ledger record"
            )
        verified_receipt = verify_fsl_probtrackx_receipt(
            copied_receipt,
            expected_identity=build_fsl_identity(
                subject=identity["subject"],
                hemisphere=identity["hemisphere"],
                registration_backend=identity["registration_backend"],
                tractography_type="st",
                mode=identity["mode"],
                mode_suffix=(
                    f"_{identity['mode']}_weight-"
                    f"{identity['connectivity_weighting']}"
                ),
                connectivity_weighting=identity["connectivity_weighting"],
                raw_unit=identity["raw_unit"],
                compartment_scope=scope,
            ),
            expected_compartments=configured_compartments,
            expected_random_seed=expected_random_seed,
            artifact_root=artifact.parents[2],
            rehash_sources=False,
        )
        selected_rows = [rows[index] for index in selected_indices]
        if len(verified_receipt.map_paths) != len(selected_rows):
            raise ValueError(
                "FSL producer receipt map count differs from target manifest"
            )
        for source_path, row in zip(
            verified_receipt.map_paths, selected_rows, strict=True
        ):
            basename = source_path.name
            if (
                basename != Path(row["source_raw_map_path"]).name
                or verified_receipt.map_sha256_by_basename.get(basename)
                != row["source_raw_sha256"]
            ):
                raise ValueError(
                    "FSL producer receipt map order/hash differs from target manifest"
                )

    if identity["engine"] == "mrtrix":
        expected_result_paths.add(P3_BUNDLE_SEAL_FILENAME)
        p3 = provenance.get("p3_seal")
        if not isinstance(p3, dict) or set(p3) != {"path", "sha256"}:
            raise ValueError("Target-artifact P3 seal provenance is malformed")
        seal_path = str(p3.get("path", ""))
        seal_sha256 = _require_sha256(p3.get("sha256"), context="target P3 seal")
        if (
            seal_path != P3_BUNDLE_SEAL_FILENAME
            or by_role["p3_seal"]["sha256"] != seal_sha256
            or _one(rows, "p3_seal_path", manifest_path) != seal_path
            or _one(rows, "p3_seal_sha256", manifest_path) != seal_sha256
        ):
            raise ValueError("Target-artifact P3 seal linkage differs")
        verify_p3_seal_reference(
            artifact,
            seal_path,
            seal_sha256,
            expected_weighting=identity["connectivity_weighting"],
            expected_tractography_type="st",
            expected_target_ids=[
                value[len("mask_") :] if value.startswith("mask_") else value
                for value in comparison_ids
            ],
            expected_artifact_identity={
                "subject": identity["subject"],
                "hemisphere": identity["hemisphere"],
                "registration_backend": identity["registration_backend"],
            },
        )
    elif any(
        _one(rows, field, manifest_path)
        for field in ("p3_seal_path", "p3_seal_sha256")
    ):
        raise ValueError("FSL target artifact cannot claim MRtrix P3 seal fields")

    if set(result_paths) != expected_result_paths:
        raise ValueError(
            "Target-artifact result inventory differs from its semantic contract"
        )
    expected_all_files = expected_result_paths | {
        TARGET_PROVENANCE_FILENAME,
        TARGET_COMPLETE_FILENAME,
    }
    actual_files = set()
    for candidate in artifact.rglob("*"):
        if candidate.name == ".snakemake_timestamp":
            continue
        if candidate.is_symlink():
            raise ValueError(f"Target artifact contains a symlink: {candidate}")
        if candidate.is_file():
            actual_files.add(candidate.relative_to(artifact).as_posix())
    if actual_files != expected_all_files:
        raise ValueError("Target-artifact directory contains missing or extra files")
    return provenance


def load_target_name_map(tsv_path) -> dict[int, str]:
    """Read st_target_compartment_map.tsv; label index = row order (1-based)."""
    out: dict[int, str] = {}
    with open(tsv_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for i, row in enumerate(reader, start=1):
            out[i] = row["target_name"].strip()
    return out


def load_target_ids(tsv_path, engine: str) -> list[str]:
    """Read authoritative target identities in their declared manifest order."""
    with open(tsv_path, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Target manifest is empty: {tsv_path}")

    target_ids = []
    if "target_name" in rows[0]:
        for row in rows:
            target = str(row["target_name"]).strip()
            compartment = str(row.get("compartment", "")).strip()
            if engine == "mrtrix" and compartment and compartment != "thalamus":
                target = f"{compartment}_{target}"
            target_ids.append(target)
    elif "seed_basename" in rows[0]:
        target_ids = [
            _target_name_from_file(
                str(row["seed_basename"]).strip(),
                "fsl",
            )
            for row in rows
        ]
    else:
        raise ValueError(
            "Target manifest requires target_name or seed_basename: "
            f"{tsv_path}"
        )
    if any(not target for target in target_ids) or len(set(target_ids)) != len(
        target_ids
    ):
        raise ValueError(
            f"Target manifest identities must be non-empty and unique: {tsv_path}"
        )
    return target_ids


def _parse_method_id(method_id: str, hemisphere: str):
    match = re.fullmatch(
        rf"{re.escape(hemisphere)}_([a-z]+)_"
        r"(competitive|independent)(?:_weight-(unit|path_length))?",
        method_id,
    )
    if match is None:
        return None
    return {
        "method_id": method_id,
        "hemisphere": hemisphere,
        "alg": match.group(1),
        "mode": match.group(2),
        "connectivity_weighting": match.group(3),
    }


def discover_methods(engine_dir, hemisphere: str, results_suffix: str = "_results"):
    """
    Find method result dirs for one hemisphere.
    Returns list of {method_id, path, hemisphere, alg, mode}.
    method_id pattern: <hemi>_<alg>_<mode>.
    """
    engine_dir = Path(engine_dir)
    out = []
    for p in sorted(engine_dir.glob(f"*{hemisphere}_*{results_suffix}")):
        if not p.is_dir():
            continue
        stem = (
            p.name[: -len(results_suffix)]
            if p.name.endswith(results_suffix)
            else p.name
        )
        stem_clean = re.sub(r"^tractography_(ct|st)_", "", stem)
        method = _parse_method_id(stem_clean, hemisphere)
        if method is None:
            continue
        method["path"] = str(p)
        out.append(method)
    return out


def discover_artifact_methods(artifact_root, hemisphere: str):
    """Discover methods from canonical target-parcellation directories.

    Canonical artifacts are engine-independent and named
    ``<hemisphere>_<algorithm>_<mode>``. Discovery deliberately includes a
    matching directory even when its ``.complete`` marker is absent so the
    artifact loader can report an incomplete product instead of silently
    omitting it from a comparison.
    """
    artifact_root = Path(artifact_root)
    out = []
    for path in sorted(artifact_root.glob(f"{hemisphere}_*")):
        if not path.is_dir():
            continue
        method = _parse_method_id(path.name, hemisphere)
        if method is None:
            continue
        method["path"] = str(path)
        out.append(method)
    return out


def _target_name_from_file(path, engine: str) -> str:
    """Parse the cortical-target name from a per-target map filename."""
    name = Path(path).name
    if engine == "fsl":
        return name.split("seeds_to_")[1].split("_from")[0]
    stem = name.split(".")[0]
    stem = re.sub(r"^density_", "", stem)
    stem = re.sub(r"_seeded$", "", stem)
    stem = re.sub(r"^thalamus_", "", stem)
    return stem


def discover_target_maps(
    method_dir,
    engine: str,
    *,
    manifest_path=None,
    allow_filename_inference: bool = False,
):
    """Return authoritative target ID -> per-target connectivity-map path.

    Filename-only identity inference is a compatibility mode and must be
    explicitly enabled. It rejects collisions instead of silently replacing a
    previously discovered map.
    """
    method_dir = Path(method_dir)
    pat = "seeds_to_*_thr.nii.gz" if engine == "fsl" else "density_*_seeded.mif"
    out = {}
    for f in sorted(method_dir.glob(pat)):
        target_id = _target_name_from_file(f, engine)
        if target_id in out:
            raise ValueError(
                f"Target identity collision {target_id!r}: {out[target_id]} and {f}"
            )
        out[target_id] = str(f)

    if manifest_path is None:
        if out and not allow_filename_inference:
            raise ValueError(
                "Corrected target-map discovery requires an authoritative manifest. "
                "Set allow_filename_inference only for explicit legacy analysis."
            )
        return out

    manifest_ids = load_target_ids(manifest_path, engine)
    observed = set(out)
    expected = set(manifest_ids)
    if observed != expected:
        raise ValueError(
            f"Target maps do not match authoritative manifest {manifest_path}: "
            f"missing={sorted(expected - observed)}, unexpected={sorted(observed - expected)}"
        )
    return {target_id: out[target_id] for target_id in manifest_ids}


def load_target_parcellation_artifact(
    artifact_dir,
    loader,
    hemisphere: str,
    *,
    expected_random_seed: int | None = None,
):
    """Load a completed canonical target-parcellation artifact.

    Returns ``(labels, image, name_map, assignment_states)`` after validating
    the manifest, declared label level, grids, labels, and state consistency.
    """
    artifact = Path(artifact_dir)
    if artifact.is_symlink() or not artifact.is_dir():
        raise ValueError(f"Target parcellation artifact is not a real directory: {artifact}")
    artifact = artifact.resolve(strict=True)
    complete_path = artifact / TARGET_COMPLETE_FILENAME
    if complete_path.is_symlink() or not complete_path.is_file():
        raise ValueError(f"Target parcellation artifact is incomplete: {artifact}")
    manifest_path = artifact / "target_manifest.tsv"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"Target manifest is not a regular file: {manifest_path}")
    with manifest_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        header = tuple(reader.fieldnames or ())
        if len(header) != len(set(header)):
            raise ValueError(f"Target manifest has duplicate columns: {manifest_path}")
        rows = list(reader)
        fields = set(header)
    required = {
        "manifest_schema_version",
        "comparison_target_id",
        "index",
        "label_level",
        "assignment_contract_version",
    }
    if missing := required.difference(fields):
        raise ValueError(
            f"Target manifest lacks required fields {sorted(missing)}: {manifest_path}"
        )
    if not rows:
        raise ValueError(f"Target manifest is empty: {manifest_path}")
    schemas = {row["manifest_schema_version"] for row in rows}
    if len(schemas) != 1 or not schemas.issubset(
        {"neurosnake-target-manifest-v2", "neurosnake-target-manifest-v3"}
    ):
        raise ValueError(f"Unsupported target manifest schema: {manifest_path}")
    weighted_path = re.search(
        r"_weight-(unit|path_length)$", artifact.name
    )
    if weighted_path is not None and schemas != {
        WEIGHTED_TARGET_MANIFEST_SCHEMA_VERSION
    }:
        raise ValueError(
            "A weighting-bearing target-artifact path requires target-manifest "
            f"v3 and its complete receipt/provenance verification: {artifact}"
        )
    if schemas == {"neurosnake-target-manifest-v3"}:
        required_v3 = {"connectivity_weighting", "raw_unit"}
        if missing := required_v3.difference(fields):
            raise ValueError(
                f"Target manifest v3 lacks weighting fields {sorted(missing)}: "
                f"{manifest_path}"
            )
        if len({row["connectivity_weighting"] for row in rows}) != 1:
            raise ValueError(
                f"Target manifest mixes connectivity weightings: {manifest_path}"
            )
        if len({row["raw_unit"] for row in rows}) != 1:
            raise ValueError(f"Target manifest mixes raw units: {manifest_path}")
        _verify_current_target_artifact(
            artifact,
            hemisphere=hemisphere,
            rows=rows,
            header=header,
            expected_random_seed=expected_random_seed,
        )
    elif complete_path.read_text(encoding="utf-8") != "ok\n":
        raise ValueError(f"Legacy target artifact completion marker is invalid: {artifact}")
    if {row["label_level"] for row in rows} != {"target"}:
        raise ValueError(f"Target artifact contains a non-target label level: {artifact}")
    if {row["assignment_contract_version"] for row in rows} != {
        ASSIGNMENT_CONTRACT_VERSION
    }:
        raise ValueError(f"Unsupported assignment contract: {manifest_path}")

    name_map = {
        int(row["index"]): str(row["comparison_target_id"]).strip()
        for row in rows
    }
    if (
        len(name_map) != len(rows)
        or any(code <= 0 or not name for code, name in name_map.items())
        or len(set(name_map.values())) != len(name_map)
    ):
        raise ValueError(f"Invalid target indices or identities: {manifest_path}")

    indexed_path = artifact / f"{hemisphere}_targets_indexed_voxels.nii.gz"
    state_path = artifact / f"{hemisphere}_target_assignment_state.nii.gz"
    labels, image = loader(indexed_path)
    states, state_image = loader(state_path)
    labels = np.asarray(labels)
    states = np.asarray(states)
    if labels.ndim == 4 and labels.shape[3] == 1:
        labels = labels[..., 0]
    if states.ndim == 4 and states.shape[3] == 1:
        states = states[..., 0]
    if labels.ndim != 3 or states.shape != labels.shape:
        raise ValueError(f"Target artifact label/state shapes disagree: {artifact}")
    require_same_grid(
        GridSpec.from_image(image),
        GridSpec.from_image(state_image),
        context="target artifact labels and assignment states",
    )
    if not np.isfinite(labels).all() or not np.array_equal(labels, np.rint(labels)):
        raise ValueError(f"Target artifact labels must be finite integers: {artifact}")
    if not np.isfinite(states).all() or not np.array_equal(states, np.rint(states)):
        raise ValueError(f"Target artifact states must be finite integers: {artifact}")
    labels = np.rint(labels).astype(np.int16)
    states = np.rint(states).astype(np.uint8)
    observed_labels = set(np.unique(labels).tolist())
    if not observed_labels.issubset({0, *name_map}):
        raise ValueError(f"Target artifact contains undeclared labels: {artifact}")
    observed_states = set(np.unique(states).tolist())
    if not observed_states.issubset(ASSIGNMENT_STATE_CODEBOOK):
        raise ValueError(f"Target artifact contains undeclared states: {artifact}")
    if not np.array_equal(
        states == int(AssignmentState.ASSIGNED), labels > 0
    ):
        raise ValueError(f"Target artifact labels and states disagree: {artifact}")
    return labels, image, name_map, states


def build_parcellation_from_targets(
    target_maps: dict[str, str],
    loader,
    *,
    tie_tolerance: float = 1e-7,
    return_assignment_state: bool = False,
    support_mask: np.ndarray | None = None,
    support_image=None,
):
    """
    Argmax over per-target connectivity maps -> integer label map.
    Labels assigned by SORTED target name (1..N) so name_map is identical across
    methods. Background (0) where all targets are zero.
    `loader(path) -> (ndarray, img)` is injected (use overlap_metrics.load_image_data)
    so this stays import-light and testable. Returns ``(label_array, img,
    name_map)``. When ``return_assignment_state`` is true, the versioned typed
    assignment-state array is appended as a fourth return value.
    """
    names = sorted(target_maps)
    if len(names) < 2:
        raise ValueError("At least two target maps are required for WTA assignment.")
    arrs, ref_img, ref_grid = [], None, None
    for nm in names:
        data, img = loader(target_maps[nm])
        if img is None:
            raise ValueError(
                f"Target map {nm!r} did not provide spatial-grid metadata."
            )
        data = np.asarray(data, dtype=np.float64)
        if data.ndim == 4 and data.shape[3] == 1:
            data = data[..., 0]
        if data.ndim != 3 or not np.isfinite(data).all():
            raise ValueError(f"Target map {nm!r} must be a finite 3-D image.")
        if np.min(data) < 0:
            raise ValueError(
                f"Target map {nm!r} contains negative connectivity values."
            )
        grid = GridSpec.from_image(img)
        if ref_img is None:
            ref_img, ref_grid = img, grid
        else:
            require_same_grid(ref_grid, grid, context=f"target map {nm}")
        arrs.append(data)
    stack = np.stack(arrs, 0)
    total = stack.sum(axis=0)
    if support_mask is None:
        support = np.ones(total.shape, dtype=bool)
        if return_assignment_state:
            raise ValueError(
                "Typed assignment states require an explicit support mask so "
                "background/outside-support is not relabeled as no-signal."
            )
    else:
        support = np.asarray(support_mask)
        if support.ndim == 4 and support.shape[3] == 1:
            support = support[..., 0]
        if support.shape != total.shape or not np.isfinite(support).all():
            raise ValueError("Support mask must be finite and match the target grid.")
        if support_image is None:
            raise ValueError("support_image is required with support_mask.")
        require_same_grid(
            ref_grid,
            GridSpec.from_image(support_image),
            context="target assignment support mask",
        )
        support = support > 0
    assignment = assign_winners(
        stack,
        support,
        total_connectivity=total,
        policy=AssignmentPolicy(
            policy_id="neurosnake-analysis-wta-v1",
            tie_tolerance=float(tie_tolerance),
            tie_comparison="inclusive",
        ),
    )
    label = assignment.labels.astype(np.int16)
    name_map = {i + 1: nm for i, nm in enumerate(names)}
    if return_assignment_state:
        return label, ref_img, name_map, assignment.states.astype(np.uint8)
    return label, ref_img, name_map
