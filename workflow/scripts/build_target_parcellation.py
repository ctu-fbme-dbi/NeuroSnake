#!/usr/bin/env python3
"""Build a target-resolved connectivity parcellation from discovered masks.

This module is intentionally engine-agnostic. Snakemake resolves FSL or MRtrix
raw target maps and passes them in the same order as ``target_rows``. Numeric
labels are run-local; ``target_manifest.tsv`` is authoritative.
"""

import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import nibabel as nib
import numpy as np

from neurosnake_bootstrap import add_workflow_lib

add_workflow_lib(__file__, globals().get("snakemake"))

from neurosnake.labels import (  # noqa: E402
    ASSIGNMENT_CONTRACT_VERSION,
    ASSIGNMENT_STATE_CODEBOOK,
    AssignmentPolicy,
    assign_winners,
)
from neurosnake.fsl_provenance import (  # noqa: E402
    build_fsl_identity,
    verify_fsl_probtrackx_receipt,
)
from neurosnake.p3_maps import (  # noqa: E402
    P3_BUNDLE_SEAL_FILENAME,
    normalize_snakemake_path_inputs,
    resolve_p3_target_maps_from_input,
    sha256_file,
    verify_current_p3_bundle_seal,
    verify_p3_selected_maps_against_seal,
)
from neurosnake.spatial import GridSpec, require_same_grid  # noqa: E402
from neurosnake.weighting import (  # noqa: E402
    mode_suffix as build_mode_suffix,
    validate_weighted_minimum_total_connectivity,
)


OUTPUT_FILENAMES = {
    "indexed": "{hemisphere}_targets_indexed_voxels.nii.gz",
    "total": "{hemisphere}_target_total_connectivity.nii.gz",
    "dominant": "{hemisphere}_target_dominant_probability.nii.gz",
    "second": "{hemisphere}_target_second_probability.nii.gz",
    "margin": "{hemisphere}_target_margin.nii.gz",
    "entropy": "{hemisphere}_target_entropy.nii.gz",
    "assigned": "{hemisphere}_target_assigned_mask.nii.gz",
    "assignment_state": "{hemisphere}_target_assignment_state.nii.gz",
}
LEGACY_TARGET_MANIFEST_SCHEMA_VERSION = "neurosnake-target-manifest-v2"
WEIGHTED_TARGET_MANIFEST_SCHEMA_VERSION = "neurosnake-target-manifest-v3"
TARGET_MANIFEST_SCHEMA_VERSION = WEIGHTED_TARGET_MANIFEST_SCHEMA_VERSION
TARGET_DERIVATION_CONTRACT_VERSION = "neurosnake-target-parcellation-derived-v1"
TARGET_RECEIPT_SCHEMA_VERSION = "neurosnake-target-parcellation-receipt.v1"
TARGET_PROVENANCE_FILENAME = "target_parcellation_provenance.json"
TARGET_COMPLETE_FILENAME = ".complete"
UPSTREAM_RECEIPT_DIRECTORY = "upstream_receipts"
MRTRIX_LEGACY_P3_RAW_UNIT = "mrtrix_first_union_hits_per_seed_attempt"
MRTRIX_P3_RAW_UNITS = {
    "unit": "mrtrix_first_union_unit_hit_per_attempt",
    "path_length": "mrtrix_first_union_arc_length_mm_per_attempt",
}
RAW_UNIT_CONTRACT = {
    ("fsl", "unit"): "probtrackx_unit_sample_contribution",
    ("fsl", "path_length"): "probtrackx_path_distance_weighted_contribution",
    ("mrtrix", "unit"): MRTRIX_P3_RAW_UNITS["unit"],
    ("mrtrix", "path_length"): MRTRIX_P3_RAW_UNITS["path_length"],
}
LEGACY_RAW_UNITS = {
    "fsl": {"probtrackx_samples"},
    "mrtrix": {
        MRTRIX_LEGACY_P3_RAW_UNIT,
        "sift2_weighted_endpoint_density",
    },
}
_SAFE_RECEIPT_BASENAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json")


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_file_record(role: str, path: str | Path) -> dict[str, object]:
    candidate = Path(path)
    resolved = candidate.resolve(strict=True)
    if candidate.is_symlink() or resolved.is_symlink() or not resolved.is_file():
        raise ValueError(
            f"Target-parcellation source must be a regular non-symlink file: {path}"
        )
    return {
        "role": role,
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _source_ledger(
    role_paths: Sequence[tuple[str, str | Path]],
) -> dict[str, object]:
    roles = [role for role, _ in role_paths]
    if not roles or len(roles) != len(set(roles)):
        raise ValueError("Target-parcellation source roles must be non-empty and unique.")
    files = [_source_file_record(role, path) for role, path in role_paths]
    return {"files": files, "ledger_sha256": _canonical_sha256(files)}


def _result_file_ledger(root: str | Path) -> dict[str, object]:
    base = Path(root).resolve(strict=True)
    files = []
    for candidate in sorted(base.rglob("*")):
        if candidate.name == ".snakemake_timestamp":
            continue
        if candidate.is_symlink():
            raise ValueError(
                f"Target-parcellation result must not contain symlinks: {candidate}"
            )
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(base).as_posix()
        if relative in {TARGET_PROVENANCE_FILENAME, TARGET_COMPLETE_FILENAME}:
            continue
        files.append(
            {
                "path": relative,
                "size_bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )
    paths = [str(record["path"]) for record in files]
    if not files or paths != sorted(paths) or len(paths) != len(set(paths)):
        raise ValueError(
            "Target-parcellation result ledger must be non-empty, unique, and sorted."
        )
    return {"files": files, "ledger_sha256": _canonical_sha256(files)}


def _write_json_fsync(path: str | Path, value: Mapping[str, object]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_text_fsync(path: str | Path, value: str) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())


def _copy_file_fsync(source: str | Path, destination: str | Path) -> None:
    source_path = Path(source)
    resolved = source_path.resolve(strict=True)
    if source_path.is_symlink() or resolved.is_symlink() or not resolved.is_file():
        raise ValueError(f"Cannot copy non-regular provenance file: {source}")
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("rb") as source_handle, destination_path.open("xb") as handle:
        shutil.copyfileobj(source_handle, handle)
        handle.flush()
        os.fsync(handle.fileno())


def _normalize_upstream_evidence(
    values: Sequence[tuple[str, str | Path]],
) -> tuple[tuple[str, Path], ...]:
    normalized = []
    for role, path in values:
        role_token = str(role).strip()
        if not role_token.startswith("upstream:") or role_token == "upstream:":
            raise ValueError(
                "Target-parcellation upstream evidence roles must use "
                "upstream:<identity>."
            )
        candidate = Path(path)
        if _SAFE_RECEIPT_BASENAME_RE.fullmatch(candidate.name) is None:
            raise ValueError(
                "Target-parcellation upstream evidence must use a safe JSON "
                f"basename: {candidate.name!r}."
            )
        normalized.append((role_token, candidate))
    roles = [role for role, _ in normalized]
    basenames = [path.name for _, path in normalized]
    if len(roles) != len(set(roles)) or len(basenames) != len(set(basenames)):
        raise ValueError(
            "Target-parcellation upstream evidence roles and basenames must be "
            "unique."
        )
    return tuple(normalized)


def _verify_fsl_upstream_receipts(
    evidence: Sequence[tuple[str, Path]],
    *,
    raw_map_paths: Sequence[str | Path],
    target_rows: Sequence[Mapping[str, str]],
    subject: str,
    hemisphere: str,
    registration_backend: str,
    mode: str,
    connectivity_weighting: str,
    raw_unit: str,
    expected_random_seed: int,
) -> None:
    compartments = tuple(
        dict.fromkeys(str(row["compartment"]).strip() for row in target_rows)
    )
    if mode == "competitive":
        expected_roles = ("upstream:fsl_producer_receipt",)
        expected_names = ("fsl_probtrackx_receipt.json",)
        scopes = ("all",)
        expected_maps = (tuple(raw_map_paths),)
    elif mode == "independent":
        expected_roles = tuple(
            f"upstream:fsl_producer_receipt:{compartment}"
            for compartment in compartments
        )
        expected_names = tuple(
            f"fsl_probtrackx_receipt_{compartment}.json"
            for compartment in compartments
        )
        scopes = compartments
        expected_maps = tuple(
            tuple(
                path
                for row, path in zip(target_rows, raw_map_paths, strict=True)
                if str(row["compartment"]).strip() == compartment
            )
            for compartment in compartments
        )
    else:
        raise ValueError(f"Unsupported weighted FSL target mode: {mode!r}.")

    observed_roles = tuple(role for role, _ in evidence)
    observed_names = tuple(path.name for _, path in evidence)
    if observed_roles != expected_roles or observed_names != expected_names:
        raise ValueError(
            "Weighted FSL target parcellation requires the exact ordered "
            f"producer receipt set; expected roles={expected_roles!r}, "
            f"basenames={expected_names!r}."
        )

    expected_result_dir = (
        f"tractography_st_{hemisphere}_{registration_backend}"
        f"{build_mode_suffix(mode, connectivity_weighting)}_results"
    )
    for (_, receipt), scope, maps in zip(
        evidence, scopes, expected_maps, strict=True
    ):
        resolved = receipt.resolve(strict=True)
        if (
            receipt.is_symlink()
            or resolved.parent.name != expected_result_dir
            or resolved.parent.parent.name != "fsl_tract"
            or resolved.parent.parent.parent.name != subject
        ):
            raise ValueError(
                "Weighted FSL producer receipt is outside its canonical "
                f"subject/result hierarchy: {receipt}."
            )
        verify_fsl_probtrackx_receipt(
            resolved,
            expected_identity=build_fsl_identity(
                subject=subject,
                hemisphere=hemisphere,
                registration_backend=registration_backend,
                tractography_type="st",
                mode=mode,
                mode_suffix=build_mode_suffix(mode, connectivity_weighting),
                connectivity_weighting=connectivity_weighting,
                raw_unit=raw_unit,
                compartment_scope=scope,
            ),
            expected_compartments=compartments,
            expected_random_seed=expected_random_seed,
            expected_map_paths=maps,
        )


def _as_optional_float(value):
    if value is None or value == "":
        return None
    return float(value)


def _validate_rows(target_rows: Sequence[Mapping[str, str]]) -> None:
    if len(target_rows) < 2:
        raise ValueError(
            "Target-level parcellation requires at least two target masks."
        )

    for field in ("compartment", "source_target_id", "comparison_target_id"):
        values = [str(row[field]).strip() for row in target_rows]
        if any(not value for value in values):
            raise ValueError(f"Every target row requires a non-empty {field}.")
        if field != "compartment" and len(set(values)) != len(values):
            raise ValueError(f"Duplicate {field} values are not allowed: {values}")


def _p3_target_id(row: Mapping[str, str]) -> str:
    target_id = str(row["comparison_target_id"])
    return target_id[len("mask_") :] if target_id.startswith("mask_") else target_id


def _resolve_p3_raw_maps(
    postanalysis_inputs: object,
    target_rows: Sequence[Mapping[str, str]],
    connectivity_weighting: str,
) -> list[Path]:
    """Resolve validated first-hit maps from one atomic P3 output bundle."""
    expected_ids = [_p3_target_id(row) for row in target_rows]
    return resolve_p3_target_maps_from_input(
        postanalysis_inputs,
        expected_ids,
        connectivity_weighting,
        require_frozen=True,
    )


def _load_nifti(path: str | Path):
    image = nib.load(str(path))
    data = np.asarray(image.dataobj, dtype=np.float64)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D image, got shape {data.shape}: {path}")
    return image, data


def _check_same_grid(reference, candidate, path) -> None:
    require_same_grid(
        GridSpec.from_image(reference),
        GridSpec.from_image(candidate),
        context=f"target map {path}",
    )


def compute_target_parcellation(
    raw_stack: np.ndarray,
    seed_mask: np.ndarray,
    *,
    minimum_total_connectivity: float = 0.0,
    minimum_dominant_probability: float | None = None,
    minimum_margin: float | None = None,
    tie_tolerance: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Compute probabilities, WTA labels, and uncertainty maps.

    ``raw_stack`` is shaped ``(targets, x, y, z)``. Values outside the seed are
    removed. Exact/near ties are left unassigned so label order cannot decide a
    biological result.
    """
    raw = np.asarray(raw_stack, dtype=np.float64)
    seed = np.asarray(seed_mask) > 0
    if raw.ndim != 4 or raw.shape[1:] != seed.shape:
        raise ValueError(
            f"Expected raw stack (targets, {seed.shape}), got {raw.shape}."
        )
    if raw.shape[0] < 2:
        raise ValueError("At least two target maps are required.")
    if not np.isfinite(raw).all():
        raise ValueError("Target connectivity maps contain NaN or infinite values.")
    if np.min(raw) < -1e-8:
        raise ValueError("Target connectivity maps contain negative values.")

    raw = np.maximum(raw, 0.0)
    raw *= seed[np.newaxis, ...]
    total = raw.sum(axis=0)
    probabilities = np.zeros_like(raw, dtype=np.float64)
    np.divide(raw, total, out=probabilities, where=total > 0)

    assignment = assign_winners(
        probabilities,
        seed,
        total_connectivity=total,
        policy=AssignmentPolicy(
            policy_id="neurosnake-target-argmax-abstention-v1",
            tie_tolerance=float(tie_tolerance),
            tie_comparison="inclusive",
            minimum_total=float(minimum_total_connectivity),
            minimum_dominant=minimum_dominant_probability,
            minimum_margin=minimum_margin,
        ),
    )
    dominant = assignment.dominant
    second = assignment.second
    margin = assignment.margin
    assigned = assignment.assigned
    indexed = assignment.labels.astype(np.int16)
    entropy = np.zeros_like(total, dtype=np.float64)
    positive = probabilities > 0
    terms = np.zeros_like(probabilities, dtype=np.float64)
    terms[positive] = probabilities[positive] * np.log(probabilities[positive])
    entropy = -terms.sum(axis=0) / math.log(raw.shape[0])
    entropy[total <= 0] = 0.0

    return {
        "raw": raw.astype(np.float32),
        "probabilities": probabilities.astype(np.float32),
        "indexed": indexed,
        "total": total.astype(np.float32),
        "dominant": dominant.astype(np.float32),
        "second": second.astype(np.float32),
        "margin": margin.astype(np.float32),
        "entropy": entropy.astype(np.float32),
        "assigned": assigned.astype(np.uint8),
        "assignment_state": assignment.states.astype(np.uint8),
    }


def build_target_parcellation(
    *,
    raw_map_paths: Sequence[str | Path],
    target_rows: Sequence[Mapping[str, str]],
    seed_mask_path: str | Path,
    out_dir: str | Path,
    hemisphere: str,
    engine: str,
    registration_backend: str,
    mode: str,
    raw_unit: str,
    subject: str | None = None,
    connectivity_weighting: str | None = None,
    minimum_total_connectivity: float = 0.0,
    minimum_dominant_probability: float | None = None,
    minimum_margin: float | None = None,
    tie_tolerance: float = 1e-7,
    p3_bundle_dir: str | Path | None = None,
    p3_seal_source: str | Path | None = None,
    p3_seal: Mapping[str, object] | None = None,
    upstream_evidence: Sequence[tuple[str, str | Path]] = (),
    random_seed: int | None = None,
) -> Path:
    """Write the validation-ready target-parcellation artifact directory."""
    _validate_rows(target_rows)
    engine_token = str(engine).strip().lower()
    weighting = str(connectivity_weighting or "").strip().lower()
    validate_weighted_minimum_total_connectivity(
        weighting or None,
        minimum_total_connectivity,
        field="target-parcellation minimum_total_connectivity",
    )
    if weighting:
        subject_token = str(subject or "").strip()
        if not subject_token:
            raise ValueError("Weighted target parcellation requires a subject identity.")
        identity = (engine_token, weighting)
        expected_raw_unit = RAW_UNIT_CONTRACT.get(identity)
        if expected_raw_unit is None:
            raise ValueError(
                "Unsupported target-parcellation engine/weighting identity: "
                f"{identity!r}."
            )
        if raw_unit != expected_raw_unit:
            raise ValueError(
                f"raw_unit={raw_unit!r} does not match {identity!r}; expected "
                f"{expected_raw_unit!r}."
            )
        manifest_schema_version = WEIGHTED_TARGET_MANIFEST_SCHEMA_VERSION
    else:
        allowed_raw_units = LEGACY_RAW_UNITS.get(engine_token, set())
        if raw_unit not in allowed_raw_units:
            raise ValueError(
                f"Unsupported legacy raw_unit={raw_unit!r} for engine {engine_token!r}."
            )
        manifest_schema_version = LEGACY_TARGET_MANIFEST_SCHEMA_VERSION
        subject_token = str(subject or "").strip()
    if len(raw_map_paths) != len(target_rows):
        raise ValueError(
            f"Expected one raw map per target row, got {len(raw_map_paths)} maps "
            f"and {len(target_rows)} rows."
        )

    normalized_upstream = _normalize_upstream_evidence(upstream_evidence)

    p3_values = (p3_bundle_dir, p3_seal_source, p3_seal)
    uses_current_p3 = bool(weighting and engine_token == "mrtrix")
    if uses_current_p3 and any(value is None for value in p3_values):
        raise ValueError(
            "Weighted MRtrix target parcellation requires its verified P3 bundle "
            "and artifact-local seal source."
        )
    if not uses_current_p3 and any(value is not None for value in p3_values):
        raise ValueError("P3 seal evidence is only valid for weighted MRtrix artifacts.")
    if not weighting and normalized_upstream:
        raise ValueError("Legacy target artifacts cannot claim upstream receipts.")
    if uses_current_p3 and normalized_upstream:
        raise ValueError(
            "Weighted MRtrix target artifacts use the P3 seal, not FSL upstream "
            "receipts."
        )
    if weighting and engine_token == "fsl":
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise ValueError(
                "Weighted FSL target parcellation requires an integer random seed."
            )
        _verify_fsl_upstream_receipts(
            normalized_upstream,
            raw_map_paths=raw_map_paths,
            target_rows=target_rows,
            subject=subject_token,
            hemisphere=str(hemisphere),
            registration_backend=str(registration_backend),
            mode=str(mode),
            connectivity_weighting=weighting,
            raw_unit=str(raw_unit),
            expected_random_seed=random_seed,
        )
    elif random_seed is not None:
        raise ValueError(
            "Target-parcellation random_seed is only valid for weighted FSL."
        )

    artifact_identity = {
        "subject": subject_token,
        "hemisphere": str(hemisphere),
        "engine": engine_token,
        "registration_backend": str(registration_backend),
        "mode": str(mode),
        "connectivity_weighting": weighting,
        "raw_unit": str(raw_unit),
    }
    if weighting and uses_current_p3:
        assert p3_seal is not None
        contract = p3_seal.get("producer_contract")
        expected_seal_identity = {
            "subject": subject_token,
            "hemisphere": str(hemisphere),
            "registration_backend": str(registration_backend),
        }
        if (
            not isinstance(contract, dict)
            or contract.get("artifact_identity") != expected_seal_identity
            or contract.get("tractography_type") != "st"
            or contract.get("target_contract") != "frozen-thalamus"
            or contract.get("target_ids")
            != [_p3_target_id(row) for row in target_rows]
            or contract.get("connectivity_weighting") != weighting
        ):
            raise ValueError(
                "P3 seal identity, ordered targets, or weighting differs from the "
                "target-parcellation artifact."
            )
        verify_p3_selected_maps_against_seal(
            p3_bundle_dir,
            raw_map_paths,
            p3_seal,
        )

    source_role_paths = [
        ("seed_mask", seed_mask_path),
        *(
            (f"source_raw:{row['source_target_id']}", path)
            for row, path in zip(target_rows, raw_map_paths)
        ),
    ]
    source_role_paths.extend(normalized_upstream)
    if uses_current_p3:
        assert p3_seal_source is not None
        source_role_paths.append(("p3_seal", p3_seal_source))
    source_inputs_pre = _source_ledger(source_role_paths) if weighting else None
    source_hashes = {
        str(record["role"]): str(record["sha256"])
        for record in (
            source_inputs_pre["files"]
            if isinstance(source_inputs_pre, dict)
            else []
        )
    }

    seed_image, seed_data = _load_nifti(seed_mask_path)
    arrays = []
    for path in raw_map_paths:
        image, data = _load_nifti(path)
        _check_same_grid(seed_image, image, path)
        arrays.append(data)

    result = compute_target_parcellation(
        np.stack(arrays, axis=0),
        seed_data,
        minimum_total_connectivity=minimum_total_connectivity,
        minimum_dominant_probability=_as_optional_float(minimum_dominant_probability),
        minimum_margin=_as_optional_float(minimum_margin),
        tie_tolerance=float(tie_tolerance),
    )

    destination = Path(out_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        raw_dir = temporary / "raw"
        probability_dir = temporary / "probability"
        raw_dir.mkdir()
        probability_dir.mkdir()

        if normalized_upstream:
            copied_receipts = temporary / UPSTREAM_RECEIPT_DIRECTORY
            copied_receipts.mkdir()
            for role, source in normalized_upstream:
                copied = copied_receipts / source.name
                _copy_file_fsync(source, copied)
                if sha256_file(copied) != source_hashes[role]:
                    raise ValueError(
                        "Copied upstream producer receipt differs from its "
                        f"verified source bytes: {source}."
                    )

        header = seed_image.header.copy()

        def save(data, path, dtype):
            local_header = header.copy()
            local_header.set_data_dtype(dtype)
            nib.save(
                nib.Nifti1Image(
                    np.asarray(data, dtype=dtype), seed_image.affine, local_header
                ),
                str(path),
            )

        for index, row in enumerate(target_rows, start=1):
            target_id = str(row["source_target_id"])
            save(result["raw"][index - 1], raw_dir / f"{target_id}.nii.gz", np.float32)
            save(
                result["probabilities"][index - 1],
                probability_dir / f"{target_id}.nii.gz",
                np.float32,
            )

        save(
            result["indexed"],
            temporary / OUTPUT_FILENAMES["indexed"].format(hemisphere=hemisphere),
            np.int16,
        )
        for key in ("total", "dominant", "second", "margin", "entropy"):
            save(
                result[key],
                temporary / OUTPUT_FILENAMES[key].format(hemisphere=hemisphere),
                np.float32,
            )
        save(
            result["assigned"],
            temporary / OUTPUT_FILENAMES["assigned"].format(hemisphere=hemisphere),
            np.uint8,
        )
        save(
            result["assignment_state"],
            temporary
            / OUTPUT_FILENAMES["assignment_state"].format(hemisphere=hemisphere),
            np.uint8,
        )
        (temporary / "assignment_state_codebook.json").write_text(
            json.dumps(
                {
                    "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
                    "assignment_policy_id": "neurosnake-target-argmax-abstention-v1",
                    "indexed_unassigned_label": 0,
                    "state_codes": {
                        str(code): meaning
                        for code, meaning in ASSIGNMENT_STATE_CODEBOOK.items()
                    },
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        p3_seal_sha256 = source_hashes.get("p3_seal", "")
        p3_seal_relative = P3_BUNDLE_SEAL_FILENAME if uses_current_p3 else ""
        if uses_current_p3:
            assert p3_seal_source is not None
            copied_seal = temporary / P3_BUNDLE_SEAL_FILENAME
            _copy_file_fsync(p3_seal_source, copied_seal)
            if sha256_file(copied_seal) != p3_seal_sha256:
                raise ValueError("Copied P3 seal differs from its verified source bytes.")

        manifest_path = temporary / "target_manifest.tsv"
        fields = [
            "manifest_schema_version",
            "source_target_id",
            "comparison_target_id",
            "index",
            "hemisphere",
            "compartment",
            "source_mask_path",
            "source_raw_map_path",
            "raw_map_path",
            "probability_map_path",
            "engine",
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
        ]
        if weighting:
            fields.insert(fields.index("raw_map_path"), "source_raw_sha256")
            fields.insert(fields.index("raw_unit"), "connectivity_weighting")
            fields.extend(("p3_seal_path", "p3_seal_sha256"))
        with manifest_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for index, (row, source_raw) in enumerate(
                zip(target_rows, raw_map_paths), start=1
            ):
                target_id = str(row["source_target_id"])
                manifest_row = {
                    "manifest_schema_version": manifest_schema_version,
                    "source_target_id": target_id,
                    "comparison_target_id": row["comparison_target_id"],
                    "index": index,
                    "hemisphere": hemisphere,
                    "compartment": row["compartment"],
                    "source_mask_path": row.get("source_mask_path", ""),
                    "source_raw_map_path": str(source_raw),
                    "raw_map_path": f"raw/{target_id}.nii.gz",
                    "probability_map_path": f"probability/{target_id}.nii.gz",
                    "engine": engine,
                    "raw_unit": raw_unit,
                    "normalization": "within_voxel_sum",
                    "registration_backend": registration_backend,
                    "mode": mode,
                    "label_level": "target",
                    "assignment_policy_id": "neurosnake-target-argmax-abstention-v1",
                    "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
                    "tie_policy": "unassigned",
                    "tie_tolerance": float(tie_tolerance),
                    "tie_comparison": "inclusive",
                    "minimum_total_connectivity": float(minimum_total_connectivity),
                    "minimum_dominant_probability": _as_optional_float(
                        minimum_dominant_probability
                    ),
                    "minimum_margin": _as_optional_float(minimum_margin),
                }
                if weighting:
                    manifest_row.update(
                        {
                            "connectivity_weighting": weighting,
                            "source_raw_sha256": source_hashes[
                                f"source_raw:{target_id}"
                            ],
                            "p3_seal_path": p3_seal_relative,
                            "p3_seal_sha256": p3_seal_sha256,
                        }
                    )
                writer.writerow(manifest_row)
            handle.flush()
            os.fsync(handle.fileno())

        provenance = {
            "manifest_schema_version": manifest_schema_version,
            "engine": engine,
            "hemisphere": hemisphere,
            "registration_backend": registration_backend,
            "mode": mode,
            "raw_unit": raw_unit,
            "normalization": "within_voxel_sum",
            "minimum_total_connectivity": float(minimum_total_connectivity),
            "minimum_dominant_probability": _as_optional_float(
                minimum_dominant_probability
            ),
            "minimum_margin": _as_optional_float(minimum_margin),
            "tie_tolerance": float(tie_tolerance),
            "tie_policy": "unassigned",
            "tie_comparison": "inclusive",
            "assignment_policy_id": "neurosnake-target-argmax-abstention-v1",
            "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
            "assignment_state_codebook": "assignment_state_codebook.json",
            "seed_mask_path": str(seed_mask_path),
            "target_count": len(target_rows),
        }
        if weighting:
            if uses_current_p3:
                assert p3_bundle_dir is not None and p3_seal is not None
                verify_p3_selected_maps_against_seal(
                    p3_bundle_dir,
                    raw_map_paths,
                    p3_seal,
                )
            source_inputs_post = _source_ledger(source_role_paths)
            if source_inputs_post != source_inputs_pre:
                raise ValueError(
                    "Target-parcellation source inputs changed during derivation."
                )
            result_files = _result_file_ledger(temporary)
            provenance.update(
                {
                    "connectivity_weighting": weighting,
                    "artifact_identity": artifact_identity,
                    "derivation_contract_version": (
                        TARGET_DERIVATION_CONTRACT_VERSION
                    ),
                    "source_inputs_pre": source_inputs_pre,
                    "source_inputs_post": source_inputs_post,
                    "source_inputs_stable": True,
                    "result_files": result_files,
                }
            )
            if engine_token == "fsl":
                provenance["random_seed"] = random_seed
            if uses_current_p3:
                provenance["p3_seal"] = {
                    "path": P3_BUNDLE_SEAL_FILENAME,
                    "sha256": p3_seal_sha256,
                }
            provenance_path = temporary / TARGET_PROVENANCE_FILENAME
            _write_json_fsync(provenance_path, provenance)
            provenance_record = {
                "path": TARGET_PROVENANCE_FILENAME,
                "size_bytes": provenance_path.stat().st_size,
                "sha256": sha256_file(provenance_path),
            }
            receipt = {
                "schema_version": TARGET_RECEIPT_SCHEMA_VERSION,
                "status": "complete",
                "artifact_identity": artifact_identity,
                "provenance_path": TARGET_PROVENANCE_FILENAME,
                "provenance_size_bytes": provenance_record["size_bytes"],
                "provenance_sha256": provenance_record["sha256"],
                "result_ledger_sha256": result_files["ledger_sha256"],
            }
            if engine_token == "fsl":
                receipt["random_seed"] = random_seed
            _write_json_fsync(temporary / TARGET_COMPLETE_FILENAME, receipt)

            expected_regular_files = {
                str(record["path"])
                for record in result_files["files"]
            } | {TARGET_PROVENANCE_FILENAME, TARGET_COMPLETE_FILENAME}
            actual_regular_files = set()
            for candidate in temporary.rglob("*"):
                if candidate.name == ".snakemake_timestamp":
                    continue
                if candidate.is_symlink():
                    raise ValueError(
                        "Target-parcellation artifact must not contain symlinks."
                    )
                if candidate.is_file():
                    actual_regular_files.add(
                        candidate.relative_to(temporary).as_posix()
                    )
            if actual_regular_files != expected_regular_files:
                raise ValueError(
                    "Target-parcellation receipt does not cover the exact artifact."
                )
        else:
            _write_json_fsync(temporary / TARGET_PROVENANCE_FILENAME, provenance)
            _write_text_fsync(temporary / TARGET_COMPLETE_FILENAME, "ok\n")

        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return destination


def _run_from_snakemake(snakemake) -> None:
    raw_inputs = normalize_snakemake_path_inputs(
        snakemake.input.raw_maps,
        context="target-parcellation raw_maps input",
    )
    target_rows = list(snakemake.params.target_rows)
    connectivity_weighting = str(snakemake.params.connectivity_weighting or "").strip()
    raw_unit = str(snakemake.params.raw_unit)
    upstream_paths = normalize_snakemake_path_inputs(
        getattr(snakemake.input, "upstream_receipts", []),
        context="target-parcellation upstream receipt input",
    )
    upstream_roles = [
        str(role)
        for role in getattr(snakemake.params, "upstream_receipt_roles", [])
    ]
    if len(upstream_paths) != len(upstream_roles):
        raise ValueError(
            "Target-parcellation upstream receipt paths and roles differ in count."
        )
    upstream_evidence = list(zip(upstream_roles, upstream_paths, strict=True))
    p3_bundle_dir = None
    p3_seal_source = None
    p3_seal = None
    if raw_unit in {*MRTRIX_P3_RAW_UNITS.values(), MRTRIX_LEGACY_P3_RAW_UNIT}:
        if len(raw_inputs) != 1:
            raise ValueError(
                "MRtrix P3 target parcellation requires one postanalysis bundle."
            )
        p3_bundle_dir = raw_inputs[0]
        if connectivity_weighting:
            seal_paths = normalize_snakemake_path_inputs(
                getattr(snakemake.input, "p3_seal", []),
                context="target-parcellation P3 seal input",
            )
            if len(seal_paths) != 1:
                raise ValueError(
                    "Weighted MRtrix target parcellation requires exactly one P3 seal."
                )

            def one_p3_input(name: str) -> str:
                values = normalize_snakemake_path_inputs(
                    getattr(snakemake.input, name, []),
                    context=f"target-parcellation {name} input",
                )
                if len(values) != 1:
                    raise ValueError(
                        f"Weighted MRtrix target parcellation requires one {name}."
                    )
                return values[0]

            p3_seal_source = seal_paths[0]
            p3_seal = verify_current_p3_bundle_seal(
                seal_path=p3_seal_source,
                bundle_dir=p3_bundle_dir,
                source_roles=list(snakemake.params.p3_source_roles),
                source_paths=normalize_snakemake_path_inputs(
                    snakemake.input.p3_sources,
                    context="target-parcellation P3 provenance sources",
                ),
                expected_producer_contract=dict(
                    snakemake.params.p3_producer_contract
                ),
                implementation_root=str(snakemake.params.p3_implementation_root),
                union_audit_tck=one_p3_input("p3_union_violations"),
                union_audit_info=one_p3_input("p3_union_info"),
                midline_audit_tck=one_p3_input("p3_midline_violations"),
                midline_audit_info=one_p3_input("p3_midline_info"),
            )
        raw_inputs = _resolve_p3_raw_maps(
            p3_bundle_dir,
            target_rows,
            connectivity_weighting or "unit",
        )
        if p3_seal is not None:
            verify_p3_selected_maps_against_seal(
                p3_bundle_dir,
                raw_inputs,
                p3_seal,
            )

    build_target_parcellation(
        raw_map_paths=raw_inputs,
        target_rows=target_rows,
        seed_mask_path=snakemake.input.seed,
        out_dir=snakemake.output.out_dir,
        hemisphere=snakemake.wildcards.hemisphere,
        engine=snakemake.wildcards.engine,
        registration_backend=snakemake.wildcards.alg,
        mode=str(snakemake.params.mode),
        subject=getattr(snakemake.wildcards, "subject", None),
        connectivity_weighting=connectivity_weighting,
        raw_unit=raw_unit,
        minimum_total_connectivity=snakemake.params.minimum_total_connectivity,
        minimum_dominant_probability=snakemake.params.minimum_dominant_probability,
        minimum_margin=snakemake.params.minimum_margin,
        tie_tolerance=snakemake.params.tie_tolerance,
        p3_bundle_dir=p3_bundle_dir if p3_seal is not None else None,
        p3_seal_source=p3_seal_source,
        p3_seal=p3_seal,
        upstream_evidence=upstream_evidence,
        random_seed=(
            snakemake.params.random_seed
            if connectivity_weighting and snakemake.wildcards.engine == "fsl"
            else None
        ),
    )


if "snakemake" in globals():
    _run_from_snakemake(globals()["snakemake"])
