"""Fail-closed reader for MRtrix composite-target result manifests.

Historical ACT/SIFT2 manifests remain readable as legacy evidence. Explicitly
weighted P3 results use ``neurosnake-compartment-manifest-v3`` and are accepted
only after the copied P3 seal, sealed source identities, source-input ledger,
and every scientifically consumed result map have been verified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping

from . import p3_maps
from .weighting import normalize_connectivity_weighting, raw_unit_id


CURRENT_CT_MANIFEST_SCHEMA = "neurosnake-compartment-manifest-v3"
CURRENT_CT_MANIFEST_HEADER = (
    "manifest_schema_version",
    "compartment",
    "index",
    "subject",
    "hemisphere",
    "registration_backend",
    "mode",
    "mode_suffix",
    "connectivity_weighting",
    "raw_unit",
    "source_map_path",
    "source_map_sha256",
    "raw_path",
    "raw_sha256",
    "ratio_path",
    "ratio_sha256",
    "voxels_path",
    "voxels_sha256",
    "indexed_voxels_path",
    "indexed_voxels_sha256",
    "density_total_path",
    "density_total_sha256",
    "dominant_ratio_path",
    "dominant_ratio_sha256",
    "wta_max_path",
    "wta_max_sha256",
    "seed_mif_path",
    "seed_mif_sha256",
    "source_input_ledger_sha256_pre",
    "source_input_ledger_sha256_post",
    "source_inputs_stable",
    "derivation_contract_version",
    "wta_min_ratio",
    "tie_policy",
    "tie_tolerance",
    "tie_comparison",
    "positive_total_threshold",
    "positive_total_comparison",
    "assignment_contract_version",
    "p3_seal_path",
    "p3_seal_sha256",
)
CURRENT_CT_MANIFEST_FIELDS = frozenset(CURRENT_CT_MANIFEST_HEADER)
_LEGACY_ALLOWED_FIELDS = frozenset(
    {
        "compartment",
        "index",
        "raw_path",
        "ratio_path",
        "voxels_path",
        "mode",
        "raw_unit",
        "tie_policy",
        "tie_tolerance",
        "tie_comparison",
        "positive_total_threshold",
        "positive_total_comparison",
        "assignment_contract_version",
    }
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_DERIVATION_CONTRACT = "neurosnake-mrtrix-ct-derived-v1"
_ASSIGNMENT_CONTRACT = "neurosnake-categorical-assignment-v1"
_ARTIFACT_IDENTITY_FIELDS = (
    "subject",
    "hemisphere",
    "registration_backend",
)


@dataclass(frozen=True)
class CompartmentManifestIdentity:
    rows: tuple[dict[str, str], ...]
    schema_version: str | None
    connectivity_weighting: str | None
    raw_unit: str | None
    p3_seal_path: str | None
    p3_seal_sha256: str | None
    raw_paths: tuple[Path, ...]
    raw_sha256_by_compartment: dict[str, str]
    derived_paths: tuple[Path, ...]
    result_paths_by_role: dict[str, Path]
    result_sha256_by_role: dict[str, str]
    source_map_sha256_by_compartment: dict[str, str]
    artifact_identity: dict[str, str]
    mode_suffix: str | None
    seed_mif_sha256: str | None
    source_input_ledger_sha256: str | None
    derivation_contract_version: str | None

    @property
    def is_current(self) -> bool:
        return self.schema_version == CURRENT_CT_MANIFEST_SCHEMA


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_rows(path: Path) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Compartment manifest is not a regular file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        header = tuple(reader.fieldnames or ())
        if len(header) != len(set(header)):
            raise ValueError(f"Compartment manifest has duplicate columns: {path}")
        rows = list(reader)
    fields = set(header)
    required = {"index", "compartment"}
    if missing := sorted(required - fields):
        raise ValueError(f"Compartment manifest lacks fields {missing}: {path}")
    if not rows:
        raise ValueError(f"Compartment manifest is empty: {path}")
    return rows, header


def _one(rows: Iterable[dict[str, str]], field: str, path: Path) -> str:
    values = {str(row.get(field, "")).strip() for row in rows}
    if len(values) != 1:
        raise ValueError(f"Compartment manifest mixes {field}: {path}")
    return next(iter(values))


def _require_sha256(value: str, *, field: str, path: Path) -> str:
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"Invalid {field} in {path}")
    return value


def _basename_value(value: str, field: str) -> str:
    relative = Path(value)
    if (
        not value
        or relative.is_absolute()
        or relative.name != value
        or value in {".", ".."}
        or "\\" in value
    ):
        raise ValueError(
            f"Current compartment manifest {field} must be an artifact-local "
            f"basename: {value!r}"
        )
    return value


def _relative_value(value: str, field: str) -> str:
    """Require one canonical, safe, bundle-relative POSIX path."""
    relative = PurePosixPath(value)
    if (
        not value
        or relative.is_absolute()
        or relative.as_posix() != value
        or any(part in {"", ".", ".."} for part in relative.parts)
        or "\\" in value
    ):
        raise ValueError(
            f"Current compartment manifest {field} must be a canonical, "
            f"bundle-relative POSIX path: {value!r}"
        )
    return value


def _artifact_file(root: Path, value: str, field: str) -> Path:
    _basename_value(value, field)
    candidate = root / value
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(
            f"Current compartment manifest {field} is not a regular file: "
            f"{candidate}"
        )
    return candidate.resolve(strict=True)


def _verified_artifact(
    root: Path,
    *,
    value: str,
    digest: str,
    field: str,
    manifest_path: Path,
) -> Path:
    candidate = _artifact_file(root, value, field)
    _require_sha256(digest, field=f"{field}_sha256", path=manifest_path)
    if _sha256(candidate) != digest:
        raise ValueError(f"SHA-256 mismatch for {field}: {candidate}")
    return candidate


def _ledger_record(record: object, *, context: str) -> dict[str, object]:
    if not isinstance(record, dict):
        raise ValueError(f"P3 seal lacks {context} record")
    value = dict(record)
    path = value.get("path")
    size = value.get("size_bytes")
    digest = value.get("sha256")
    if (
        not isinstance(path, str)
        or not path
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size < 0
        or not isinstance(digest, str)
        or not _SHA256_RE.fullmatch(digest)
    ):
        raise ValueError(f"P3 seal has malformed {context} record")
    return value


def _finite_float(value: str, *, field: str, path: Path) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric {field} in {path}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite {field} in {path}")
    return number


def _legacy_identity(
    rows: list[dict[str, str]], raw_unit_claim: str
) -> CompartmentManifestIdentity:
    return CompartmentManifestIdentity(
        rows=tuple(rows),
        schema_version=None,
        connectivity_weighting=None,
        raw_unit=raw_unit_claim or None,
        p3_seal_path=None,
        p3_seal_sha256=None,
        raw_paths=(),
        raw_sha256_by_compartment={},
        derived_paths=(),
        result_paths_by_role={},
        result_sha256_by_role={},
        source_map_sha256_by_compartment={},
        artifact_identity={},
        mode_suffix=None,
        seed_mif_sha256=None,
        source_input_ledger_sha256=None,
        derivation_contract_version=None,
    )


def verify_mrtrix_ct_compartment_manifest(
    manifest_path: str | Path,
    *,
    expected_weighting: str | None = None,
    expected_raw_maps: Iterable[str | Path] | None = None,
    expected_derived_maps: Iterable[str | Path] | None = None,
    expected_compartments: Iterable[str] | None = None,
    expected_artifact_identity: Mapping[str, str] | None = None,
    allow_legacy: bool = True,
) -> CompartmentManifestIdentity:
    """Read and authenticate one MRtrix CT result manifest.

    ``expected_derived_maps`` uses manifest order: ratio then voxels for each
    compartment, followed by indexed voxels, density total, dominant ratio,
    and WTA maximum.
    """

    path = Path(manifest_path)
    rows, header = _read_rows(path)
    fields = set(header)
    artifact_root = path.parent.resolve(strict=True)

    compartments = [str(row["compartment"]).strip() for row in rows]
    try:
        indices = [int(row["index"]) for row in rows]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid compartment index in {path}") from exc
    if (
        any(not value for value in compartments)
        or len(set(compartments)) != len(compartments)
        or indices != list(range(1, len(rows) + 1))
    ):
        raise ValueError(f"Invalid compartment identities or indices: {path}")
    if expected_compartments is not None and compartments != list(
        expected_compartments
    ):
        raise ValueError(f"Compartment manifest order differs from expected: {path}")

    schema = _one(rows, "manifest_schema_version", path)
    weighting_claim = _one(rows, "connectivity_weighting", path)
    raw_unit_claim = _one(rows, "raw_unit", path)
    if not schema:
        if not allow_legacy:
            raise ValueError(f"Current weighted compartment manifest required: {path}")
        current_only = CURRENT_CT_MANIFEST_FIELDS - _LEGACY_ALLOWED_FIELDS
        claimed = sorted(
            field
            for field in current_only
            if any(str(row.get(field, "")).strip() for row in rows)
        )
        if claimed:
            raise ValueError(
                "Legacy MRtrix compartment manifest cannot claim current fields "
                f"{claimed}: {path}"
            )
        if expected_weighting is not None:
            raise ValueError(
                f"Weighted output requires {CURRENT_CT_MANIFEST_SCHEMA}: {path}"
            )
        return _legacy_identity(rows, raw_unit_claim)

    if schema != CURRENT_CT_MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported compartment manifest schema {schema!r}: {path}")
    if header != CURRENT_CT_MANIFEST_HEADER:
        missing = sorted(CURRENT_CT_MANIFEST_FIELDS - fields)
        extra = sorted(fields - CURRENT_CT_MANIFEST_FIELDS)
        raise ValueError(
            f"Current compartment manifest header is incompatible; "
            f"missing={missing}, extra={extra}, ordered={header == CURRENT_CT_MANIFEST_HEADER}: "
            f"{path}"
        )

    weighting = normalize_connectivity_weighting(weighting_claim, required=True)
    if expected_weighting is not None:
        expected = normalize_connectivity_weighting(expected_weighting, required=True)
        if weighting != expected:
            raise ValueError(
                f"Compartment manifest weighting {weighting!r} differs from "
                f"expected {expected!r}: {path}"
            )
    expected_unit = raw_unit_id("mrtrix", weighting)
    if raw_unit_claim != expected_unit:
        raise ValueError(
            f"Compartment manifest raw_unit differs from {expected_unit!r}: {path}"
        )

    if expected_artifact_identity is None:
        raise ValueError(
            f"Current compartment manifest requires caller artifact identity: {path}"
        )
    expected_identity = {
        field: str(expected_artifact_identity.get(field, ""))
        for field in _ARTIFACT_IDENTITY_FIELDS
    }
    if set(expected_artifact_identity) != set(expected_identity) or any(
        not value for value in expected_identity.values()
    ):
        raise ValueError("Expected CT artifact identity is incomplete or has extra keys")
    manifest_identity = {
        field: _one(rows, field, path) for field in _ARTIFACT_IDENTITY_FIELDS
    }
    if manifest_identity != expected_identity:
        raise ValueError(f"Compartment manifest artifact identity differs: {path}")
    mode = _one(rows, "mode", path)
    mode_suffix = _one(rows, "mode_suffix", path)
    if mode != "competitive" or mode_suffix != f"_competitive_weight-{weighting}":
        raise ValueError(f"Compartment manifest mode identity is incompatible: {path}")

    seal_path = _one(rows, "p3_seal_path", path)
    seal_sha256 = _require_sha256(
        _one(rows, "p3_seal_sha256", path),
        field="p3_seal_sha256",
        path=path,
    )
    if seal_path != p3_maps.P3_BUNDLE_SEAL_FILENAME:
        raise ValueError(
            f"Current compartment manifest has a non-canonical P3 seal path: {path}"
        )
    seal = p3_maps.verify_p3_seal_reference(
        artifact_root,
        seal_path,
        seal_sha256,
        expected_weighting=weighting,
        expected_tractography_type="ct",
        expected_target_ids=tuple(compartments),
        expected_artifact_identity=expected_identity,
    )

    selected = seal.get("selected_inputs") if isinstance(seal, dict) else None
    selected_files = selected.get("files") if isinstance(selected, dict) else None
    if not isinstance(selected_files, list):
        raise ValueError("Referenced P3 seal lacks its selected-input ledger")
    selected_by_role = {
        str(record.get("role")): _ledger_record(
            record, context=f"selected input {record.get('role')!r}"
        )
        for record in selected_files
        if isinstance(record, dict)
    }
    seed_record = selected_by_role.get("seed_mif")
    if seed_record is None:
        raise ValueError("Referenced P3 seal lacks its seed_mif identity")

    postanalysis = seal.get("postanalysis") if isinstance(seal, dict) else None
    post_files = (
        postanalysis.get("file_ledger") if isinstance(postanalysis, dict) else None
    )
    if not isinstance(post_files, list):
        raise ValueError("Referenced P3 seal lacks its postanalysis file ledger")
    post_by_path = {
        str(record.get("path")): _ledger_record(
            record, context=f"postanalysis file {record.get('path')!r}"
        )
        for record in post_files
        if isinstance(record, dict)
    }

    seed_mif_path = _basename_value(
        _one(rows, "seed_mif_path", path), "seed_mif_path"
    )
    seed_mif_sha256 = _require_sha256(
        _one(rows, "seed_mif_sha256", path), field="seed_mif_sha256", path=path
    )
    expected_seed_name = (
        f"seed_{manifest_identity['hemisphere']}_from_mni_in_DWI_"
        f"{manifest_identity['registration_backend']}_corrected.mif"
    )
    if (
        seed_mif_path != expected_seed_name
        or Path(str(seed_record["path"])).name != seed_mif_path
        or seed_record["sha256"] != seed_mif_sha256
    ):
        raise ValueError(f"Compartment manifest seed identity differs from seal: {path}")

    result_paths_by_role: dict[str, Path] = {}
    result_sha256_by_role: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    source_records: list[tuple[str, dict[str, object]]] = []
    raw_paths: list[Path] = []
    derived_paths: list[Path] = []

    claimed_result_names = [
        str(row[f"{kind}_path"]).strip()
        for row in rows
        for kind in ("raw", "ratio", "voxels")
    ]
    claimed_result_names.extend(
        _one(rows, f"{role}_path", path)
        for role in (
            "indexed_voxels",
            "density_total",
            "dominant_ratio",
            "wta_max",
        )
    )
    if len(set(claimed_result_names)) != len(claimed_result_names):
        raise ValueError(f"Current compartment manifest reuses a result map: {path}")

    descriptor = p3_maps.MAP_DESCRIPTORS[weighting]
    hemisphere = manifest_identity["hemisphere"]
    for row, compartment in zip(rows, compartments):
        source_name = _relative_value(
            str(row["source_map_path"]).strip(), "source_map_path"
        )
        expected_source_name = f"{compartment}.{descriptor}.nii.gz"
        source_digest = _require_sha256(
            str(row["source_map_sha256"]).strip(),
            field="source_map_sha256",
            path=path,
        )
        source_record = post_by_path.get(source_name)
        if (
            PurePosixPath(source_name).name != expected_source_name
            or source_record is None
            or source_record["sha256"] != source_digest
        ):
            raise ValueError(
                f"Compartment source map differs from sealed {weighting} channel: "
                f"{compartment!r}"
            )
        source_hashes[compartment] = source_digest
        source_records.append((compartment, source_record))

        for kind in ("raw", "ratio", "voxels"):
            name = str(row[f"{kind}_path"]).strip()
            digest = str(row[f"{kind}_sha256"]).strip()
            expected_name = f"{hemisphere}_{compartment}_{kind}.mif"
            if name != expected_name:
                raise ValueError(
                    f"Current CT {kind} basename differs for {compartment!r}: {name!r}"
                )
            role = f"{kind}:{compartment}"
            artifact = _verified_artifact(
                artifact_root,
                value=name,
                digest=digest,
                field=f"{kind}_path",
                manifest_path=path,
            )
            result_paths_by_role[role] = artifact
            result_sha256_by_role[role] = digest
            if kind == "raw":
                raw_paths.append(artifact)
            else:
                derived_paths.append(artifact)

    shared_specs = (
        ("indexed_voxels", f"{hemisphere}_compartments_indexed_voxels.mif"),
        ("density_total", "density_total.mif"),
        ("dominant_ratio", "dominant_ratio.mif"),
        ("wta_max", "wta_max_final.mif"),
    )
    for role, expected_name in shared_specs:
        name = _one(rows, f"{role}_path", path)
        digest = _one(rows, f"{role}_sha256", path)
        if name != expected_name:
            raise ValueError(f"Current CT {role} basename differs: {name!r}")
        artifact = _verified_artifact(
            artifact_root,
            value=name,
            digest=digest,
            field=f"{role}_path",
            manifest_path=path,
        )
        result_paths_by_role[role] = artifact
        result_sha256_by_role[role] = digest
        derived_paths.append(artifact)

    if len(set(result_paths_by_role.values())) != len(result_paths_by_role):
        raise ValueError(f"Current compartment manifest reuses a result map: {path}")

    if expected_raw_maps is not None:
        expected_paths = []
        for value in expected_raw_maps:
            candidate = Path(value)
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError(f"Expected raw map is not a regular file: {candidate}")
            expected_paths.append(candidate.resolve(strict=True))
        if expected_paths != raw_paths:
            raise ValueError(
                f"Manifest raw maps differ from the declared DAG inputs: {path}"
            )
    if expected_derived_maps is not None:
        expected_paths = []
        for value in expected_derived_maps:
            candidate = Path(value)
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError(
                    f"Expected derived map is not a regular file: {candidate}"
                )
            expected_paths.append(candidate.resolve(strict=True))
        if expected_paths != derived_paths:
            raise ValueError(
                f"Manifest derived maps differ from the declared DAG inputs: {path}"
            )

    copied_seal = _artifact_file(artifact_root, seal_path, "p3_seal_path")
    source_input_records = [
        {
            "role": "seed_mif",
            "path": seed_mif_path,
            "size_bytes": seed_record["size_bytes"],
            "sha256": seed_mif_sha256,
        },
        {
            "role": "p3_seal",
            "path": seal_path,
            "size_bytes": copied_seal.stat().st_size,
            "sha256": seal_sha256,
        },
    ]
    source_input_records.extend(
        {
            "role": f"source_map:{compartment}",
            "path": str(record["path"]),
            "size_bytes": record["size_bytes"],
            "sha256": record["sha256"],
        }
        for compartment, record in source_records
    )
    expected_ledger_sha256 = _canonical_sha256(source_input_records)
    ledger_pre = _require_sha256(
        _one(rows, "source_input_ledger_sha256_pre", path),
        field="source_input_ledger_sha256_pre",
        path=path,
    )
    ledger_post = _require_sha256(
        _one(rows, "source_input_ledger_sha256_post", path),
        field="source_input_ledger_sha256_post",
        path=path,
    )
    if (
        ledger_pre != expected_ledger_sha256
        or ledger_post != expected_ledger_sha256
        or _one(rows, "source_inputs_stable", path) != "true"
    ):
        raise ValueError(f"Current CT source-input stability ledger is invalid: {path}")

    derivation_contract = _one(rows, "derivation_contract_version", path)
    wta_min_ratio = _finite_float(
        _one(rows, "wta_min_ratio", path), field="wta_min_ratio", path=path
    )
    tie_tolerance = _finite_float(
        _one(rows, "tie_tolerance", path), field="tie_tolerance", path=path
    )
    positive_total = _finite_float(
        _one(rows, "positive_total_threshold", path),
        field="positive_total_threshold",
        path=path,
    )
    if (
        derivation_contract != _DERIVATION_CONTRACT
        or not 0 <= wta_min_ratio <= 1
        or tie_tolerance < 0
        or _one(rows, "tie_policy", path) != "unassigned"
        or _one(rows, "tie_comparison", path) != "exclusive"
        or positive_total != 0
        or _one(rows, "positive_total_comparison", path) != "exclusive"
        or _one(rows, "assignment_contract_version", path)
        != _ASSIGNMENT_CONTRACT
    ):
        raise ValueError(f"Current CT derivation contract is incompatible: {path}")

    return CompartmentManifestIdentity(
        rows=tuple(rows),
        schema_version=schema,
        connectivity_weighting=weighting,
        raw_unit=raw_unit_claim,
        p3_seal_path=seal_path,
        p3_seal_sha256=seal_sha256,
        raw_paths=tuple(raw_paths),
        raw_sha256_by_compartment={
            compartment: result_sha256_by_role[f"raw:{compartment}"]
            for compartment in compartments
        },
        derived_paths=tuple(derived_paths),
        result_paths_by_role=result_paths_by_role,
        result_sha256_by_role=result_sha256_by_role,
        source_map_sha256_by_compartment=source_hashes,
        artifact_identity=manifest_identity,
        mode_suffix=mode_suffix,
        seed_mif_sha256=seed_mif_sha256,
        source_input_ledger_sha256=expected_ledger_sha256,
        derivation_contract_version=derivation_contract,
    )
