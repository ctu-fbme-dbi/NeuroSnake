"""Fail-closed provenance for explicitly weighted FSL ProbtrackX outputs.

Legacy ProbtrackX artifacts intentionally remain outside this contract.  A
weighted producer first records the exact ``seeds_to_*`` inventory and its
causal inputs.  The compartment post-processing step then seals every raw and
derived result together with those producer receipts.

All paths stored by these schemas are relative to the subject output root so
that an intact subject directory can be relocated without weakening path
containment checks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .weighting import (
    mode_suffix as build_mode_suffix,
    normalize_connectivity_weighting,
    normalize_tractography_mode,
    probtrackx_path_distribution_flag,
    raw_unit_id,
)


FSL_PROBTRACKX_RECEIPT_SCHEMA = "neurosnake.fsl-probtrackx-receipt.v1"
FSL_RAW_COMPARTMENT_RECEIPT_SCHEMA = "neurosnake.fsl-raw-compartment-receipt.v1"
FSL_COMPARTMENT_BUNDLE_SCHEMA = "neurosnake.fsl-compartment-bundle.v2"
FSL_RAW_COMPARTMENT_DERIVATION_CONTRACT = (
    "neurosnake.fsl-raw-compartment-derived.v1"
)
FSL_RAW_COMPARTMENT_PUBLICATION_CONTRACT = (
    "neurosnake.fsl-raw-atomic-publication.v1"
)
FSL_COMPARTMENT_DERIVATION_CONTRACT = "neurosnake.fsl-compartment-derived.v1"
FSL_ASSIGNMENT_CONTRACT = "neurosnake-categorical-assignment-v1"

_SAFE_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_BASE_IDENTITY_FIELDS = (
    "subject",
    "hemisphere",
    "registration_backend",
    "tractography_type",
    "mode",
    "mode_suffix",
    "connectivity_weighting",
    "raw_unit",
)
_RECEIPT_IDENTITY_FIELDS = _BASE_IDENTITY_FIELDS + ("compartment_scope",)
_VALID_BACKENDS = {"ants", "fsl", "fs"}
_VALID_TRACTOGRAPHY_TYPES = {"st", "ct"}

PROBTRACKX_GPU_EXECUTABLE = "probtrackx2_gpu"
PROBTRACKX_CPU_EXECUTABLE = "probtrackx2"
# The executed binary is provenance: it is recorded verbatim in every receipt
# argv, so only the two approved FSL executables may ever reach a command line.
_VALID_PROBTRACKX_EXECUTABLES = frozenset(
    {PROBTRACKX_GPU_EXECUTABLE, PROBTRACKX_CPU_EXECUTABLE}
)


@dataclass(frozen=True)
class FSLProbtrackxReceiptIdentity:
    """Integrity-verified producer identity and exact output-map selection."""

    identity: dict[str, str]
    configured_compartments: tuple[str, ...]
    receipt_payload_sha256: str
    map_inventory_sha256: str
    map_paths: tuple[Path, ...]
    map_paths_by_compartment: dict[str, tuple[Path, ...]]
    map_sha256_by_basename: dict[str, str]


@dataclass(frozen=True)
class FSLRawCompartmentReceiptIdentity:
    """Integrity-verified raw-map derivation from stable producer source maps."""

    identity: dict[str, str]
    compartment: str
    random_seed: int
    receipt_payload_sha256: str
    source_ledger_sha256: str
    producer_receipt_path: Path
    source_map_paths: tuple[Path, ...]
    raw_path: Path
    raw_sha256: str


@dataclass(frozen=True)
class FSLCompartmentBundleIdentity:
    """Integrity-verified final compartment bundle and scientific artifacts."""

    identity: dict[str, str]
    configured_compartments: tuple[str, ...]
    random_seed: int
    seal_payload_sha256: str
    source_map_ledger_sha256: str
    receipt_paths: tuple[Path, ...]
    raw_derivation_receipt_paths: tuple[Path, ...]
    raw_paths: tuple[Path, ...]
    ratio_paths: tuple[Path, ...]
    voxel_paths: tuple[Path, ...]
    indexed_voxels_path: Path
    manifest_path: Path


def sha256_file(path: str | Path) -> str:
    """Return SHA-256 for one regular, non-symlink file."""

    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(
            f"FSL provenance requires a regular non-symlink file: {candidate}"
        )
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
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


def _pretty_payload_sha256(value: Mapping[str, object], field: str) -> str:
    payload = dict(value)
    payload.pop(field, None)
    return _canonical_sha256(payload)


def _atomic_json_dump(path: str | Path, value: Mapping[str, object]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory_descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return destination


def _atomic_text_dump(path: str | Path, value: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory_descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return destination


def _load_json_object(path: str | Path, *, context: str) -> dict[str, object]:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"{context} is not a regular file: {candidate}")
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {context}: {candidate}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object: {candidate}")
    return value


def _artifact_root(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_dir():
        raise ValueError(f"FSL subject artifact root is not a real directory: {candidate}")
    return candidate.resolve(strict=True)


def infer_fsl_subject_artifact_root(provenance_path: str | Path) -> Path:
    """Infer ``<output_path>/<subject>`` from a result-directory receipt/seal."""

    path = Path(provenance_path).resolve(strict=True)
    result_dir = path.parent
    if result_dir.parent.name != "fsl_tract" or not result_dir.name.endswith(
        "_results"
    ):
        raise ValueError(
            "FSL provenance must live directly in an fsl_tract result directory: "
            f"{path}"
        )
    return _artifact_root(result_dir.parent.parent)


def _safe_relative_path(value: object, *, context: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid artifact-relative {context}: {value!r}")
    relative = Path(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"Invalid artifact-relative {context}: {value!r}")
    return relative


def _contained_regular(path: str | Path, root: Path, *, context: str) -> Path:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"{context} is not a regular non-symlink file: {candidate}")
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{context} escapes the subject artifact root: {candidate}") from exc
    return resolved


def _resolve_record_path(record: Mapping[str, object], root: Path, *, context: str) -> Path:
    relative = _safe_relative_path(record.get("path"), context=f"{context} path")
    return _contained_regular(root / relative, root, context=context)


def _file_record(
    path: str | Path,
    *,
    root: Path,
    role: str | None = None,
) -> dict[str, object]:
    candidate = _contained_regular(path, root, context=role or "provenance file")
    before = candidate.stat()
    digest = sha256_file(candidate)
    after = candidate.stat()
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
        raise ValueError(
            "FSL provenance input changed while it was being hashed: "
            f"{candidate}"
        )
    record: dict[str, object] = {
        "path": candidate.relative_to(root).as_posix(),
        "size_bytes": after.st_size,
        "sha256": digest,
    }
    if role is not None:
        record["role"] = str(role)
    return record


def _validate_file_record(
    record: object,
    *,
    root: Path,
    context: str,
    with_role: bool,
    rehash: bool,
) -> Path:
    expected_keys = {"path", "size_bytes", "sha256"}
    if with_role:
        expected_keys.add("role")
    if not isinstance(record, dict) or set(record) != expected_keys:
        raise ValueError(f"Malformed {context} record")
    size = record.get("size_bytes")
    digest = record.get("sha256")
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or size < 0
        or not isinstance(digest, str)
        or not _SHA256_RE.fullmatch(digest)
    ):
        raise ValueError(f"Malformed {context} size/hash")
    if with_role and (
        not isinstance(record.get("role"), str) or not record.get("role")
    ):
        raise ValueError(f"Malformed {context} role")
    relative = _safe_relative_path(record.get("path"), context=f"{context} path")
    candidate = root / relative
    if not rehash:
        return candidate
    resolved = _contained_regular(candidate, root, context=context)
    if resolved.stat().st_size != size or sha256_file(resolved) != digest:
        raise ValueError(f"FSL provenance hash/size mismatch for {context}: {resolved}")
    return resolved


def _directory_record(
    path: str | Path,
    *,
    root: Path,
    role: str,
    selection: str,
) -> dict[str, object]:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_dir():
        raise ValueError(f"{role} is not a real directory: {candidate}")
    resolved = candidate.resolve(strict=True)
    try:
        relative_root = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{role} escapes the subject artifact root: {candidate}") from exc

    before = resolved.stat()
    selected = sorted(resolved.glob(selection))
    files = []
    for item in selected:
        if item.is_symlink() or not item.is_file():
            raise ValueError(f"{role} contains a non-regular selected entry: {item}")
        record = _file_record(item, root=root)
        record["path"] = item.relative_to(resolved).as_posix()
        files.append(record)
    selected_after = sorted(resolved.glob(selection))
    after = resolved.stat()
    if (
        [item.name for item in selected] != [item.name for item in selected_after]
        or before.st_dev != after.st_dev
        or before.st_ino != after.st_ino
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise ValueError(f"{role} changed while its selected inputs were hashed")
    if not files:
        raise ValueError(f"{role} selection {selection!r} is empty: {resolved}")
    return {
        "role": role,
        "path": relative_root.as_posix(),
        "selection": selection,
        "files": files,
        "ledger_sha256": _canonical_sha256(files),
    }


def _validate_directory_record(
    record: object,
    *,
    root: Path,
    context: str,
    rehash: bool,
) -> None:
    expected = {"role", "path", "selection", "files", "ledger_sha256"}
    if not isinstance(record, dict) or set(record) != expected:
        raise ValueError(f"Malformed {context} directory record")
    role = record.get("role")
    selection = record.get("selection")
    files = record.get("files")
    ledger = record.get("ledger_sha256")
    if (
        not isinstance(role, str)
        or not role
        or not isinstance(selection, str)
        or not selection
        or not isinstance(files, list)
        or not files
        or not isinstance(ledger, str)
        or not _SHA256_RE.fullmatch(ledger)
        or ledger != _canonical_sha256(files)
    ):
        raise ValueError(f"Malformed {context} directory ledger")
    relative = _safe_relative_path(record.get("path"), context=f"{context} path")
    if not rehash:
        return
    current = _directory_record(
        root / relative,
        root=root,
        role=role,
        selection=selection,
    )
    if current != record:
        raise ValueError(f"FSL provenance directory ledger changed for {context}")


def _safe_token(value: object, *, field: str) -> str:
    token = str(value).strip()
    if not _SAFE_TOKEN_RE.fullmatch(token):
        raise ValueError(f"Invalid FSL provenance {field}: {value!r}")
    return token


def _configured_compartments(values: Iterable[str]) -> tuple[str, ...]:
    compartments = tuple(_safe_token(value, field="compartment") for value in values)
    if not compartments or len(set(compartments)) != len(compartments):
        raise ValueError("Configured FSL compartments must be non-empty and unique")
    return compartments


def _base_identity(value: Mapping[str, object]) -> dict[str, str]:
    if set(value) != set(_BASE_IDENTITY_FIELDS):
        raise ValueError(
            "FSL compartment identity requires exactly "
            f"{list(_BASE_IDENTITY_FIELDS)}"
        )
    subject = _safe_token(value["subject"], field="subject")
    hemisphere = _safe_token(value["hemisphere"], field="hemisphere")
    backend = _safe_token(value["registration_backend"], field="registration_backend")
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported FSL registration backend: {backend!r}")
    tractography_type = str(value["tractography_type"]).strip().lower()
    if tractography_type not in _VALID_TRACTOGRAPHY_TYPES:
        raise ValueError(f"Unsupported FSL tractography type: {tractography_type!r}")
    mode = normalize_tractography_mode(value["mode"])
    weighting = normalize_connectivity_weighting(
        value["connectivity_weighting"], required=True
    )
    suffix = str(value["mode_suffix"]).strip().lower()
    expected_suffix = build_mode_suffix(mode, weighting)
    if suffix != expected_suffix:
        raise ValueError(
            f"FSL identity mode_suffix {suffix!r} differs from {expected_suffix!r}"
        )
    unit = str(value["raw_unit"]).strip()
    expected_unit = raw_unit_id("fsl", weighting)
    if unit != expected_unit:
        raise ValueError(f"FSL identity raw_unit differs from {expected_unit!r}")
    return {
        "subject": subject,
        "hemisphere": hemisphere,
        "registration_backend": backend,
        "tractography_type": tractography_type,
        "mode": mode,
        "mode_suffix": suffix,
        "connectivity_weighting": weighting,
        "raw_unit": unit,
    }


def _receipt_identity(
    value: Mapping[str, object], compartments: Sequence[str]
) -> dict[str, str]:
    if set(value) != set(_RECEIPT_IDENTITY_FIELDS):
        raise ValueError(
            "FSL ProbtrackX receipt identity requires exactly "
            f"{list(_RECEIPT_IDENTITY_FIELDS)}"
        )
    base = _base_identity({field: value[field] for field in _BASE_IDENTITY_FIELDS})
    scope = str(value["compartment_scope"]).strip()
    if base["mode"] == "competitive":
        if scope != "all":
            raise ValueError("Competitive FSL receipt requires compartment_scope='all'")
    elif scope not in compartments:
        raise ValueError(
            "Independent FSL receipt scope is not a configured compartment: "
            f"{scope!r}"
        )
    base["compartment_scope"] = scope
    return base


def build_fsl_identity(
    *,
    subject: str,
    hemisphere: str,
    registration_backend: str,
    tractography_type: str,
    mode: str,
    mode_suffix: str,
    connectivity_weighting: str,
    raw_unit: str,
    compartment_scope: str | None = None,
) -> dict[str, str]:
    """Build and validate a bundle or receipt identity dictionary."""

    value: dict[str, str] = {
        "subject": subject,
        "hemisphere": hemisphere,
        "registration_backend": registration_backend,
        "tractography_type": tractography_type,
        "mode": mode,
        "mode_suffix": mode_suffix,
        "connectivity_weighting": connectivity_weighting,
        "raw_unit": raw_unit,
    }
    if compartment_scope is None:
        return _base_identity(value)
    value["compartment_scope"] = compartment_scope
    # Scope membership is checked by the receipt writer/verifier.
    return value


def _read_strict_lines(path: str | Path, *, context: str) -> list[str]:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"{context} is not a regular file: {candidate}")
    lines = [line.strip() for line in candidate.read_text(encoding="utf-8").splitlines()]
    if not lines or any(not line for line in lines):
        raise ValueError(f"{context} is empty or contains blank rows: {candidate}")
    if len(set(lines)) != len(lines):
        raise ValueError(f"{context} contains duplicate rows: {candidate}")
    return lines


def _resolve_listed_file(raw: str, *, list_path: Path, context: str) -> Path:
    listed = Path(raw)
    if listed.is_absolute():
        candidates = [listed]
    else:
        candidates = [Path.cwd() / listed, list_path.parent / listed]
    existing: dict[Path, Path] = {}
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        existing[resolved] = candidate
    if len(existing) != 1:
        raise ValueError(
            f"{context} does not resolve to exactly one existing path: {raw!r}"
        )
    resolved, lexical = next(iter(existing.items()))
    if lexical.is_symlink() or not resolved.is_file():
        raise ValueError(f"{context} is not a regular non-symlink file: {raw!r}")
    return resolved


def resolve_target_mask_inventory(target_list_path: str | Path) -> tuple[Path, ...]:
    """Resolve an exact, regular, basename-unique ProbtrackX target list."""

    target_list = Path(target_list_path)
    lines = _read_strict_lines(target_list, context="ProbtrackX target list")
    targets = tuple(
        _resolve_listed_file(
            line,
            list_path=target_list,
            context="ProbtrackX target mask",
        )
        for line in lines
    )
    basenames = [path.name for path in targets]
    if any(not name.endswith(".nii.gz") for name in basenames):
        raise ValueError("ProbtrackX targets must use .nii.gz basenames")
    if len(set(targets)) != len(targets) or len(set(basenames)) != len(basenames):
        raise ValueError("ProbtrackX target masks and basenames must be unique")
    return targets


def resolve_probtrackx_map_inventory(
    output_seeds_path: str | Path,
    target_list_path: str | Path,
    run_dir: str | Path,
    *,
    expected_map_paths: Iterable[str | Path] | None = None,
) -> tuple[Path, ...]:
    """Return exact ``seeds_to`` maps in target-list order.

    Listed maps must be top-level regular files in ``run_dir`` and their
    basenames must exactly equal the names implied by the target list.
    """

    output_seeds = Path(output_seeds_path)
    target_paths = resolve_target_mask_inventory(target_list_path)
    run_path = Path(run_dir)
    if run_path.is_symlink() or not run_path.is_dir():
        raise ValueError(f"ProbtrackX run directory is not a real directory: {run_path}")
    run_root = run_path.resolve(strict=True)
    lines = _read_strict_lines(output_seeds, context="ProbtrackX output_seeds inventory")
    listed_paths = []
    for line in lines:
        path = _resolve_listed_file(
            line,
            list_path=output_seeds,
            context="ProbtrackX seeds_to map",
        )
        if path.parent != run_root:
            raise ValueError(
                f"ProbtrackX seeds_to map is nested or escapes its run directory: {path}"
            )
        listed_paths.append(path)
    listed_basenames = [path.name for path in listed_paths]
    if len(set(listed_paths)) != len(listed_paths) or len(
        set(listed_basenames)
    ) != len(listed_basenames):
        raise ValueError("ProbtrackX output_seeds inventory is not path/basename unique")

    expected_basenames = [f"seeds_to_{path.name}" for path in target_paths]
    if set(listed_basenames) != set(expected_basenames) or len(
        listed_basenames
    ) != len(expected_basenames):
        missing = sorted(set(expected_basenames) - set(listed_basenames))
        extra = sorted(set(listed_basenames) - set(expected_basenames))
        raise ValueError(
            "ProbtrackX seeds_to inventory differs from exact target names; "
            f"missing={missing}, extra={extra}"
        )
    discovered_paths = tuple(
        sorted(
            path.resolve(strict=True)
            for path in run_root.iterdir()
            if path.is_file() and path.name.startswith("seeds_to_")
        )
    )
    if set(discovered_paths) != set(listed_paths):
        unlisted = sorted(
            str(path) for path in set(discovered_paths) - set(listed_paths)
        )
        missing = sorted(
            str(path) for path in set(listed_paths) - set(discovered_paths)
        )
        raise ValueError(
            "ProbtrackX run-directory inventory differs from output_seeds; "
            f"unlisted={unlisted}, missing={missing}"
        )
    by_basename = dict(zip(listed_basenames, listed_paths, strict=True))
    ordered = tuple(by_basename[name] for name in expected_basenames)

    if expected_map_paths is not None:
        expected = tuple(Path(path).resolve(strict=True) for path in expected_map_paths)
        if expected != ordered:
            raise ValueError("Declared ProbtrackX map inputs differ from exact inventory")
    return ordered


def _st_target_compartments(
    target_map_path: str | Path,
    *,
    target_paths: Sequence[Path],
    compartments: Sequence[str],
) -> tuple[str, ...]:
    mapping = Path(target_map_path)
    if mapping.is_symlink() or not mapping.is_file():
        raise ValueError(f"ST target map is not a regular file: {mapping}")
    with mapping.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        rows = list(reader)
    if not rows or rows[0] != ["seed_basename", "compartment", "target_path"]:
        raise ValueError("ST target map header differs from the frozen schema")
    data = rows[1:]
    if any(len(row) != 3 or any(not value.strip() for value in row) for row in data):
        raise ValueError("ST target map contains malformed or blank rows")
    if len(data) != len(target_paths):
        raise ValueError("ST target map row count differs from the target inventory")

    assignments = []
    for target, row in zip(target_paths, data, strict=True):
        seed_basename, compartment, target_value = (value.strip() for value in row)
        if seed_basename != f"seeds_to_{target.name}":
            raise ValueError("ST target map seed basename/order differs from target list")
        if compartment not in compartments:
            raise ValueError(f"ST target map uses unknown compartment {compartment!r}")
        mapped_target = _resolve_listed_file(
            target_value,
            list_path=mapping,
            context="ST mapped target mask",
        )
        if mapped_target != target:
            raise ValueError("ST target map target path/order differs from target list")
        assignments.append(compartment)
    if len({row[0] for row in data}) != len(data):
        raise ValueError("ST target map contains duplicate seed basenames")
    return tuple(assignments)


def _target_compartment_assignments(
    *,
    identity: Mapping[str, str],
    target_paths: Sequence[Path],
    compartments: Sequence[str],
    target_map_path: str | Path | None,
) -> tuple[str, ...]:
    mode = identity["mode"]
    tractography_type = identity["tractography_type"]
    scope = identity["compartment_scope"]
    if tractography_type == "st":
        if mode == "competitive":
            if target_map_path is None:
                raise ValueError("Competitive ST receipt requires a target map")
            return _st_target_compartments(
                target_map_path,
                target_paths=target_paths,
                compartments=compartments,
            )
        if target_map_path is not None:
            raise ValueError("Independent ST receipt must not claim a target map")
        return tuple(scope for _ in target_paths)

    if target_map_path is not None:
        raise ValueError("CT receipt must not claim an ST target map")
    selected_compartments = compartments if mode == "competitive" else (scope,)
    expected = [
        (
            f"{identity['hemisphere']}_{compartment}_"
            f"{identity['registration_backend']}_composite_target.nii.gz"
        )
        for compartment in selected_compartments
    ]
    observed = [path.name for path in target_paths]
    if observed != expected:
        raise ValueError(
            "CT target list differs from exact configured compartment names/order; "
            f"expected={expected}, observed={observed}"
        )
    return tuple(selected_compartments)


def _random_seed(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError("ProbtrackX random seed must be an integer")
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("ProbtrackX random seed must be an integer") from exc
    return seed


def _command_relative_file(
    path: str | Path,
    *,
    root: Path,
    context: str,
) -> str:
    return _contained_regular(path, root, context=context).relative_to(root).as_posix()


def _command_relative_directory(
    path: str | Path,
    *,
    root: Path,
    context: str,
) -> str:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_dir():
        raise ValueError(f"{context} is not a real directory: {candidate}")
    resolved = candidate.resolve(strict=True)
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"{context} escapes the subject artifact root") from exc


def normalize_probtrackx_executable(value: str | None) -> str:
    """Resolve and validate the probtrackx binary recorded in a receipt argv."""

    if value is None:
        return PROBTRACKX_GPU_EXECUTABLE
    candidate = str(value).strip()
    if candidate not in _VALID_PROBTRACKX_EXECUTABLES:
        approved = ", ".join(sorted(_VALID_PROBTRACKX_EXECUTABLES))
        raise ValueError(
            f"Unsupported probtrackx executable {value!r}; expected one of: {approved}"
        )
    return candidate


def _canonical_probtrackx_argv(
    *,
    random_seed: int,
    weighting: str,
    run_relative: str,
    target_list_relative: str,
    seed_relative: str,
    avoid_relative: str,
    brain_mask_relative: str,
    bedpostx_relative: str,
    executable: str | None = None,
) -> tuple[str, ...]:
    seed = _random_seed(random_seed)
    normalized_weighting = normalize_connectivity_weighting(weighting, required=True)
    argv = [
        normalize_probtrackx_executable(executable),
        f"--rseed={seed}",
        f"--samples={bedpostx_relative}/merged",
        f"--mask={brain_mask_relative}",
        f"--seed={seed_relative}",
        f"--avoid={avoid_relative}",
        f"--targetmasks={target_list_relative}",
        f"--dir={run_relative}",
        "--loopcheck",
        "--cthr=0.2",
        "--onewaycondition",
        "--nsamples=5000",
        "--sampvox=0.0",
        "--nsteps=2000",
        "--steplength=0.5",
        "--forcedir",
        "--opd",
        "--os2t",
    ]
    weighting_flag = probtrackx_path_distribution_flag(normalized_weighting)
    if weighting_flag:
        argv.append(weighting_flag)
    return tuple(argv)


def build_fsl_probtrackx_argv(
    *,
    artifact_root: str | Path,
    random_seed: int,
    weighting: str,
    run_dir: str | Path,
    target_list_path: str | Path,
    seed_path: str | Path,
    avoid_path: str | Path,
    brain_mask_path: str | Path,
    bedpostx_path: str | Path,
    executable: str | None = None,
) -> tuple[str, ...]:
    """Build the one canonical argv executed and recorded for a weighted run.

    Paths are relative to the subject artifact root.  Weighted producer rules
    execute this argv with that directory as their working directory, keeping
    the exact evidence portable with an intact subject tree.

    ``executable`` selects the GPU or CPU probtrackx binary and defaults to the
    GPU one, so an unchanged caller reproduces the frozen legacy command.
    """

    root = _artifact_root(artifact_root)
    run_relative = _command_relative_directory(
        run_dir, root=root, context="ProbtrackX run directory"
    )
    bedpostx_relative = _command_relative_directory(
        bedpostx_path, root=root, context="ProbtrackX bedpostx directory"
    )
    return _canonical_probtrackx_argv(
        random_seed=random_seed,
        weighting=weighting,
        executable=executable,
        run_relative=run_relative,
        target_list_relative=_command_relative_file(
            target_list_path, root=root, context="target list"
        ),
        seed_relative=_command_relative_file(
            seed_path, root=root, context="seed mask"
        ),
        avoid_relative=_command_relative_file(
            avoid_path, root=root, context="avoid mask"
        ),
        brain_mask_relative=_command_relative_file(
            brain_mask_path, root=root, context="brain mask"
        ),
        bedpostx_relative=bedpostx_relative,
    )


def capture_fsl_probtrackx_input_state(
    *,
    artifact_root: str | Path,
    target_list_path: str | Path,
    seed_path: str | Path,
    avoid_path: str | Path,
    brain_mask_path: str | Path,
    bedpostx_path: str | Path,
    target_map_path: str | Path | None = None,
) -> dict[str, object]:
    """Hash every causal producer input into one stable point-in-time ledger."""

    root = _artifact_root(artifact_root)
    target_paths = resolve_target_mask_inventory(target_list_path)
    files = [
        _file_record(target_list_path, root=root, role="target_list"),
        _file_record(seed_path, root=root, role="seed_mask"),
        _file_record(avoid_path, root=root, role="avoid_mask"),
        _file_record(brain_mask_path, root=root, role="brain_mask"),
    ]
    if target_map_path is not None:
        files.append(_file_record(target_map_path, root=root, role="st_target_map"))
    files.extend(
        _file_record(target, root=root, role=f"target_mask:{target.name}")
        for target in target_paths
    )
    directories = [
        _directory_record(
            bedpostx_path,
            root=root,
            role="bedpostx_model",
            selection="merged*",
        )
    ]
    state: dict[str, object] = {"files": files, "directories": directories}
    state["ledger_sha256"] = _canonical_sha256(state)
    return state


def write_fsl_probtrackx_output_inventory(
    output_path: str | Path,
    *,
    run_dir: str | Path,
    target_list_path: str | Path,
) -> tuple[Path, ...]:
    """Publish the exact top-level ``seeds_to`` inventory in target order."""

    run_path = Path(run_dir)
    if run_path.is_symlink() or not run_path.is_dir():
        raise ValueError(f"ProbtrackX run directory is not a real directory: {run_path}")
    run_root = run_path.resolve(strict=True)
    target_paths = resolve_target_mask_inventory(target_list_path)
    expected_names = [f"seeds_to_{target.name}" for target in target_paths]
    observed: dict[str, Path] = {}
    for path in sorted(run_root.glob("seeds_to_*.nii.gz")):
        if path.is_symlink() or not path.is_file() or path.parent != run_root:
            raise ValueError(f"Invalid ProbtrackX output-map entry: {path}")
        if path.name in observed:
            raise ValueError(f"Duplicate ProbtrackX output-map basename: {path.name}")
        observed[path.name] = path
    if set(observed) != set(expected_names) or len(observed) != len(expected_names):
        missing = sorted(set(expected_names) - set(observed))
        extra = sorted(set(observed) - set(expected_names))
        raise ValueError(
            "ProbtrackX produced map inventory differs from exact targets; "
            f"missing={missing}, extra={extra}"
        )
    ordered = tuple(observed[name] for name in expected_names)
    destination = Path(output_path)
    if destination.parent.resolve(strict=True) != run_root:
        raise ValueError("ProbtrackX output inventory must live in its run directory")
    _atomic_text_dump(destination, "".join(f"{path.name}\n" for path in ordered))
    return ordered


def _probtrackx_command_contract(
    *,
    random_seed: int,
    weighting: str,
    configured_compartments: Sequence[str],
    probtrackx_argv: Sequence[str],
) -> dict[str, object]:
    seed = _random_seed(random_seed)
    argv = [str(value) for value in probtrackx_argv]
    if not argv or any(not value for value in argv):
        raise ValueError("ProbtrackX argv must be a non-empty token sequence")
    flag = probtrackx_path_distribution_flag(weighting)
    return {
        "program": "probtrackx2_gpu",
        "argv": argv,
        "working_directory": "subject_artifact_root",
        "random_seed": seed,
        "samples_prefix": "bedpostx_model/merged",
        "loopcheck": True,
        "curvature_threshold": 0.2,
        "onewaycondition": True,
        "nsamples": 5000,
        "sampvox": 0.0,
        "nsteps": 2000,
        "steplength_mm": 0.5,
        "forcedir": True,
        "opd": True,
        "os2t": True,
        "path_distribution_flag": flag,
        "path_distribution_flag_present": "--pd" in argv,
        "configured_compartments": list(configured_compartments),
    }


def write_fsl_probtrackx_receipt(
    output_path: str | Path,
    *,
    artifact_root: str | Path,
    identity: Mapping[str, object],
    configured_compartments: Iterable[str],
    random_seed: int,
    run_dir: str | Path,
    output_seeds_path: str | Path,
    target_list_path: str | Path,
    map_paths: Iterable[str | Path],
    seed_path: str | Path,
    avoid_path: str | Path,
    brain_mask_path: str | Path,
    bedpostx_path: str | Path,
    source_state_pre: Mapping[str, object],
    probtrackx_argv: Sequence[str],
    target_map_path: str | Path | None = None,
) -> Path:
    """Verify one producer transaction and atomically publish its receipt last."""

    root = _artifact_root(artifact_root)
    compartments = _configured_compartments(configured_compartments)
    normalized_identity = _receipt_identity(identity, compartments)
    pre_state = _validate_probtrackx_input_state(
        source_state_pre,
        root=root,
        context="pre-execution ProbtrackX input state",
        rehash=False,
    )
    executed_argv = tuple(str(value) for value in probtrackx_argv)
    if not executed_argv:
        raise ValueError("Executed ProbtrackX argv is empty")
    # The compute backend is configurable, so argv[0] is legitimately either
    # probtrackx2_gpu or probtrackx2. Take it from what actually ran, but push
    # it through the allowlist first: everything after argv[0] must still match
    # the canonical command exactly, and an unapproved binary is rejected here
    # rather than silently certified.
    executed_executable = normalize_probtrackx_executable(executed_argv[0])
    expected_argv = build_fsl_probtrackx_argv(
        artifact_root=root,
        random_seed=random_seed,
        weighting=normalized_identity["connectivity_weighting"],
        executable=executed_executable,
        run_dir=run_dir,
        target_list_path=target_list_path,
        seed_path=seed_path,
        avoid_path=avoid_path,
        brain_mask_path=brain_mask_path,
        bedpostx_path=bedpostx_path,
    )
    if executed_argv != expected_argv:
        raise ValueError(
            "Executed ProbtrackX argv differs from the canonical weighted command"
        )
    target_paths = resolve_target_mask_inventory(target_list_path)
    declared_maps = tuple(Path(path).resolve(strict=True) for path in map_paths)
    resolved_maps = resolve_probtrackx_map_inventory(
        output_seeds_path,
        target_list_path,
        run_dir,
        expected_map_paths=declared_maps,
    )
    assignments = _target_compartment_assignments(
        identity=normalized_identity,
        target_paths=target_paths,
        compartments=compartments,
        target_map_path=target_map_path,
    )

    target_inventory = []
    output_maps = []
    for ordinal, (target, output_map, compartment) in enumerate(
        zip(target_paths, resolved_maps, assignments, strict=True), start=1
    ):
        target_record = _file_record(target, root=root)
        target_inventory.append(
            {
                "ordinal": ordinal,
                "compartment": compartment,
                "target_path": target_record["path"],
                "target_sha256": target_record["sha256"],
                "expected_map_basename": output_map.name,
            }
        )
        map_record = _file_record(output_map, root=root)
        output_maps.append(
            {
                "ordinal": ordinal,
                "compartment": compartment,
                "basename": output_map.name,
                "path": map_record["path"],
                "size_bytes": map_record["size_bytes"],
                "sha256": map_record["sha256"],
                "target_sha256": target_record["sha256"],
            }
        )

    probtrackx_outputs = {
        "output_seeds": _file_record(output_seeds_path, root=root),
        "maps": output_maps,
        "map_inventory_sha256": _canonical_sha256(output_maps),
    }
    post_state = capture_fsl_probtrackx_input_state(
        artifact_root=root,
        target_list_path=target_list_path,
        seed_path=seed_path,
        avoid_path=avoid_path,
        brain_mask_path=brain_mask_path,
        bedpostx_path=bedpostx_path,
        target_map_path=target_map_path,
    )
    if pre_state != post_state:
        raise ValueError("ProbtrackX causal inputs changed across producer execution")
    causal_inputs = {"pre": pre_state, "post": post_state}
    causal_inputs["equality_sha256"] = _canonical_sha256(causal_inputs)
    receipt: dict[str, object] = {
        "schema_version": FSL_PROBTRACKX_RECEIPT_SCHEMA,
        "identity": normalized_identity,
        "command_contract": _probtrackx_command_contract(
            random_seed=random_seed,
            weighting=normalized_identity["connectivity_weighting"],
            configured_compartments=compartments,
            probtrackx_argv=executed_argv,
        ),
        "causal_inputs": causal_inputs,
        "target_inventory": target_inventory,
        "probtrackx_outputs": probtrackx_outputs,
    }
    receipt["receipt_payload_sha256"] = _pretty_payload_sha256(
        receipt, "receipt_payload_sha256"
    )
    return _atomic_json_dump(output_path, receipt)


def _require_exact_keys(value: object, keys: set[str], *, context: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        missing = sorted(keys - set(value) if isinstance(value, dict) else keys)
        extra = sorted(set(value) - keys if isinstance(value, dict) else set())
        raise ValueError(
            f"{context} field set is incompatible; missing={missing}, extra={extra}"
        )
    return value


def _require_sha256(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"Invalid SHA-256 for {context}")
    return value


def _validate_probtrackx_input_state(
    value: object,
    *,
    root: Path,
    context: str,
    rehash: bool,
) -> dict[str, object]:
    state = _require_exact_keys(
        value,
        {"files", "directories", "ledger_sha256"},
        context=context,
    )
    files = state["files"]
    directories = state["directories"]
    if not isinstance(files, list) or not files or not isinstance(directories, list):
        raise ValueError(f"{context} is malformed")
    expected_ledger = _canonical_sha256(
        {"files": files, "directories": directories}
    )
    if _require_sha256(
        state["ledger_sha256"], context=f"{context} ledger"
    ) != expected_ledger:
        raise ValueError(f"{context} ledger hash mismatch")
    roles: set[str] = set()
    for index, record in enumerate(files, start=1):
        _validate_file_record(
            record,
            root=root,
            context=f"{context} file {index}",
            with_role=True,
            rehash=rehash,
        )
        role = str(record["role"])
        if role in roles:
            raise ValueError(f"{context} has duplicate role {role!r}")
        roles.add(role)
    if len(directories) != 1:
        raise ValueError(f"{context} requires exactly one directory ledger")
    _validate_directory_record(
        directories[0],
        root=root,
        context=f"{context} bedpostx model",
        rehash=rehash,
    )
    if directories[0].get("role") != "bedpostx_model":
        raise ValueError(f"{context} directory role must be bedpostx_model")
    return json.loads(json.dumps(state, sort_keys=True))


def _coerce_expected_paths(
    values: Iterable[str | Path] | None,
) -> tuple[Path, ...] | None:
    if values is None:
        return None
    return tuple(Path(value).resolve(strict=True) for value in values)


def verify_fsl_probtrackx_receipt(
    receipt_path: str | Path,
    *,
    expected_identity: Mapping[str, object],
    expected_compartments: Iterable[str],
    expected_random_seed: int,
    artifact_root: str | Path | None = None,
    expected_map_paths: Iterable[str | Path] | None = None,
    rehash_sources: bool = True,
) -> FSLProbtrackxReceiptIdentity:
    """Verify integrity of a weighted receipt and its exact map inventory.

    ``expected_identity`` is mandatory and must include every receipt identity
    field, including ``compartment_scope``.  Set ``rehash_sources=False`` only
    for archival inspection where the subject's causal inputs are deliberately
    unavailable; scientific consumers should keep the fail-closed default.
    """

    receipt_file = Path(receipt_path)
    root = (
        infer_fsl_subject_artifact_root(receipt_file)
        if artifact_root is None
        else _artifact_root(artifact_root)
    )
    receipt = _load_json_object(receipt_file, context="FSL ProbtrackX receipt")
    _require_exact_keys(
        receipt,
        {
            "schema_version",
            "identity",
            "command_contract",
            "causal_inputs",
            "target_inventory",
            "probtrackx_outputs",
            "receipt_payload_sha256",
        },
        context="FSL ProbtrackX receipt",
    )
    if receipt["schema_version"] != FSL_PROBTRACKX_RECEIPT_SCHEMA:
        raise ValueError("FSL ProbtrackX receipt schema is incompatible")
    claimed_payload = _require_sha256(
        receipt["receipt_payload_sha256"], context="receipt payload"
    )
    if claimed_payload != _pretty_payload_sha256(
        receipt, "receipt_payload_sha256"
    ):
        raise ValueError("FSL ProbtrackX receipt payload hash mismatch")

    compartments = _configured_compartments(expected_compartments)
    actual_identity = _receipt_identity(receipt["identity"], compartments)
    caller_identity = _receipt_identity(expected_identity, compartments)
    if actual_identity != caller_identity:
        raise ValueError(
            "FSL ProbtrackX receipt identity differs from caller expectation"
        )

    command = _require_exact_keys(
        receipt["command_contract"],
        {
            "program",
            "argv",
            "working_directory",
            "random_seed",
            "samples_prefix",
            "loopcheck",
            "curvature_threshold",
            "onewaycondition",
            "nsamples",
            "sampvox",
            "nsteps",
            "steplength_mm",
            "forcedir",
            "opd",
            "os2t",
            "path_distribution_flag",
            "path_distribution_flag_present",
            "configured_compartments",
        },
        context="FSL ProbtrackX command contract",
    )
    claimed_argv = command["argv"]
    if not isinstance(claimed_argv, list) or any(
        not isinstance(value, str) or not value for value in claimed_argv
    ):
        raise ValueError("FSL ProbtrackX command argv is malformed")
    expected_command = _probtrackx_command_contract(
        random_seed=_random_seed(expected_random_seed),
        weighting=actual_identity["connectivity_weighting"],
        configured_compartments=compartments,
        probtrackx_argv=claimed_argv,
    )
    if command != expected_command:
        raise ValueError("FSL ProbtrackX command/config contract changed")
    expected_pd = bool(
        probtrackx_path_distribution_flag(actual_identity["connectivity_weighting"])
    )
    if ("--pd" in claimed_argv) != expected_pd:
        raise ValueError("FSL ProbtrackX --pd argv presence differs from weighting")

    causal = _require_exact_keys(
        receipt["causal_inputs"],
        {"pre", "post", "equality_sha256"},
        context="FSL ProbtrackX causal-input boundary",
    )
    equality_value = {"pre": causal["pre"], "post": causal["post"]}
    if _require_sha256(
        causal["equality_sha256"], context="causal-input boundary"
    ) != _canonical_sha256(equality_value):
        raise ValueError("FSL ProbtrackX causal-input boundary hash mismatch")
    pre_state = _validate_probtrackx_input_state(
        causal["pre"],
        root=root,
        context="pre-execution ProbtrackX input state",
        rehash=rehash_sources,
    )
    post_state = _validate_probtrackx_input_state(
        causal["post"],
        root=root,
        context="post-execution ProbtrackX input state",
        rehash=rehash_sources,
    )
    if pre_state != post_state:
        raise ValueError("ProbtrackX causal inputs differ across producer execution")
    files = post_state["files"]
    directories = post_state["directories"]

    files_by_role: dict[str, dict] = {}
    for record in files:
        role = str(record["role"])
        files_by_role[role] = record

    targets = receipt["target_inventory"]
    if not isinstance(targets, list) or not targets:
        raise ValueError("FSL receipt target inventory is empty")
    target_fields = {
        "ordinal",
        "compartment",
        "target_path",
        "target_sha256",
        "expected_map_basename",
    }
    target_paths: list[Path] = []
    target_compartments: list[str] = []
    target_hashes: list[str] = []
    expected_map_basenames: list[str] = []
    for ordinal, record in enumerate(targets, start=1):
        _require_exact_keys(record, target_fields, context="FSL target record")
        if record["ordinal"] != ordinal:
            raise ValueError("FSL target inventory ordinals are not contiguous")
        compartment = str(record["compartment"])
        if compartment not in compartments:
            raise ValueError("FSL target inventory uses an unknown compartment")
        relative = _safe_relative_path(
            record["target_path"], context="target inventory path"
        )
        digest = _require_sha256(
            record["target_sha256"], context="target inventory"
        )
        basename = str(record["expected_map_basename"])
        if basename != f"seeds_to_{relative.name}" or not basename.endswith(
            ".nii.gz"
        ):
            raise ValueError("FSL target inventory has an invalid exact map basename")
        path = root / relative
        if rehash_sources:
            resolved = _contained_regular(path, root, context="target inventory mask")
            if sha256_file(resolved) != digest:
                raise ValueError("FSL target inventory mask hash mismatch")
            path = resolved
        target_paths.append(path)
        target_compartments.append(compartment)
        target_hashes.append(digest)
        expected_map_basenames.append(basename)
    if len(set(target_paths)) != len(target_paths) or len(
        set(expected_map_basenames)
    ) != len(expected_map_basenames):
        raise ValueError("FSL target inventory paths/basenames are not unique")

    outputs = _require_exact_keys(
        receipt["probtrackx_outputs"],
        {"output_seeds", "maps", "map_inventory_sha256"},
        context="FSL ProbtrackX output ledger",
    )
    output_seeds_record = outputs["output_seeds"]
    output_seeds = _validate_file_record(
        output_seeds_record,
        root=root,
        context="ProbtrackX output_seeds",
        with_role=False,
        rehash=rehash_sources,
    )
    maps = outputs["maps"]
    if not isinstance(maps, list) or len(maps) != len(targets):
        raise ValueError("FSL ProbtrackX map inventory length differs from targets")
    if _require_sha256(
        outputs["map_inventory_sha256"], context="ProbtrackX map inventory"
    ) != _canonical_sha256(maps):
        raise ValueError("FSL ProbtrackX map inventory hash mismatch")

    map_fields = {
        "ordinal",
        "compartment",
        "basename",
        "path",
        "size_bytes",
        "sha256",
        "target_sha256",
    }
    map_paths: list[Path] = []
    map_hashes: dict[str, str] = {}
    by_compartment: dict[str, list[Path]] = {name: [] for name in compartments}
    for ordinal, (record, target_hash, target_compartment, expected_basename) in enumerate(
        zip(
            maps,
            target_hashes,
            target_compartments,
            expected_map_basenames,
            strict=True,
        ),
        start=1,
    ):
        _require_exact_keys(record, map_fields, context="FSL ProbtrackX map record")
        if (
            record["ordinal"] != ordinal
            or record["compartment"] != target_compartment
            or record["basename"] != expected_basename
            or record["target_sha256"] != target_hash
        ):
            raise ValueError("FSL ProbtrackX map/target identity linkage changed")
        path = _validate_file_record(
            {
                "path": record["path"],
                "size_bytes": record["size_bytes"],
                "sha256": record["sha256"],
            },
            root=root,
            context=f"ProbtrackX map {expected_basename}",
            with_role=False,
            rehash=rehash_sources,
        )
        if Path(str(record["path"])).name != expected_basename:
            raise ValueError("FSL ProbtrackX map path/basename identity changed")
        map_paths.append(path)
        by_compartment[target_compartment].append(path)
        map_hashes[expected_basename] = _require_sha256(
            record["sha256"], context=f"ProbtrackX map {expected_basename}"
        )
    if len(set(map_paths)) != len(map_paths):
        raise ValueError("FSL ProbtrackX map paths are not unique")

    expected_roles = {"target_list", "seed_mask", "avoid_mask", "brain_mask"}
    if actual_identity["tractography_type"] == "st" and actual_identity[
        "mode"
    ] == "competitive":
        expected_roles.add("st_target_map")
    expected_roles.update(f"target_mask:{path.name}" for path in target_paths)
    if set(files_by_role) != expected_roles:
        raise ValueError(
            "FSL causal-input roles differ from exact producer contract; "
            f"expected={sorted(expected_roles)}, observed={sorted(files_by_role)}"
        )
    for path, digest in zip(target_paths, target_hashes, strict=True):
        role_record = files_by_role[f"target_mask:{path.name}"]
        if (
            role_record["path"] != path.relative_to(root).as_posix()
            or role_record["sha256"] != digest
        ):
            raise ValueError(
                "FSL target inventory differs from causal-input target ledger"
            )

    run_relatives = {
        Path(str(record["path"])).parent.as_posix() for record in maps
    }
    if len(run_relatives) != 1:
        raise ValueError("FSL receipt maps do not share one canonical run directory")
    claimed_tuple = tuple(str(value) for value in claimed_argv)
    if not claimed_tuple:
        raise ValueError("FSL receipt records an empty ProbtrackX argv")
    # As in the writer: the recorded binary may be either approved backend,
    # but it must be one of them and the rest of the command must be canonical.
    expected_argv = _canonical_probtrackx_argv(
        random_seed=_random_seed(expected_random_seed),
        weighting=actual_identity["connectivity_weighting"],
        executable=normalize_probtrackx_executable(claimed_tuple[0]),
        run_relative=next(iter(run_relatives)),
        target_list_relative=str(files_by_role["target_list"]["path"]),
        seed_relative=str(files_by_role["seed_mask"]["path"]),
        avoid_relative=str(files_by_role["avoid_mask"]["path"]),
        brain_mask_relative=str(files_by_role["brain_mask"]["path"]),
        bedpostx_relative=str(directories[0]["path"]),
    )
    if claimed_tuple != expected_argv:
        raise ValueError("FSL ProbtrackX argv differs from canonical exact argv")

    if rehash_sources:
        target_list = _resolve_record_path(
            files_by_role["target_list"], root, context="target list"
        )
        resolved_targets = resolve_target_mask_inventory(target_list)
        if tuple(target_paths) != resolved_targets:
            raise ValueError("FSL receipt target inventory differs from target-list content")
        target_map = None
        if "st_target_map" in files_by_role:
            target_map = _resolve_record_path(
                files_by_role["st_target_map"], root, context="ST target map"
            )
        assignments = _target_compartment_assignments(
            identity=actual_identity,
            target_paths=resolved_targets,
            compartments=compartments,
            target_map_path=target_map,
        )
        if tuple(target_compartments) != assignments:
            raise ValueError("FSL receipt target-compartment assignments changed")
        if not map_paths:
            raise ValueError("FSL receipt has no ProbtrackX maps")
        if len({path.parent for path in map_paths}) != 1:
            raise ValueError("FSL receipt maps do not share one run directory")
        resolved_inventory = resolve_probtrackx_map_inventory(
            output_seeds,
            target_list,
            map_paths[0].parent,
            expected_map_paths=map_paths,
        )
        if tuple(map_paths) != resolved_inventory:
            raise ValueError("FSL receipt map inventory changed")

    expected_paths = _coerce_expected_paths(expected_map_paths)
    if expected_paths is not None:
        current = tuple(
            path.resolve(strict=True) if rehash_sources else path for path in map_paths
        )
        if current != expected_paths:
            raise ValueError("FSL receipt maps differ from caller-declared inputs")

    return FSLProbtrackxReceiptIdentity(
        identity=actual_identity,
        configured_compartments=compartments,
        receipt_payload_sha256=claimed_payload,
        map_inventory_sha256=str(outputs["map_inventory_sha256"]),
        map_paths=tuple(map_paths),
        map_paths_by_compartment={
            compartment: tuple(paths)
            for compartment, paths in by_compartment.items()
            if paths
        },
        map_sha256_by_basename=map_hashes,
    )


def capture_fsl_raw_compartment_source_state(
    producer_receipt_path: str | Path,
    *,
    artifact_root: str | Path,
    verified_producer: FSLProbtrackxReceiptIdentity,
    compartment: str,
) -> dict[str, object]:
    """Snapshot the exact receipt and selected source maps before derivation."""

    root = _artifact_root(artifact_root)
    compartment_token = _safe_token(compartment, field="raw compartment")
    selected = verified_producer.map_paths_by_compartment.get(compartment_token, ())
    if not selected:
        raise ValueError(
            f"Producer receipt has no maps for compartment {compartment_token!r}"
        )
    producer_record = _file_record(producer_receipt_path, root=root)
    producer = {
        **producer_record,
        "receipt_payload_sha256": verified_producer.receipt_payload_sha256,
        "map_inventory_sha256": verified_producer.map_inventory_sha256,
    }
    maps = []
    for ordinal, path in enumerate(selected, start=1):
        record = _file_record(path, root=root)
        expected_hash = verified_producer.map_sha256_by_basename[path.name]
        if record["sha256"] != expected_hash:
            raise ValueError(
                f"Selected source map changed after producer verification: {path}"
            )
        maps.append(
            {
                "ordinal": ordinal,
                "basename": path.name,
                **record,
            }
        )
    state: dict[str, object] = {
        "producer_receipt": producer,
        "selected_maps": maps,
    }
    state["ledger_sha256"] = _canonical_sha256(state)
    return state


def _validate_raw_source_state(
    state: object,
    *,
    root: Path,
    context: str,
    rehash_sources: bool,
) -> tuple[Path, tuple[Path, ...]]:
    value = _require_exact_keys(
        state,
        {"producer_receipt", "selected_maps", "ledger_sha256"},
        context=context,
    )
    producer = _require_exact_keys(
        value["producer_receipt"],
        {
            "path",
            "size_bytes",
            "sha256",
            "receipt_payload_sha256",
            "map_inventory_sha256",
        },
        context=f"{context} producer receipt",
    )
    producer_path = _validate_file_record(
        {
            "path": producer["path"],
            "size_bytes": producer["size_bytes"],
            "sha256": producer["sha256"],
        },
        root=root,
        context=f"{context} producer receipt",
        with_role=False,
        rehash=True,
    )
    _require_sha256(
        producer["receipt_payload_sha256"],
        context=f"{context} producer payload",
    )
    _require_sha256(
        producer["map_inventory_sha256"],
        context=f"{context} producer map inventory",
    )
    maps = value["selected_maps"]
    if not isinstance(maps, list) or not maps:
        raise ValueError(f"{context} selected-map ledger is empty")
    map_paths = []
    map_fields = {"ordinal", "basename", "path", "size_bytes", "sha256"}
    for ordinal, record in enumerate(maps, start=1):
        _require_exact_keys(record, map_fields, context=f"{context} source map")
        if record["ordinal"] != ordinal:
            raise ValueError(f"{context} source-map ordinals are not contiguous")
        basename = str(record["basename"])
        if not basename.startswith("seeds_to_") or not basename.endswith(".nii.gz"):
            raise ValueError(f"{context} source map has invalid basename")
        path = _validate_file_record(
            {
                "path": record["path"],
                "size_bytes": record["size_bytes"],
                "sha256": record["sha256"],
            },
            root=root,
            context=f"{context} source map {basename}",
            with_role=False,
            rehash=rehash_sources,
        )
        if Path(str(record["path"])).name != basename:
            raise ValueError(f"{context} source-map path/basename mismatch")
        map_paths.append(path)
    if len(set(map_paths)) != len(map_paths):
        raise ValueError(f"{context} source-map paths are not unique")
    claimed_ledger = _require_sha256(
        value["ledger_sha256"], context=f"{context} ledger"
    )
    if claimed_ledger != _canonical_sha256(
        {
            "producer_receipt": producer,
            "selected_maps": maps,
        }
    ):
        raise ValueError(f"{context} ledger hash mismatch")
    return producer_path, tuple(map_paths)


def create_fsl_raw_compartment_candidate(
    raw_path: str | Path,
    source_paths: Iterable[str | Path],
) -> tuple[Path, tuple[str, ...]]:
    """Create a private same-directory candidate and its exact derivation argv."""

    destination = Path(raw_path)
    parent = destination.parent
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError(f"FSL raw output parent is not a real directory: {parent}")
    if not destination.name.endswith(".nii.gz"):
        raise ValueError("FSL raw output candidate requires a .nii.gz destination")
    source_candidates = tuple(Path(path) for path in source_paths)
    if not source_candidates or any(
        path.is_symlink() or not path.is_file() for path in source_candidates
    ):
        raise ValueError("FSL raw candidate sources must be regular non-symlink files")
    sources = tuple(path.resolve(strict=True) for path in source_candidates)

    descriptor, candidate_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".candidate.nii.gz",
        dir=parent,
    )
    os.close(descriptor)
    candidate = Path(candidate_name)
    if len(sources) == 1:
        argv = ("cp", "--", str(sources[0]), str(candidate))
    else:
        command = ["fslmaths", str(sources[0])]
        for source in sources[1:]:
            command.extend(("-add", str(source)))
        command.append(str(candidate))
        argv = tuple(command)
    return candidate, argv


def _expected_raw_derivation_argv(
    candidate: Path,
    source_paths: Sequence[Path],
) -> tuple[str, ...]:
    if len(source_paths) == 1:
        return ("cp", "--", str(source_paths[0]), str(candidate))
    command = ["fslmaths", str(source_paths[0])]
    for source in source_paths[1:]:
        command.extend(("-add", str(source)))
    command.append(str(candidate))
    return tuple(command)


def _fsync_and_hash_candidate(candidate: Path, *, parent: Path) -> dict[str, object]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(candidate, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("FSL raw candidate is not one private regular file")
        if before.st_dev != parent.stat().st_dev:
            raise ValueError("FSL raw candidate is not on the output filesystem")
        os.fsync(descriptor)
        os.lseek(descriptor, 0, os.SEEK_SET)
        digest = hashlib.sha256()
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("FSL raw candidate changed while it was being hashed")
    finally:
        os.close(descriptor)

    lexical = candidate.lstat()
    if (lexical.st_dev, lexical.st_ino) != (after.st_dev, after.st_ino):
        raise ValueError("FSL raw candidate path changed while it was being hashed")
    return {"size_bytes": after.st_size, "sha256": digest.hexdigest()}


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _raw_aggregation_contract(
    compartment: str,
    source_state: Mapping[str, object],
    raw_output: Mapping[str, object],
) -> dict[str, object]:
    maps = source_state["selected_maps"]
    assert isinstance(maps, list)
    operation = (
        "copy_exact_receipted_map"
        if len(maps) == 1
        else "fslmaths_add_exact_receipted_maps_in_order"
    )
    source_paths = [str(record["path"]) for record in maps]
    if len(maps) == 1:
        derivation_argv = ["cp", "--", source_paths[0], "<private-candidate>"]
    else:
        derivation_argv = ["fslmaths", source_paths[0]]
        for source in source_paths[1:]:
            derivation_argv.extend(("-add", source))
        derivation_argv.append("<private-candidate>")
    candidate_size = raw_output["size_bytes"]
    candidate_sha256 = raw_output["sha256"]
    return {
        "version": FSL_RAW_COMPARTMENT_DERIVATION_CONTRACT,
        "compartment": compartment,
        "operation": operation,
        "source_count": len(maps),
        "source_basenames": [str(record["basename"]) for record in maps],
        "source_ledger_sha256": str(source_state["ledger_sha256"]),
        "derivation_argv": derivation_argv,
        "publication_contract": {
            "version": FSL_RAW_COMPARTMENT_PUBLICATION_CONTRACT,
            "candidate_policy": "unique_private_same_directory_regular_file",
            "candidate_fsynced_before_publication": True,
            "candidate_size_bytes": candidate_size,
            "candidate_sha256": candidate_sha256,
            "single_source_digest_match": len(maps) == 1,
            "publication_operation": "os.replace",
            "same_filesystem": True,
            "published_output_digest_verified": True,
            "receipt_written_after_publication": True,
        },
    }


def write_fsl_raw_compartment_receipt(
    output_path: str | Path,
    *,
    artifact_root: str | Path,
    identity: Mapping[str, object],
    compartment: str,
    configured_compartments: Iterable[str],
    random_seed: int,
    producer_receipt_path: str | Path,
    source_state_pre: Mapping[str, object],
    raw_candidate_path: str | Path,
    derivation_argv: Sequence[str],
    raw_path: str | Path,
) -> Path:
    """Publish exactly one private candidate, then seal it receipt-last."""

    root = _artifact_root(artifact_root)
    normalized_identity = _base_identity(identity)
    compartments = _configured_compartments(configured_compartments)
    compartment_token = _safe_token(compartment, field="raw compartment")
    if compartment_token not in compartments:
        raise ValueError("Raw derivation compartment is not configured")
    seed = _random_seed(random_seed)
    raw_destination = Path(raw_path)
    raw_parent = raw_destination.parent
    if raw_parent.is_symlink() or not raw_parent.is_dir():
        raise ValueError("FSL raw output parent is not a real directory")
    resolved_parent = raw_parent.resolve(strict=True)
    try:
        resolved_parent.relative_to(root)
    except ValueError as exc:
        raise ValueError("FSL raw output escapes the subject artifact root") from exc
    candidate = Path(raw_candidate_path)
    if candidate.parent.resolve(strict=True) != resolved_parent:
        raise ValueError("FSL raw candidate is not in the output directory")
    if candidate == raw_destination or candidate.is_symlink():
        raise ValueError("FSL raw candidate must be private and distinct from output")
    expected_prefix = f".{raw_destination.name}."
    if not candidate.name.startswith(expected_prefix) or not candidate.name.endswith(
        ".candidate.nii.gz"
    ):
        raise ValueError("FSL raw candidate does not follow the private-name contract")

    candidate_digest = _fsync_and_hash_candidate(candidate, parent=resolved_parent)
    scope = (
        "all"
        if normalized_identity["mode"] == "competitive"
        else compartment_token
    )
    verified_post = verify_fsl_probtrackx_receipt(
        producer_receipt_path,
        expected_identity={
            **normalized_identity,
            "compartment_scope": scope,
        },
        expected_compartments=compartments,
        expected_random_seed=seed,
        artifact_root=root,
        rehash_sources=True,
    )
    source_state_post = capture_fsl_raw_compartment_source_state(
        producer_receipt_path,
        artifact_root=root,
        verified_producer=verified_post,
        compartment=compartment_token,
    )
    _validate_raw_source_state(
        source_state_pre,
        root=root,
        context="raw pre-derivation source state",
        rehash_sources=True,
    )
    _validate_raw_source_state(
        source_state_post,
        root=root,
        context="raw post-derivation source state",
        rehash_sources=True,
    )
    if dict(source_state_pre) != source_state_post:
        raise ValueError("FSL raw derivation source inputs changed during aggregation")

    selected = verified_post.map_paths_by_compartment.get(compartment_token, ())
    expected_argv = _expected_raw_derivation_argv(candidate, selected)
    if tuple(str(value) for value in derivation_argv) != expected_argv:
        raise ValueError("FSL raw derivation command differs from exact source order")
    if len(selected) == 1:
        source_record = source_state_post["selected_maps"][0]
        if (
            candidate_digest["size_bytes"] != source_record["size_bytes"]
            or candidate_digest["sha256"] != source_record["sha256"]
        ):
            raise ValueError("Single-source raw candidate is not an exact byte copy")

    raw_record = {
        "path": (resolved_parent / raw_destination.name).relative_to(root).as_posix(),
        "size_bytes": candidate_digest["size_bytes"],
        "sha256": candidate_digest["sha256"],
    }
    os.replace(candidate, raw_destination)
    _fsync_directory(resolved_parent)
    _validate_file_record(
        raw_record,
        root=root,
        context=f"published FSL raw output {compartment_token}",
        with_role=False,
        rehash=True,
    )
    receipt: dict[str, object] = {
        "schema_version": FSL_RAW_COMPARTMENT_RECEIPT_SCHEMA,
        "identity": normalized_identity,
        "compartment": compartment_token,
        "random_seed": seed,
        "aggregation_contract": _raw_aggregation_contract(
            compartment_token, source_state_post, raw_record
        ),
        "source_state_pre": dict(source_state_pre),
        "source_state_post": source_state_post,
        "sources_stable": True,
        "raw_output": raw_record,
    }
    receipt["receipt_payload_sha256"] = _pretty_payload_sha256(
        receipt, "receipt_payload_sha256"
    )
    return _atomic_json_dump(output_path, receipt)


def verify_fsl_raw_compartment_receipt(
    raw_receipt_path: str | Path,
    *,
    expected_identity: Mapping[str, object],
    expected_compartment: str,
    expected_compartments: Iterable[str],
    expected_random_seed: int,
    artifact_root: str | Path | None = None,
    expected_raw_path: str | Path | None = None,
    expected_producer_receipt_path: str | Path | None = None,
    rehash_sources: bool = True,
) -> FSLRawCompartmentReceiptIdentity:
    """Verify integrity of one raw map and its producer-map derivation."""

    receipt_file = Path(raw_receipt_path)
    root = (
        infer_fsl_subject_artifact_root(receipt_file)
        if artifact_root is None
        else _artifact_root(artifact_root)
    )
    receipt = _load_json_object(
        receipt_file, context="FSL raw-compartment derivation receipt"
    )
    _require_exact_keys(
        receipt,
        {
            "schema_version",
            "identity",
            "compartment",
            "random_seed",
            "aggregation_contract",
            "source_state_pre",
            "source_state_post",
            "sources_stable",
            "raw_output",
            "receipt_payload_sha256",
        },
        context="FSL raw-compartment derivation receipt",
    )
    if receipt["schema_version"] != FSL_RAW_COMPARTMENT_RECEIPT_SCHEMA:
        raise ValueError("FSL raw-compartment receipt schema is incompatible")
    payload_sha256 = _require_sha256(
        receipt["receipt_payload_sha256"], context="raw receipt payload"
    )
    if payload_sha256 != _pretty_payload_sha256(
        receipt, "receipt_payload_sha256"
    ):
        raise ValueError("FSL raw-compartment receipt payload hash mismatch")
    compartments = _configured_compartments(expected_compartments)
    actual_identity = _base_identity(receipt["identity"])
    caller_identity = _base_identity(expected_identity)
    if actual_identity != caller_identity:
        raise ValueError("FSL raw-compartment identity differs from caller")
    compartment = _safe_token(
        receipt["compartment"], field="raw receipt compartment"
    )
    expected_compartment_token = _safe_token(
        expected_compartment, field="expected raw compartment"
    )
    if (
        compartment != expected_compartment_token
        or compartment not in compartments
    ):
        raise ValueError("FSL raw-compartment receipt scope differs from caller")
    seed = _random_seed(expected_random_seed)
    if receipt["random_seed"] != seed:
        raise ValueError("FSL raw-compartment random seed differs from current config")
    if receipt["sources_stable"] is not True:
        raise ValueError("FSL raw-compartment receipt does not prove source stability")

    producer_pre, map_paths_pre = _validate_raw_source_state(
        receipt["source_state_pre"],
        root=root,
        context="raw pre-derivation source state",
        rehash_sources=rehash_sources,
    )
    producer_post, map_paths_post = _validate_raw_source_state(
        receipt["source_state_post"],
        root=root,
        context="raw post-derivation source state",
        rehash_sources=rehash_sources,
    )
    if (
        receipt["source_state_pre"] != receipt["source_state_post"]
        or producer_pre != producer_post
        or map_paths_pre != map_paths_post
    ):
        raise ValueError("FSL raw-compartment source inputs were not stable")
    if expected_producer_receipt_path is not None and producer_post != Path(
        expected_producer_receipt_path
    ).resolve(strict=True):
        raise ValueError("FSL raw receipt references a different producer receipt")

    scope = "all" if actual_identity["mode"] == "competitive" else compartment
    verified_producer = verify_fsl_probtrackx_receipt(
        producer_post,
        expected_identity={
            **actual_identity,
            "compartment_scope": scope,
        },
        expected_compartments=compartments,
        expected_random_seed=seed,
        artifact_root=root,
        rehash_sources=rehash_sources,
    )
    selected = verified_producer.map_paths_by_compartment.get(compartment, ())
    if tuple(selected) != map_paths_post:
        raise ValueError("FSL raw receipt source maps differ from producer receipt")
    expected_source_hashes = [
        verified_producer.map_sha256_by_basename[path.name] for path in selected
    ]
    recorded_source_hashes = [
        str(record["sha256"])
        for record in receipt["source_state_post"]["selected_maps"]
    ]
    if recorded_source_hashes != expected_source_hashes:
        raise ValueError("FSL raw receipt source hashes differ from producer receipt")

    contract = _require_exact_keys(
        receipt["aggregation_contract"],
        {
            "version",
            "compartment",
            "operation",
            "source_count",
            "source_basenames",
            "source_ledger_sha256",
            "derivation_argv",
            "publication_contract",
        },
        context="FSL raw aggregation contract",
    )
    expected_contract = _raw_aggregation_contract(
        compartment, receipt["source_state_post"], receipt["raw_output"]
    )
    if contract != expected_contract:
        raise ValueError("FSL raw aggregation contract changed")

    raw_output = receipt["raw_output"]
    raw_path = _validate_file_record(
        raw_output,
        root=root,
        context=f"FSL raw output {compartment}",
        with_role=False,
        rehash=True,
    )
    if expected_raw_path is not None and raw_path != Path(expected_raw_path).resolve(
        strict=True
    ):
        raise ValueError("FSL raw receipt points to a different raw output")
    raw_sha256 = _require_sha256(
        raw_output["sha256"], context=f"FSL raw output {compartment}"
    )
    return FSLRawCompartmentReceiptIdentity(
        identity=actual_identity,
        compartment=compartment,
        random_seed=seed,
        receipt_payload_sha256=payload_sha256,
        source_ledger_sha256=str(receipt["source_state_post"]["ledger_sha256"]),
        producer_receipt_path=producer_post,
        source_map_paths=map_paths_post,
        raw_path=raw_path,
        raw_sha256=raw_sha256,
    )


_FSL_MANIFEST_FIELDS = (
    "compartment",
    "index",
    "raw_path",
    "ratio_path",
    "voxels_path",
    "mode",
    "connectivity_weighting",
    "raw_unit",
    "tie_policy",
    "tie_tolerance",
    "tie_comparison",
    "positive_total_threshold",
    "positive_total_comparison",
    "assignment_contract_version",
)


def _finite_float(value: object, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid FSL derivation parameter {field}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite FSL derivation parameter {field}")
    return number


def build_fsl_compartment_derivation_contract(
    *,
    wta_min_ratio: float,
    wta_eq_tolerance: float,
    single_map_max_fraction: float,
) -> dict[str, object]:
    """Return the frozen deterministic FSL compartment post-processing contract."""

    minimum = _finite_float(wta_min_ratio, field="wta_min_ratio")
    tolerance = _finite_float(wta_eq_tolerance, field="wta_eq_tolerance")
    single_fraction = _finite_float(
        single_map_max_fraction, field="single_map_max_fraction"
    )
    if not 0 <= minimum <= 1:
        raise ValueError("FSL wta_min_ratio must be within [0, 1]")
    if tolerance <= 0:
        raise ValueError("FSL wta_eq_tolerance must be greater than zero")
    if not 0 <= single_fraction <= 1:
        raise ValueError("FSL single_map_max_fraction must be within [0, 1]")
    return {
        "version": FSL_COMPARTMENT_DERIVATION_CONTRACT,
        "raw_aggregation": "sum_exact_receipted_seeds_to_maps_by_compartment",
        "ratio_normalization": "raw_over_within_voxel_compartment_sum",
        "wta_min_ratio": minimum,
        "tie_policy": "unassigned",
        "tie_tolerance": tolerance,
        "tie_comparison": "exclusive",
        "positive_total_threshold": 0.0,
        "positive_total_comparison": "exclusive",
        "single_map_threshold": "fraction_of_raw_max_then_binary",
        "single_map_max_fraction": single_fraction,
        "assignment_contract_version": FSL_ASSIGNMENT_CONTRACT,
    }


def write_fsl_compartment_manifest(
    manifest_path: str | Path,
    *,
    identity: Mapping[str, object],
    compartments: Iterable[str],
    raw_paths: Iterable[str | Path],
    ratio_paths: Iterable[str | Path],
    voxel_paths: Iterable[str | Path],
    derivation_contract: Mapping[str, object],
) -> Path:
    """Atomically write the backwards-readable TSV beside the JSON seal."""

    normalized_identity = _base_identity(identity)
    ordered_compartments = _configured_compartments(compartments)
    raws = tuple(Path(path) for path in raw_paths)
    ratios = tuple(Path(path) for path in ratio_paths)
    voxels = tuple(Path(path) for path in voxel_paths)
    if not (
        len(raws) == len(ratios) == len(voxels) == len(ordered_compartments)
    ):
        raise ValueError("FSL manifest artifact counts differ from compartments")
    expected_contract = build_fsl_compartment_derivation_contract(
        wta_min_ratio=derivation_contract.get("wta_min_ratio"),
        wta_eq_tolerance=derivation_contract.get("tie_tolerance"),
        single_map_max_fraction=derivation_contract.get("single_map_max_fraction"),
    )
    if dict(derivation_contract) != expected_contract:
        raise ValueError("FSL derivation contract differs from the frozen schema")

    rows = ["\t".join(_FSL_MANIFEST_FIELDS)]
    for index, (compartment, raw, ratio, voxel) in enumerate(
        zip(ordered_compartments, raws, ratios, voxels, strict=True), start=1
    ):
        rows.append(
            "\t".join(
                [
                    compartment,
                    str(index),
                    raw.name,
                    ratio.name,
                    voxel.name,
                    normalized_identity["mode"],
                    normalized_identity["connectivity_weighting"],
                    normalized_identity["raw_unit"],
                    str(expected_contract["tie_policy"]),
                    str(expected_contract["tie_tolerance"]),
                    str(expected_contract["tie_comparison"]),
                    str(expected_contract["positive_total_threshold"]),
                    str(expected_contract["positive_total_comparison"]),
                    str(expected_contract["assignment_contract_version"]),
                ]
            )
        )
    return _atomic_text_dump(manifest_path, "\n".join(rows) + "\n")


def _result_record(
    path: str | Path,
    *,
    root: Path,
    compartment: str | None = None,
    index: int | None = None,
) -> dict[str, object]:
    record = _file_record(path, root=root)
    if compartment is not None:
        record = {
            "compartment": compartment,
            "index": index,
            **record,
        }
    return record


def _receipt_source_maps(
    verified: FSLProbtrackxReceiptIdentity,
) -> list[dict[str, str]]:
    compartment_by_path = {
        path: compartment
        for compartment, paths in verified.map_paths_by_compartment.items()
        for path in paths
    }
    return [
        {
            "compartment": compartment_by_path[path],
            "basename": path.name,
            "sha256": verified.map_sha256_by_basename[path.name],
        }
        for path in verified.map_paths
    ]


def seal_fsl_compartment_bundle(
    seal_path: str | Path,
    *,
    artifact_root: str | Path,
    identity: Mapping[str, object],
    configured_compartments: Iterable[str],
    random_seed: int,
    receipt_paths: Iterable[str | Path],
    raw_derivation_receipt_paths: Iterable[str | Path],
    raw_paths: Iterable[str | Path],
    ratio_paths: Iterable[str | Path],
    voxel_paths: Iterable[str | Path],
    indexed_voxels_path: str | Path,
    manifest_path: str | Path,
    derivation_contract: Mapping[str, object],
) -> Path:
    """Atomically seal a complete weighted FSL compartment result bundle."""

    root = _artifact_root(artifact_root)
    normalized_identity = _base_identity(identity)
    compartments = _configured_compartments(configured_compartments)
    seed = _random_seed(random_seed)
    receipts = tuple(Path(path) for path in receipt_paths)
    raw_receipts = tuple(Path(path) for path in raw_derivation_receipt_paths)
    raws = tuple(Path(path) for path in raw_paths)
    ratios = tuple(Path(path) for path in ratio_paths)
    voxels = tuple(Path(path) for path in voxel_paths)
    if not (
        len(raws) == len(ratios) == len(voxels) == len(compartments)
    ):
        raise ValueError("FSL bundle artifact counts differ from compartments")
    if len(raw_receipts) != len(compartments):
        raise ValueError("FSL bundle requires one raw derivation receipt per compartment")
    expected_receipt_count = 1 if normalized_identity["mode"] == "competitive" else len(
        compartments
    )
    if len(receipts) != expected_receipt_count:
        raise ValueError(
            "FSL bundle receipt count differs from mode/compartment contract"
        )

    expected_contract = build_fsl_compartment_derivation_contract(
        wta_min_ratio=derivation_contract.get("wta_min_ratio"),
        wta_eq_tolerance=derivation_contract.get("tie_tolerance"),
        single_map_max_fraction=derivation_contract.get("single_map_max_fraction"),
    )
    if dict(derivation_contract) != expected_contract:
        raise ValueError("FSL derivation contract differs from the frozen schema")

    receipt_records = []
    source_maps = []
    scopes = (
        ("all",)
        if normalized_identity["mode"] == "competitive"
        else compartments
    )
    for receipt, scope in zip(receipts, scopes, strict=True):
        expected_receipt_identity = {
            **normalized_identity,
            "compartment_scope": scope,
        }
        verified = verify_fsl_probtrackx_receipt(
            receipt,
            expected_identity=expected_receipt_identity,
            expected_compartments=compartments,
            expected_random_seed=seed,
            artifact_root=root,
            rehash_sources=True,
        )
        receipt_record = _file_record(receipt, root=root)
        receipt_maps = _receipt_source_maps(verified)
        receipt_records.append(
            {
                "scope": scope,
                **receipt_record,
                "receipt_payload_sha256": verified.receipt_payload_sha256,
                "map_inventory_sha256": verified.map_inventory_sha256,
                "source_maps": receipt_maps,
            }
        )
        source_maps.extend(
            {"receipt_scope": scope, **record} for record in receipt_maps
        )
    source_map_ledger_sha256 = _canonical_sha256(source_maps)

    raw_derivation_records = []
    producer_by_compartment = (
        {compartment: receipts[0] for compartment in compartments}
        if normalized_identity["mode"] == "competitive"
        else dict(zip(compartments, receipts, strict=True))
    )
    for index, (compartment, raw_receipt, raw) in enumerate(
        zip(compartments, raw_receipts, raws, strict=True), start=1
    ):
        verified_raw = verify_fsl_raw_compartment_receipt(
            raw_receipt,
            expected_identity=normalized_identity,
            expected_compartment=compartment,
            expected_compartments=compartments,
            expected_random_seed=seed,
            artifact_root=root,
            expected_raw_path=raw,
            expected_producer_receipt_path=producer_by_compartment[compartment],
            rehash_sources=True,
        )
        raw_receipt_record = _file_record(raw_receipt, root=root)
        raw_derivation_records.append(
            {
                "compartment": compartment,
                "index": index,
                **raw_receipt_record,
                "receipt_payload_sha256": verified_raw.receipt_payload_sha256,
                "source_ledger_sha256": verified_raw.source_ledger_sha256,
                "raw_sha256": verified_raw.raw_sha256,
            }
        )

    artifacts = {
        "raw_maps": [
            _result_record(
                path,
                root=root,
                compartment=compartment,
                index=index,
            )
            for index, (compartment, path) in enumerate(
                zip(compartments, raws, strict=True), start=1
            )
        ],
        "ratio_maps": [
            _result_record(
                path,
                root=root,
                compartment=compartment,
                index=index,
            )
            for index, (compartment, path) in enumerate(
                zip(compartments, ratios, strict=True), start=1
            )
        ],
        "voxel_maps": [
            _result_record(
                path,
                root=root,
                compartment=compartment,
                index=index,
            )
            for index, (compartment, path) in enumerate(
                zip(compartments, voxels, strict=True), start=1
            )
        ],
        "indexed_voxels": _result_record(indexed_voxels_path, root=root),
        "manifest": _result_record(manifest_path, root=root),
    }
    bundle: dict[str, object] = {
        "schema_version": FSL_COMPARTMENT_BUNDLE_SCHEMA,
        "identity": normalized_identity,
        "configured_compartments": list(compartments),
        "random_seed": seed,
        "upstream_receipts": receipt_records,
        "raw_derivation_receipts": raw_derivation_records,
        "source_map_ledger_sha256": source_map_ledger_sha256,
        "derivation_contract": expected_contract,
        "artifacts": artifacts,
        "artifact_ledger_sha256": _canonical_sha256(artifacts),
    }
    bundle["seal_payload_sha256"] = _pretty_payload_sha256(
        bundle, "seal_payload_sha256"
    )
    return _atomic_json_dump(seal_path, bundle)


def _validate_result_records(
    records: object,
    *,
    root: Path,
    context: str,
    compartments: Sequence[str],
) -> tuple[Path, ...]:
    if not isinstance(records, list) or len(records) != len(compartments):
        raise ValueError(f"FSL {context} count differs from compartments")
    paths = []
    fields = {"compartment", "index", "path", "size_bytes", "sha256"}
    for index, (compartment, record) in enumerate(
        zip(compartments, records, strict=True), start=1
    ):
        _require_exact_keys(record, fields, context=f"FSL {context} record")
        if record["compartment"] != compartment or record["index"] != index:
            raise ValueError(f"FSL {context} compartment/index order changed")
        paths.append(
            _validate_file_record(
                {
                    "path": record["path"],
                    "size_bytes": record["size_bytes"],
                    "sha256": record["sha256"],
                },
                root=root,
                context=f"FSL {context} {compartment}",
                with_role=False,
                rehash=True,
            )
        )
    if len(set(paths)) != len(paths):
        raise ValueError(f"FSL {context} paths are not unique")
    return tuple(paths)


def _verify_fsl_compartment_manifest(
    manifest_path: Path,
    *,
    identity: Mapping[str, str],
    compartments: Sequence[str],
    raw_paths: Sequence[Path],
    ratio_paths: Sequence[Path],
    voxel_paths: Sequence[Path],
    derivation_contract: Mapping[str, object],
) -> None:
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)
        fields = tuple(reader.fieldnames or ())
    if fields != _FSL_MANIFEST_FIELDS or len(rows) != len(compartments):
        raise ValueError("FSL weighted manifest shape/schema changed")
    for index, (compartment, row, raw, ratio, voxel) in enumerate(
        zip(
            compartments,
            rows,
            raw_paths,
            ratio_paths,
            voxel_paths,
            strict=True,
        ),
        start=1,
    ):
        expected = {
            "compartment": compartment,
            "index": str(index),
            "raw_path": raw.name,
            "ratio_path": ratio.name,
            "voxels_path": voxel.name,
            "mode": identity["mode"],
            "connectivity_weighting": identity["connectivity_weighting"],
            "raw_unit": identity["raw_unit"],
            "tie_policy": str(derivation_contract["tie_policy"]),
            "tie_tolerance": str(derivation_contract["tie_tolerance"]),
            "tie_comparison": str(derivation_contract["tie_comparison"]),
            "positive_total_threshold": str(
                derivation_contract["positive_total_threshold"]
            ),
            "positive_total_comparison": str(
                derivation_contract["positive_total_comparison"]
            ),
            "assignment_contract_version": str(
                derivation_contract["assignment_contract_version"]
            ),
        }
        if row != expected:
            raise ValueError(
                f"FSL weighted manifest row differs from sealed contract: {compartment}"
            )


def _compare_expected_path_tuple(
    current: Sequence[Path],
    expected: Iterable[str | Path] | None,
    *,
    context: str,
) -> None:
    expected_paths = _coerce_expected_paths(expected)
    if expected_paths is not None and tuple(current) != expected_paths:
        raise ValueError(f"FSL sealed {context} differ from caller-declared paths")


def verify_fsl_compartment_bundle(
    seal_path: str | Path,
    *,
    expected_identity: Mapping[str, object],
    expected_compartments: Iterable[str],
    expected_random_seed: int,
    artifact_root: str | Path | None = None,
    expected_raw_derivation_receipt_paths: Iterable[str | Path] | None = None,
    expected_raw_paths: Iterable[str | Path] | None = None,
    expected_ratio_paths: Iterable[str | Path] | None = None,
    expected_voxel_paths: Iterable[str | Path] | None = None,
    expected_indexed_voxels_path: str | Path | None = None,
    expected_manifest_path: str | Path | None = None,
    rehash_sources: bool = True,
) -> FSLCompartmentBundleIdentity:
    """Verify integrity of a complete weighted FSL compartment bundle.

    Result maps and the manifest are always rehashed.  ``rehash_sources`` only
    controls whether causal inputs and ``seeds_to`` maps referenced by the
    embedded producer receipts must still be available.
    """

    seal_file = Path(seal_path)
    root = (
        infer_fsl_subject_artifact_root(seal_file)
        if artifact_root is None
        else _artifact_root(artifact_root)
    )
    seal = _load_json_object(seal_file, context="FSL compartment bundle seal")
    _require_exact_keys(
        seal,
        {
            "schema_version",
            "identity",
            "configured_compartments",
            "random_seed",
            "upstream_receipts",
            "raw_derivation_receipts",
            "source_map_ledger_sha256",
            "derivation_contract",
            "artifacts",
            "artifact_ledger_sha256",
            "seal_payload_sha256",
        },
        context="FSL compartment bundle seal",
    )
    if seal["schema_version"] != FSL_COMPARTMENT_BUNDLE_SCHEMA:
        raise ValueError("FSL compartment bundle schema is incompatible")
    payload_sha256 = _require_sha256(
        seal["seal_payload_sha256"], context="FSL bundle payload"
    )
    if payload_sha256 != _pretty_payload_sha256(seal, "seal_payload_sha256"):
        raise ValueError("FSL compartment bundle payload hash mismatch")

    compartments = _configured_compartments(expected_compartments)
    if seal["configured_compartments"] != list(compartments):
        raise ValueError("FSL bundle configured compartment order changed")
    actual_identity = _base_identity(seal["identity"])
    caller_identity = _base_identity(expected_identity)
    if actual_identity != caller_identity:
        raise ValueError("FSL bundle identity differs from caller expectation")
    seed = _random_seed(expected_random_seed)
    if seal["random_seed"] != seed:
        raise ValueError("FSL bundle random seed differs from current config")

    contract = _require_exact_keys(
        seal["derivation_contract"],
        {
            "version",
            "raw_aggregation",
            "ratio_normalization",
            "wta_min_ratio",
            "tie_policy",
            "tie_tolerance",
            "tie_comparison",
            "positive_total_threshold",
            "positive_total_comparison",
            "single_map_threshold",
            "single_map_max_fraction",
            "assignment_contract_version",
        },
        context="FSL compartment derivation contract",
    )
    expected_contract = build_fsl_compartment_derivation_contract(
        wta_min_ratio=contract.get("wta_min_ratio"),
        wta_eq_tolerance=contract.get("tie_tolerance"),
        single_map_max_fraction=contract.get("single_map_max_fraction"),
    )
    if contract != expected_contract:
        raise ValueError("FSL compartment derivation contract changed")

    receipts = seal["upstream_receipts"]
    scopes = (
        ("all",) if actual_identity["mode"] == "competitive" else compartments
    )
    if not isinstance(receipts, list) or len(receipts) != len(scopes):
        raise ValueError("FSL bundle upstream receipt count changed")
    receipt_fields = {
        "scope",
        "path",
        "size_bytes",
        "sha256",
        "receipt_payload_sha256",
        "map_inventory_sha256",
        "source_maps",
    }
    source_map_fields = {"compartment", "basename", "sha256"}
    receipt_paths = []
    source_maps = []
    for scope, record in zip(scopes, receipts, strict=True):
        _require_exact_keys(record, receipt_fields, context="FSL upstream receipt")
        if record["scope"] != scope:
            raise ValueError("FSL upstream receipt scope/order changed")
        receipt = _validate_file_record(
            {
                "path": record["path"],
                "size_bytes": record["size_bytes"],
                "sha256": record["sha256"],
            },
            root=root,
            context=f"FSL upstream receipt {scope}",
            with_role=False,
            rehash=True,
        )
        verified = verify_fsl_probtrackx_receipt(
            receipt,
            expected_identity={
                **actual_identity,
                "compartment_scope": scope,
            },
            expected_compartments=compartments,
            expected_random_seed=seed,
            artifact_root=root,
            rehash_sources=rehash_sources,
        )
        if (
            record["receipt_payload_sha256"] != verified.receipt_payload_sha256
            or record["map_inventory_sha256"] != verified.map_inventory_sha256
        ):
            raise ValueError("FSL upstream receipt digest identity changed")
        recorded_maps = record["source_maps"]
        expected_maps = _receipt_source_maps(verified)
        if not isinstance(recorded_maps, list) or len(recorded_maps) != len(
            expected_maps
        ):
            raise ValueError("FSL upstream source-map ledger length changed")
        for source_record in recorded_maps:
            _require_exact_keys(
                source_record,
                source_map_fields,
                context="FSL upstream source map",
            )
            if source_record["compartment"] not in compartments:
                raise ValueError("FSL upstream source map uses unknown compartment")
            _safe_token(source_record["basename"], field="source map basename")
            _require_sha256(source_record["sha256"], context="source map")
        if recorded_maps != expected_maps:
            raise ValueError("FSL upstream source-map ledger changed")
        source_maps.extend(
            {"receipt_scope": scope, **source_record}
            for source_record in recorded_maps
        )
        receipt_paths.append(receipt)
    source_ledger_sha256 = _require_sha256(
        seal["source_map_ledger_sha256"], context="source-map ledger"
    )
    if source_ledger_sha256 != _canonical_sha256(source_maps):
        raise ValueError("FSL bundle source-map ledger hash mismatch")

    artifacts = _require_exact_keys(
        seal["artifacts"],
        {
            "raw_maps",
            "ratio_maps",
            "voxel_maps",
            "indexed_voxels",
            "manifest",
        },
        context="FSL bundle artifact ledger",
    )
    if _require_sha256(
        seal["artifact_ledger_sha256"], context="bundle artifact ledger"
    ) != _canonical_sha256(artifacts):
        raise ValueError("FSL bundle artifact ledger hash mismatch")
    raw_paths = _validate_result_records(
        artifacts["raw_maps"],
        root=root,
        context="raw maps",
        compartments=compartments,
    )
    raw_receipt_records = seal["raw_derivation_receipts"]
    if not isinstance(raw_receipt_records, list) or len(
        raw_receipt_records
    ) != len(compartments):
        raise ValueError("FSL bundle raw derivation receipt count changed")
    raw_receipt_fields = {
        "compartment",
        "index",
        "path",
        "size_bytes",
        "sha256",
        "receipt_payload_sha256",
        "source_ledger_sha256",
        "raw_sha256",
    }
    producer_by_compartment = (
        {compartment: receipt_paths[0] for compartment in compartments}
        if actual_identity["mode"] == "competitive"
        else dict(zip(compartments, receipt_paths, strict=True))
    )
    raw_derivation_receipt_paths = []
    for index, (compartment, record, raw_path) in enumerate(
        zip(compartments, raw_receipt_records, raw_paths, strict=True), start=1
    ):
        _require_exact_keys(
            record,
            raw_receipt_fields,
            context="FSL raw derivation receipt reference",
        )
        if record["compartment"] != compartment or record["index"] != index:
            raise ValueError("FSL raw derivation receipt order changed")
        raw_receipt = _validate_file_record(
            {
                "path": record["path"],
                "size_bytes": record["size_bytes"],
                "sha256": record["sha256"],
            },
            root=root,
            context=f"FSL raw derivation receipt {compartment}",
            with_role=False,
            rehash=True,
        )
        verified_raw = verify_fsl_raw_compartment_receipt(
            raw_receipt,
            expected_identity=actual_identity,
            expected_compartment=compartment,
            expected_compartments=compartments,
            expected_random_seed=seed,
            artifact_root=root,
            expected_raw_path=raw_path,
            expected_producer_receipt_path=producer_by_compartment[compartment],
            rehash_sources=rehash_sources,
        )
        if (
            record["receipt_payload_sha256"]
            != verified_raw.receipt_payload_sha256
            or record["source_ledger_sha256"]
            != verified_raw.source_ledger_sha256
            or record["raw_sha256"] != verified_raw.raw_sha256
        ):
            raise ValueError("FSL raw derivation receipt digest linkage changed")
        raw_derivation_receipt_paths.append(raw_receipt)
    ratio_paths = _validate_result_records(
        artifacts["ratio_maps"],
        root=root,
        context="ratio maps",
        compartments=compartments,
    )
    voxel_paths = _validate_result_records(
        artifacts["voxel_maps"],
        root=root,
        context="voxel maps",
        compartments=compartments,
    )
    indexed_voxels = _validate_file_record(
        artifacts["indexed_voxels"],
        root=root,
        context="FSL indexed compartment map",
        with_role=False,
        rehash=True,
    )
    manifest = _validate_file_record(
        artifacts["manifest"],
        root=root,
        context="FSL compartment manifest",
        with_role=False,
        rehash=True,
    )
    result_parent = seal_file.resolve(strict=True).parent
    all_results = (
        *raw_paths,
        *ratio_paths,
        *voxel_paths,
        *raw_derivation_receipt_paths,
        indexed_voxels,
        manifest,
    )
    if any(path.parent != result_parent for path in all_results):
        raise ValueError("FSL sealed result artifact escapes its result directory")

    _verify_fsl_compartment_manifest(
        manifest,
        identity=actual_identity,
        compartments=compartments,
        raw_paths=raw_paths,
        ratio_paths=ratio_paths,
        voxel_paths=voxel_paths,
        derivation_contract=contract,
    )
    _compare_expected_path_tuple(
        raw_paths, expected_raw_paths, context="raw maps"
    )
    _compare_expected_path_tuple(
        raw_derivation_receipt_paths,
        expected_raw_derivation_receipt_paths,
        context="raw derivation receipts",
    )
    _compare_expected_path_tuple(
        ratio_paths, expected_ratio_paths, context="ratio maps"
    )
    _compare_expected_path_tuple(
        voxel_paths, expected_voxel_paths, context="voxel maps"
    )
    if expected_indexed_voxels_path is not None and indexed_voxels != Path(
        expected_indexed_voxels_path
    ).resolve(strict=True):
        raise ValueError("FSL sealed indexed map differs from caller-declared path")
    if expected_manifest_path is not None and manifest != Path(
        expected_manifest_path
    ).resolve(strict=True):
        raise ValueError("FSL sealed manifest differs from caller-declared path")

    return FSLCompartmentBundleIdentity(
        identity=actual_identity,
        configured_compartments=compartments,
        random_seed=seed,
        seal_payload_sha256=payload_sha256,
        source_map_ledger_sha256=source_ledger_sha256,
        receipt_paths=tuple(receipt_paths),
        raw_derivation_receipt_paths=tuple(raw_derivation_receipt_paths),
        raw_paths=raw_paths,
        ratio_paths=ratio_paths,
        voxel_paths=voxel_paths,
        indexed_voxels_path=indexed_voxels,
        manifest_path=manifest,
    )
