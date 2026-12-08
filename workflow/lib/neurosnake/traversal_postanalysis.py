"""Per-seed traversal and first-entry maps for the traversal validation route.

The fixed denominator is the configured 5,000 starts for every declared seed
voxel. Accepted TCK streamlines are numerators, never denominators: rejected
and target-free starts remain visible as zero contribution.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
from p3prod.constants import (
    DEFAULT_SEED_VERTEX_TOLERANCE_MM,
    DEFAULT_TRACKING_STEP_MM,
    DYNAMIC_TARGET_CONTRACT,
    FROZEN_TARGET_CONTRACT,
    MAX_VOXEL_STEP,
    STARTS_PER_VOXEL,
    TARGET_CONTRACTS,
    TARGET_IDS,
    TRAVERSAL_SEED_MASK_BOUNDARY_TOLERANCE_MM,
    AnalysisError,
)
from p3prod.ledger import AcceptedSeedStream
from p3prod.masks import load_mask
from p3prod.streaming import (
    MaskMembershipStack,
    TraversalEvent,
    classify_traversal_streamline,
)

from neurosnake.artifact_validation import ARTIFACT_VALIDATION_SCHEMA
from neurosnake.file_access import normalize_shared_output_tree
from neurosnake.traversal_route import required_branch
from neurosnake.p3_maps import (
    P3_BOUNDARY_MISMATCH_FRACTION_MAX,
    TRAVERSAL_POLICY,
    TRAVERSAL_TCKGEN_MECHANICS,
    traversal_rng_record,
    traversal_tckgen_parameters,
)
from neurosnake.traversal_exclusion_gate import (
    EVIDENCE_DIRECTORY_NAME as NATIVE_EXCLUSION_EVIDENCE_DIRECTORY,
)
from neurosnake.traversal_exclusion_gate import (
    validate_native_exclusion_gate,
    validate_native_exclusion_gate_directory,
)

SCHEMA_VERSION = "neurosnake.traversal-postanalysis.v4"
NPZ_SCHEMA_VERSION = "neurosnake.traversal-postanalysis.maps.v2"
CELL_SCHEMA_VERSION = "neurosnake.traversal-cell.v2"
RECEIPT_SCHEMA_VERSION = "neurosnake.traversal-postanalysis-receipt.v4"
POLICY = TRAVERSAL_POLICY
EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX = P3_BOUNDARY_MISMATCH_FRACTION_MAX
FROZEN_FIRST_ENTRY_POLICY = {
    "first_entry_definition": "forward_from_seed_index",
    "first_entry_arms": "forward",
    "first_entry_overlap_allocation": "fractional_1_over_k",
}
TWO_ARM_FIRST_ENTRY_POLICY = {
    "first_entry_definition": "bidirectional_per_arm_from_seed",
    "first_entry_arms": "both",
    "first_entry_overlap_allocation": "fractional_1_over_k",
    "first_entry_arm_combination": "maximum_per_target",
}


def _estimator_policy_for_contract(target_contract: str) -> dict[str, str]:
    if target_contract == DYNAMIC_TARGET_CONTRACT:
        return dict(TWO_ARM_FIRST_ENTRY_POLICY)
    if target_contract == FROZEN_TARGET_CONTRACT:
        return dict(FROZEN_FIRST_ENTRY_POLICY)
    raise AnalysisError(f"unknown target contract {target_contract!r}")


_WORKER_EXCLUSION = None
_WORKER_TARGETS = None
_WORKER_STACK = None
_WORKER_MAX_VOXEL_STEP = None
_WORKER_TRACKING_STEP_MM = None
_WORKER_FIRST_ENTRY_ARMS = "forward"


def _initialize_classification_worker(
    exclusion_mask_path: str,
    target_mask_paths: tuple[str, ...],
    target_ids: tuple[str, ...],
    max_voxel_step: float,
    tracking_step_mm: float,
    first_entry_arms: Literal["forward", "both"] = "forward",
) -> None:
    """Load immutable masks once in each classification worker process."""

    global _WORKER_EXCLUSION
    global _WORKER_TARGETS
    global _WORKER_STACK
    global _WORKER_MAX_VOXEL_STEP
    global _WORKER_TRACKING_STEP_MM
    global _WORKER_FIRST_ENTRY_ARMS

    _WORKER_EXCLUSION = load_mask(exclusion_mask_path, "exclusion")
    _WORKER_TARGETS = tuple(
        load_mask(path, target)
        for path, target in zip(target_mask_paths, target_ids, strict=True)
    )
    _WORKER_STACK = MaskMembershipStack(
        [_WORKER_EXCLUSION, *_WORKER_TARGETS]
    )
    _WORKER_MAX_VOXEL_STEP = max_voxel_step
    _WORKER_TRACKING_STEP_MM = tracking_step_mm
    _WORKER_FIRST_ENTRY_ARMS = first_entry_arms


def _classify_track_batch(
    batch: tuple[tuple[int, np.ndarray, int, int], ...],
) -> list[tuple[int, int, TraversalEvent]]:
    """Classify one bounded batch; input and output order are identical."""

    if (
        _WORKER_EXCLUSION is None
        or _WORKER_TARGETS is None
        or _WORKER_STACK is None
        or _WORKER_MAX_VOXEL_STEP is None
        or _WORKER_TRACKING_STEP_MM is None
    ):
        raise AnalysisError("classification worker was not initialized")
    return [
        (
            track_index,
            row_index,
            classify_traversal_streamline(
                streamline,
                seed_index=seed_index,
                midline=_WORKER_EXCLUSION,
                targets=_WORKER_TARGETS,
                max_voxel_step=_WORKER_MAX_VOXEL_STEP,
                tracking_step_mm=_WORKER_TRACKING_STEP_MM,
                membership_stack=_WORKER_STACK,
                first_entry_arms=_WORKER_FIRST_ENTRY_ARMS,
            ),
        )
        for track_index, streamline, seed_index, row_index in batch
    ]


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_record(path: str | Path, role: str) -> dict[str, object]:
    candidate = Path(path)
    resolved = candidate.resolve(strict=True)
    if candidate.is_symlink() or resolved.is_symlink() or not resolved.is_file():
        raise AnalysisError(f"input is not a regular non-symlink file: {candidate}")
    return {
        "role": role,
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _same_command_input(command_path: str, ledger_path: str, role: str) -> bool:
    """Compare producer-command inputs by file identity, not mount-alias text."""

    command = Path(command_path)
    ledger = Path(ledger_path)
    if not command.is_absolute() or not ledger.is_absolute():
        raise AnalysisError(
            f"cell provenance tckgen {role} path must be absolute"
        )
    try:
        return command.samefile(ledger)
    except OSError as error:
        raise AnalysisError(
            f"cell provenance tckgen {role} path cannot be resolved"
        ) from error


def _read_json(path: str | Path, context: str) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisError(f"invalid {context}: {path}") from error
    if not isinstance(value, dict):
        raise AnalysisError(f"{context} must be a JSON object: {path}")
    return value


def _tck_count(tck_file: object) -> int:
    value = tck_file.header.get("count")
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise AnalysisError(f"invalid TCK header count {value!r}") from error
    if count < 0:
        raise AnalysisError("negative TCK header count")
    return count


def _wta(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = counts.sum(axis=1)
    no_hit = total == 0
    maximum = counts.max(axis=1)
    tied = counts == maximum[:, None]
    tied[no_hit] = False
    tie_count = tied.sum(axis=1)
    state = np.zeros(len(counts), dtype=np.uint8)
    state[(~no_hit) & (tie_count == 1)] = 1
    state[(~no_hit) & (tie_count > 1)] = 2
    labels = np.zeros(len(counts), dtype=np.int16)
    unique = state == 1
    labels[unique] = np.argmax(counts[unique], axis=1).astype(np.int16) + 1
    return labels, state, tied


DYNAMIC_MAX_TARGET_COUNT = 32
_TARGET_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def _validate_target_ids(
    target_ids: Sequence[str], target_contract: str
) -> tuple[str, ...]:
    """Return the declared ordered target ids for one target contract."""

    if target_contract not in TARGET_CONTRACTS:
        raise AnalysisError(f"unknown target contract {target_contract!r}")
    ids = tuple(target_ids)
    if target_contract == FROZEN_TARGET_CONTRACT:
        if ids != TARGET_IDS:
            raise AnalysisError(
                f"target order must be the frozen thalamus order {list(TARGET_IDS)}"
            )
        return TARGET_IDS
    if not 1 <= len(ids) <= DYNAMIC_MAX_TARGET_COUNT:
        raise AnalysisError(
            f"dynamic target contract requires 1-{DYNAMIC_MAX_TARGET_COUNT} "
            f"targets, got {len(ids)}"
        )
    for target in ids:
        if not isinstance(target, str) or _TARGET_ID_RE.fullmatch(target) is None:
            raise AnalysisError(f"invalid dynamic target id {target!r}")
    if len(set(ids)) != len(ids):
        raise AnalysisError("dynamic target ids must be unique")
    return ids


def _validate_starts_per_voxel(starts_per_voxel: object, target_contract: str) -> int:
    if (
        isinstance(starts_per_voxel, bool)
        or not isinstance(starts_per_voxel, int)
        or starts_per_voxel < 1
    ):
        raise AnalysisError(
            f"starts per voxel must be a positive integer, got {starts_per_voxel!r}"
        )
    if (
        target_contract == FROZEN_TARGET_CONTRACT
        and starts_per_voxel != STARTS_PER_VOXEL
    ):
        raise AnalysisError(
            f"frozen thalamus contract requires {STARTS_PER_VOXEL} starts per voxel"
        )
    return starts_per_voxel


@dataclass
class TraversalAnalysisResult:
    target_ids: tuple[str, ...]
    seed_voxels: np.ndarray
    attempts: np.ndarray
    accepted_counts: np.ndarray
    traversal_counts: np.ndarray
    first_entry_counts: np.ndarray
    traversal_labels: np.ndarray
    traversal_state: np.ndarray
    traversal_ties: np.ndarray
    first_entry_labels: np.ndarray
    first_entry_state: np.ndarray
    first_entry_ties: np.ndarray
    seed_shape: tuple[int, int, int]
    seed_affine: np.ndarray
    metadata: dict[str, object]
    track_length_summary: dict[str, object] | None = None
    track_length_histogram: dict[str, object] | None = None
    target_contract: str = FROZEN_TARGET_CONTRACT
    starts_per_voxel: int = STARTS_PER_VOXEL
    target_reaching_counts: np.ndarray | None = None
    target_free_accepted_counts: np.ndarray | None = None
    first_entry_reaching_counts: np.ndarray | None = None

    def __post_init__(self) -> None:
        row_count = len(self.seed_voxels)
        if self.target_reaching_counts is None:
            self.target_reaching_counts = np.zeros(row_count, dtype=np.int64)
        if self.target_free_accepted_counts is None:
            self.target_free_accepted_counts = (
                np.asarray(self.accepted_counts, dtype=np.int64)
                - np.asarray(self.target_reaching_counts, dtype=np.int64)
            )
        if self.first_entry_reaching_counts is None:
            self.first_entry_reaching_counts = np.zeros(row_count, dtype=np.int64)


def verify_cell_source(
    source: object,
    *,
    traversal_source_commit: str,
    required_source_branch: str | None,
    traversal_release_version: str | None = None,
) -> None:
    """Check a cell's source record against the run that reads it.

    A git record holds branch and commit. A tree without git holds an empty branch
    and commit and the release version, so only a run without git, reading the same
    release version, matches it. A frozen campaign needs a git branch, so a no-git
    record never satisfies a required branch.
    """
    if not isinstance(source, dict):
        raise AnalysisError("cell provenance source is malformed")
    no_git = source.get("commit") == ""
    expected_keys = {"branch", "commit", "release_version"} if no_git else {"branch", "commit"}
    if set(source) != expected_keys:
        raise AnalysisError("cell provenance source is malformed")
    if source["commit"] != traversal_source_commit:
        raise AnalysisError("cell provenance source commit differs")
    if no_git:
        version = source["release_version"]
        if source["branch"] != "" or not isinstance(version, str) or not version:
            raise AnalysisError("cell provenance source is malformed")
        if required_source_branch is not None:
            raise AnalysisError(
                "cell was made without a git checkout, but the frozen campaign "
                f"requires branch {required_source_branch!r}"
            )
        if traversal_release_version is None or version != traversal_release_version:
            raise AnalysisError(
                f"cell provenance release version {version!r} differs from this run's "
                f"release version {traversal_release_version!r}"
            )
        return
    if not isinstance(source["branch"], str) or not source["branch"]:
        raise AnalysisError("cell provenance records no source branch")
    if required_source_branch is not None and source["branch"] != required_source_branch:
        raise AnalysisError(
            f"cell provenance source branch {source['branch']!r} differs from "
            f"required {required_source_branch!r}"
        )


def _verify_cell_provenance(
    path: str | Path,
    *,
    identity: Mapping[str, str],
    traversal_source_commit: str,
    files: Mapping[str, str | Path],
    producer_inputs: Mapping[str, str | Path],
    expected_schema_version: str = CELL_SCHEMA_VERSION,
    expected_campaign: str,
    expected_rng_record: Mapping[str, object] | None = None,
    starts_per_voxel: int = STARTS_PER_VOXEL,
    required_source_branch: str | None = None,
    traversal_release_version: str | None = None,
) -> dict:
    receipt = _read_json(path, "traversal cell provenance")
    expected = {
        "schema_version": expected_schema_version,
        "campaign": expected_campaign,
        "policy": POLICY,
        "subject": identity["subject"],
        "hemisphere": identity["hemisphere"],
        "registration_backend": identity["registration_backend"],
        "complete": True,
        "returncode": 0,
    }
    for field, value in expected.items():
        if receipt.get(field) != value:
            raise AnalysisError(
                f"cell provenance {field}={receipt.get(field)!r}, expected {value!r}"
            )
    verify_cell_source(
        receipt.get("source"),
        traversal_source_commit=traversal_source_commit,
        required_source_branch=required_source_branch,
        traversal_release_version=traversal_release_version,
    )
    threads = receipt.get("threads")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise AnalysisError("cell provenance thread count is invalid")
    expected_rng = (
        dict(expected_rng_record)
        if expected_rng_record is not None
        else traversal_rng_record(
            subject=identity["subject"],
            hemisphere=identity["hemisphere"],
            registration_backend=identity["registration_backend"],
            threads=threads,
        )
    )
    if receipt.get("rng") != expected_rng:
        raise AnalysisError("cell provenance RNG derivation differs")
    if receipt.get("tckgen_mechanics") != TRAVERSAL_TCKGEN_MECHANICS:
        raise AnalysisError("cell provenance traversal mechanics differ")
    if receipt.get("tckgen_parameters") != traversal_tckgen_parameters(
        starts_per_voxel=starts_per_voxel, threads=threads
    ):
        raise AnalysisError("cell provenance traversal parameters differ")

    inputs = receipt.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(producer_inputs):
        raise AnalysisError("cell provenance producer input ledger differs")
    for role, file_path in producer_inputs.items():
        record = inputs.get(role)
        candidate = Path(file_path)
        if (
            not isinstance(record, dict)
            or record.get("path") != str(candidate.resolve(strict=True))
            or record.get("size_bytes") != candidate.stat().st_size
            or record.get("sha256") != _sha256(candidate)
        ):
            raise AnalysisError(f"cell provenance input hash/size mismatch for {role}")

    argv = receipt.get("argv")
    if not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
        raise AnalysisError("cell provenance tckgen argv is invalid")
    if (
        len(argv) < 2
        or argv[0] != "tckgen"
        or not _same_command_input(argv[1], inputs["fod"]["path"], "FOD")
    ):
        raise AnalysisError("cell provenance tckgen input command differs")
    if any(option in argv for option in ("-stop", "-include", "-seed_unidirectional")):
        raise AnalysisError("cell provenance contains forbidden traversal mechanics")

    def option_value(option: str) -> str:
        if argv.count(option) != 1:
            raise AnalysisError(f"cell provenance must contain one {option}")
        index = argv.index(option)
        if index + 1 >= len(argv):
            raise AnalysisError(f"cell provenance {option} lacks a value")
        return argv[index + 1]

    if (
        not _same_command_input(
            option_value("-seed_random_per_voxel"),
            inputs["seed"]["path"],
            "seed",
        )
        or not _same_command_input(
            option_value("-exclude"), inputs["exclude"]["path"], "exclusion"
        )
        or option_value("-nthreads") != str(threads)
        or option_value("-select") != "0"
        or option_value("-config") != "TckgenEarlyExit"
    ):
        raise AnalysisError("cell provenance traversal command differs")
    config_index = argv.index("-config")
    if config_index + 2 >= len(argv) or argv[config_index + 2] != "0":
        raise AnalysisError("cell provenance TckgenEarlyExit value differs")
    # The count follows the seed path; it is the denominator's only producer-side
    # witness, so a cell seeded at another count must not be normalised as 5000.
    starts_index = argv.index("-seed_random_per_voxel") + 2
    if starts_index >= len(argv) or argv[starts_index] != str(starts_per_voxel):
        raise AnalysisError(
            f"cell provenance starts per voxel differ from declared {starts_per_voxel}"
        )

    container = receipt.get("container")
    if (
        not isinstance(container, dict)
        or not Path(str(container.get("path", ""))).is_absolute()
        or not isinstance(container.get("size_bytes"), int)
        or container["size_bytes"] <= 0
        or re.fullmatch(r"[0-9a-f]{64}", str(container.get("sha256"))) is None
    ):
        raise AnalysisError("cell provenance container identity is invalid")
    outputs = receipt.get("outputs")
    if not isinstance(outputs, dict):
        raise AnalysisError("cell provenance output ledger is absent")
    for role, file_path in files.items():
        record = outputs.get(role)
        if not isinstance(record, dict):
            raise AnalysisError(f"cell provenance lacks output role {role}")
        candidate = Path(file_path)
        if (
            record.get("size_bytes") != candidate.stat().st_size
            or record.get("sha256") != _sha256(candidate)
        ):
            raise AnalysisError(f"cell provenance hash/size mismatch for {role}")
    return receipt


def analyze_traversal(
    *,
    fod_path: str,
    tck_path: str,
    seeds_path: str,
    tckinfo_path: str,
    artifact_validation_path: str,
    cell_provenance_path: str,
    seed_mask_path: str,
    exclusion_mask_path: str,
    target_paths: Mapping[str, str],
    identity: Mapping[str, str],
    source_commit: str,
    traversal_source_commit: str,
    expected_mrtrix_commit: str,
    native_exclusion_gate: Mapping[str, object],
    traversal_release_version: str | None = None,
    analysis_campaign: str,
    max_voxel_step: float = MAX_VOXEL_STEP,
    tracking_step_mm: float = DEFAULT_TRACKING_STEP_MM,
    seed_vertex_tolerance_mm: float = DEFAULT_SEED_VERTEX_TOLERANCE_MM,
    seed_mask_boundary_tolerance_mm: float = (
        TRAVERSAL_SEED_MASK_BOUNDARY_TOLERANCE_MM
    ),
    classification_worker_processes: int = 0,
    classification_batch_size: int = 256,
    progress_interval_tracks: int = 0,
    expected_cell_schema_version: str = CELL_SCHEMA_VERSION,
    expected_cell_campaign: str,
    expected_rng_record: Mapping[str, object] | None = None,
    length_histogram_edges_mm: Sequence[float] | None = None,
    target_contract: str = FROZEN_TARGET_CONTRACT,
    starts_per_voxel: int = STARTS_PER_VOXEL,
) -> TraversalAnalysisResult:
    """Score one accepted-track stream into fixed-denominator seed maps."""

    target_ids = _validate_target_ids(tuple(target_paths), target_contract)
    starts_per_voxel = _validate_starts_per_voxel(starts_per_voxel, target_contract)
    first_entry_arms = "both" if target_contract == DYNAMIC_TARGET_CONTRACT else "forward"
    required_identity = {"subject", "hemisphere", "registration_backend"}
    if set(identity) != required_identity:
        raise AnalysisError(f"identity must contain exactly {sorted(required_identity)}")
    if identity["hemisphere"] not in {"left", "right"}:
        raise AnalysisError("invalid hemisphere")
    if identity["registration_backend"] not in {"ants", "fsl", "fs"}:
        raise AnalysisError("invalid registration backend")
    if source_commit and re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        raise AnalysisError("source commit must be empty or a 40-character lowercase SHA")
    if traversal_source_commit and re.fullmatch(r"[0-9a-f]{40}", traversal_source_commit) is None:
        raise AnalysisError(
            "traversal source commit must be empty or a 40-character lowercase SHA"
        )
    if re.fullmatch(r"[0-9a-f]{40}", expected_mrtrix_commit) is None:
        raise AnalysisError(
            "expected MRtrix commit must be a 40-character lowercase SHA"
        )
    if re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", analysis_campaign) is None:
        raise AnalysisError("analysis campaign identifier is invalid")
    if not 0 < max_voxel_step <= MAX_VOXEL_STEP:
        raise AnalysisError(f"max voxel step must be in (0, {MAX_VOXEL_STEP}]")
    for value, label, allow_zero in (
        (tracking_step_mm, "tracking step", False),
        (seed_vertex_tolerance_mm, "seed vertex tolerance", True),
        (seed_mask_boundary_tolerance_mm, "seed-mask boundary tolerance", True),
    ):
        if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            raise AnalysisError(f"{label} is outside its finite range")
    for value, label, minimum in (
        (classification_worker_processes, "classification worker processes", 0),
        (classification_batch_size, "classification batch size", 1),
        (progress_interval_tracks, "progress interval", 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise AnalysisError(f"{label} must be an integer >= {minimum}")
    histogram_edges: np.ndarray | None = None
    histogram_counts: np.ndarray | None = None
    if length_histogram_edges_mm is not None:
        histogram_edges = np.asarray(length_histogram_edges_mm, dtype=np.float64)
        if (
            histogram_edges.ndim != 1
            or len(histogram_edges) < 2
            or not np.all(np.isfinite(histogram_edges))
            or histogram_edges[0] != 0.0
            or not np.all(np.diff(histogram_edges) > 0)
        ):
            raise AnalysisError(
                "length histogram edges must be finite, strictly increasing, "
                "start at zero, and contain at least two values"
            )
        histogram_counts = np.zeros(len(histogram_edges), dtype=np.int64)

    cell_files = {
        "tck": tck_path,
        "seeds": seeds_path,
        "tckinfo": tckinfo_path,
        "artifact_validation": artifact_validation_path,
    }
    cell_receipt = _verify_cell_provenance(
        cell_provenance_path,
        identity=identity,
        traversal_source_commit=traversal_source_commit,
        files=cell_files,
        producer_inputs={
            "fod": fod_path,
            "seed": seed_mask_path,
            "exclude": exclusion_mask_path,
        },
        expected_schema_version=expected_cell_schema_version,
        expected_campaign=expected_cell_campaign,
        expected_rng_record=expected_rng_record,
        starts_per_voxel=starts_per_voxel,
        required_source_branch=required_branch(
            frozen_target=target_contract == FROZEN_TARGET_CONTRACT,
        ),
        traversal_release_version=traversal_release_version,
    )
    semantic = _read_json(artifact_validation_path, "cell artifact validation")
    if (
        semantic.get("schema_version") != ARTIFACT_VALIDATION_SCHEMA
        or semantic.get("status") not in {"passed", "passed_with_warnings"}
    ):
        raise AnalysisError("cell artifact validation did not pass")

    input_ledger = [
        _file_record(fod_path, "fod"),
        _file_record(tck_path, "tck"),
        _file_record(seeds_path, "output_seeds"),
        _file_record(tckinfo_path, "tckinfo"),
        _file_record(artifact_validation_path, "artifact_validation"),
        _file_record(cell_provenance_path, "cell_provenance"),
        _file_record(seed_mask_path, "seed_mask"),
        _file_record(exclusion_mask_path, "exclusion_mask"),
        *(
            _file_record(target_paths[target], f"target:{target}")
            for target in target_ids
        ),
    ]

    seed_mask = load_mask(seed_mask_path, "seed")
    exclusion = load_mask(exclusion_mask_path, "exclusion")
    targets = [load_mask(target_paths[target], target) for target in target_ids]
    if target_contract == DYNAMIC_TARGET_CONTRACT:
        # Dynamic masks are caller-supplied, so a mixed grid must fail loudly
        # rather than be scored through the slow per-mask fallback.
        for mask in (exclusion, *targets):
            if mask.data.shape != seed_mask.data.shape or not np.array_equal(
                mask.affine, seed_mask.affine
            ):
                raise AnalysisError(
                    f"dynamic target contract requires mask {mask.name} on the "
                    "seed mask grid (shape and affine)"
                )
    seed_voxels = np.argwhere(seed_mask.data).astype(np.int32)
    if len(seed_voxels) == 0:
        raise AnalysisError("declared seed mask is empty")
    seed_lookup = {
        tuple(int(value) for value in voxel): index
        for index, voxel in enumerate(seed_voxels)
    }
    row_count = len(seed_voxels)
    target_count = len(target_ids)
    traversal_counts = np.zeros((row_count, target_count), dtype=np.float64)
    first_entry_counts = np.zeros_like(traversal_counts)
    accepted_counts = np.zeros(row_count, dtype=np.int64)
    target_reaching_counts = np.zeros(row_count, dtype=np.int64)
    first_entry_reaching_counts = np.zeros(row_count, dtype=np.int64)
    attempts = np.full(row_count, starts_per_voxel, dtype=np.int32)
    stack = MaskMembershipStack([exclusion, *targets])

    payload_digest = hashlib.sha256()
    assignment_digest = hashlib.sha256()
    seed_assignment_digest = hashlib.sha256()
    reach_any = 0
    first_reach_any = 0
    boundary_resolutions = 0
    track_length_sum = 0.0
    track_length_count = 0
    track_length_mean = 0.0
    track_length_m2 = 0.0
    track_length_minimum = math.inf
    track_length_maximum = -math.inf

    tck_file = nib.streamlines.load(tck_path, lazy_load=True)
    track_count = _tck_count(tck_file)
    input_by_role = {
        str(record["role"]): record for record in input_ledger
    }
    verified_native_gate = validate_native_exclusion_gate(
        native_exclusion_gate,
        expected_track_count=track_count,
        expected_mrtrix_commit=expected_mrtrix_commit,
        tck_record=input_by_role["tck"],
        exclusion_record=input_by_role["exclusion_mask"],
        producer_container_record=cell_receipt["container"],
    )
    if progress_interval_tracks:
        print(
            f"[post-stage] classification configured: tracks={track_count} "
            f"worker_processes={classification_worker_processes} "
            f"batch_size={classification_batch_size} "
            "input_order_reduction=true",
            file=sys.stderr,
            flush=True,
        )
    iterated_count = 0
    densified_exclusion_intersection_count = 0
    first_densified_exclusion_track_index: int | None = None
    completed_count = 0
    progress_started = time.monotonic()
    maximum_inflight_batches = max(1, 2 * classification_worker_processes)

    def reduce_events(events: list[tuple[int, int, TraversalEvent]]) -> None:
        nonlocal completed_count
        nonlocal densified_exclusion_intersection_count
        nonlocal first_densified_exclusion_track_index
        nonlocal track_length_sum
        nonlocal track_length_count
        nonlocal track_length_mean
        nonlocal track_length_m2
        nonlocal track_length_minimum
        nonlocal track_length_maximum
        nonlocal reach_any
        nonlocal first_reach_any

        for track_index, row_index, event in events:
            if track_index != completed_count:
                raise AnalysisError(
                    "parallel classification results differ from TCK input order"
                )
            if event.any_midline:
                densified_exclusion_intersection_count += 1
                if first_densified_exclusion_track_index is None:
                    first_densified_exclusion_track_index = track_index
            length_mm = float(event.length_mm)
            if not math.isfinite(length_mm) or length_mm < 0:
                raise AnalysisError(
                    f"track {track_index} has invalid length {length_mm!r}"
                )
            track_length_sum += length_mm
            track_length_count += 1
            delta = length_mm - track_length_mean
            track_length_mean += delta / track_length_count
            track_length_m2 += delta * (length_mm - track_length_mean)
            track_length_minimum = min(track_length_minimum, length_mm)
            track_length_maximum = max(track_length_maximum, length_mm)
            if histogram_edges is not None and histogram_counts is not None:
                histogram_index = int(
                    np.searchsorted(histogram_edges, length_mm, side="right") - 1
                )
                histogram_counts[min(histogram_index, len(histogram_counts) - 1)] += 1
            if event.reach_any:
                reach_any += 1
                target_reaching_counts[row_index] += 1
            for target_index in event.traversed_target_indices:
                traversal_counts[row_index, target_index] += 1.0

            if event.first_target_indices:
                first_reach_any += 1
                first_entry_reaching_counts[row_index] += 1
                for target_index, weight in zip(
                    event.first_target_indices, event.first_target_weights, strict=True
                ):
                    first_entry_counts[row_index, target_index] += weight
            assignment_digest.update(
                (
                    f"{track_index}\t"
                    f"{','.join(map(str, event.traversed_target_indices))}\t"
                    f"{','.join(map(str, event.first_target_indices))}\n"
                ).encode()
            )
            if first_entry_arms == "both":
                # The same target union can carry different per-arm tie weights.
                assignment_digest.update(
                    np.asarray(event.first_target_weights, dtype="<f8").tobytes()
                )
            completed_count += 1
            if progress_interval_tracks and (
                completed_count % progress_interval_tracks == 0
                or completed_count == track_count
            ):
                elapsed = max(time.monotonic() - progress_started, 1.0e-9)
                print(
                    f"[post-progress] tracks={completed_count}/{track_count} "
                    f"rate={completed_count / elapsed:.2f}_tracks_per_second",
                    file=sys.stderr,
                    flush=True,
                )

    executor: ProcessPoolExecutor | None = None
    pending: deque[
        Future[list[tuple[int, int, TraversalEvent]]]
    ] = deque()
    batch: list[tuple[int, np.ndarray, int, int]] = []

    def consume_oldest_batch() -> None:
        reduce_events(pending.popleft().result())

    def submit_batch() -> None:
        nonlocal batch
        if not batch:
            return
        frozen_batch = tuple(batch)
        batch = []
        if executor is None:
            reduce_events(
                [
                    (
                        track_index,
                        row_index,
                        classify_traversal_streamline(
                            streamline,
                            seed_index=seed_index,
                            midline=exclusion,
                            targets=targets,
                            max_voxel_step=max_voxel_step,
                            tracking_step_mm=tracking_step_mm,
                            membership_stack=stack,
                            first_entry_arms=first_entry_arms,
                        ),
                    )
                    for track_index, streamline, seed_index, row_index in frozen_batch
                ]
            )
            return
        pending.append(executor.submit(_classify_track_batch, frozen_batch))
        if len(pending) >= maximum_inflight_batches:
            consume_oldest_batch()

    if classification_worker_processes:
        executor = ProcessPoolExecutor(
            max_workers=classification_worker_processes,
            mp_context=get_context("spawn"),
            initializer=_initialize_classification_worker,
            initargs=(
                exclusion_mask_path,
                tuple(target_paths[target] for target in target_ids),
                target_ids,
                max_voxel_step,
                tracking_step_mm,
                first_entry_arms,
            ),
        )

    try:
        with AcceptedSeedStream(seeds_path, track_count) as seed_stream:
            for track_index, raw_streamline in enumerate(
                tck_file.tractogram.streamlines
            ):
                if track_index >= track_count:
                    raise AnalysisError(
                        "TCK contains more streamlines than its header count"
                    )
                streamline = np.asarray(raw_streamline, dtype=np.float64)
                if (
                    streamline.ndim != 2
                    or streamline.shape[1] != 3
                    or len(streamline) == 0
                    or not np.all(np.isfinite(streamline))
                ):
                    raise AnalysisError(
                        f"track {track_index} is not a finite Nx3 path"
                    )
                iterated_count += 1
                payload_digest.update(
                    struct.pack("<qq", track_index, len(streamline))
                )
                payload_digest.update(
                    np.asarray(streamline, dtype="<f8").tobytes()
                )

                seed = seed_stream.next_for_track(track_index)
                if seed.seed_index >= len(streamline):
                    raise AnalysisError(
                        f"track {track_index} seed index is out of bounds"
                    )
                seed_xyz = np.asarray(seed.xyz, dtype=np.float64)
                vertex_error = float(
                    np.linalg.norm(streamline[seed.seed_index] - seed_xyz)
                )
                if vertex_error > seed_vertex_tolerance_mm:
                    raise AnalysisError(
                        f"track {track_index} seed vertex differs by "
                        f"{vertex_error:.9g} mm"
                    )
                seed_voxel, boundary_resolved = seed_mask.resolve_active_index(
                    seed_xyz, seed_mask_boundary_tolerance_mm
                )
                row_index = seed_lookup.get(seed_voxel)
                if row_index is None:
                    raise AnalysisError(
                        f"track {track_index} recorded seed lies outside the "
                        "seed mask"
                    )
                boundary_resolutions += int(boundary_resolved)
                accepted_counts[row_index] += 1
                seed_assignment_digest.update(
                    struct.pack("<qiii", track_index, *seed_voxel)
                )

                batch.append(
                    (track_index, streamline, seed.seed_index, row_index)
                )
                if len(batch) == classification_batch_size:
                    submit_batch()

            submit_batch()
            while pending:
                consume_oldest_batch()

            if iterated_count != track_count:
                raise AnalysisError(
                    f"TCK header count {track_count} differs from iterated count "
                    f"{iterated_count}"
                )
            if completed_count != track_count:
                raise AnalysisError(
                    f"classified count {completed_count} differs from TCK count "
                    f"{track_count}"
                )
            seed_ledger = seed_stream.finish()
    finally:
        if executor is not None:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)

    densified_exclusion_mismatch_fraction = (
        densified_exclusion_intersection_count / float(track_count)
        if track_count
        else 0.0
    )
    if (
        densified_exclusion_mismatch_fraction
        > EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX
        and not math.isclose(
            densified_exclusion_mismatch_fraction,
            EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    ):
        raise AnalysisError(
            "native-MRtrix versus independent densified-NIfTI exclusion "
            "mismatch exceeds the frozen 0.001 gate"
        )

    configured_attempts = row_count * starts_per_voxel
    accepted_total = int(accepted_counts.sum())
    if accepted_total != track_count:
        raise AnalysisError("accepted seed-voxel counts do not conserve track count")
    if track_length_count != track_count:
        raise AnalysisError("streamline length count does not conserve track count")
    if np.any(accepted_counts > attempts):
        raise AnalysisError("accepted count exceeds configured starts at a seed voxel")
    if np.any(traversal_counts > accepted_counts[:, None]):
        raise AnalysisError("a traversal target is counted more than once per track")
    target_free_accepted_counts = accepted_counts - target_reaching_counts
    if (
        int(target_reaching_counts.sum()) != reach_any
        or int(first_entry_reaching_counts.sum()) != first_reach_any
        or np.any(target_free_accepted_counts < 0)
    ):
        raise AnalysisError("per-seed streamline reach counts do not conserve totals")
    if np.any(first_entry_counts < 0) or np.any(first_entry_counts > traversal_counts):
        raise AnalysisError("first-entry target count exceeds traversal bounds")
    first_mass = float(first_entry_counts.sum())
    if first_entry_arms == "forward":
        if not math.isclose(first_mass, float(first_reach_any), abs_tol=1.0e-8):
            raise AnalysisError("fractional first-entry allocation does not conserve mass")
    else:
        if first_reach_any != reach_any or not np.array_equal(
            first_entry_reaching_counts, target_reaching_counts
        ):
            raise AnalysisError("two-arm first-entry reach differs from traversal reach")
        if not first_reach_any - 1.0e-8 <= first_mass <= 2 * first_reach_any + 1.0e-8:
            raise AnalysisError("two-arm first-entry mass exceeds per-arm bounds")
    # First-entry intentionally walks only forward from the recorded seed to
    # reproduce the frozen unidirectional P3 rule. Traversal walks both arms.
    # A target reached only on the preceding arm therefore contributes to the
    # traversal estimator but not to first-entry; equality is not an invariant.
    if first_reach_any > reach_any:
        raise AnalysisError("first-entry reach exceeds whole-path traversal reach")

    traversal_labels, traversal_state, traversal_ties = _wta(traversal_counts)
    first_labels, first_state, first_ties = _wta(first_entry_counts)
    traversal_mass = float(traversal_counts.sum())
    multi_hit_excess = traversal_mass / reach_any if reach_any else None
    track_length_population_sd = (
        math.sqrt(track_length_m2 / track_length_count)
        if track_length_count
        else None
    )
    track_length_summary: dict[str, object] = {
        "finite_count": track_length_count,
        "nonfinite_count": 0,
        "minimum_mm": track_length_minimum if track_length_count else None,
        "mean_mm": track_length_mean if track_length_count else None,
        "population_sd_mm": track_length_population_sd,
        "coefficient_of_variation": (
            track_length_population_sd / track_length_mean
            if track_length_population_sd is not None and track_length_mean > 0
            else None
        ),
        "maximum_mm": track_length_maximum if track_length_count else None,
    }
    track_length_histogram: dict[str, object] | None = None
    if histogram_edges is not None and histogram_counts is not None:
        track_length_histogram = {
            "schema_version": "neurosnake.streamline-length-histogram.v1",
            "bin_width_mm": (
                float(histogram_edges[1] - histogram_edges[0])
                if np.allclose(np.diff(histogram_edges), histogram_edges[1])
                else None
            ),
            "edges_mm": histogram_edges.tolist(),
            "finite_bins": [
                {
                    "lower_inclusive_mm": float(histogram_edges[index]),
                    "upper_exclusive_mm": float(histogram_edges[index + 1]),
                    "count": int(histogram_counts[index]),
                }
                for index in range(len(histogram_edges) - 1)
            ],
            "overflow": {
                "lower_inclusive_mm": float(histogram_edges[-1]),
                "count": int(histogram_counts[-1]),
            },
            "total_count": int(histogram_counts.sum()),
        }

    metadata: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "campaign": analysis_campaign,
        "policy": POLICY,
        "estimator_policy": _estimator_policy_for_contract(target_contract),
        "identity": dict(identity),
        "source": {
            "branch": cell_receipt["source"]["branch"],
            "commit": source_commit,
        },
        "producer_sources": {
            "traversal": dict(cell_receipt["source"]),
        },
        "target_ids": list(target_ids),
        "starts_per_declared_seed_voxel": starts_per_voxel,
        "declared_seed_voxel_count": row_count,
        "configured_attempt_count": configured_attempts,
        "track_count": track_count,
        "producer": {
            "source": dict(cell_receipt["source"]),
            "argv": cell_receipt["argv"],
            "rng": cell_receipt["rng"],
            "container": cell_receipt["container"],
        },
        "native_exclusion_gate": verified_native_gate,
        "input_file_ledger": input_ledger,
        "input_file_ledger_sha256": _canonical_sha256(input_ledger),
        "parameters": {
            "max_voxel_step": max_voxel_step,
            "tracking_step_mm": tracking_step_mm,
            "seed_vertex_tolerance_mm": seed_vertex_tolerance_mm,
            "seed_mask_boundary_tolerance_mm": seed_mask_boundary_tolerance_mm,
            "first_entry_overlap_allocation": "fractional_1_over_k",
            "normalization_denominator": "configured_starts_per_seed_voxel",
            "no_smoothing": True,
            "exclusion_boundary_mismatch_maximum_fraction": (
                EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX
            ),
        },
        "execution": {
            "classification_worker_processes": classification_worker_processes,
            "classification_batch_size": classification_batch_size,
            "maximum_inflight_batches": (
                maximum_inflight_batches if classification_worker_processes else 0
            ),
            "input_order_reduction": True,
            "progress_interval_tracks": progress_interval_tracks,
        },
        "seed_ledger": seed_ledger,
        "integrity": {
            "accepted_count_total": accepted_total,
            "rejected_attempt_count": configured_attempts - accepted_total,
            "accepted_counts_within_attempt_contract": True,
            "accepted_seed_voxel_counts_conserve_track_count": True,
            "all_recorded_seeds_resolved_to_active_closed_mask_support": True,
            "seed_mask_boundary_resolution_count": boundary_resolutions,
            "native_exclusion_violation_count": 0,
            "native_exclusion_gate_passed": True,
            "independent_densified_chord_exclusion_intersection_count": (
                densified_exclusion_intersection_count
            ),
            "independent_densified_chord_exclusion_first_track_index": (
                first_densified_exclusion_track_index
            ),
            "independent_densified_chord_exclusion_mismatch_fraction": (
                densified_exclusion_mismatch_fraction
            ),
            "independent_densified_chord_exclusion_mismatch_gate_passed": True,
            "exclusion_semantics": {
                "producer": "native_tckgen_high_resolution_path",
                "posthoc_native_gate": "tckedit_stored_vertices",
                "independent_consumer": "densified_straight_chords",
                "densified_contacts_are_boundary_diagnostics_not_native_violations": True,
            },
            "traversal_target_count_per_track_bounded": True,
            "fractional_first_entry_mass_conserved": True,
            "first_entry_reach_within_traversal_reach": True,
            "streamline_payload_sha256": payload_digest.hexdigest(),
            "assignment_sha256": assignment_digest.hexdigest(),
            "seed_voxel_assignment_sha256": seed_assignment_digest.hexdigest(),
        },
        "estimators": {
            "traversal": {
                "reach_any": reach_any,
                "mass": traversal_mass,
                "multi_hit_excess": multi_hit_excess,
                "per_target_hits": {
                    target: float(traversal_counts[:, index].sum())
                    for index, target in enumerate(target_ids)
                },
            },
            "first_entry": {
                "reach_any": first_reach_any,
                "mass": first_mass,
                "multi_hit_excess": (
                    first_mass / first_reach_any if first_reach_any else None
                ),
                "per_target_fractional_hits": {
                    target: float(first_entry_counts[:, index].sum())
                    for index, target in enumerate(target_ids)
                },
            },
        },
        "attempt_outcomes": {
            "traversal_accepted_target_reaching": reach_any,
            "traversal_accepted_no_target": accepted_total - reach_any,
            "first_entry_accepted_target_reaching": first_reach_any,
            "first_entry_accepted_no_target": accepted_total - first_reach_any,
            "rejected_or_unretained": configured_attempts - accepted_total,
            "traversal_zero_contribution": configured_attempts - reach_any,
            "first_entry_zero_contribution": configured_attempts - first_reach_any,
        },
        "streamline_accounting": {
            "configured_attempts": configured_attempts,
            "accepted_streamlines": accepted_total,
            "rejected_or_unretained": configured_attempts - accepted_total,
            "target_reaching_streamlines": reach_any,
            "target_free_accepted_streamlines": accepted_total - reach_any,
            "first_entry_reaching_streamlines": first_reach_any,
            "per_target_traversal_sums": {
                target: float(traversal_counts[:, index].sum())
                for index, target in enumerate(target_ids)
            },
            "per_target_first_entry_sums": {
                target: float(first_entry_counts[:, index].sum())
                for index, target in enumerate(target_ids)
            },
            "multi_hit_excess": multi_hit_excess,
        },
        "map_state": {
            "traversal": {
                "seed_voxels_with_hit": int(np.sum(traversal_state != 0)),
                "seed_voxels_no_hit": int(np.sum(traversal_state == 0)),
                "seed_voxels_unique_wta": int(np.sum(traversal_state == 1)),
                "seed_voxels_tied_wta": int(np.sum(traversal_state == 2)),
            },
            "first_entry": {
                "seed_voxels_with_hit": int(np.sum(first_state != 0)),
                "seed_voxels_no_hit": int(np.sum(first_state == 0)),
                "seed_voxels_unique_wta": int(np.sum(first_state == 1)),
                "seed_voxels_tied_wta": int(np.sum(first_state == 2)),
            },
        },
        "mean_accepted_track_length_mm": (
            track_length_sum / track_count if track_count else None
        ),
        "memory_contract": {
            "tck_loading": "nibabel_lazy_streamline_iterator",
            "seed_ledger": "monotone_group_stream_last_row_per_track",
            "retained_per_track_records": 0,
            "maximum_buffered_track_records": (
                classification_batch_size
                * (
                    maximum_inflight_batches
                    if classification_worker_processes
                    else 1
                )
            ),
            "parallel_batches_are_bounded": True,
            "retained_scientific_state": "one_row_per_declared_seed_voxel",
        },
    }
    if target_contract == DYNAMIC_TARGET_CONTRACT:
        metadata["target_contract"] = target_contract
        metadata["starts_per_voxel"] = starts_per_voxel
        metadata["parameters"].update(TWO_ARM_FIRST_ENTRY_POLICY)
        del metadata["integrity"]["fractional_first_entry_mass_conserved"]
        metadata["integrity"].update(
            first_entry_per_target_bounded_by_traversal=True,
            first_entry_reach_equals_traversal_reach=True,
            first_entry_mass_within_per_arm_bounds=True,
        )
    return TraversalAnalysisResult(
        target_ids=target_ids,
        seed_voxels=seed_voxels,
        attempts=attempts,
        accepted_counts=accepted_counts,
        traversal_counts=traversal_counts,
        first_entry_counts=first_entry_counts,
        traversal_labels=traversal_labels,
        traversal_state=traversal_state,
        traversal_ties=traversal_ties,
        first_entry_labels=first_labels,
        first_entry_state=first_state,
        first_entry_ties=first_ties,
        seed_shape=tuple(int(value) for value in seed_mask.data.shape),
        seed_affine=seed_mask.affine.copy(),
        metadata=metadata,
        track_length_summary=track_length_summary,
        track_length_histogram=track_length_histogram,
        target_contract=target_contract,
        starts_per_voxel=starts_per_voxel,
        target_reaching_counts=target_reaching_counts,
        target_free_accepted_counts=target_free_accepted_counts,
        first_entry_reaching_counts=first_entry_reaching_counts,
    )


def _dense(result: TraversalAnalysisResult, values: np.ndarray, dtype) -> np.ndarray:
    dense = np.zeros(result.seed_shape, dtype=dtype)
    voxels = result.seed_voxels
    dense[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = values
    return dense


def _write_nifti(
    path: Path, result: TraversalAnalysisResult, values: np.ndarray, dtype
) -> None:
    image = nib.Nifti1Image(
        _dense(result, values, dtype), result.seed_affine
    )
    image.set_qform(result.seed_affine, code=1)
    image.set_sform(result.seed_affine, code=1)
    nib.save(image, str(path))


def _bundle_ledger(root: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise AnalysisError(f"output bundle contains symlink: {path}")
        if path.is_file() and path.name != "complete.json":
            rows.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return rows


def write_traversal_outputs(
    result: TraversalAnalysisResult, output_dir: str | Path
) -> Path:
    """Atomically publish the complete v4 map bundle and final receipt."""

    destination = Path(output_dir)
    if destination.exists():
        raise AnalysisError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        native_gate = result.metadata.get("native_exclusion_gate")
        if not isinstance(native_gate, dict):
            raise AnalysisError("native exclusion gate is absent from result metadata")
        native_gate_source = Path(str(native_gate.get("evidence_directory", "")))
        validate_native_exclusion_gate_directory(native_gate_source, native_gate)
        shutil.copytree(
            native_gate_source,
            temporary / NATIVE_EXCLUSION_EVIDENCE_DIRECTORY,
        )
        state_dir = temporary / "state"
        state_dir.mkdir()
        manifest_rows = []
        estimator_counts = {
            "traversal": result.traversal_counts,
            "first_entry": result.first_entry_counts,
        }
        for estimator, counts in estimator_counts.items():
            hit_dir = temporary / estimator / "hits"
            probability_dir = temporary / estimator / "unit_probability"
            hit_dir.mkdir(parents=True)
            probability_dir.mkdir(parents=True)
            for index, target in enumerate(result.target_ids, start=1):
                hit_path = hit_dir / f"{target}.nii.gz"
                probability_path = probability_dir / f"{target}.nii.gz"
                _write_nifti(
                    hit_path, result, counts[:, index - 1], np.float32
                )
                _write_nifti(
                    probability_path,
                    result,
                    counts[:, index - 1] / result.attempts,
                    np.float32,
                )
                manifest_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "estimator": estimator,
                        "target_id": target,
                        "index": index,
                        "hit_map": hit_path.relative_to(temporary).as_posix(),
                        "hit_map_sha256": _sha256(hit_path),
                        "unit_probability_map": probability_path.relative_to(
                            temporary
                        ).as_posix(),
                        "unit_probability_map_sha256": _sha256(probability_path),
                        "denominator": result.starts_per_voxel,
                    }
                )

        _write_nifti(
            state_dir / "accepted_counts.nii.gz",
            result,
            result.accepted_counts,
            np.int32,
        )
        _write_nifti(
            state_dir / "accepted_over_attempts.nii.gz",
            result,
            result.accepted_counts / result.attempts,
            np.float32,
        )
        if result.target_contract == DYNAMIC_TARGET_CONTRACT:
            for field in (
                "target_reaching_counts",
                "target_free_accepted_counts",
                "first_entry_reaching_counts",
            ):
                _write_nifti(
                    state_dir / f"{field}.nii.gz",
                    result,
                    np.asarray(getattr(result, field)),
                    np.int32,
                )
        for estimator, labels, state in (
            ("traversal", result.traversal_labels, result.traversal_state),
            ("first_entry", result.first_entry_labels, result.first_entry_state),
        ):
            _write_nifti(
                state_dir / f"{estimator}_wta_labels.nii.gz",
                result,
                labels,
                np.int16,
            )
            _write_nifti(
                state_dir / f"{estimator}_assignment_state.nii.gz",
                result,
                state,
                np.uint8,
            )

        with (temporary / "target_manifest.tsv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(manifest_rows[0]),
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        (temporary / "assignment_state_codebook.json").write_text(
            json.dumps(
                {
                    "wta_labels": {
                        "0": "unassigned_no_hit_or_tie",
                        **{
                            str(index): target
                            for index, target in enumerate(result.target_ids, start=1)
                        },
                    },
                    "assignment_state": {"0": "no_hit", "1": "unique", "2": "tie"},
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        npz_arrays: dict[str, np.ndarray] = {
            "schema_version": np.asarray(NPZ_SCHEMA_VERSION),
            "target_ids": np.asarray(result.target_ids),
            "seed_voxels": result.seed_voxels,
            "attempts": result.attempts,
            "accepted_counts": result.accepted_counts,
            "traversal_counts": result.traversal_counts,
            "first_entry_counts": result.first_entry_counts,
            "traversal_labels": result.traversal_labels,
            "traversal_state": result.traversal_state,
            "traversal_ties": result.traversal_ties,
            "first_entry_labels": result.first_entry_labels,
            "first_entry_state": result.first_entry_state,
            "first_entry_ties": result.first_entry_ties,
        }
        if result.target_contract == DYNAMIC_TARGET_CONTRACT:
            npz_arrays.update(
                target_reaching_counts=np.asarray(result.target_reaching_counts),
                target_free_accepted_counts=np.asarray(
                    result.target_free_accepted_counts
                ),
                first_entry_reaching_counts=np.asarray(
                    result.first_entry_reaching_counts
                ),
            )
        with (temporary / "seed_maps.npz").open("wb") as handle:
            np.savez_compressed(handle, **npz_arrays)

        expected_policy = _estimator_policy_for_contract(result.target_contract)
        summary = dict(result.metadata)
        if (
            "estimator_policy" in summary
            and summary["estimator_policy"] != expected_policy
        ):
            raise AnalysisError(
                "result metadata estimator policy differs from target contract"
            )
        summary["estimator_policy"] = dict(expected_policy)
        summary["output_manifest"] = {
            "target_manifest": "target_manifest.tsv",
            "seed_maps": "seed_maps.npz",
            "state_directory": "state",
            "estimators": ["traversal", "first_entry"],
            "native_exclusion_gate": NATIVE_EXCLUSION_EVIDENCE_DIRECTORY,
        }
        (temporary / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        ledger = _bundle_ledger(temporary)
        complete = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "status": "complete",
            "identity": result.metadata["identity"],
            "source": result.metadata["source"],
            "producer_sources": result.metadata["producer_sources"],
            "estimator_policy": dict(expected_policy),
            "files": ledger,
            "files_sha256": _canonical_sha256(ledger),
        }
        (temporary / "complete.json").write_text(
            json.dumps(complete, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        normalize_shared_output_tree(temporary)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def verify_traversal_bundle(
    path: str | Path, *, require_frozen: bool = False
) -> dict:
    root = Path(path)
    receipt = _read_json(root / "complete.json", "traversal output receipt")
    if (
        receipt.get("schema_version")
        != RECEIPT_SCHEMA_VERSION
        or receipt.get("status") != "complete"
    ):
        raise AnalysisError("traversal output receipt is not complete")
    expected = receipt.get("files")
    actual = _bundle_ledger(root)
    if expected != actual or receipt.get("files_sha256") != _canonical_sha256(actual):
        raise AnalysisError("traversal output bundle differs from its receipt")
    summary = _read_json(root / "summary.json", "traversal summary")
    if summary.get("schema_version") != SCHEMA_VERSION:
        raise AnalysisError("traversal summary schema differs")
    # Bundles without the dynamic keys are frozen and keep their existing checks.
    target_contract = summary.get("target_contract", FROZEN_TARGET_CONTRACT)
    if target_contract not in TARGET_CONTRACTS:
        raise AnalysisError("traversal summary target contract differs")
    if require_frozen and target_contract != FROZEN_TARGET_CONTRACT:
        raise AnalysisError(
            f"traversal bundle has target contract {target_contract!r}, "
            "expected frozen-thalamus"
        )
    if target_contract == DYNAMIC_TARGET_CONTRACT:
        if "starts_per_voxel" not in summary:
            raise AnalysisError("dynamic traversal summary lacks starts per voxel")
        starts_per_voxel = _validate_starts_per_voxel(
            summary["starts_per_voxel"], target_contract
        )
        _validate_target_ids(summary.get("target_ids", ()), target_contract)
        if summary.get("configured_attempt_count") != (
            summary.get("declared_seed_voxel_count", -1) * starts_per_voxel
        ):
            raise AnalysisError("traversal summary attempt denominator differs")
    expected_policy = _estimator_policy_for_contract(target_contract)
    if (
        target_contract == DYNAMIC_TARGET_CONTRACT
        or "estimator_policy" in summary
        or "estimator_policy" in receipt
    ):
        if (
            summary.get("estimator_policy") != expected_policy
            or receipt.get("estimator_policy") != expected_policy
        ):
            raise AnalysisError("traversal estimator policy differs from contract")
    if "streamline_accounting" in summary:
        accounting = summary["streamline_accounting"]
        if not isinstance(accounting, dict) or set(accounting) != {
            "configured_attempts",
            "accepted_streamlines",
            "rejected_or_unretained",
            "target_reaching_streamlines",
            "target_free_accepted_streamlines",
            "first_entry_reaching_streamlines",
            "per_target_traversal_sums",
            "per_target_first_entry_sums",
            "multi_hit_excess",
        }:
            raise AnalysisError("traversal streamline accounting schema differs")
        if (
            accounting["configured_attempts"] != summary.get("configured_attempt_count")
            or accounting["accepted_streamlines"] != summary.get("track_count")
            or accounting["rejected_or_unretained"] < 0
            or accounting["target_free_accepted_streamlines"] < 0
            or accounting["rejected_or_unretained"]
            != accounting["configured_attempts"] - accounting["accepted_streamlines"]
            or accounting["target_free_accepted_streamlines"]
            != accounting["accepted_streamlines"]
            - accounting["target_reaching_streamlines"]
            or not 0
            <= accounting["first_entry_reaching_streamlines"]
            <= accounting["target_reaching_streamlines"]
            or (
                target_contract == DYNAMIC_TARGET_CONTRACT
                and accounting["first_entry_reaching_streamlines"]
                != accounting["target_reaching_streamlines"]
            )
        ):
            raise AnalysisError("traversal streamline accounting totals do not conserve")
        expected_targets = set(summary.get("target_ids", ()))
        trav_sums = accounting["per_target_traversal_sums"]
        first_sums = accounting["per_target_first_entry_sums"]
        if (
            not isinstance(trav_sums, dict)
            or not isinstance(first_sums, dict)
            or set(trav_sums) != expected_targets
            or set(first_sums) != expected_targets
            or any(
                not (0.0 <= float(first_sums[t]) <= float(trav_sums[t]) + 1.0e-9)
                for t in expected_targets
            )
        ):
            raise AnalysisError(
                "traversal streamline accounting per-target sums are invalid"
            )
    native_gate = summary.get("native_exclusion_gate")
    if not isinstance(native_gate, dict):
        raise AnalysisError("traversal summary lacks the native exclusion gate")
    validate_native_exclusion_gate_directory(
        root / NATIVE_EXCLUSION_EVIDENCE_DIRECTORY,
        native_gate,
    )
    integrity = summary.get("integrity")
    parameters = summary.get("parameters")
    count = native_gate.get("input_track_count")
    chord_count = (
        integrity.get(
            "independent_densified_chord_exclusion_intersection_count"
        )
        if isinstance(integrity, dict)
        else None
    )
    chord_fraction = (
        integrity.get(
            "independent_densified_chord_exclusion_mismatch_fraction"
        )
        if isinstance(integrity, dict)
        else None
    )
    if (
        not isinstance(integrity, dict)
        or not isinstance(parameters, dict)
        or parameters.get("exclusion_boundary_mismatch_maximum_fraction")
        != EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX
        or integrity.get("native_exclusion_violation_count") != 0
        or integrity.get("native_exclusion_gate_passed") is not True
        or integrity.get(
            "independent_densified_chord_exclusion_mismatch_gate_passed"
        )
        is not True
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count != summary.get("track_count")
        or isinstance(chord_count, bool)
        or not isinstance(chord_count, int)
        or not 0 <= chord_count <= count
        or isinstance(chord_fraction, bool)
        or not isinstance(chord_fraction, (int, float))
        or not math.isclose(
            float(chord_fraction),
            chord_count / float(count) if count else 0.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or float(chord_fraction) > EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX
    ):
        raise AnalysisError("traversal exclusion boundary evidence differs")
    producer = summary.get("producer")
    producer_source = producer.get("source") if isinstance(producer, dict) else None
    producer_sources = summary.get("producer_sources")
    if (
        receipt.get("identity") != summary.get("identity")
        or receipt.get("source") != summary.get("source")
        or receipt.get("producer_sources") != producer_sources
        or producer_sources != {"traversal": producer_source}
    ):
        raise AnalysisError(
            "traversal receipt identity/producer/source differs from summary"
        )
    return summary
