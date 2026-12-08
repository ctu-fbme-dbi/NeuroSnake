"""Streaming TCK/seed-ledger analysis into dense seed-voxel aggregates."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np

from .constants import (
    AnalysisError,
    DEFAULT_CORE_TIE_TOLERANCE_MM,
    DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM,
    DEFAULT_SEED_VERTEX_TOLERANCE_MM,
    DEFAULT_TRACKING_STEP_MM,
    DYNAMIC_NPZ_SCHEMA_VERSION,
    DYNAMIC_SCHEMA_VERSION,
    DYNAMIC_TARGET_CONTRACT,
    FROZEN_TARGET_CONTRACT,
    MAX_VOXEL_STEP,
    NPZ_SCHEMA_VERSION,
    SCHEMA_VERSION,
    STARTS_PER_VOXEL,
    TARGET_IDS,
)
from .ledger import AcceptedSeedStream
from .masks import NearestNonOverlapCore, load_mask
from .streaming import MaskMembershipStack, classify_p3_streamline


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _input_file_record(path: str, role: str) -> dict[str, object]:
    candidate = Path(path)
    resolved = candidate.resolve(strict=True)
    if candidate.is_symlink() or resolved.is_symlink() or not resolved.is_file():
        raise AnalysisError(
            f"P3 postanalysis input must be a regular non-symlink file: {path}"
        )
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


@dataclass
class AnalysisResult:
    target_ids: tuple[str, ...]
    npz_schema_version: str
    seed_voxels: np.ndarray
    target_counts: np.ndarray
    target_arc_sums_mm: np.ndarray
    attempts: np.ndarray
    accepted_counts: np.ndarray
    nearest_core_target_counts: np.ndarray
    nearest_core_arc_sums_mm: np.ndarray
    conditional_proportions: np.ndarray
    wta_label_index: np.ndarray
    wta_state: np.ndarray
    wta_tied_targets: np.ndarray
    seed_shape: tuple[int, int, int]
    seed_affine: np.ndarray
    seed_mask_path: str
    metadata: dict[str, Any]


class RunningSummary:
    def __init__(self) -> None:
        self.count = 0
        self.nonfinite_count = 0
        self.total = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def update(self, value: float) -> None:
        numeric = float(value)
        if not math.isfinite(numeric):
            self.nonfinite_count += 1
            return
        self.count += 1
        self.total += numeric
        self.minimum = min(self.minimum, numeric)
        self.maximum = max(self.maximum, numeric)

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "finite_count": self.count,
            "nonfinite_count": self.nonfinite_count,
            "minimum": self.minimum if self.count else None,
            "mean": self.total / self.count if self.count else None,
            "maximum": self.maximum if self.count else None,
        }


class StreamingHistogram:
    """Explicit fixed-edge histogram with a final overflow bin."""

    def __init__(self, edges: Sequence[float]):
        values = np.asarray(edges, dtype=np.float64)
        if (
            values.ndim != 1
            or len(values) < 2
            or not np.all(np.isfinite(values))
            or values[0] != 0.0
            or not np.all(np.diff(values) > 0)
        ):
            raise AnalysisError(
                "length histogram edges must be finite, strictly increasing, "
                "start at zero, and contain at least two values"
            )
        self.edges = values
        self.counts = np.zeros(len(values), dtype=np.int64)

    def update(self, value: float) -> None:
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0:
            raise AnalysisError("histogram values must be finite and non-negative")
        index = int(np.searchsorted(self.edges, numeric, side="right") - 1)
        index = min(index, len(self.counts) - 1)
        self.counts[index] += 1

    def to_dict(self) -> dict[str, object]:
        bins = [
            {
                "lower_inclusive_mm": float(self.edges[index]),
                "upper_exclusive_mm": float(self.edges[index + 1]),
                "count": int(self.counts[index]),
            }
            for index in range(len(self.edges) - 1)
        ]
        return {
            "edges_mm": self.edges.tolist(),
            "finite_bins": bins,
            "overflow": {
                "lower_inclusive_mm": float(self.edges[-1]),
                "count": int(self.counts[-1]),
            },
            "total_count": int(np.sum(self.counts)),
        }


class WeightedStreamingHistogram:
    """Fixed-edge histogram for conserved fractional target-hit mass."""

    def __init__(self, edges: Sequence[float]):
        validated = StreamingHistogram(edges)
        self.edges = validated.edges
        self.mass = np.zeros(len(self.edges), dtype=np.float64)

    def update(self, value: float, weight: float) -> None:
        numeric = float(value)
        numeric_weight = float(weight)
        if not math.isfinite(numeric) or numeric < 0:
            raise AnalysisError("histogram values must be finite and non-negative")
        if not math.isfinite(numeric_weight) or numeric_weight < 0:
            raise AnalysisError("histogram weights must be finite and non-negative")
        index = int(np.searchsorted(self.edges, numeric, side="right") - 1)
        index = min(index, len(self.mass) - 1)
        self.mass[index] += numeric_weight

    def to_dict(self) -> dict[str, object]:
        bins = [
            {
                "lower_inclusive_mm": float(self.edges[index]),
                "upper_exclusive_mm": float(self.edges[index + 1]),
                "fractional_hit_mass": float(self.mass[index]),
            }
            for index in range(len(self.edges) - 1)
        ]
        return {
            "edges_mm": self.edges.tolist(),
            "finite_bins": bins,
            "overflow": {
                "lower_inclusive_mm": float(self.edges[-1]),
                "fractional_hit_mass": float(self.mass[-1]),
            },
            "total_fractional_hit_mass": float(np.sum(self.mass)),
        }


def _tck_count(tck_file: object) -> int:
    value = tck_file.header.get("count")
    if value is None:
        raise AnalysisError("TCK header has no streamline count")
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise AnalysisError(f"invalid TCK header count {value!r}") from exc
    if count < 0:
        raise AnalysisError("negative TCK header count")
    return count


def _validate_target_paths(
    target_paths: Mapping[str, str], target_contract: str
) -> tuple[tuple[str, ...], dict[str, str]]:
    supplied = {str(key): str(value) for key, value in target_paths.items()}
    if target_contract == FROZEN_TARGET_CONTRACT:
        target_ids = TARGET_IDS
    elif target_contract == DYNAMIC_TARGET_CONTRACT:
        target_ids = tuple(supplied)
        if len(target_ids) < 1:
            raise AnalysisError(
                "dynamic target contract requires at least one ordered target"
            )
        invalid = [
            target
            for target in target_ids
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", target) is None
        ]
        if invalid:
            raise AnalysisError(
                "dynamic target IDs must be safe non-path tokens; "
                f"invalid={invalid}"
            )
    else:
        raise AnalysisError(f"unsupported target contract: {target_contract!r}")
    if target_contract == FROZEN_TARGET_CONTRACT and set(supplied) != set(target_ids):
        missing = sorted(set(TARGET_IDS) - set(supplied))
        extra = sorted(set(supplied) - set(TARGET_IDS))
        raise AnalysisError(
            "target paths must contain exactly the frozen target IDs; "
            f"missing={missing}, extra={extra}"
        )
    return target_ids, {target: supplied[target] for target in target_ids}


def _wta(
    target_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_total = np.sum(target_counts, axis=1)
    no_hit = row_total == 0.0
    maximum = np.max(target_counts, axis=1)
    tied_targets = target_counts == maximum[:, None]
    tied_targets[no_hit] = False
    tie_count = np.sum(tied_targets, axis=1)
    tie = (~no_hit) & (tie_count > 1)
    unique = (~no_hit) & (~tie)
    labels = np.full(len(target_counts), -1, dtype=np.int16)
    labels[tie] = -2
    labels[unique] = np.argmax(target_counts[unique], axis=1).astype(np.int16)
    state = np.zeros(len(target_counts), dtype=np.uint8)
    state[unique] = 1
    state[tie] = 2
    return labels, state, tied_targets


def analyze_p3(
    *,
    tck_path: str,
    seeds_path: str,
    seed_mask_path: str,
    midline_mask_path: str,
    target_paths: Mapping[str, str],
    target_contract: str = FROZEN_TARGET_CONTRACT,
    length_histogram_edges_mm: Sequence[float],
    max_voxel_step: float = MAX_VOXEL_STEP,
    tracking_step_mm: float = DEFAULT_TRACKING_STEP_MM,
    seed_vertex_tolerance_mm: float = DEFAULT_SEED_VERTEX_TOLERANCE_MM,
    seed_mask_boundary_tolerance_mm: float = (
        DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM
    ),
    core_tie_tolerance_mm: float = DEFAULT_CORE_TIE_TOLERANCE_MM,
) -> AnalysisResult:
    """Analyze one production P3 run in track-count-independent memory.

    The only retained scientific state is one row per declared seed voxel.
    Streamlines and accepted seed rows are consumed together and discarded.
    """

    if not 0 < max_voxel_step <= MAX_VOXEL_STEP:
        raise AnalysisError(
            f"max voxel step must be in (0, {MAX_VOXEL_STEP}]"
        )
    for value, name, allow_zero in (
        (tracking_step_mm, "tracking step", False),
        (seed_vertex_tolerance_mm, "seed vertex tolerance", True),
        (
            seed_mask_boundary_tolerance_mm,
            "seed-mask boundary tolerance",
            True,
        ),
        (core_tie_tolerance_mm, "core tie tolerance", True),
    ):
        if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            qualifier = "non-negative" if allow_zero else "positive"
            raise AnalysisError(f"{name} must be finite and {qualifier}")
    target_ids, ordered_paths = _validate_target_paths(
        target_paths, target_contract
    )
    input_file_ledger = [
        _input_file_record(tck_path, "tck"),
        _input_file_record(seeds_path, "output_seeds"),
        _input_file_record(seed_mask_path, "seed_mask_nifti"),
        _input_file_record(midline_mask_path, "midline_nifti"),
        *(
            _input_file_record(ordered_paths[target_id], f"target:{target_id}")
            for target_id in target_ids
        ),
    ]
    seed_mask = load_mask(seed_mask_path, "seed")
    midline = load_mask(midline_mask_path, "midline")
    targets = [
        load_mask(ordered_paths[target], target) for target in target_ids
    ]
    seed_voxels = np.argwhere(seed_mask.data).astype(np.int32)
    if len(seed_voxels) == 0:
        raise AnalysisError("declared seed mask is empty")
    seed_lookup = {
        tuple(int(value) for value in voxel): index
        for index, voxel in enumerate(seed_voxels)
    }
    row_count = len(seed_voxels)
    target_count = len(target_ids)
    target_counts = np.zeros((row_count, target_count), dtype=np.float64)
    arc_sums = np.zeros_like(target_counts)
    core_counts = np.zeros_like(target_counts)
    core_arc_sums = np.zeros_like(target_counts)
    accepted_counts = np.zeros(row_count, dtype=np.int64)
    attempts = np.full(row_count, STARTS_PER_VOXEL, dtype=np.int32)
    core_index = NearestNonOverlapCore(targets)
    membership_stack = MaskMembershipStack([midline, *targets])

    track_length_histogram = StreamingHistogram(length_histogram_edges_mm)
    core_valid_length_histogram = StreamingHistogram(
        length_histogram_edges_mm
    )
    first_hit_arc_histogram = StreamingHistogram(length_histogram_edges_mm)
    target_first_hit_histograms = [
        WeightedStreamingHistogram(length_histogram_edges_mm)
        for _ in target_ids
    ]
    track_length_summary = RunningSummary()
    first_hit_arc_summary = RunningSummary()
    terminal_distance_summary = RunningSummary()
    nearest_core_distance_summary = RunningSummary()
    reasons: Counter[str] = Counter()
    exact_terminal_target_counts = np.zeros(target_count, dtype=np.int64)
    tolerant_terminal_target_counts = np.zeros(target_count, dtype=np.int64)
    diagnostics: Counter[str] = Counter()
    payload_digest = hashlib.sha256()
    assignment_digest = hashlib.sha256()
    seed_assignment_digest = hashlib.sha256()

    tck_file = nib.streamlines.load(tck_path, lazy_load=True)
    track_count = _tck_count(tck_file)
    iterated_count = 0
    with AcceptedSeedStream(seeds_path, track_count) as seed_stream:
        for track_index, raw_streamline in enumerate(
            tck_file.tractogram.streamlines
        ):
            if track_index >= track_count:
                raise AnalysisError(
                    f"TCK contains more streamlines than header count {track_count}"
                )
            iterated_count += 1
            streamline = np.asarray(raw_streamline, dtype=np.float64)
            if (
                streamline.ndim != 2
                or streamline.shape[1] != 3
                or len(streamline) == 0
                or not np.all(np.isfinite(streamline))
            ):
                raise AnalysisError(
                    f"track {track_index} is not a finite non-empty Nx3 streamline"
                )
            payload_digest.update(
                struct.pack("<qq", track_index, len(streamline))
            )
            payload_digest.update(
                np.asarray(streamline, dtype="<f8").tobytes(order="C")
            )
            seed = seed_stream.next_for_track(track_index)
            if seed.seed_index >= len(streamline):
                raise AnalysisError(
                    f"Seed_index {seed.seed_index} is out of bounds for track "
                    f"{track_index} with {len(streamline)} vertices"
                )
            seed_xyz = np.asarray(seed.xyz, dtype=np.float64)
            vertex_error = float(
                np.linalg.norm(streamline[seed.seed_index] - seed_xyz)
            )
            if vertex_error > seed_vertex_tolerance_mm:
                raise AnalysisError(
                    f"track {track_index} seed XYZ differs from the stored seed "
                    f"vertex by {vertex_error:.9g} mm"
                )
            seed_voxel, seed_boundary_resolved = (
                seed_mask.resolve_active_index(
                    seed_xyz, seed_mask_boundary_tolerance_mm
                )
            )
            row_index = seed_lookup.get(seed_voxel)
            if row_index is None:
                raise AnalysisError(
                    f"track {track_index} recorded seed lies outside the seed mask"
                )
            diagnostics["seed_mask_boundary_resolution_count"] += int(
                seed_boundary_resolved
            )
            seed_assignment_digest.update(
                struct.pack("<qiii", track_index, *seed_voxel)
            )
            accepted_counts[row_index] += 1
            event = classify_p3_streamline(
                streamline,
                seed_index=seed.seed_index,
                midline=midline,
                targets=targets,
                max_voxel_step=max_voxel_step,
                tracking_step_mm=tracking_step_mm,
                membership_stack=membership_stack,
            )
            reasons[event.core_reason] += 1
            diagnostics["union_hit_count"] += int(event.has_union)
            diagnostics["midline_any_count"] += int(event.any_midline)
            diagnostics["midline_before_union_count"] += int(
                event.midline_before_union
            )
            diagnostics["core_valid_count"] += int(event.core_valid)
            diagnostics["terminal_exact_union_count"] += int(
                bool(event.terminal_target_indices)
            )
            diagnostics["tolerant_termination_count"] += int(
                bool(event.tolerant_terminal_target_indices)
            )
            diagnostics["first_union_final_segment_count"] += int(
                event.first_union_on_final_segment
            )
            strict_stored_valid = (
                event.core_valid
                and bool(event.terminal_target_indices)
                and event.first_union_on_final_segment
            )
            tolerant_core_valid = (
                event.core_valid
                and bool(event.tolerant_terminal_target_indices)
            )
            diagnostics["strict_stored_representation_valid_count"] += int(
                strict_stored_valid
            )
            diagnostics["step_tolerant_core_valid_count"] += int(
                tolerant_core_valid
            )
            diagnostics["overlapping_first_union_count"] += int(
                len(event.first_target_indices) > 1
            )
            diagnostics["one_point_track_count"] += int(len(streamline) == 1)
            track_length_histogram.update(event.length_mm)
            track_length_summary.update(event.length_mm)
            terminal_distance_summary.update(
                event.terminal_minimum_distance_mm
            )
            for target_index in event.terminal_target_indices:
                exact_terminal_target_counts[target_index] += 1
            for target_index in event.tolerant_terminal_target_indices:
                tolerant_terminal_target_counts[target_index] += 1
            if event.first_hit_arc_mm is not None:
                first_hit_arc_histogram.update(event.first_hit_arc_mm)
                first_hit_arc_summary.update(event.first_hit_arc_mm)

            assignment_text = event.core_reason
            if event.core_valid:
                if (
                    event.first_hit_arc_mm is None
                    or event.first_hit_point is None
                    or not event.first_target_indices
                ):
                    raise AnalysisError(
                        "internal error: valid P3 event lacks a first hit"
                    )
                weight = 1.0 / float(len(event.first_target_indices))
                for target_index in event.first_target_indices:
                    target_counts[row_index, target_index] += weight
                    arc_sums[row_index, target_index] += (
                        weight * event.first_hit_arc_mm
                    )
                    target_first_hit_histograms[target_index].update(
                        event.first_hit_arc_mm, weight
                    )
                core_valid_length_histogram.update(event.length_mm)
                assignment_text += ":" + ",".join(
                    target_ids[index] for index in event.first_target_indices
                )
                choice = core_index.query(
                    event.first_hit_point,
                    tie_tolerance_mm=core_tie_tolerance_mm,
                )
                if choice.selected_index is None:
                    diagnostics["nearest_core_unavailable_count"] += 1
                else:
                    core_counts[row_index, choice.selected_index] += 1.0
                    core_arc_sums[row_index, choice.selected_index] += (
                        event.first_hit_arc_mm
                    )
                    nearest_core_distance_summary.update(
                        float(choice.minimum_distance_mm)
                    )
                    diagnostics["nearest_core_tie_count"] += int(
                        len(choice.tied_indices) > 1
                    )
            assignment_digest.update(
                f"{track_index}\t{assignment_text}\n".encode("utf-8")
            )

        if iterated_count != track_count:
            raise AnalysisError(
                f"TCK header count {track_count} differs from iterated count "
                f"{iterated_count}"
            )
        seed_diagnostics = seed_stream.finish()

    if np.any(accepted_counts > attempts):
        offending = int(np.flatnonzero(accepted_counts > attempts)[0])
        raise AnalysisError(
            f"accepted count exceeds {STARTS_PER_VOXEL} attempts at seed row "
            f"{offending}"
        )
    if int(np.sum(accepted_counts)) != track_count:
        raise AnalysisError(
            "accepted seed-voxel counts do not conserve the TCK track count"
        )
    per_seed_primary_mass = np.sum(target_counts, axis=1)
    if np.any(per_seed_primary_mass > accepted_counts + 1.0e-8):
        offending = int(
            np.flatnonzero(
                per_seed_primary_mass > accepted_counts + 1.0e-8
            )[0]
        )
        raise AnalysisError(
            "fractional primary hit mass exceeds accepted tracks at seed row "
            f"{offending}"
        )
    expected_primary_mass = float(diagnostics["core_valid_count"])
    observed_primary_mass = float(np.sum(target_counts))
    if not math.isclose(
        expected_primary_mass, observed_primary_mass, rel_tol=0.0, abs_tol=1e-8
    ):
        raise AnalysisError("fractional first-hit allocation failed conservation")

    conditional = np.zeros_like(target_counts)
    row_mass = np.sum(target_counts, axis=1)
    np.divide(
        target_counts,
        row_mass[:, None],
        out=conditional,
        where=row_mass[:, None] > 0,
    )
    wta_label_index, wta_state, wta_tied_targets = _wta(target_counts)
    denominator = float(track_count) if track_count else 1.0
    metadata: dict[str, Any] = {
        "schema_version": (
            SCHEMA_VERSION
            if target_contract == FROZEN_TARGET_CONTRACT
            else DYNAMIC_SCHEMA_VERSION
        ),
        "policy": "P3-native-union-stop-unidirectional",
        "target_contract": target_contract,
        "target_ids": list(target_ids),
        "starts_per_declared_seed_voxel": STARTS_PER_VOXEL,
        "declared_seed_voxel_count": row_count,
        "track_count": track_count,
        "input_paths": {
            "tck": str(tck_path),
            "output_seeds": str(seeds_path),
            "seed_mask": str(seed_mask_path),
            "midline_mask": str(midline_mask_path),
            "targets": ordered_paths,
        },
        "input_file_ledger": input_file_ledger,
        "input_file_ledger_sha256": _canonical_sha256(input_file_ledger),
        "parameters": {
            "max_voxel_step": max_voxel_step,
            "tracking_step_mm": tracking_step_mm,
            "seed_vertex_tolerance_mm": seed_vertex_tolerance_mm,
            "seed_mask_boundary_tolerance_mm": (
                seed_mask_boundary_tolerance_mm
            ),
            "seed_mask_membership_rule": (
                "nearest-active-or-closed-voxel-support"
            ),
            "seed_mask_boundary_tie_rule": (
                "minimum-support-distance-then-centre-distance-then-lexicographic"
            ),
            "core_tie_tolerance_mm": core_tie_tolerance_mm,
            "first_hit_overlap_allocation": "fractional_1_over_k",
            "nearest_core_rule": (
                "nearest_nonoverlap_target_voxel_centre_world_mm"
            ),
            "nearest_core_tie_rule": "declared_target_order",
            "wta_tie_rule": "explicit_tie_state",
            "wta_tie_tolerance": 0.0,
            "mask_binarization": "nonzero",
            "no_smoothing": True,
            "no_endpoint_seed_attribution": True,
            "no_posthoc_minimum_length_derivation": True,
        },
        "seed_ledger": seed_diagnostics,
        "integrity": {
            "accepted_count_total": int(np.sum(accepted_counts)),
            "accepted_counts_within_attempt_contract": True,
            "accepted_seed_voxel_counts_conserve_track_count": True,
            "per_seed_primary_mass_within_accepted_counts": True,
            "fractional_primary_mass": observed_primary_mass,
            "fractional_primary_mass_conserved": True,
            "streamline_payload_sha256": payload_digest.hexdigest(),
            "assignment_sha256": assignment_digest.hexdigest(),
            "seed_voxel_assignment_sha256": (
                seed_assignment_digest.hexdigest()
            ),
            "all_recorded_seeds_resolved_to_active_closed_mask_support": True,
            "native_mif_audit": "caller_owned_not_computed",
        },
        "p3_diagnostics": {
            "seed_mask_boundary_resolution_count": int(
                diagnostics["seed_mask_boundary_resolution_count"]
            ),
            "seed_mask_boundary_resolution_fraction": (
                diagnostics["seed_mask_boundary_resolution_count"] / denominator
                if track_count
                else 0.0
            ),
            "union_hit_count": int(diagnostics["union_hit_count"]),
            "union_traversal_fraction": (
                diagnostics["union_hit_count"] / denominator
                if track_count
                else 1.0
            ),
            "midline_any_count": int(diagnostics["midline_any_count"]),
            "midline_avoidance_fraction": (
                (track_count - diagnostics["midline_any_count"]) / denominator
                if track_count
                else 1.0
            ),
            "midline_before_union_count": int(
                diagnostics["midline_before_union_count"]
            ),
            "core_valid_count": int(diagnostics["core_valid_count"]),
            "core_invariant_fraction": (
                diagnostics["core_valid_count"] / denominator
                if track_count
                else 1.0
            ),
            "terminal_exact_union_count": int(
                diagnostics["terminal_exact_union_count"]
            ),
            "terminal_exact_union_fraction": (
                diagnostics["terminal_exact_union_count"] / denominator
                if track_count
                else 1.0
            ),
            "tolerant_termination_count": int(
                diagnostics["tolerant_termination_count"]
            ),
            "tolerant_termination_fraction": (
                diagnostics["tolerant_termination_count"] / denominator
                if track_count
                else 1.0
            ),
            "tolerant_target_label_coverage_fraction": (
                diagnostics["tolerant_termination_count"] / denominator
                if track_count
                else 1.0
            ),
            "step_tolerant_core_valid_count": int(
                diagnostics["step_tolerant_core_valid_count"]
            ),
            "step_tolerant_core_valid_fraction": (
                diagnostics["step_tolerant_core_valid_count"] / denominator
                if track_count
                else 1.0
            ),
            "first_union_final_segment_count": int(
                diagnostics["first_union_final_segment_count"]
            ),
            "first_union_final_segment_fraction": (
                diagnostics["first_union_final_segment_count"] / denominator
                if track_count
                else 1.0
            ),
            "strict_stored_representation_valid_count": int(
                diagnostics["strict_stored_representation_valid_count"]
            ),
            "strict_stored_representation_valid_fraction": (
                diagnostics["strict_stored_representation_valid_count"]
                / denominator
                if track_count
                else 1.0
            ),
            "overlapping_first_union_count": int(
                diagnostics["overlapping_first_union_count"]
            ),
            "one_point_track_count": int(diagnostics["one_point_track_count"]),
            "reason_counts": dict(sorted(reasons.items())),
            "exact_terminal_target_counts": {
                target: int(exact_terminal_target_counts[index])
                for index, target in enumerate(target_ids)
            },
            "tolerant_terminal_target_counts": {
                target: int(tolerant_terminal_target_counts[index])
                for index, target in enumerate(target_ids)
            },
            "terminal_minimum_distance_mm": terminal_distance_summary.to_dict(),
        },
        "nearest_nonoverlap_core_sensitivity": {
            "core_voxel_counts": {
                target: core_index.core_voxel_counts[index]
                for index, target in enumerate(target_ids)
            },
            "assigned_count": int(np.sum(core_counts)),
            "unavailable_count": int(
                diagnostics["nearest_core_unavailable_count"]
            ),
            "distance_tie_count": int(diagnostics["nearest_core_tie_count"]),
            "selected_core_distance_mm": nearest_core_distance_summary.to_dict(),
        },
        "map_state": {
            "seed_voxels_with_hit": int(np.sum(wta_state != 0)),
            "seed_voxels_no_hit": int(np.sum(wta_state == 0)),
            "seed_voxels_unique_wta": int(np.sum(wta_state == 1)),
            "seed_voxels_tied_wta": int(np.sum(wta_state == 2)),
        },
        "short_track_histograms": {
            "stored_streamline_length_mm": track_length_histogram.to_dict(),
            "core_valid_stored_streamline_length_mm": (
                core_valid_length_histogram.to_dict()
            ),
            "first_hit_arc_mm": first_hit_arc_histogram.to_dict(),
            "primary_fractional_first_hit_arc_by_target": {
                target: target_first_hit_histograms[index].to_dict()
                for index, target in enumerate(target_ids)
            },
        },
        "summaries": {
            "stored_streamline_length_mm": track_length_summary.to_dict(),
            "first_hit_arc_mm": first_hit_arc_summary.to_dict(),
        },
        "memory_contract": {
            "tck_loading": "nibabel_lazy_streamline_iterator",
            "seed_ledger": "monotone_group_stream_last_row_per_track",
            "retained_per_track_records": 0,
            "retained_scientific_state": "one_row_per_declared_seed_voxel",
        },
    }
    return AnalysisResult(
        target_ids=target_ids,
        npz_schema_version=(
            NPZ_SCHEMA_VERSION
            if target_contract == FROZEN_TARGET_CONTRACT
            else DYNAMIC_NPZ_SCHEMA_VERSION
        ),
        seed_voxels=seed_voxels,
        target_counts=target_counts,
        target_arc_sums_mm=arc_sums,
        attempts=attempts,
        accepted_counts=accepted_counts,
        nearest_core_target_counts=core_counts,
        nearest_core_arc_sums_mm=core_arc_sums,
        conditional_proportions=conditional,
        wta_label_index=wta_label_index,
        wta_state=wta_state,
        wta_tied_targets=wta_tied_targets,
        seed_shape=tuple(int(value) for value in seed_mask.data.shape),
        seed_affine=seed_mask.affine.copy(),
        seed_mask_path=str(seed_mask_path),
        metadata=metadata,
    )
