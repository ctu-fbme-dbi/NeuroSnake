"""Per-streamline P3 mechanics without retaining a densified full path."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import nibabel as nib
import numpy as np

from .constants import AnalysisError
from .masks import Mask


@dataclass(frozen=True)
class P3Event:
    core_valid: bool
    core_reason: str
    has_union: bool
    first_target_indices: tuple[int, ...]
    first_hit_arc_mm: float | None
    first_hit_point: np.ndarray | None
    any_midline: bool
    midline_before_union: bool
    terminal_target_indices: tuple[int, ...]
    tolerant_terminal_target_indices: tuple[int, ...]
    terminal_minimum_distance_mm: float
    first_union_on_final_segment: bool
    length_mm: float


class MaskMembershipStack:
    """Sample aligned masks with one affine transform and one voxel gather.

    The fast path is used only when every mask has exactly the same shape,
    affine, and inverse affine. Otherwise methods delegate to the original
    per-mask operations. This makes the optimization semantics-preserving for
    aligned production masks and fail-safe for any future mixed-grid input.
    """

    def __init__(self, masks: Sequence[Mask]):
        if not masks:
            raise AnalysisError("mask membership stack requires masks")
        if len(masks) > 16:
            raise AnalysisError("mask membership stack supports at most 16 masks")
        self.masks = tuple(masks)
        reference = self.masks[0]
        self.fast_path = all(
            mask.data.shape == reference.data.shape
            and np.array_equal(mask.affine, reference.affine)
            and np.array_equal(mask.inverse_affine, reference.inverse_affine)
            for mask in self.masks[1:]
        )
        self._reference = reference
        self._bit_values = np.left_shift(
            np.uint16(1), np.arange(len(self.masks), dtype=np.uint16)
        )
        self._packed: np.ndarray | None = None
        if self.fast_path:
            packed = np.zeros(reference.data.shape, dtype=np.uint16)
            for bit_value, mask in zip(self._bit_values, self.masks):
                packed[mask.data] |= bit_value
            self._packed = packed

    @classmethod
    def reference(cls, masks: Sequence[Mask]) -> MaskMembershipStack:
        """Construct the original per-mask sampler for equivalence tests."""

        result = cls(masks)
        result.fast_path = False
        result._packed = None
        return result

    def membership(self, world_points: np.ndarray) -> np.ndarray:
        """Return one boolean membership column per mask."""

        points = np.asarray(world_points, dtype=np.float64)
        if points.size == 0:
            return np.zeros((0, len(self.masks)), dtype=bool)
        if not self.fast_path:
            return np.column_stack(
                [mask.membership(points) for mask in self.masks]
            )
        if self._packed is None:
            raise AnalysisError("internal error: packed mask stack is absent")
        voxel = nib.affines.apply_affine(
            self._reference.inverse_affine, points
        )
        index = np.floor(voxel + 0.5).astype(np.int64)
        shape = np.asarray(self._packed.shape, dtype=np.int64)
        inside = np.all((index >= 0) & (index < shape), axis=1)
        packed_values = np.zeros(len(index), dtype=np.uint16)
        if np.any(inside):
            valid = index[inside]
            packed_values[inside] = self._packed[
                valid[:, 0], valid[:, 1], valid[:, 2]
            ]
        return (
            np.bitwise_and(
                packed_values[:, None], self._bit_values[None, :]
            )
            != 0
        )

    def max_delta_voxel(self, delta: np.ndarray) -> float:
        """Return the reference implementation's maximum voxel displacement."""

        if self.fast_path:
            return float(
                np.max(
                    np.abs(
                        self._reference.inverse_affine[:3, :3].dot(delta)
                    )
                )
            )
        return max(
            float(np.max(np.abs(mask.inverse_affine[:3, :3].dot(delta))))
            for mask in self.masks
        )

def classify_p3_streamline(
    streamline: np.ndarray,
    *,
    seed_index: int,
    midline: Mask,
    targets: Sequence[Mask],
    max_voxel_step: float,
    tracking_step_mm: float,
    membership_stack: MaskMembershipStack | None = None,
) -> P3Event:
    """Classify one stored P3 path using the preflight's v2 core semantics."""

    vertices = np.asarray(streamline, dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) == 0
        or not np.all(np.isfinite(vertices))
    ):
        raise AnalysisError("streamline must be a finite non-empty Nx3 array")
    if seed_index < 0 or seed_index >= len(vertices):
        raise AnalysisError("seed index is outside the streamline")
    if not math.isfinite(max_voxel_step) or max_voxel_step <= 0:
        raise AnalysisError("max voxel step must be finite and positive")
    if not math.isfinite(tracking_step_mm) or tracking_step_mm <= 0:
        raise AnalysisError("tracking step must be finite and positive")

    stored_length_mm = (
        float(np.sum(np.linalg.norm(np.diff(vertices, axis=0), axis=1)))
        if len(vertices) > 1
        else 0.0
    )
    path = vertices[seed_index:]
    sampler = membership_stack or MaskMembershipStack([midline, *targets])
    expected_masks = (midline, *targets)
    if len(sampler.masks) != len(expected_masks) or any(
        observed is not expected
        for observed, expected in zip(sampler.masks, expected_masks)
    ):
        raise AnalysisError("mask membership stack differs from classifier masks")
    cumulative_arc = 0.0
    sample_ordinal = 0
    initial = path[0:1]
    initial_membership = sampler.membership(initial)[0]
    initial_midline = bool(initial_membership[0])
    initial_targets = initial_membership[1:]
    any_midline = initial_midline
    first_midline_ordinal: int | None = 0 if initial_midline else None
    first_union_ordinal: int | None = 0 if np.any(initial_targets) else None
    first_union_segment = -1 if first_union_ordinal is not None else None
    first_hit_point = (
        np.asarray(path[0], dtype=np.float64).copy()
        if first_union_ordinal is not None
        else None
    )
    first_targets = (
        tuple(int(index) for index in np.flatnonzero(initial_targets))
        if first_union_ordinal is not None
        else ()
    )
    first_hit_arc = 0.0 if first_union_ordinal is not None else None

    for segment_index in range(max(0, len(path) - 1)):
        start = path[segment_index]
        finish = path[segment_index + 1]
        delta = finish - start
        segment_length = float(np.linalg.norm(delta))
        max_delta_voxel = sampler.max_delta_voxel(delta)
        step_count = max(
            1, int(math.ceil(max_delta_voxel / max_voxel_step))
        )
        fractions = (
            np.arange(1, step_count + 1, dtype=np.float64)
            / float(step_count)
        )
        points = start[None, :] + fractions[:, None] * delta[None, :]
        sampled_membership = sampler.membership(points)
        midline_membership = sampled_membership[:, 0]
        target_membership = sampled_membership[:, 1:]
        if np.any(midline_membership):
            any_midline = True
            if first_midline_ordinal is None:
                first_midline_ordinal = (
                    sample_ordinal
                    + 1
                    + int(np.flatnonzero(midline_membership)[0])
                )
        if first_union_ordinal is None:
            union = np.any(target_membership, axis=1)
            if np.any(union):
                local_index = int(np.flatnonzero(union)[0])
                first_union_ordinal = sample_ordinal + 1 + local_index
                first_union_segment = segment_index
                first_hit_point = np.asarray(
                    points[local_index], dtype=np.float64
                ).copy()
                first_targets = tuple(
                    int(index)
                    for index in np.flatnonzero(
                        target_membership[local_index]
                    )
                )
                first_hit_arc = (
                    cumulative_arc
                    + float(fractions[local_index]) * segment_length
                )
        sample_ordinal += step_count
        cumulative_arc += segment_length

    endpoint = path[-1:]
    terminal_membership = sampler.membership(endpoint)[0, 1:]
    terminal_targets = tuple(
        int(index) for index in np.flatnonzero(terminal_membership)
    )
    terminal_distances = [
        target.distance_to_mask_mm(path[-1], tracking_step_mm)
        for target in targets
    ]
    tolerant_targets = tuple(
        index
        for index, distance in enumerate(terminal_distances)
        if distance <= tracking_step_mm + 1.0e-9
    )
    terminal_minimum_distance = min(terminal_distances)
    midline_before = (
        first_midline_ordinal is not None
        and (
            first_union_ordinal is None
            or first_midline_ordinal < first_union_ordinal
        )
    )
    if seed_index != 0:
        core_valid = False
        reason = "seed_not_unidirectional_start"
    elif first_union_ordinal is None:
        core_valid = False
        reason = "no_union_hit"
    elif any_midline:
        core_valid = False
        reason = "midline_anywhere"
    else:
        core_valid = True
        reason = "ok"
    return P3Event(
        core_valid=core_valid,
        core_reason=reason,
        has_union=first_union_ordinal is not None,
        first_target_indices=first_targets,
        first_hit_arc_mm=first_hit_arc,
        first_hit_point=first_hit_point,
        any_midline=any_midline,
        midline_before_union=midline_before,
        terminal_target_indices=terminal_targets,
        tolerant_terminal_target_indices=tolerant_targets,
        terminal_minimum_distance_mm=terminal_minimum_distance,
        first_union_on_final_segment=(
            first_union_segment is not None
            and first_union_segment == len(path) - 2
        ),
        length_mm=stored_length_mm,
    )


@dataclass(frozen=True)
class TraversalEvent:
    """One streamline scored as a traversal sample.

    This is the ProbtrackX-comparable estimator. Where P3 asks *which target
    did this path enter first*, traversal asks *which targets did this path
    cross at all* — the question ProbtrackX classification answers. A path is
    counted at most once per target, so the values are independent per-target
    indicators and do not form a composition.

    ``first_target_weights`` aligns with ``first_target_indices``. In forward
    mode these are the frozen P3 fractional hits. In both-arm mode they are
    the per-target maximum of each arm's fractional earliest hits, not a
    fractional split over the union of targets. ``first_hit_arc_mm`` is the
    nearest first hit along either scored arm (forward only in frozen mode).

    Traversal requires untruncated bidirectional tractography. It cannot be
    computed from retained P3 output, which was written with ``-stop`` and
    unidirectional seeding, so the later target intersections and the second
    arm were never generated.
    """

    traversed_target_indices: tuple[int, ...]
    reach_any: bool
    first_target_indices: tuple[int, ...]
    first_hit_arc_mm: float | None
    any_midline: bool
    length_mm: float
    first_target_weights: tuple[float, ...] = ()


def _classify_two_arm_traversal(
    vertices: np.ndarray,
    seed_index: int,
    sampler: MaskMembershipStack,
    max_voxel_step: float,
) -> TraversalEvent:
    """Sample both arms outward, sharing samples between the two estimators.

    Outward sampling for *both* readouts is important: reversing a chord's
    interpolation can round a boundary sample into a different voxel. Swapping
    the stored vertex order must only swap the two identically sampled arms.
    """

    initial = sampler.membership(vertices[seed_index : seed_index + 1])[0]
    traversed = initial[1:].copy()
    any_midline = bool(initial[0])
    weights = np.zeros(len(traversed), dtype=np.float64)
    hit_arcs = []
    arm_lengths = []
    for path in (vertices[seed_index:], vertices[seed_index::-1]):
        first = initial[1:] if np.any(initial[1:]) else None
        first_arc = 0.0 if first is not None else None
        arc = 0.0
        for start, finish in zip(path[:-1], path[1:]):
            delta = finish - start
            length = float(np.linalg.norm(delta))
            steps = max(
                1, int(math.ceil(sampler.max_delta_voxel(delta) / max_voxel_step))
            )
            fractions = np.arange(1, steps + 1, dtype=np.float64) / float(steps)
            membership = sampler.membership(
                start[None, :] + fractions[:, None] * delta[None, :]
            )
            any_midline |= bool(np.any(membership[:, 0]))
            traversed |= np.any(membership[:, 1:], axis=0)
            if first is None:
                hits = np.flatnonzero(np.any(membership[:, 1:], axis=1))
                if len(hits):
                    index = int(hits[0])
                    first = membership[index, 1:]
                    first_arc = arc + float(fractions[index]) * length
            arc += length
        arm_lengths.append(arc)
        if first is not None:
            weights = np.maximum(weights, first / float(np.count_nonzero(first)))
            hit_arcs.append(first_arc)

    indices = tuple(int(index) for index in np.flatnonzero(weights))
    return TraversalEvent(
        traversed_target_indices=tuple(int(i) for i in np.flatnonzero(traversed)),
        reach_any=bool(np.any(traversed)),
        first_target_indices=indices,
        first_hit_arc_mm=min(hit_arcs) if hit_arcs else None,
        any_midline=any_midline,
        length_mm=float(arm_lengths[0] + arm_lengths[1]),
        first_target_weights=tuple(float(weights[i]) for i in indices),
    )


def classify_traversal_streamline(
    streamline: np.ndarray,
    *,
    seed_index: int,
    midline: Mask,
    targets: Sequence[Mask],
    max_voxel_step: float,
    tracking_step_mm: float,
    membership_stack: MaskMembershipStack | None = None,
    first_entry_arms: Literal["forward", "both"] = "forward",
) -> TraversalEvent:
    """Score one streamline for target traversal over its whole retained path.

    Unlike :func:`classify_p3_streamline`, this walks every vertex rather than
    only forward from the seed: a bidirectional sample reaches targets on both
    arms, and discarding one arm is exactly what makes P3 output incomparable
    with ProbtrackX.

    Densification reuses the same membership stack and step sizing as the P3
    walker, so a thin target cannot be crossed by one estimator and missed by
    the other.

    The default preserves frozen forward-only first entry. ``both`` walks
    outward from the seed on each arm, tie-splits each earliest hit and takes
    the per-target maximum across arms. Its total first-entry mass may exceed
    one; every target's weight remains bounded by its traversal indicator.
    """

    vertices = np.asarray(streamline, dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) == 0
        or not np.all(np.isfinite(vertices))
    ):
        raise AnalysisError("streamline must be a finite non-empty Nx3 array")
    if seed_index < 0 or seed_index >= len(vertices):
        raise AnalysisError("seed index is outside the streamline")
    if not math.isfinite(max_voxel_step) or max_voxel_step <= 0:
        raise AnalysisError("max voxel step must be finite and positive")
    if not math.isfinite(tracking_step_mm) or tracking_step_mm <= 0:
        raise AnalysisError("tracking step must be finite and positive")

    sampler = membership_stack or MaskMembershipStack([midline, *targets])
    expected_masks = (midline, *targets)
    if len(sampler.masks) != len(expected_masks) or any(
        observed is not expected
        for observed, expected in zip(sampler.masks, expected_masks)
    ):
        raise AnalysisError("mask membership stack differs from classifier masks")

    if first_entry_arms not in {"forward", "both"}:
        raise AnalysisError("first entry arms must be 'forward' or 'both'")
    if first_entry_arms == "both":
        return _classify_two_arm_traversal(
            vertices, seed_index, sampler, max_voxel_step
        )

    traversed = np.zeros(len(targets), dtype=bool)
    initial_membership = sampler.membership(vertices[0:1])[0]
    any_midline = bool(initial_membership[0])
    traversed |= initial_membership[1:]

    length_mm = (
        float(np.sum(np.linalg.norm(np.diff(vertices, axis=0), axis=1)))
        if len(vertices) > 1
        else 0.0
    )

    # First entry is defined only on the arm beginning at the recorded seed.
    # Track it while the whole path is sampled so the shared forward segments
    # are never densified twice.  The seed point remains an explicit sample,
    # exactly as in classify_p3_streamline().
    seed_membership = sampler.membership(
        vertices[seed_index : seed_index + 1]
    )[0, 1:]
    first_target_indices: tuple[int, ...] | None = (
        tuple(int(index) for index in np.flatnonzero(seed_membership))
        if np.any(seed_membership)
        else None
    )
    first_hit_arc_mm: float | None = (
        0.0 if first_target_indices is not None else None
    )
    forward_arc_mm = 0.0

    for segment_index in range(max(0, len(vertices) - 1)):
        start = vertices[segment_index]
        delta = vertices[segment_index + 1] - start
        segment_length = float(np.linalg.norm(delta))
        step_count = max(
            1, int(math.ceil(sampler.max_delta_voxel(delta) / max_voxel_step))
        )
        fractions = (
            np.arange(1, step_count + 1, dtype=np.float64) / float(step_count)
        )
        points = start[None, :] + fractions[:, None] * delta[None, :]
        membership = sampler.membership(points)
        if np.any(membership[:, 0]):
            any_midline = True
        # Accumulate, never counting one target twice for a single path.
        traversed |= np.any(membership[:, 1:], axis=0)
        if segment_index >= seed_index:
            if first_target_indices is None:
                union = np.any(membership[:, 1:], axis=1)
                if np.any(union):
                    local_index = int(np.flatnonzero(union)[0])
                    first_target_indices = tuple(
                        int(index)
                        for index in np.flatnonzero(
                            membership[local_index, 1:]
                        )
                    )
                    first_hit_arc_mm = (
                        forward_arc_mm
                        + float(fractions[local_index]) * segment_length
                    )
            forward_arc_mm += segment_length

    return TraversalEvent(
        traversed_target_indices=tuple(
            int(index) for index in np.flatnonzero(traversed)
        ),
        reach_any=bool(np.any(traversed)),
        first_target_indices=first_target_indices or (),
        first_hit_arc_mm=first_hit_arc_mm,
        any_midline=any_midline,
        length_mm=length_mm,
        first_target_weights=(
            (1.0 / len(first_target_indices),) * len(first_target_indices)
            if first_target_indices else ()
        ),
    )


@dataclass
class TraversalAccumulator:
    """Aggregate traversal events into per-target and diagnostic totals.

    ``multi_hit_excess`` is the quantity that explains any disagreement between
    the two engines. It is ``mass / reach_any``: 1 when every cortex-reaching
    sample hit exactly one target, and above 1 in proportion to how far the
    traversal reading has moved from P3's exclusive-destination reading. Report
    it alongside any cross-engine comparison, otherwise a disagreement cannot
    be separated from the definitional difference that produced it.
    """

    target_count: int

    def __post_init__(self) -> None:
        if self.target_count <= 0:
            raise AnalysisError("target count must be positive")
        self.hits = np.zeros(self.target_count, dtype=np.int64)
        self.attempts = 0
        self.reach_any = 0

    def add(self, event: TraversalEvent) -> None:
        self.attempts += 1
        if not event.reach_any:
            return
        self.reach_any += 1
        for index in event.traversed_target_indices:
            if index < 0 or index >= self.target_count:
                raise AnalysisError(f"target index out of range: {index}")
            self.hits[index] += 1

    @property
    def mass(self) -> int:
        """Total target hits. Exceeds ``reach_any`` when paths cross several."""
        return int(self.hits.sum())

    @property
    def multi_hit_excess(self) -> float | None:
        """``mass / reach_any``; None when nothing reached a target."""
        if self.reach_any == 0:
            return None
        return self.mass / float(self.reach_any)

    def unit_hit_probability(self) -> np.ndarray:
        """Per-target ``hits / attempts`` — the primary traversal estimate."""
        if self.attempts == 0:
            return np.zeros(self.target_count, dtype=np.float64)
        return self.hits.astype(np.float64) / float(self.attempts)
