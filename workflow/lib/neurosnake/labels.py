"""Canonical label, categorical assignment, and transition contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, Mapping, Sequence

import numpy as np


ASSIGNMENT_CONTRACT_VERSION = "neurosnake-categorical-assignment-v1"
TRANSITION_CONTRACT_VERSION = "neurosnake-label-transition-v1"
TYPED_TRANSITION_CONTRACT_VERSION = "neurosnake-typed-label-transition-v1"


class LabelContractError(ValueError):
    """Raised when labels or their manifest violate the declared contract."""


class AssignmentState(IntEnum):
    OUTSIDE_SUPPORT = 0
    NO_SIGNAL = 1
    BELOW_MINIMUM_TOTAL = 2
    TIE = 3
    BELOW_DOMINANT = 4
    BELOW_MARGIN = 5
    ASSIGNED = 6


ASSIGNMENT_STATE_CODEBOOK = {
    int(AssignmentState.OUTSIDE_SUPPORT): "outside_support",
    int(AssignmentState.NO_SIGNAL): "unassigned_no_signal",
    int(AssignmentState.BELOW_MINIMUM_TOTAL): "unassigned_below_minimum_total",
    int(AssignmentState.TIE): "unassigned_tie",
    int(AssignmentState.BELOW_DOMINANT): "unassigned_below_dominant",
    int(AssignmentState.BELOW_MARGIN): "unassigned_below_margin",
    int(AssignmentState.ASSIGNED): "assigned",
}


@dataclass(frozen=True)
class AssignmentPolicy:
    policy_id: str = "neurosnake-argmax-abstention-v1"
    tie_tolerance: float = 1e-7
    tie_comparison: Literal["inclusive", "exclusive"] = "inclusive"
    minimum_total: float = 0.0
    minimum_dominant: float | None = None
    minimum_margin: float | None = None
    unassigned_label: int = 0


@dataclass(frozen=True)
class AssignmentResult:
    labels: np.ndarray
    assigned: np.ndarray
    states: np.ndarray
    winner_zero_based: np.ndarray
    dominant: np.ndarray
    second: np.ndarray
    margin: np.ndarray


def _validate_policy(policy: AssignmentPolicy) -> None:
    numeric = {
        "tie_tolerance": policy.tie_tolerance,
        "minimum_total": policy.minimum_total,
        "minimum_dominant": policy.minimum_dominant,
        "minimum_margin": policy.minimum_margin,
    }
    for name, value in numeric.items():
        if value is not None and (not np.isfinite(value) or float(value) < 0):
            raise LabelContractError(f"{name} must be finite and non-negative.")
    if policy.tie_comparison not in {"inclusive", "exclusive"}:
        raise LabelContractError(
            f"Unsupported tie comparison: {policy.tie_comparison!r}."
        )


def assign_winners(
    scores: np.ndarray,
    support_mask: np.ndarray,
    *,
    label_values: Sequence[int] | None = None,
    total_connectivity: np.ndarray | None = None,
    policy: AssignmentPolicy = AssignmentPolicy(),
) -> AssignmentResult:
    """Assign a unique winning channel or emit a typed unassigned state."""
    _validate_policy(policy)
    scores = np.asarray(scores, dtype=np.float64)
    support = np.asarray(support_mask, dtype=bool)
    if scores.ndim < 2 or scores.shape[1:] != support.shape:
        raise LabelContractError(
            f"Expected scores shaped (channels, {support.shape}), got {scores.shape}."
        )
    if scores.shape[0] < 2:
        raise LabelContractError("Winner assignment requires at least two channels.")
    if not np.isfinite(scores).all():
        raise LabelContractError("Assignment scores contain NaN or infinite values.")
    if np.min(scores) < 0:
        raise LabelContractError("Assignment scores contain negative values.")

    labels = (
        tuple(range(1, scores.shape[0] + 1))
        if label_values is None
        else tuple(int(value) for value in label_values)
    )
    if len(labels) != scores.shape[0] or len(set(labels)) != len(labels):
        raise LabelContractError(
            "Declared label values must be unique and match channels."
        )
    if any(value <= 0 or value == policy.unassigned_label for value in labels):
        raise LabelContractError(
            "Assigned labels must be positive and distinct from unassigned."
        )

    if total_connectivity is None:
        total = scores.sum(axis=0)
    else:
        total = np.asarray(total_connectivity, dtype=np.float64)
        if (
            total.shape != support.shape
            or not np.isfinite(total).all()
            or np.min(total) < 0
        ):
            raise LabelContractError(
                "Total connectivity must be finite, non-negative, and match support."
            )

    order = np.argsort(scores, axis=0)
    winner = order[-1]
    dominant = np.take_along_axis(scores, winner[np.newaxis, ...], axis=0)[0]
    second = np.take_along_axis(scores, order[-2][np.newaxis, ...], axis=0)[0]
    margin = dominant - second
    if policy.tie_comparison == "inclusive":
        tied = margin <= float(policy.tie_tolerance)
    else:
        tied = margin < float(policy.tie_tolerance)

    states = np.full(
        support.shape, int(AssignmentState.OUTSIDE_SUPPORT), dtype=np.uint8
    )
    active = support.copy()
    no_signal = active & (total <= 0)
    states[no_signal] = int(AssignmentState.NO_SIGNAL)
    active &= ~no_signal

    below_total = active & (total <= float(policy.minimum_total))
    states[below_total] = int(AssignmentState.BELOW_MINIMUM_TOTAL)
    active &= ~below_total

    tie_mask = active & tied
    states[tie_mask] = int(AssignmentState.TIE)
    active &= ~tie_mask

    if policy.minimum_dominant is not None:
        below = active & (dominant < float(policy.minimum_dominant))
        states[below] = int(AssignmentState.BELOW_DOMINANT)
        active &= ~below
    if policy.minimum_margin is not None:
        below = active & (margin < float(policy.minimum_margin))
        states[below] = int(AssignmentState.BELOW_MARGIN)
        active &= ~below

    states[active] = int(AssignmentState.ASSIGNED)
    label_lookup = np.asarray(labels, dtype=np.int32)
    indexed = np.full(support.shape, int(policy.unassigned_label), dtype=np.int32)
    indexed[active] = label_lookup[winner[active]]
    allowed = {int(policy.unassigned_label), *labels}
    observed = set(np.unique(indexed).tolist())
    if not observed.issubset(allowed):  # pragma: no cover - defensive invariant
        raise LabelContractError(
            f"Assignment emitted undeclared labels: {sorted(observed.difference(allowed))}."
        )
    return AssignmentResult(
        labels=indexed,
        assigned=active,
        states=states,
        winner_zero_based=winner.astype(np.int32),
        dominant=dominant,
        second=second,
        margin=margin,
    )


def assign_winning_tail(
    probabilities: np.ndarray,
    support_mask: np.ndarray,
    *,
    effective_threshold: float,
    label_values: Sequence[int] | None = None,
    total_connectivity: np.ndarray | None = None,
    tie_tolerance: float = 1e-6,
    tie_comparison: Literal["inclusive", "exclusive"] = "exclusive",
    policy_id: str = "neurosnake-winning-tail-v1",
) -> AssignmentResult:
    """Apply the shared inclusive-threshold, unique-winning-tail contract."""
    threshold = float(effective_threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise LabelContractError(
            "Winning-tail effective_threshold must be finite and within [0, 1]."
        )
    return assign_winners(
        probabilities,
        support_mask,
        label_values=label_values,
        total_connectivity=total_connectivity,
        policy=AssignmentPolicy(
            policy_id=policy_id,
            tie_tolerance=float(tie_tolerance),
            tie_comparison=tie_comparison,
            minimum_dominant=threshold,
        ),
    )


@dataclass(frozen=True)
class LabelEntry:
    local_code: int
    canonical_id: str
    display_name: str
    level: Literal["channel", "target"] = "target"


@dataclass(frozen=True)
class LabelManifest:
    namespace: str
    entries: tuple[LabelEntry, ...]
    background_code: int = 0

    @classmethod
    def from_name_map(
        cls,
        name_map: Mapping[int, str],
        *,
        namespace: str,
        level: Literal["channel", "target"] = "target",
    ) -> "LabelManifest":
        entries = tuple(
            LabelEntry(int(code), str(name), str(name), level)
            for code, name in sorted(name_map.items())
        )
        manifest = cls(namespace=namespace, entries=entries)
        manifest.validate()
        return manifest

    def validate(self) -> None:
        codes = [entry.local_code for entry in self.entries]
        canonical = [entry.canonical_id for entry in self.entries]
        if self.background_code != 0:
            raise LabelContractError(
                "Label contract v1 requires background_code=0."
            )
        if not self.namespace.strip() or not self.entries:
            raise LabelContractError("Label manifest requires a namespace and entries.")
        if any(code <= 0 or code == self.background_code for code in codes):
            raise LabelContractError(
                "Manifest label codes must be positive and non-background."
            )
        if len(codes) != len(set(codes)):
            raise LabelContractError("Manifest contains duplicate local label codes.")
        if any(not value.strip() for value in canonical) or len(canonical) != len(
            set(canonical)
        ):
            raise LabelContractError(
                "Manifest canonical IDs must be non-empty and unique."
            )


@dataclass(frozen=True)
class CanonicalLabelPair:
    labels_a: np.ndarray
    labels_b: np.ndarray
    manifest: LabelManifest
    omitted_from_a: tuple[str, ...]
    omitted_from_b: tuple[str, ...]
    comparison_mask: np.ndarray


def _integer_labels(
    labels: np.ndarray, manifest: LabelManifest, *, name: str
) -> np.ndarray:
    values = np.asarray(labels)
    if not np.isfinite(values).all() or not np.allclose(
        values, np.rint(values), atol=1e-7
    ):
        raise LabelContractError(f"{name} contains non-finite or non-integer labels.")
    values = np.rint(values).astype(np.int32)
    declared = {
        manifest.background_code,
        *(entry.local_code for entry in manifest.entries),
    }
    observed = set(np.unique(values).tolist())
    if not observed.issubset(declared):
        raise LabelContractError(
            f"{name} contains labels absent from {manifest.namespace}: "
            f"{sorted(observed.difference(declared))}."
        )
    return values


def canonicalize_label_pair(
    labels_a: np.ndarray,
    manifest_a: LabelManifest | Mapping[int, str],
    labels_b: np.ndarray,
    manifest_b: LabelManifest | Mapping[int, str],
    *,
    label_set_policy: Literal["exact", "intersection", "union"] = "exact",
) -> CanonicalLabelPair:
    if isinstance(manifest_a, Mapping):
        manifest_a = LabelManifest.from_name_map(manifest_a, namespace="operand_a")
    if isinstance(manifest_b, Mapping):
        manifest_b = LabelManifest.from_name_map(manifest_b, namespace="operand_b")
    manifest_a.validate()
    manifest_b.validate()
    a = _integer_labels(labels_a, manifest_a, name="Operand A")
    b = _integer_labels(labels_b, manifest_b, name="Operand B")
    if a.shape != b.shape:
        raise LabelContractError(
            f"Canonical label shapes differ: {a.shape} != {b.shape}."
        )

    ids_a = {entry.canonical_id for entry in manifest_a.entries}
    ids_b = {entry.canonical_id for entry in manifest_b.entries}
    if label_set_policy == "exact":
        if ids_a != ids_b:
            raise LabelContractError(
                "Exact label comparison requires identical canonical IDs; "
                f"only A={sorted(ids_a - ids_b)}, only B={sorted(ids_b - ids_a)}."
            )
        canonical_ids = sorted(ids_a)
    elif label_set_policy == "intersection":
        canonical_ids = sorted(ids_a & ids_b)
        if not canonical_ids:
            raise LabelContractError("Canonical label intersection is empty.")
    elif label_set_policy == "union":
        canonical_ids = sorted(ids_a | ids_b)
    else:
        raise LabelContractError(f"Unsupported label-set policy: {label_set_policy!r}.")

    canonical_codes = {
        canonical_id: index for index, canonical_id in enumerate(canonical_ids, 1)
    }
    entries_a = {entry.canonical_id: entry for entry in manifest_a.entries}
    entries_b = {entry.canonical_id: entry for entry in manifest_b.entries}
    for canonical_id in ids_a & ids_b:
        if entries_a[canonical_id].level != entries_b[canonical_id].level:
            raise LabelContractError(
                f"Canonical label {canonical_id!r} has incompatible levels: "
                f"{entries_a[canonical_id].level!r} != "
                f"{entries_b[canonical_id].level!r}."
            )

    def remap(
        values: np.ndarray, manifest: LabelManifest
    ) -> tuple[np.ndarray, np.ndarray]:
        output = np.zeros(values.shape, dtype=np.int32)
        included = values == manifest.background_code
        for entry in manifest.entries:
            if entry.canonical_id in canonical_codes:
                output[values == entry.local_code] = canonical_codes[entry.canonical_id]
                included |= values == entry.local_code
        return output, included

    remapped_a, included_a = remap(a, manifest_a)
    remapped_b, included_b = remap(b, manifest_b)
    comparison_mask = (
        included_a & included_b
        if label_set_policy == "intersection"
        else np.ones(a.shape, dtype=bool)
    )

    canonical_manifest = LabelManifest(
        namespace="canonical-comparison",
        entries=tuple(
            LabelEntry(
                code,
                canonical_id,
                canonical_id,
                (
                    entries_a.get(canonical_id)
                    or entries_b[canonical_id]
                ).level,
            )
            for canonical_id, code in canonical_codes.items()
        ),
    )
    canonical_manifest.validate()
    return CanonicalLabelPair(
        labels_a=remapped_a,
        labels_b=remapped_b,
        manifest=canonical_manifest,
        omitted_from_a=tuple(sorted(ids_b - ids_a)),
        omitted_from_b=tuple(sorted(ids_a - ids_b)),
        comparison_mask=comparison_mask,
    )


TRANSITION_CODEBOOK = {
    0: "both_unassigned_or_background",
    1: "a_assigned_b_unassigned_or_background",
    2: "a_unassigned_or_background_b_assigned",
    3: "both_assigned_different_label",
    4: "both_assigned_same_label",
    5: "excluded_by_comparison_policy",
}


@dataclass(frozen=True)
class TransitionArtifact:
    image: np.ndarray
    codebook: dict[int, str]
    confusion: np.ndarray
    confusion_codes: tuple[int, ...]
    counts: dict[int, int]
    comparison_voxels: int
    excluded_voxels: int
    contract_version: str = TRANSITION_CONTRACT_VERSION


@dataclass(frozen=True)
class TypedTransitionArtifact:
    """Lossless transitions across background, reasons, channels, and targets."""

    image: np.ndarray
    semantic_codebook: dict[int, str]
    transition_codebook: dict[int, dict[str, int | str]]
    confusion: np.ndarray
    counts: dict[int, int]
    comparison_voxels: int
    excluded_voxels: int
    contract_version: str = TYPED_TRANSITION_CONTRACT_VERSION


def _typed_semantic_codes(
    labels: np.ndarray,
    states: np.ndarray | None,
    manifest: LabelManifest,
    *,
    name: str,
    state_codes: Mapping[int, int],
    label_codes: Mapping[int, int],
) -> np.ndarray:
    values = _integer_labels(labels, manifest, name=f"{name} labels")
    semantic = np.zeros(values.shape, dtype=np.int32)
    for entry in manifest.entries:
        semantic[values == entry.local_code] = label_codes[entry.local_code]

    if states is None:
        return semantic

    state_values = np.asarray(states)
    if state_values.shape != values.shape or not np.isfinite(state_values).all():
        raise LabelContractError(f"{name} assignment states must match label shape.")
    if not np.array_equal(state_values, np.rint(state_values)):
        raise LabelContractError(f"{name} assignment states must be integers.")
    state_values = np.rint(state_values).astype(np.int16)
    declared_states = {int(state) for state in AssignmentState}
    observed_states = set(np.unique(state_values).tolist())
    if not observed_states.issubset(declared_states):
        raise LabelContractError(
            f"{name} contains undeclared assignment states: "
            f"{sorted(observed_states.difference(declared_states))}."
        )
    assigned_state = int(AssignmentState.ASSIGNED)
    if np.any((state_values == assigned_state) != (values > 0)):
        raise LabelContractError(
            f"{name} labels and assignment states disagree about assigned voxels."
        )
    for state, code in state_codes.items():
        semantic[(values == manifest.background_code) & (state_values == state)] = code
    return semantic


def build_typed_transition_artifact(
    labels_a: np.ndarray,
    states_a: np.ndarray | None,
    labels_b: np.ndarray,
    states_b: np.ndarray | None,
    manifest: LabelManifest,
    *,
    comparison_mask: np.ndarray | None = None,
) -> TypedTransitionArtifact:
    """Encode every ordered semantic transition without collapsing reasons.

    An operand without an assignment-state map uses the explicit ``background``
    semantic for label zero. An operand with a state map retains every declared
    unassigned reason. Voxels outside ``comparison_mask`` receive one dedicated
    transition code and are excluded from the confusion matrix.
    """
    manifest.validate()
    semantic_codebook = {0: "background"}
    state_codes = {}
    for state in AssignmentState:
        if state == AssignmentState.ASSIGNED:
            continue
        code = len(semantic_codebook)
        state_codes[int(state)] = code
        semantic_codebook[code] = ASSIGNMENT_STATE_CODEBOOK[int(state)]
    label_codes = {}
    for entry in manifest.entries:
        code = len(semantic_codebook)
        label_codes[entry.local_code] = code
        semantic_codebook[code] = f"{entry.level}:{entry.canonical_id}"

    semantic_a = _typed_semantic_codes(
        labels_a,
        states_a,
        manifest,
        name="Operand A",
        state_codes=state_codes,
        label_codes=label_codes,
    )
    semantic_b = _typed_semantic_codes(
        labels_b,
        states_b,
        manifest,
        name="Operand B",
        state_codes=state_codes,
        label_codes=label_codes,
    )
    if semantic_a.shape != semantic_b.shape:
        raise LabelContractError("Typed transition operands are incompatible.")
    if comparison_mask is None:
        comparison_mask = np.ones(semantic_a.shape, dtype=bool)
    else:
        comparison_mask = np.asarray(comparison_mask, dtype=bool)
        if comparison_mask.shape != semantic_a.shape:
            raise LabelContractError(
                "Typed transition comparison mask must match label shape."
            )

    semantic_count = len(semantic_codebook)
    image_values = semantic_a * semantic_count + semantic_b
    excluded_code = semantic_count * semantic_count
    image_values = np.where(comparison_mask, image_values, excluded_code)
    dtype = np.uint16 if excluded_code <= np.iinfo(np.uint16).max else np.uint32
    image = image_values.astype(dtype)
    confusion = np.zeros((semantic_count, semantic_count), dtype=np.int64)
    np.add.at(
        confusion,
        (semantic_a[comparison_mask], semantic_b[comparison_mask]),
        1,
    )
    transition_codebook = {}
    counts = {}
    for code_a in range(semantic_count):
        for code_b in range(semantic_count):
            code = code_a * semantic_count + code_b
            transition_codebook[code] = {
                "from_code": code_a,
                "from": semantic_codebook[code_a],
                "to_code": code_b,
                "to": semantic_codebook[code_b],
            }
            counts[code] = int(confusion[code_a, code_b])
    transition_codebook[excluded_code] = {
        "from_code": -1,
        "from": "excluded_by_comparison_policy",
        "to_code": -1,
        "to": "excluded_by_comparison_policy",
    }
    excluded_voxels = int(np.count_nonzero(~comparison_mask))
    comparison_voxels = int(np.count_nonzero(comparison_mask))
    counts[excluded_code] = excluded_voxels
    if (
        int(confusion.sum()) != comparison_voxels
        or sum(counts.values()) != int(semantic_a.size)
    ):
        raise LabelContractError(
            "Typed transition artifact does not cover the full comparison grid."
        )
    return TypedTransitionArtifact(
        image=image,
        semantic_codebook=semantic_codebook,
        transition_codebook=transition_codebook,
        confusion=confusion,
        counts=counts,
        comparison_voxels=comparison_voxels,
        excluded_voxels=excluded_voxels,
    )


def build_transition_artifact(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    manifest: LabelManifest,
    *,
    comparison_mask: np.ndarray | None = None,
) -> TransitionArtifact:
    manifest.validate()
    a = _integer_labels(labels_a, manifest, name="Canonical operand A")
    b = _integer_labels(labels_b, manifest, name="Canonical operand B")
    if a.shape != b.shape:
        raise LabelContractError(f"Transition shapes differ: {a.shape} != {b.shape}.")

    if comparison_mask is None:
        comparison_mask = np.ones(a.shape, dtype=bool)
    else:
        comparison_mask = np.asarray(comparison_mask, dtype=bool)
        if comparison_mask.shape != a.shape:
            raise LabelContractError(
                "Transition comparison mask must match label shape."
            )

    image = np.full(a.shape, 5, dtype=np.uint8)
    image[comparison_mask] = 0
    image[comparison_mask & (a > 0) & (b == 0)] = 1
    image[comparison_mask & (a == 0) & (b > 0)] = 2
    image[comparison_mask & (a > 0) & (b > 0) & (a != b)] = 3
    image[comparison_mask & (a > 0) & (a == b)] = 4

    codes = (
        manifest.background_code,
        *(entry.local_code for entry in manifest.entries),
    )
    index = {code: position for position, code in enumerate(codes)}
    confusion = np.zeros((len(codes), len(codes)), dtype=np.int64)
    np.add.at(
        confusion,
        (
            np.asarray([index[int(value)] for value in a[comparison_mask]]),
            np.asarray([index[int(value)] for value in b[comparison_mask]]),
        ),
        1,
    )
    counts = {
        code: int(np.count_nonzero(image == code)) for code in TRANSITION_CODEBOOK
    }
    comparison_voxels = int(np.count_nonzero(comparison_mask))
    excluded_voxels = int(a.size - comparison_voxels)
    if (
        int(confusion.sum()) != comparison_voxels
        or sum(counts.values()) != int(a.size)
        or counts[5] != excluded_voxels
    ):
        raise LabelContractError(
            "Transition artifact does not cover the full comparison grid."
        )
    return TransitionArtifact(
        image=image,
        codebook=dict(TRANSITION_CODEBOOK),
        confusion=confusion,
        confusion_codes=tuple(int(value) for value in codes),
        counts=counts,
        comparison_voxels=comparison_voxels,
        excluded_voxels=excluded_voxels,
    )
