import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.labels import (  # noqa: E402
    AssignmentPolicy,
    AssignmentState,
    LabelContractError,
    LabelEntry,
    LabelManifest,
    assign_winners,
    assign_winning_tail,
    build_transition_artifact,
    build_typed_transition_artifact,
    canonicalize_label_pair,
)
from neurosnake.spatial import (  # noqa: E402
    GridPolicy,
    GridSpec,
    SpatialContractError,
    centroid_displacement_mm,
    compare_grids,
    resample_to_grid,
)


def _image(data, affine=None):
    image = nib.Nifti1Image(
        np.asarray(data), np.eye(4) if affine is None else np.asarray(affine)
    )
    image.header.set_xyzt_units("mm")
    return image


def test_resampling_uses_reference_voxel_to_source_voxel_transform():
    source = np.zeros((5, 5, 5), dtype=np.int16)
    source[2, 2, 2] = 7
    source_image = _image(source)
    reference_affine = np.eye(4)
    reference_affine[0, 3] = 1.0
    reference_image = _image(np.zeros_like(source), reference_affine)

    result = resample_to_grid(
        source,
        GridSpec.from_image(source_image),
        GridSpec.from_image(reference_image),
        kind="label",
    )

    expected = np.zeros_like(source)
    expected[1, 2, 2] = 7
    assert np.array_equal(result.data, expected)
    transform = np.asarray(result.record.reference_to_source_voxel)
    assert transform[0, 3] == pytest.approx(1.0)


def test_equal_shape_changed_origin_is_not_the_same_grid():
    first = _image(np.zeros((3, 3, 3)))
    shifted = np.eye(4)
    shifted[2, 3] = 4.0
    second = _image(np.zeros((3, 3, 3)), shifted)
    comparison = compare_grids(GridSpec.from_image(first), GridSpec.from_image(second))
    assert comparison.same_shape
    assert not comparison.same_affine
    assert not comparison.equivalent


def test_flip_and_non_ras_orientation_resample_known_world_labels():
    source = np.zeros((4, 2, 2), dtype=np.int16)
    source[0, 0, 0] = 11
    source[3, 0, 0] = 22
    flip = np.diag([-1.0, 1.0, 1.0, 1.0])
    flip[0, 3] = 3.0
    source_grid = GridSpec.from_image(_image(source))
    reference_grid = GridSpec.from_image(_image(np.zeros_like(source), flip))

    result = resample_to_grid(source, source_grid, reference_grid, kind="label")

    assert result.data[0, 0, 0] == 22
    assert result.data[3, 0, 0] == 11
    assert reference_grid.orientation[0] == "L"


def test_ninety_degree_rotation_resamples_known_world_labels():
    source = np.zeros((3, 3, 1), dtype=np.int16)
    source[2, 0, 0] = 11
    source[0, 2, 0] = 22
    rotation = np.asarray(
        [
            [0.0, -1.0, 0.0, 2.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    result = resample_to_grid(
        source,
        GridSpec.from_image(_image(source)),
        GridSpec.from_image(_image(np.zeros_like(source), rotation)),
        kind="label",
    )
    assert result.data[0, 0, 0] == 11
    assert result.data[2, 2, 0] == 22


def test_categorical_resampling_preserves_declared_values_and_dtype():
    source = np.zeros((3, 3, 3), dtype=np.int16)
    source[1, 1, 1] = 8103
    reference_affine = np.diag([0.5, 0.5, 0.5, 1.0])
    result = resample_to_grid(
        source,
        GridSpec.from_image(_image(source)),
        GridSpec.from_image(_image(np.zeros((6, 6, 6)), reference_affine)),
        kind="label",
    )
    assert result.data.dtype == np.int16
    assert set(np.unique(result.data)) == {0, 8103}


def test_continuous_resampling_requires_declared_interpolation():
    data = np.arange(27, dtype=np.float32).reshape((3, 3, 3))
    source = GridSpec.from_image(_image(data))
    reference_affine = np.eye(4)
    reference_affine[0, 3] = 0.5
    reference = GridSpec.from_image(_image(np.zeros_like(data), reference_affine))
    with pytest.raises(SpatialContractError, match="explicit interpolation"):
        resample_to_grid(data, source, reference, kind="continuous")
    result = resample_to_grid(
        data, source, reference, kind="continuous", interpolation="linear"
    )
    assert result.record.interpolation == "linear"
    assert result.data[0, 1, 1] == pytest.approx((data[0, 1, 1] + data[1, 1, 1]) / 2)


def test_non_overlapping_fov_fails_or_is_explicitly_permitted():
    data = np.ones((2, 2, 2), dtype=np.int16)
    source = GridSpec.from_image(_image(data))
    far = np.eye(4)
    far[0, 3] = 100.0
    reference = GridSpec.from_image(_image(np.zeros_like(data), far))
    with pytest.raises(SpatialContractError, match="do not overlap"):
        resample_to_grid(data, source, reference, kind="label")
    result = resample_to_grid(
        data,
        source,
        reference,
        kind="label",
        require_world_overlap=False,
    )
    assert result.record.world_overlap == "none"
    assert not np.any(result.data)


def test_rotated_fovs_with_overlapping_aabbs_but_no_physical_overlap_fail():
    angle = np.deg2rad(45.0)
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0, 0.0],
            [np.sin(angle), np.cos(angle), 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    shifted = rotation.copy()
    shifted[:3, 3] = rotation[:3, :3] @ np.asarray([2.2, 0.0, 0.0])
    data = np.ones((2, 2, 2), dtype=np.int16)
    source = GridSpec.from_image(_image(data, rotation))
    reference = GridSpec.from_image(_image(np.zeros_like(data), shifted))

    with pytest.raises(SpatialContractError, match="do not overlap"):
        resample_to_grid(data, source, reference, kind="label")


def test_centroid_displacement_is_signed_ras_and_millimetres():
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    grid = GridSpec.from_image(_image(np.zeros((4, 4, 4)), affine))
    first = np.zeros(grid.shape, dtype=np.uint8)
    second = np.zeros_like(first)
    first[1, 1, 1] = 1
    second[2, 1, 1] = 1

    result = centroid_displacement_mm(first, grid, second, grid)

    assert result.status == "ok"
    assert result.delta_ras_mm == pytest.approx((2.0, 0.0, 0.0))
    assert result.distance_mm == pytest.approx(2.0)


def test_centroid_empty_states_are_explicit():
    grid = GridSpec.from_image(_image(np.zeros((2, 2, 2))))
    empty = np.zeros(grid.shape, dtype=np.uint8)
    present = empty.copy()
    present[0, 0, 0] = 1
    assert centroid_displacement_mm(empty, grid, empty, grid).status == "both_empty"
    assert centroid_displacement_mm(empty, grid, present, grid).status == "a_empty"
    assert centroid_displacement_mm(present, grid, empty, grid).status == "b_empty"


def test_grid_rejects_qform_sform_conflict_by_default_and_can_record_it():
    image = _image(np.zeros((2, 2, 2)))
    qform = np.eye(4)
    sform = np.eye(4)
    sform[0, 3] = 0.25
    image.set_qform(qform, code=1)
    image.set_sform(sform, code=2)
    with pytest.raises(SpatialContractError, match="NIFTI_QFORM_SFORM_CONFLICT"):
        GridSpec.from_image(image)

    spec = GridSpec.from_image(image, policy=GridPolicy(qform_sform_conflict="record"))
    assert spec.selected_affine == "sform"
    assert spec.qform_code == 1
    assert spec.sform_code == 2
    assert spec.qform_sform_consistent is False
    assert spec.policy_id == "neurosnake-grid-policy-v1"
    assert spec.to_record()["policy_id"] == "neurosnake-grid-policy-v1"


def test_grid_selects_only_coded_transform_and_controls_uncoded_fallback():
    image = _image(np.zeros((2, 2, 2)))
    qform = np.eye(4)
    qform[1, 3] = 3.0
    image.set_qform(qform, code=1)
    image.set_sform(np.eye(4), code=0)
    spec = GridSpec.from_image(image)
    assert spec.selected_affine == "qform"
    assert spec.affine[1, 3] == pytest.approx(3.0)

    image.set_qform(np.eye(4), code=0)
    compatible = GridSpec.from_image(image)
    assert compatible.selected_affine == "base"
    assert compatible.spatial_unit_assumed is False
    with pytest.raises(SpatialContractError, match="NIFTI_AFFINE_UNCODED"):
        GridSpec.from_image(image, policy=GridPolicy(uncoded_affine="error"))


def test_grid_record_has_world_bounds_and_stable_content_digest():
    spec = GridSpec.from_image(_image(np.zeros((2, 2, 2))))
    record = spec.to_record()
    assert record["world_bounds_mm"] == {
        "minimum": [-0.5, -0.5, -0.5],
        "maximum": [1.5, 1.5, 1.5],
    }
    assert len(record["grid_sha256"]) == 64
    assert record["grid_sha256"] == spec.to_record()["grid_sha256"]

    shifted = np.eye(4)
    shifted[0, 3] = 1.0
    shifted_record = GridSpec.from_image(
        _image(np.zeros((2, 2, 2)), shifted)
    ).to_record()
    assert shifted_record["grid_sha256"] != record["grid_sha256"]


def test_grid_rejects_invalid_policy_values_and_tolerances():
    image = _image(np.zeros((2, 2, 2)))
    with pytest.raises(SpatialContractError, match="conflict policy"):
        GridSpec.from_image(image, policy=GridPolicy(qform_sform_conflict="invalid"))
    with pytest.raises(SpatialContractError, match="finite and non-negative"):
        GridSpec.from_image(image, policy=GridPolicy(affine_atol_mm=float("nan")))


def test_assignment_emits_every_typed_state_and_declared_labels_only():
    scores = np.asarray(
        [
            [0.9, 0.0, 0.3, 0.6, 0.6, 0.75, 0.9],
            [0.1, 0.0, 0.1, 0.6, 0.4, 0.20, 0.1],
        ]
    ).reshape((2, 1, 1, 7))
    support = np.ones((1, 1, 7), dtype=bool)
    support[..., 0] = False
    totals = np.asarray([1.0, 0.0, 0.4, 1.2, 1.0, 0.95, 1.0]).reshape((1, 1, 7))
    result = assign_winners(
        scores,
        support,
        label_values=(1, 5),
        total_connectivity=totals,
        policy=AssignmentPolicy(
            tie_tolerance=0.01,
            minimum_total=0.5,
            minimum_dominant=0.7,
            minimum_margin=0.6,
        ),
    )

    assert result.states.ravel().tolist() == [
        AssignmentState.OUTSIDE_SUPPORT,
        AssignmentState.NO_SIGNAL,
        AssignmentState.BELOW_MINIMUM_TOTAL,
        AssignmentState.TIE,
        AssignmentState.BELOW_DOMINANT,
        AssignmentState.BELOW_MARGIN,
        AssignmentState.ASSIGNED,
    ]
    assert result.labels.ravel().tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert set(np.unique(result.labels)).issubset({0, 1, 5})


def test_tie_tolerance_boundary_is_explicit_and_channel_order_independent():
    scores = np.asarray([[0.75], [0.5]]).reshape((2, 1, 1, 1))
    support = np.ones((1, 1, 1), dtype=bool)
    inclusive = assign_winners(
        scores,
        support,
        policy=AssignmentPolicy(tie_tolerance=0.25, tie_comparison="inclusive"),
    )
    exclusive = assign_winners(
        scores,
        support,
        policy=AssignmentPolicy(tie_tolerance=0.25, tie_comparison="exclusive"),
    )
    assert inclusive.states.item() == AssignmentState.TIE
    assert exclusive.labels.item() == 1

    exact_tie = np.asarray([[0.5], [0.5]]).reshape((2, 1, 1, 1))
    forward = assign_winners(exact_tie, support)
    reverse = assign_winners(exact_tie[::-1], support, label_values=(2, 1))
    assert forward.labels.item() == reverse.labels.item() == 0


def test_assignment_rejects_invalid_scores_and_tolerances():
    support = np.ones((1, 1, 1), dtype=bool)
    with pytest.raises(LabelContractError, match="negative"):
        assign_winners(np.asarray([[[[-1.0]]], [[[1.0]]]]), support)
    with pytest.raises(LabelContractError, match="tie_tolerance"):
        assign_winners(
            np.ones((2, 1, 1, 1)),
            support,
            policy=AssignmentPolicy(tie_tolerance=float("nan")),
        )


def test_three_way_tie_and_randomized_assignments_never_emit_undeclared_labels():
    support = np.ones((1, 1, 20), dtype=bool)
    tied = np.ones((3, 1, 1, 20), dtype=np.float64)
    tie_result = assign_winners(tied, support, label_values=(1, 5, 9))
    assert not np.any(tie_result.labels)
    assert set(np.unique(tie_result.states)) == {AssignmentState.TIE}

    rng = np.random.default_rng(42)
    scores = rng.random((3, 1, 1, 20))
    result = assign_winners(scores, support, label_values=(1, 5, 9))
    assert set(np.unique(result.labels)).issubset({0, 1, 5, 9})


def test_winning_tail_has_inclusive_threshold_and_exclusive_unique_ties():
    probabilities = np.asarray(
        [
            [0.0, 0.9, 0.1, 0.5, 0.5000004, 0.8],
            [0.0, 0.1, 0.9, 0.5, 0.4999996, 0.2],
        ]
    ).reshape((2, 1, 1, 6))
    support = np.ones((1, 1, 6), dtype=bool)
    totals = np.asarray([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]).reshape((1, 1, 6))
    result = assign_winning_tail(
        probabilities,
        support,
        effective_threshold=0.8,
        label_values=(1, 5),
        total_connectivity=totals,
        tie_tolerance=1e-6,
    )
    assert result.labels.ravel().tolist() == [0, 1, 5, 0, 0, 1]
    assert result.states.ravel().tolist() == [
        AssignmentState.NO_SIGNAL,
        AssignmentState.ASSIGNED,
        AssignmentState.ASSIGNED,
        AssignmentState.TIE,
        AssignmentState.TIE,
        AssignmentState.ASSIGNED,
    ]
    assert set(np.unique(result.labels)).issubset({0, 1, 5})

    reversed_result = assign_winning_tail(
        probabilities[::-1],
        support,
        effective_threshold=0.8,
        label_values=(5, 1),
        total_connectivity=totals,
        tie_tolerance=1e-6,
    )
    assert np.array_equal(result.labels, reversed_result.labels)


def test_canonical_remapping_of_both_operands_is_order_independent():
    labels_a = np.asarray([1, 2, 0], dtype=np.int16)
    labels_b = np.asarray([2, 1, 0], dtype=np.int16)
    pair = canonicalize_label_pair(
        labels_a,
        {1: "motor", 2: "visual"},
        labels_b,
        {1: "visual", 2: "motor"},
    )
    assert np.array_equal(pair.labels_a, pair.labels_b)
    assert {
        entry.local_code: entry.canonical_id for entry in pair.manifest.entries
    } == {
        1: "motor",
        2: "visual",
    }


def test_canonical_remapping_rejects_unknown_observed_labels():
    manifest = LabelManifest.from_name_map({1: "motor"}, namespace="test")
    with pytest.raises(LabelContractError, match="absent"):
        canonicalize_label_pair(np.asarray([2]), manifest, np.asarray([1]), manifest)


def test_manifest_rejects_nonzero_background_code():
    manifest = LabelManifest(
        namespace="invalid",
        entries=(LabelEntry(1, "motor", "Motor"),),
        background_code=-1,
    )
    with pytest.raises(LabelContractError, match="background_code=0"):
        manifest.validate()


def test_transition_artifact_covers_every_voxel_and_transition_class():
    manifest = LabelManifest.from_name_map(
        {1: "motor", 2: "visual"}, namespace="canonical"
    )
    a = np.asarray([0, 1, 0, 1, 2], dtype=np.int16)
    b = np.asarray([0, 0, 1, 2, 2], dtype=np.int16)
    artifact = build_transition_artifact(a, b, manifest)
    assert artifact.image.tolist() == [0, 1, 2, 3, 4]
    assert artifact.counts == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 0}
    assert artifact.confusion.sum() == a.size
    assert artifact.confusion_codes == (0, 1, 2)
    assert artifact.comparison_voxels == a.size
    assert artifact.excluded_voxels == 0


def test_intersection_policy_excludes_omitted_labels_instead_of_backgrounding():
    pair = canonicalize_label_pair(
        np.asarray([2, 1]),
        {1: "motor", 2: "visual"},
        np.asarray([0, 1]),
        {1: "motor"},
        label_set_policy="intersection",
    )
    artifact = build_transition_artifact(
        pair.labels_a,
        pair.labels_b,
        pair.manifest,
        comparison_mask=pair.comparison_mask,
    )
    assert pair.comparison_mask.tolist() == [False, True]
    assert artifact.image.tolist() == [5, 4]
    assert artifact.comparison_voxels == 1
    assert artifact.excluded_voxels == 1
    assert artifact.confusion.sum() == 1


def test_typed_transitions_preserve_reasons_channels_and_targets():
    manifest = LabelManifest(
        namespace="mixed-level",
        entries=(
            LabelEntry(1, "striatal_channel", "Striatal", "channel"),
            LabelEntry(2, "cortical_target", "Cortical", "target"),
        ),
    )
    labels_a = np.asarray([0, 0, 1, 2], dtype=np.int16)
    states_a = np.asarray(
        [
            AssignmentState.OUTSIDE_SUPPORT,
            AssignmentState.NO_SIGNAL,
            AssignmentState.ASSIGNED,
            AssignmentState.ASSIGNED,
        ],
        dtype=np.uint8,
    )
    labels_b = np.asarray([0, 0, 2, 1], dtype=np.int16)
    states_b = np.asarray(
        [
            AssignmentState.NO_SIGNAL,
            AssignmentState.BELOW_MARGIN,
            AssignmentState.ASSIGNED,
            AssignmentState.ASSIGNED,
        ],
        dtype=np.uint8,
    )

    artifact = build_typed_transition_artifact(
        labels_a, states_a, labels_b, states_b, manifest
    )

    assert artifact.semantic_codebook[0] == "background"
    assert "outside_support" in artifact.semantic_codebook.values()
    assert "unassigned_no_signal" in artifact.semantic_codebook.values()
    assert "unassigned_below_margin" in artifact.semantic_codebook.values()
    assert "channel:striatal_channel" in artifact.semantic_codebook.values()
    assert "target:cortical_target" in artifact.semantic_codebook.values()
    assert artifact.confusion.sum() == labels_a.size
    assert sum(artifact.counts.values()) == labels_a.size
    assert len(np.unique(artifact.image)) == labels_a.size


def test_typed_transitions_distinguish_background_from_unassigned_and_excluded():
    manifest = LabelManifest.from_name_map({1: "motor"}, namespace="target")
    labels_a = np.asarray([0, 0, 1], dtype=np.int16)
    labels_b = np.asarray([0, 0, 1], dtype=np.int16)
    states_b = np.asarray(
        [
            AssignmentState.NO_SIGNAL,
            AssignmentState.OUTSIDE_SUPPORT,
            AssignmentState.ASSIGNED,
        ],
        dtype=np.uint8,
    )
    artifact = build_typed_transition_artifact(
        labels_a,
        None,
        labels_b,
        states_b,
        manifest,
        comparison_mask=np.asarray([True, False, True]),
    )
    background = next(
        code for code, meaning in artifact.semantic_codebook.items()
        if meaning == "background"
    )
    no_signal = next(
        code for code, meaning in artifact.semantic_codebook.items()
        if meaning == "unassigned_no_signal"
    )
    assert artifact.confusion[background, no_signal] == 1
    assert artifact.comparison_voxels == 2
    assert artifact.excluded_voxels == 1
    excluded_code = max(artifact.transition_codebook)
    assert artifact.counts[excluded_code] == 1


def test_typed_transition_rejects_label_state_inconsistency():
    manifest = LabelManifest.from_name_map({1: "motor"}, namespace="test")
    with pytest.raises(LabelContractError, match="disagree"):
        build_typed_transition_artifact(
            np.asarray([1]),
            np.asarray([AssignmentState.NO_SIGNAL]),
            np.asarray([1]),
            np.asarray([AssignmentState.ASSIGNED]),
            manifest,
        )


def test_canonical_remapping_rejects_channel_target_level_mismatch():
    channel = LabelManifest(
        namespace="a", entries=(LabelEntry(1, "motor", "Motor", "channel"),)
    )
    target = LabelManifest(
        namespace="b", entries=(LabelEntry(1, "motor", "Motor", "target"),)
    )
    with pytest.raises(LabelContractError, match="incompatible levels"):
        canonicalize_label_pair(
            np.asarray([1]), channel, np.asarray([1]), target
        )
