import numpy as np
import pytest
from p3prod.constants import AnalysisError
from p3prod.masks import load_mask
from p3prod.streaming import MaskMembershipStack, classify_p3_streamline

TARGETS = (
    "motor",
    "occipital",
    "parietal",
    "prefrontal",
    "premotor",
    "somatosensory",
    "temporal",
)


def load_classifier_masks(synthetic_inputs):
    midline = load_mask(synthetic_inputs["midline_mask"], "midline")
    targets = [
        load_mask(synthetic_inputs["targets"][target], target)
        for target in TARGETS
    ]
    return midline, targets


def assert_event_equal(observed, expected):
    for name in observed.__dataclass_fields__:
        observed_value = getattr(observed, name)
        expected_value = getattr(expected, name)
        if isinstance(observed_value, np.ndarray):
            assert np.array_equal(observed_value, expected_value), name
        else:
            assert observed_value == expected_value, name


def test_tolerant_termination_is_separate_from_exact_endpoint(
    synthetic_inputs,
):
    _, targets = load_classifier_masks(synthetic_inputs)
    event = classify_p3_streamline(
        np.asarray(
            [[0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [4.0, 0.0, 1.0]]
        ),
        seed_index=0,
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=targets,
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
    )
    assert event.core_valid is True
    assert event.terminal_target_indices == ()
    # The endpoint is exactly halfway between motor x=3 and prefrontal x=5
    # voxel boxes, so the tolerant diagnostic reports both rather than using
    # target order as an unrequested primary-label rule.
    assert event.tolerant_terminal_target_indices == (0, 3)
    assert event.terminal_minimum_distance_mm == 0.5
    assert event.first_union_on_final_segment is False


def test_midline_anywhere_invalidates_p3_core(synthetic_inputs):
    _, targets = load_classifier_masks(synthetic_inputs)
    event = classify_p3_streamline(
        np.asarray([[0.0, 2.0, 1.0], [2.6, 2.0, 1.0]]),
        seed_index=0,
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=targets,
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
    )
    assert event.has_union is True
    assert event.any_midline is True
    assert event.core_valid is False
    assert event.core_reason == "midline_anywhere"


def test_aligned_mask_stack_matches_reference_membership(synthetic_inputs):
    midline, targets = load_classifier_masks(synthetic_inputs)
    masks = [midline, *targets]
    stack = MaskMembershipStack(masks)
    points = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [1.0, 2.0, 1.0],
            [2.5, 1.0, 1.0],
            [3.0, 1.0, 1.0],
            [6.5, 2.0, 2.0],
        ],
        dtype=np.float64,
    )
    expected = np.column_stack(
        [mask.membership(points) for mask in masks]
    )

    assert stack.fast_path is True
    assert np.array_equal(stack.membership(points), expected)
    delta = np.asarray([0.25, -0.5, 1.0], dtype=np.float64)
    expected_delta = max(
        float(
            np.max(np.abs(mask.inverse_affine[:3, :3].dot(delta)))
        )
        for mask in masks
    )
    assert stack.max_delta_voxel(delta) == expected_delta


def test_fast_classifier_matches_reference_sampler(synthetic_inputs):
    midline, targets = load_classifier_masks(synthetic_inputs)
    masks = [midline, *targets]
    fast = MaskMembershipStack(masks)
    reference = MaskMembershipStack.reference(masks)
    rng = np.random.default_rng(20260726)

    streamlines = [
        np.asarray(
            [[0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [4.0, 0.0, 1.0]]
        ),
        np.asarray([[0.0, 2.0, 1.0], [2.6, 2.0, 1.0]]),
    ]
    for _ in range(100):
        vertex_count = int(rng.integers(1, 16))
        start = rng.uniform([0.0, 0.0, 0.0], [1.0, 2.0, 2.0])
        steps = rng.normal(0.0, 0.75, size=(vertex_count, 3))
        steps[0] = start
        streamlines.append(np.cumsum(steps, axis=0))

    for streamline in streamlines:
        observed = classify_p3_streamline(
            streamline,
            seed_index=0,
            midline=midline,
            targets=targets,
            max_voxel_step=0.25,
            tracking_step_mm=0.5,
            membership_stack=fast,
        )
        expected = classify_p3_streamline(
            streamline,
            seed_index=0,
            midline=midline,
            targets=targets,
            max_voxel_step=0.25,
            tracking_step_mm=0.5,
            membership_stack=reference,
        )
        assert_event_equal(observed, expected)


def _traversal_targets(synthetic_inputs):
    return [
        load_mask(synthetic_inputs["targets"][target], target)
        for target in (
            "motor",
            "occipital",
            "parietal",
            "prefrontal",
            "premotor",
            "somatosensory",
            "temporal",
        )
    ]


def test_traversal_sees_every_target_the_path_crosses(synthetic_inputs):
    """The reason the traversal estimator exists.

    A path that enters motor and continues into prefrontal is one sample that
    reached both. P3 stops at motor and can never report prefrontal, which is
    exactly the ProbtrackX-incomparability this removes.
    """
    from p3prod.streaming import classify_traversal_streamline

    path = np.asarray([[0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [5.0, 0.0, 1.0]])
    kwargs = dict(
        seed_index=0,
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
    )

    traversal = classify_traversal_streamline(path, **kwargs)
    first_entry = classify_p3_streamline(path, **kwargs)

    assert traversal.traversed_target_indices == (0, 3)
    assert traversal.reach_any is True
    # First entry is recoverable from the same pass and agrees with P3.
    assert traversal.first_target_indices == first_entry.first_target_indices


def test_traversal_counts_a_target_once_per_streamline(synthetic_inputs):
    """Re-entering a target must not inflate its count."""
    from p3prod.streaming import classify_traversal_streamline

    path = np.asarray(
        [[0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [0.0, 0.0, 1.0], [3.0, 0.0, 1.0]]
    )
    event = classify_traversal_streamline(
        path,
        seed_index=0,
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
    )
    assert event.traversed_target_indices.count(0) == 1


def test_traversal_walks_the_whole_path_not_only_forward_from_the_seed(
    synthetic_inputs,
):
    """Traversal is bidirectional; P3 is not."""
    from p3prod.streaming import classify_traversal_streamline

    path = np.asarray([[3.0, 0.0, 1.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    kwargs = dict(
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
    )

    traversal = classify_traversal_streamline(path, seed_index=1, **kwargs)
    forward_only = classify_p3_streamline(path, seed_index=1, **kwargs)

    assert 0 in traversal.traversed_target_indices
    assert 0 not in forward_only.first_target_indices


def test_traversal_rejects_a_mismatched_membership_stack(synthetic_inputs):
    """The stack guard must apply to traversal too, not only to P3."""
    from p3prod.streaming import (
        MaskMembershipStack,
        classify_traversal_streamline,
    )

    targets = _traversal_targets(synthetic_inputs)
    midline = load_mask(synthetic_inputs["midline_mask"], "midline")
    wrong = MaskMembershipStack([midline, *targets[:-1]])

    with pytest.raises(AnalysisError):
        classify_traversal_streamline(
            np.asarray([[0.0, 0.0, 1.0], [3.0, 0.0, 1.0]]),
            seed_index=0,
            midline=midline,
            targets=targets,
            max_voxel_step=0.25,
            tracking_step_mm=0.5,
            membership_stack=wrong,
        )


@pytest.mark.parametrize("seed_index", [0, 1, 2])
@pytest.mark.parametrize("use_fast_stack", [False, True])
def test_traversal_first_entry_matches_p3_oracle_for_random_paths(
    synthetic_inputs, seed_index, use_fast_stack
):
    """The fused whole/forward scan must preserve the frozen P3 oracle."""

    from p3prod.streaming import (
        MaskMembershipStack,
        classify_traversal_streamline,
    )

    midline = load_mask(synthetic_inputs["midline_mask"], "midline")
    targets = _traversal_targets(synthetic_inputs)
    stack = MaskMembershipStack([midline, *targets])
    if not use_fast_stack:
        stack = MaskMembershipStack.reference([midline, *targets])
    rng = np.random.default_rng(20260812 + seed_index)
    paths = [np.cumsum(rng.normal(size=(12, 3)), axis=0) for _ in range(100)]
    paths.extend(
        [
            np.asarray(
                [
                    [0.0, 0.0, 1.0],
                    [3.0, 0.0, 1.0],
                    [5.0, 0.0, 1.0],
                    [6.0, 0.0, 1.0],
                ]
            ),
            np.asarray(
                [
                    [3.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                    [-1.0, 0.0, 1.0],
                    [5.0, 0.0, 1.0],
                ]
            ),
        ]
    )
    for path in paths:
        kwargs = dict(
            seed_index=seed_index,
            midline=midline,
            targets=targets,
            max_voxel_step=0.25,
            tracking_step_mm=0.5,
            membership_stack=stack,
        )
        traversal = classify_traversal_streamline(path, **kwargs)
        oracle = classify_p3_streamline(path, **kwargs)

        assert traversal.first_target_indices == oracle.first_target_indices
        assert traversal.first_hit_arc_mm == oracle.first_hit_arc_mm


def test_multi_hit_excess_quantifies_the_departure_from_exclusive_targets():
    """The number that makes a cross-engine disagreement interpretable."""
    from p3prod.streaming import TraversalAccumulator, TraversalEvent

    def event(indices):
        return TraversalEvent(
            traversed_target_indices=tuple(indices),
            reach_any=bool(indices),
            first_target_indices=tuple(indices[:1]),
            first_hit_arc_mm=1.0 if indices else None,
            any_midline=False,
            length_mm=10.0,
        )

    exclusive = TraversalAccumulator(target_count=3)
    for indices in ((0,), (1,), (2,)):
        exclusive.add(event(indices))
    assert exclusive.multi_hit_excess == 1.0

    overlapping = TraversalAccumulator(target_count=3)
    overlapping.add(event((0, 1)))
    overlapping.add(event((0, 1, 2)))
    assert overlapping.multi_hit_excess == 2.5

    with_misses = TraversalAccumulator(target_count=3)
    with_misses.add(event((0,)))
    with_misses.add(event(()))
    assert with_misses.attempts == 2
    assert with_misses.reach_any == 1
    assert with_misses.unit_hit_probability()[0] == 0.5

    empty = TraversalAccumulator(target_count=3)
    assert empty.multi_hit_excess is None


def test_two_arm_reverse_serial_path_credits_first_target(synthetic_inputs):
    from p3prod.streaming import classify_traversal_streamline

    # Seed is the last vertex: the only nonempty arm meets motor before prefrontal.
    path = np.asarray([[5.0, 0.0, 1.0], [3.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    kwargs = dict(
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
        first_entry_arms="both",
    )
    event = classify_traversal_streamline(path, seed_index=2, **kwargs)
    reversed_event = classify_traversal_streamline(
        path[::-1], seed_index=0, **kwargs
    )
    for observed in (event, reversed_event):
        assert observed.traversed_target_indices == (0, 3)
        assert observed.first_target_indices == (0,)
        assert observed.first_target_weights == (1.0,)
        assert observed.reach_any is True
    assert_event_equal(event, reversed_event)


def test_two_arm_opposite_arms_credit_both_targets(synthetic_inputs):
    from p3prod.streaming import classify_traversal_streamline

    # Seed at [4, 2, 1]: reverse arm hits occipital [3, 2, 1], forward arm hits prefrontal [5, 0, 1].
    path = np.asarray([[3.0, 2.0, 1.0], [4.0, 2.0, 1.0], [5.0, 0.0, 1.0]])
    base_kwargs = dict(
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
    )
    both = classify_traversal_streamline(
        path, seed_index=1, first_entry_arms="both", **base_kwargs
    )
    both_rev = classify_traversal_streamline(
        path[::-1], seed_index=1, first_entry_arms="both", **base_kwargs
    )
    forward_only = classify_traversal_streamline(
        path, seed_index=1, **base_kwargs
    )

    assert_event_equal(both, both_rev)
    assert both.traversed_target_indices == (1, 3)
    assert both.first_target_indices == (1, 3)
    assert both.first_target_weights == (1.0, 1.0)
    assert forward_only.first_target_indices == (3,)
    assert forward_only.first_target_weights == (1.0,)


def test_two_arm_duplicate_hits_same_arm_and_across_arms_bounded_by_one(
    synthetic_inputs,
):
    from p3prod.streaming import classify_traversal_streamline

    kwargs = dict(
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
        first_entry_arms="both",
    )
    # Same-arm re-entry into motor (0) before hitting prefrontal (3), with empty reverse arm.
    reentry = np.asarray(
        [[0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [1.0, 0.0, 1.0], [3.0, 0.0, 1.0], [5.0, 0.0, 1.0]]
    )
    reentry_event = classify_traversal_streamline(reentry, seed_index=0, **kwargs)
    reentry_rev = classify_traversal_streamline(reentry[::-1], seed_index=4, **kwargs)
    assert_event_equal(reentry_event, reentry_rev)
    assert reentry_event.traversed_target_indices == (0, 3)
    assert reentry_event.first_target_indices == (0,)
    assert reentry_event.first_target_weights == (1.0,)

    # Both arms independently hitting motor (0) must combine via max(1.0, 1.0) == 1.0.
    both_same = np.asarray([[3.0, 0.0, 1.0], [0.0, 0.0, 1.0], [3.0, 0.0, 1.0]])
    both_same_event = classify_traversal_streamline(both_same, seed_index=1, **kwargs)
    assert both_same_event.traversed_target_indices == (0,)
    assert both_same_event.first_target_indices == (0,)
    assert both_same_event.first_target_weights == (1.0,)


def test_two_arm_simultaneous_tie_and_asymmetric_arm_combination(
    synthetic_inputs,
):
    from p3prod.streaming import classify_traversal_streamline

    kwargs = dict(
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
        first_entry_arms="both",
    )
    # [3, 1, 1] is shared by motor (0) and occipital (1); [3, 0, 1] is solo motor (0).
    # Seed at [1, 1, 1]: reverse arm hits solo motor (w_rev = [1.0, 0]),
    # forward arm hits tied {motor, occipital} (w_fwd = [0.5, 0.5]) -> max = [1.0, 0.5].
    asymmetric = np.asarray([[3.0, 0.0, 1.0], [1.0, 1.0, 1.0], [3.0, 1.0, 1.0]])
    event = classify_traversal_streamline(asymmetric, seed_index=1, **kwargs)
    rev_event = classify_traversal_streamline(asymmetric[::-1], seed_index=1, **kwargs)
    assert_event_equal(event, rev_event)
    assert event.traversed_target_indices == (0, 1)
    assert event.first_target_indices == (0, 1)
    assert event.first_target_weights == (1.0, 0.5)

    # Tie {motor, occipital} on one arm and solo prefrontal (3) at [5, 0, 1] on the other.
    disjoint_tie = np.asarray([[3.0, 1.0, 1.0], [4.0, 1.0, 1.0], [5.0, 0.0, 1.0]])
    tie_event = classify_traversal_streamline(disjoint_tie, seed_index=1, **kwargs)
    tie_rev = classify_traversal_streamline(disjoint_tie[::-1], seed_index=1, **kwargs)
    assert_event_equal(tie_event, tie_rev)
    assert tie_event.traversed_target_indices == (0, 1, 3)
    assert tie_event.first_target_indices == (0, 1, 3)
    assert tie_event.first_target_weights == (0.5, 0.5, 1.0)


def test_two_arm_single_vertex_and_seed_in_target_edge_cases(synthetic_inputs):
    from p3prod.streaming import classify_traversal_streamline

    kwargs = dict(
        midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
        targets=_traversal_targets(synthetic_inputs),
        max_voxel_step=0.25,
        tracking_step_mm=0.5,
        first_entry_arms="both",
    )
    # 1-vertex streamline outside targets.
    miss_1v = classify_traversal_streamline(
        np.asarray([[0.0, 0.0, 1.0]]), seed_index=0, **kwargs
    )
    assert miss_1v.reach_any is False
    assert miss_1v.traversed_target_indices == ()
    assert miss_1v.first_target_indices == ()
    assert miss_1v.first_target_weights == ()
    assert miss_1v.first_hit_arc_mm is None
    assert miss_1v.length_mm == 0.0

    # 1-vertex streamline inside solo target motor (0).
    solo_1v = classify_traversal_streamline(
        np.asarray([[3.0, 0.0, 1.0]]), seed_index=0, **kwargs
    )
    assert solo_1v.reach_any is True
    assert solo_1v.traversed_target_indices == (0,)
    assert solo_1v.first_target_indices == (0,)
    assert solo_1v.first_target_weights == (1.0,)
    assert solo_1v.first_hit_arc_mm == 0.0
    assert solo_1v.length_mm == 0.0

    # 1-vertex streamline inside tied targets {motor (0), occipital (1)}.
    tied_1v = classify_traversal_streamline(
        np.asarray([[3.0, 1.0, 1.0]]), seed_index=0, **kwargs
    )
    assert tied_1v.reach_any is True
    assert tied_1v.traversed_target_indices == (0, 1)
    assert tied_1v.first_target_indices == (0, 1)
    assert tied_1v.first_target_weights == (0.5, 0.5)
    assert tied_1v.first_hit_arc_mm == 0.0
    assert tied_1v.length_mm == 0.0

    # Multi-vertex streamline with seed vertex [3, 0, 1] inside motor (0),
    # reverse arm visiting temporal (6) at [5, 2, 2], forward arm visiting prefrontal (3) at [5, 0, 1].
    seed_in_target = np.asarray([[5.0, 2.0, 2.0], [3.0, 0.0, 1.0], [5.0, 0.0, 1.0]])
    sit_fwd = classify_traversal_streamline(seed_in_target, seed_index=1, **kwargs)
    sit_rev = classify_traversal_streamline(seed_in_target[::-1], seed_index=1, **kwargs)
    assert_event_equal(sit_fwd, sit_rev)
    assert sit_fwd.traversed_target_indices == (0, 3, 6)
    assert sit_fwd.first_target_indices == (0,)
    assert sit_fwd.first_target_weights == (1.0,)
    assert sit_fwd.first_hit_arc_mm == 0.0


@pytest.mark.parametrize("use_fast_stack", [False, True])
def test_two_arm_reversal_invariance_and_bounds_for_random_paths(
    synthetic_inputs, use_fast_stack
):
    from p3prod.streaming import MaskMembershipStack, classify_traversal_streamline

    midline = load_mask(synthetic_inputs["midline_mask"], "midline")
    targets = _traversal_targets(synthetic_inputs)
    stack = (
        MaskMembershipStack([midline, *targets])
        if use_fast_stack
        else MaskMembershipStack.reference([midline, *targets])
    )
    rng = np.random.default_rng(20261205)
    paths = [
        np.cumsum(rng.normal(scale=1.25, size=(int(rng.integers(1, 14)), 3)), axis=0)
        + np.asarray([2.5, 1.0, 1.0])
        for _ in range(150)
    ]
    paths.extend(
        [
            np.asarray([[3.0, 1.0, 1.0]]),
            np.asarray([[0.0, 0.0, 1.0]]),
            np.asarray([[3.0, 2.0, 1.0], [1.5, 1.5, 1.0], [5.0, 0.0, 1.0]]),
            np.asarray([[5.0, 0.0, 0.0], [3.0, 1.0, 1.0], [5.0, 2.0, 2.0]]),
        ]
    )

    for path in paths:
        candidate_seeds = sorted({0, len(path) // 2, len(path) - 1})
        for seed_index in candidate_seeds:
            event = classify_traversal_streamline(
                path,
                seed_index=seed_index,
                midline=midline,
                targets=targets,
                max_voxel_step=0.25,
                tracking_step_mm=0.5,
                membership_stack=stack,
                first_entry_arms="both",
            )
            reversed_event = classify_traversal_streamline(
                path[::-1],
                seed_index=len(path) - 1 - seed_index,
                midline=midline,
                targets=targets,
                max_voxel_step=0.25,
                tracking_step_mm=0.5,
                membership_stack=stack,
                first_entry_arms="both",
            )
            assert_event_equal(event, reversed_event)

            traversal_vec = np.zeros(len(targets), dtype=np.float64)
            for idx in event.traversed_target_indices:
                traversal_vec[idx] = 1.0
            first_vec = np.zeros(len(targets), dtype=np.float64)
            for idx, weight in zip(
                event.first_target_indices, event.first_target_weights, strict=True
            ):
                assert weight > 0.0
                first_vec[idx] = weight

            assert np.all(first_vec >= 0.0)
            assert np.all(first_vec <= traversal_vec)
            assert bool(event.first_target_indices) is event.reach_any
            if event.reach_any:
                assert 1.0 - 1.0e-12 <= float(first_vec.sum()) <= 2.0 + 1.0e-12


def test_invalid_first_entry_arms_rejected(synthetic_inputs):
    from p3prod.streaming import classify_traversal_streamline

    with pytest.raises(AnalysisError, match="first entry arms"):
        classify_traversal_streamline(
            np.asarray([[0.0, 0.0, 1.0], [3.0, 0.0, 1.0]]),
            seed_index=0,
            midline=load_mask(synthetic_inputs["midline_mask"], "midline"),
            targets=_traversal_targets(synthetic_inputs),
            max_voxel_step=0.25,
            tracking_step_mm=0.5,
            first_entry_arms="reverse",  # type: ignore[arg-type]
        )
