import nibabel as nib
import numpy as np
import pytest

from p3prod.analysis import analyze_p3
from p3prod.constants import AnalysisError, STARTS_PER_VOXEL, TARGET_IDS


def run_analysis(inputs):
    return analyze_p3(
        tck_path=inputs["tck"],
        seeds_path=inputs["seeds"],
        seed_mask_path=inputs["seed_mask"],
        midline_mask_path=inputs["midline_mask"],
        target_paths=inputs["targets"],
        length_histogram_edges_mm=[0, 1, 3, 5],
    )


def row_for(result, voxel):
    matches = np.all(result.seed_voxels == np.asarray(voxel), axis=1)
    return int(np.flatnonzero(matches)[0])


def test_end_to_end_fractional_maps_and_states(synthetic_inputs):
    result = run_analysis(synthetic_inputs)
    motor = TARGET_IDS.index("motor")
    occipital = TARGET_IDS.index("occipital")
    motor_seed = row_for(result, (0, 0, 1))
    overlap_seed = row_for(result, (0, 1, 1))
    invalid_seed = row_for(result, (0, 2, 1))

    assert result.target_counts.shape == (4, 7)
    np.testing.assert_array_equal(
        result.attempts, np.full(4, STARTS_PER_VOXEL)
    )
    assert int(np.sum(result.accepted_counts)) == 3
    assert result.accepted_counts[row_for(result, (0, 0, 0))] == 0
    assert result.target_counts[motor_seed, motor] == 1.0
    assert result.target_counts[overlap_seed, motor] == 0.5
    assert result.target_counts[overlap_seed, occipital] == 0.5
    assert np.sum(result.target_counts[invalid_seed]) == 0.0
    assert result.target_arc_sums_mm[overlap_seed, motor] == pytest.approx(1.3)
    assert result.conditional_proportions[overlap_seed, motor] == 0.5
    assert result.conditional_proportions[overlap_seed, occipital] == 0.5
    assert result.wta_state[motor_seed] == 1
    assert result.wta_state[overlap_seed] == 2
    assert result.wta_label_index[overlap_seed] == -2
    assert result.wta_state[invalid_seed] == 0
    assert result.wta_state[row_for(result, (0, 0, 0))] == 0

    # Equal nearest-core distance at the overlap is resolved by frozen order.
    assert result.nearest_core_target_counts[motor_seed, motor] == 1.0
    assert result.nearest_core_target_counts[overlap_seed, motor] == 1.0
    assert np.sum(result.nearest_core_target_counts[:, occipital]) == 0.0

    metadata = result.metadata
    assert metadata["track_count"] == 3
    assert metadata["integrity"]["fractional_primary_mass"] == 2.0
    assert metadata["seed_ledger"]["raw_row_count"] == 5
    assert metadata["seed_ledger"]["repeated_accepted_index_rows"] == 1
    assert metadata["seed_ledger"]["trailing_rejected_attempt_rows"] == 1
    assert metadata["p3_diagnostics"]["union_hit_count"] == 3
    assert metadata["p3_diagnostics"]["midline_any_count"] == 1
    assert metadata["p3_diagnostics"]["core_valid_count"] == 2
    assert metadata["p3_diagnostics"]["tolerant_termination_count"] == 3
    assert metadata["p3_diagnostics"]["step_tolerant_core_valid_count"] == 2
    assert (
        metadata["p3_diagnostics"][
            "strict_stored_representation_valid_count"
        ]
        == 2
    )
    assert (
        metadata["short_track_histograms"]["stored_streamline_length_mm"][
            "total_count"
        ]
        == 3
    )
    assert metadata["memory_contract"]["retained_per_track_records"] == 0
    assert "accepted_seed_records" not in metadata
    assert (
        metadata["short_track_histograms"][
            "primary_fractional_first_hit_arc_by_target"
        ]["motor"]["total_fractional_hit_mass"]
        == 1.5
    )


def test_seed_on_closed_voxel_face_is_attributed_to_active_seed_voxel(
    synthetic_inputs,
):
    tck = nib.streamlines.load(synthetic_inputs["tck"])
    streamlines = [
        np.asarray(streamline, dtype=np.float32)
        for streamline in tck.tractogram.streamlines
    ]
    streamlines[0][0] = np.asarray([0.5, 1.0, 1.0], dtype=np.float32)
    nib.streamlines.save(
        nib.streamlines.Tractogram(
            streamlines, affine_to_rasmm=np.eye(4)
        ),
        synthetic_inputs["tck"],
    )
    seeds = synthetic_inputs["tmp_path"] / "successful_seeds.txt"
    seeds.write_text(
        seeds.read_text(encoding="utf-8").replace(
            "0,0,0,1,1\n1,0", "0,0,0.5,1,1\n1,0"
        ),
        encoding="utf-8",
    )

    result = run_analysis(synthetic_inputs)

    assert result.accepted_counts[row_for(result, (0, 1, 1))] == 1
    assert (
        result.metadata["p3_diagnostics"][
            "seed_mask_boundary_resolution_count"
        ]
        == 1
    )
    assert (
        result.metadata["integrity"][
            "all_recorded_seeds_resolved_to_active_closed_mask_support"
        ]
        is True
    )


@pytest.mark.parametrize("case", ["renamed", "single", "empty"])
def test_target_ids_are_exact_and_fixed(synthetic_inputs, case):
    targets = dict(synthetic_inputs["targets"])
    if case == "renamed":
        targets["other"] = targets.pop("temporal")
    elif case == "single":
        targets = {"motor": targets["motor"]}
    else:
        targets = {}
    with pytest.raises(AnalysisError, match="frozen target IDs"):
        analyze_p3(
            tck_path=synthetic_inputs["tck"],
            seeds_path=synthetic_inputs["seeds"],
            seed_mask_path=synthetic_inputs["seed_mask"],
            midline_mask_path=synthetic_inputs["midline_mask"],
            target_paths=targets,
            length_histogram_edges_mm=[0, 1],
        )


def test_dynamic_target_contract_preserves_declared_order(synthetic_inputs):
    targets = {
        target: synthetic_inputs["targets"][target]
        for target in ("occipital", "motor")
    }
    result = analyze_p3(
        tck_path=synthetic_inputs["tck"],
        seeds_path=synthetic_inputs["seeds"],
        seed_mask_path=synthetic_inputs["seed_mask"],
        midline_mask_path=synthetic_inputs["midline_mask"],
        target_paths=targets,
        target_contract="dynamic",
        length_histogram_edges_mm=[0, 1, 3, 5],
    )

    assert result.target_ids == ("occipital", "motor")
    assert result.target_counts.shape == (4, 2)
    assert result.metadata["schema_version"] == "p3-production-analysis.result.v3"
    assert result.metadata["target_contract"] == "dynamic"
    frozen = run_analysis(synthetic_inputs)
    for name in ("target_counts", "target_arc_sums_mm", "conditional_proportions"):
        np.testing.assert_array_equal(
            getattr(result, name), getattr(frozen, name)[:, [1, 0]]
        )


def test_dynamic_single_target_exact_maps_and_nohit(synthetic_inputs, tmp_path):
    import json

    from p3prod.output import write_outputs
    from neurosnake.p3_maps import resolve_p3_target_maps

    result = analyze_p3(
        tck_path=synthetic_inputs["tck"],
        seeds_path=synthetic_inputs["seeds"],
        seed_mask_path=synthetic_inputs["seed_mask"],
        midline_mask_path=synthetic_inputs["midline_mask"],
        target_paths={"whole_striatum": synthetic_inputs["targets"]["motor"]},
        target_contract="dynamic",
        length_histogram_edges_mm=[0, 1, 3, 5],
    )
    assert result.target_ids == ("whole_striatum",)
    np.testing.assert_array_equal(result.target_counts[:, 0], [0, 1, 1, 0])
    np.testing.assert_allclose(result.target_arc_sums_mm[:, 0], [0, 2.6, 2.6, 0])
    np.testing.assert_array_equal(result.conditional_proportions[:, 0], [0, 1, 1, 0])
    np.testing.assert_array_equal(result.wta_state, [0, 1, 1, 0])
    bundle = tmp_path / "single-bundle"
    write_outputs(result, bundle)
    summary = json.loads((bundle / "summary.json").read_text())
    assert summary["schema_version"] == "p3-production-analysis.result.v3"
    assert summary["target_contract"] == "dynamic"
    assert summary["target_ids"] == ["whole_striatum"]
    assert list(summary["output_manifest"]["target_maps"]) == ["whole_striatum"]
    states = summary["output_manifest"]["state_maps"]
    assert states["wta_nifti_labels"] == {"-1": "tie", "0": "no_hit", "1": "whole_striatum"}
    wta = nib.load(bundle / states["wta"]).get_fdata()
    nohit = nib.load(bundle / states["nohit"]).get_fdata()
    assert wta[0, 0, 1] == wta[0, 1, 1] == 1
    assert wta[0, 0, 0] == wta[0, 2, 1] == 0
    assert nohit[0, 0, 0] == nohit[0, 2, 1] == 1
    assert nohit[0, 0, 1] == nohit[0, 1, 1] == 0
    for weighting, contribution in (("unit", 1.0), ("path_length", 2.6)):
        selected = resolve_p3_target_maps(
            bundle, ["whole_striatum"], weighting, require_dynamic=True
        )
        assert len(selected) == 1
        expected = np.zeros((7, 3, 3))
        expected[0, 0, 1] = expected[0, 1, 1] = contribution / STARTS_PER_VOXEL
        np.testing.assert_allclose(nib.load(selected[0]).get_fdata(), expected)


def test_dynamic_target_contract_rejects_unsafe_or_empty_ids(synthetic_inputs):
    common = {
        "tck_path": synthetic_inputs["tck"],
        "seeds_path": synthetic_inputs["seeds"],
        "seed_mask_path": synthetic_inputs["seed_mask"],
        "midline_mask_path": synthetic_inputs["midline_mask"],
        "target_contract": "dynamic",
        "length_histogram_edges_mm": [0, 1],
    }
    with pytest.raises(AnalysisError, match="at least one"):
        analyze_p3(target_paths={}, **common)
    with pytest.raises(AnalysisError, match="safe non-path"):
        analyze_p3(
            target_paths={
                "../motor": synthetic_inputs["targets"]["motor"],
                "occipital": synthetic_inputs["targets"]["occipital"],
            },
            **common,
        )
