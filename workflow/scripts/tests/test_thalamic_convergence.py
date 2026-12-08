import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_thalamic_convergence import (  # noqa: E402
    analyze_convergence,
    load_mapping,
    surface_metrics,
)
from resample_thalamic_reference import resample_labels  # noqa: E402


def _save(path, data, affine=None):
    nib.save(
        nib.Nifti1Image(np.asarray(data), np.eye(4) if affine is None else affine),
        path,
    )


def test_resample_labels_uses_reference_grid_and_nearest_neighbor(tmp_path):
    source = tmp_path / "source.nii.gz"
    reference = tmp_path / "reference.nii.gz"
    output = tmp_path / "output.nii.gz"
    values = np.zeros((3, 3, 3), dtype=np.int16)
    values[1, 1, 1] = 8103
    _save(source, values)
    _save(reference, np.zeros((6, 6, 6)), np.diag([0.5, 0.5, 0.5, 1]))

    resample_labels(source, reference, output)
    result = nib.load(output)
    observed = np.asarray(result.dataobj)
    assert result.shape == (6, 6, 6)
    assert np.array_equal(result.affine, np.diag([0.5, 0.5, 0.5, 1]))
    assert set(np.unique(observed)) == {0, 8103}


def test_mapping_rejects_duplicate_primary_nucleus(tmp_path):
    path = tmp_path / "mapping.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "mapping_id": "bad",
                "primary_groups": {
                    "one": {"target": "a", "nuclei": ["MDl"]},
                    "two": {"target": "b", "nuclei": ["MDl"]},
                },
                "multi_target_hypotheses": {},
            }
        )
    )
    with pytest.raises(ValueError, match="occurs in primary groups"):
        load_mapping(path)


def test_frozen_mapping_uses_all_seven_pipeline_target_families():
    mapping_path = (
        Path(__file__).resolve().parents[2]
        / "analyzes"
        / "configs"
        / "mappings"
        / "freesurfer_nuclei_to_connectivity_groups.yaml"
    )
    mapping = load_mapping(mapping_path)
    targets = {spec["target"] for spec in mapping["primary_groups"].values()}
    assert targets == {
        "mask_prefrontal",
        "mask_premotor",
        "mask_motor",
        "mask_somatosensory",
        "mask_parietal",
        "mask_occipital",
        "mask_temporal",
    }


def test_surface_metrics_are_in_millimetres():
    reference = np.zeros((7, 7, 7), dtype=bool)
    prediction = np.zeros_like(reference)
    reference[2:5, 2:5, 2:5] = True
    prediction[3:6, 2:5, 2:5] = True
    result = surface_metrics(reference, prediction, (2.0, 1.0, 1.0))
    assert result["hausdorff95_mm"] == pytest.approx(2.0)
    assert 0 < result["surface_dice_1mm"] < 1
    assert result["surface_dice_2mm"] == pytest.approx(1.0)


def test_convergence_emits_profiles_overlap_and_qc_maps(tmp_path):
    shape = (6, 6, 6)
    reference = np.zeros(shape, dtype=np.int16)
    reference[1:3, 1:3, 1:3] = 8101
    reference[3:5, 3:5, 3:5] = 8102
    reference_path = tmp_path / "reference.nii.gz"
    _save(reference_path, reference)

    reference_manifest = tmp_path / "reference.tsv"
    reference_manifest.write_text(
        "name\themisphere\toriginal_id\tcompressed_id\tobserved_id\tpresent\tencoding\n"
        "Left-MDl\tleft\t8101\t1\t8101\ttrue\toriginal_id\n"
        "Left-LGN\tleft\t8102\t2\t8102\ttrue\toriginal_id\n"
    )
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text(
        yaml.safe_dump(
            {
                "mapping_id": "synthetic-v1",
                "primary_groups": {
                    "prefrontal": {
                        "target": "mask_prefrontal",
                        "nuclei": ["MDl"],
                    },
                    "occipital": {
                        "target": "mask_occipital",
                        "nuclei": ["LGN"],
                    },
                },
                "multi_target_hypotheses": {},
            },
            sort_keys=False,
        )
    )

    parcellation = tmp_path / "parcellation"
    (parcellation / "probability").mkdir(parents=True)
    prefrontal = np.full(shape, 0.1, dtype=np.float32)
    occipital = np.full(shape, 0.9, dtype=np.float32)
    prefrontal[reference == 8101] = 0.9
    occipital[reference == 8101] = 0.1
    indexed = np.where(prefrontal > occipital, 1, 2).astype(np.int16)
    assigned = np.ones(shape, dtype=np.uint8)
    _save(parcellation / "probability" / "pre.nii.gz", prefrontal)
    _save(parcellation / "probability" / "occ.nii.gz", occipital)
    _save(parcellation / "left_targets_indexed_voxels.nii.gz", indexed)
    _save(parcellation / "left_target_assigned_mask.nii.gz", assigned)
    _save(
        parcellation / "left_target_assignment_state.nii.gz",
        np.full(shape, 6, dtype=np.uint8),
    )
    (parcellation / "target_manifest.tsv").write_text(
        "manifest_schema_version\tcomparison_target_id\tindex\t"
        "probability_map_path\tconnectivity_weighting\traw_unit\n"
        "neurosnake-target-manifest-v3\tmask_prefrontal\t1\t"
        "probability/pre.nii.gz\tunit\tmrtrix_first_union_unit_hit_per_attempt\n"
        "neurosnake-target-manifest-v3\tmask_occipital\t2\t"
        "probability/occ.nii.gz\tunit\tmrtrix_first_union_unit_hit_per_attempt\n"
    )
    (parcellation / "target_parcellation_provenance.json").write_text(
        json.dumps(
            {
                "manifest_schema_version": "neurosnake-target-manifest-v3",
                "engine": "mrtrix",
                "hemisphere": "left",
                "registration_backend": "ants",
                "mode": "competitive",
                "connectivity_weighting": "unit",
                "raw_unit": "mrtrix_first_union_unit_hit_per_attempt",
            }
        )
    )

    out = tmp_path / "out"
    analyze_convergence(
        reference_labels_path=reference_path,
        reference_manifest_path=reference_manifest,
        target_parcellation_dir=parcellation,
        mapping_path=mapping,
        out_dir=out,
        subject="900001",
        hemisphere="left",
        engine="mrtrix",
        registration_backend="ants",
        mode="competitive",
        connectivity_weighting="unit",
        minimum_nucleus_voxels=2,
    )

    with (out / "metrics.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    expected = [
        row
        for row in rows
        if row["nucleus"] == "MDl" and row["metric"] == "expected_enrichment_vs_uniform"
    ]
    assert float(expected[0]["value"]) == pytest.approx(1.8)
    dice = [
        row for row in rows if row["group"] == "prefrontal" and row["metric"] == "dice"
    ]
    assert float(dice[0]["value"]) > 0
    assert {row["connectivity_weighting"] for row in rows} == {"unit"}
    assert {row["metric_version"] for row in rows} == {
        "neurosnake-thalamic-convergence-v3"
    }
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["connectivity_weighting"] == "unit"
    assert provenance["metric_version"] == "neurosnake-thalamic-convergence-v3"
    assert provenance["reference_role"].endswith("not_ground_truth")
    assert len(provenance["mapping_sha256"]) == 64
    assert (out / "mapping.yaml").is_file()
    assert (out / "group_disagreement.nii.gz").is_file()
    assert (out / "group_typed_disagreement.nii.gz").is_file()
    assert (out / "group_typed_confusion.tsv").is_file()
    qc = json.loads((out / "qc.json").read_text())
    assert qc["typed_transition"]["contract_version"] == (
        "neurosnake-typed-label-transition-v1"
    )
    assert (out / ".complete").is_file()


def test_convergence_rejects_requested_weighting_missing_from_manifest(tmp_path):
    parcellation = tmp_path / "parcellation"
    parcellation.mkdir()
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text(
        yaml.safe_dump(
            {
                "mapping_id": "identity-test-v1",
                "primary_groups": {},
                "multi_target_hypotheses": {},
            }
        )
    )
    (parcellation / "target_manifest.tsv").write_text(
        "manifest_schema_version\tcomparison_target_id\tindex\t"
        "probability_map_path\traw_unit\n"
        "neurosnake-target-manifest-v2\tmotor\t1\tmotor.nii.gz\t"
        "mrtrix_first_union_hits_per_seed_attempt\n"
    )

    with pytest.raises(ValueError, match="differs from target manifest"):
        analyze_convergence(
            reference_labels_path=tmp_path / "unused-reference.nii.gz",
            reference_manifest_path=tmp_path / "unused-reference.tsv",
            target_parcellation_dir=parcellation,
            mapping_path=mapping,
            out_dir=tmp_path / "out",
            subject="S1",
            hemisphere="left",
            engine="mrtrix",
            registration_backend="ants",
            mode="competitive",
            connectivity_weighting="unit",
        )
