import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_compartment_overlap_ct as driver  # noqa: E402


def _write_method(root, directory, local_labels, manifest_rows):
    result = root / "S1" / directory
    result.mkdir(parents=True)
    image_path = result / "left_compartments_indexed_voxels.nii.gz"
    image = nib.Nifti1Image(
        np.asarray(local_labels, dtype=np.int16).reshape((3, 1, 1)), np.eye(4)
    )
    image.header.set_xyzt_units("mm")
    nib.save(image, image_path)
    with (result / "compartment_voxels_manifest.tsv").open(
        "w", newline=""
    ) as handle:
        extra_fields = sorted(
            set().union(*(row.keys() for row in manifest_rows))
            - {"index", "compartment"}
        )
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "compartment", *extra_fields],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)


def test_driver_uses_each_operand_manifest_for_reversed_local_codes(tmp_path):
    _write_method(
        tmp_path,
        "fsl/left_ants_competitive_results",
        [1, 2, 0],
        [
            {"index": 1, "compartment": "striosome"},
            {"index": 2, "compartment": "matrix"},
        ],
    )
    _write_method(
        tmp_path,
        "mrtrix/left_ants_competitive_results",
        [2, 1, 0],
        [
            {"index": 1, "compartment": "matrix"},
            {"index": 2, "compartment": "striosome"},
        ],
    )
    engines = [
        {
            "engine": "fsl",
            "engine_subdir": "fsl",
            "glob": "left_ants_competitive_results/left_compartments_indexed_voxels.nii.gz",
            "method_regex": "left_(ants)_competitive_results",
        },
        {
            "engine": "mrtrix",
            "engine_subdir": "mrtrix",
            "glob": "left_ants_competitive_results/left_compartments_indexed_voxels.nii.gz",
            "method_regex": "left_(ants)_competitive_results",
        },
    ]

    rows = driver.run(tmp_path, ["S1"], engines, ["left"], tmp_path / "out.csv")

    dice = [row for row in rows if row["metric"] == "dice"]
    assert len(dice) == 2
    assert {row["label"] for row in dice} == {"matrix", "striosome"}
    assert {row["value"] for row in dice} == {1.0}


def test_weighted_mrtrix_operand_propagates_reverified_p3_identity(
    tmp_path, monkeypatch
):
    _write_method(
        tmp_path,
        "mrtrix/left_ants_competitive_weight-unit_results",
        [1, 2, 0],
        [
            {"index": 1, "compartment": "striosome"},
            {"index": 2, "compartment": "matrix"},
        ],
    )
    _write_method(
        tmp_path,
        "fsl_tract/tractography_ct_left_ants_competitive_weight-unit_results",
        [1, 2, 0],
        [
            {
                "index": 1,
                "compartment": "striosome",
                "raw_path": "left_striosome_raw.nii.gz",
                "ratio_path": "left_striosome_ratio.nii.gz",
                "voxels_path": "left_striosome_voxels.nii.gz",
                "connectivity_weighting": "unit",
                "raw_unit": "probtrackx_unit_sample_contribution",
            },
            {
                "index": 2,
                "compartment": "matrix",
                "raw_path": "left_matrix_raw.nii.gz",
                "ratio_path": "left_matrix_ratio.nii.gz",
                "voxels_path": "left_matrix_voxels.nii.gz",
                "connectivity_weighting": "unit",
                "raw_unit": "probtrackx_unit_sample_contribution",
            },
        ],
    )
    fsl_result = (
        tmp_path
        / "S1"
        / "fsl_tract"
        / "tractography_ct_left_ants_competitive_weight-unit_results"
    )
    compartments = ("striosome", "matrix")
    raw_paths = tuple(fsl_result / f"left_{value}_raw.nii.gz" for value in compartments)
    ratio_paths = tuple(
        fsl_result / f"left_{value}_ratio.nii.gz" for value in compartments
    )
    voxel_paths = tuple(
        fsl_result / f"left_{value}_voxels.nii.gz" for value in compartments
    )
    raw_receipts = tuple(
        fsl_result / f"left_{value}_raw_derivation.json" for value in compartments
    )
    for path in (*raw_paths, *ratio_paths, *voxel_paths, *raw_receipts):
        path.write_bytes(path.name.encode())
    bundle = fsl_result / "fsl_compartment_bundle.json"
    bundle.write_text("{}\n")
    calls = []
    monkeypatch.setattr(
        driver,
        "verify_mrtrix_ct_compartment_manifest",
        lambda path, **kwargs: calls.append((path, kwargs))
        or SimpleNamespace(
            schema_version="neurosnake-compartment-manifest-v3",
            connectivity_weighting="unit",
            raw_unit="mrtrix_first_union_unit_hit_per_attempt",
            p3_seal_path="p3_bundle_seal.json",
            p3_seal_sha256="a" * 64,
            raw_sha256_by_compartment={"striosome": "b" * 64, "matrix": "c" * 64},
            result_sha256_by_role={"indexed_voxels": "d" * 64},
            is_current=True,
        ),
    )
    fsl_calls = []
    monkeypatch.setattr(
        driver,
        "verify_fsl_compartment_bundle",
        lambda path, **kwargs: fsl_calls.append((path, kwargs))
        or SimpleNamespace(
            configured_compartments=compartments,
            random_seed=42,
            source_map_ledger_sha256="e" * 64,
            raw_derivation_receipt_paths=raw_receipts,
            raw_paths=raw_paths,
            ratio_paths=ratio_paths,
            voxel_paths=voxel_paths,
            indexed_voxels_path=(
                fsl_result / "left_compartments_indexed_voxels.nii.gz"
            ),
            manifest_path=fsl_result / "compartment_voxels_manifest.tsv",
        ),
    )
    engines = [
        {
            "engine": "mrtrix",
            "engine_subdir": "mrtrix",
            "glob": "left_ants_competitive_weight-unit_results/left_compartments_indexed_voxels.nii.gz",
            "method_regex": "left_(ants)_competitive_weight-unit_results",
            "connectivity_weighting": "unit",
        },
        {
            "engine": "fsl",
            "engine_subdir": "fsl_tract",
            "glob": "tractography_ct_left_ants_competitive_weight-unit_results/left_compartments_indexed_voxels.nii.gz",
            "method_regex": "tractography_ct_left_(ants)_competitive_weight-unit_results",
            "connectivity_weighting": "unit",
        },
    ]

    rows = driver.run(
        tmp_path,
        ["S1"],
        engines,
        ["left"],
        tmp_path / "out.csv",
        expected_random_seed=42,
    )

    assert calls[0][1] == {
        "expected_weighting": "unit",
        "expected_artifact_identity": {
            "subject": "S1",
            "hemisphere": "left",
            "registration_backend": "ants",
        },
        "allow_legacy": False,
    }
    assert {row["connectivity_weighting_a"] for row in rows} == {"unit"}
    assert {row["p3_seal_path_a"] for row in rows} == {"p3_bundle_seal.json"}
    assert {row["p3_seal_sha256_a"] for row in rows} == {"a" * 64}
    assert all("striosome" in row["source_raw_sha256_a"] for row in rows)
    assert all("indexed_voxels" in row["source_result_sha256_a"] for row in rows)
    assert fsl_calls[0][0] == bundle
    assert fsl_calls[0][1]["expected_random_seed"] == 42
    assert fsl_calls[0][1]["expected_raw_derivation_receipt_paths"] == list(
        raw_receipts
    )
    assert {row["fsl_bundle_schema_version_b"] for row in rows} == {
        "neurosnake.fsl-compartment-bundle.v2"
    }
    assert {row["fsl_random_seed_b"] for row in rows} == {42}


def test_overlap_rejects_current_weighted_vs_legacy_operand():
    current = {"identity": {"connectivity_weighting": "unit"}}
    legacy = {"identity": {"connectivity_weighting": ""}}
    with pytest.raises(ValueError, match="different current/legacy weighting"):
        driver._require_matching_connectivity_identity(current, legacy)
