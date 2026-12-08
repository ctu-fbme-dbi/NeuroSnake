import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qc_montage as qc  # noqa: E402


def test_manifest_name_map_prefers_target_identity(tmp_path):
    manifest = tmp_path / "target_manifest.tsv"
    manifest.write_text(
        "index\tcompartment\tcomparison_target_id\n"
        "1\tthalamus\tmotor\n"
        "2\tthalamus\tvisual\n"
    )
    assert qc._load_manifest_name_map(manifest) == {1: "motor", 2: "visual"}


def test_manifest_name_map_supports_compartment_artifact(tmp_path):
    manifest = tmp_path / "compartment_voxels_manifest.tsv"
    manifest.write_text("index\tcompartment\n1\tstriosome\n2\tmatrix\n")
    assert qc._load_manifest_name_map(manifest) == {1: "striosome", 2: "matrix"}


def test_manifest_name_map_rejects_duplicate_names(tmp_path):
    manifest = tmp_path / "bad.tsv"
    manifest.write_text("index\tcompartment\n1\tthalamus\n2\tthalamus\n")
    with pytest.raises(ValueError, match="unique"):
        qc._load_manifest_name_map(manifest)


def test_weighted_mrtrix_qc_reverifies_and_propagates_seal(tmp_path, monkeypatch):
    result = (
        tmp_path
        / "S1"
        / "mrtrix_tract_ct"
        / "left_ants_competitive_weight-unit_results"
    )
    result.mkdir(parents=True)
    label_map = result / "left_compartments_indexed_voxels.mif"
    label_map.write_bytes(b"map")
    manifest = result / "compartment_voxels_manifest.tsv"
    manifest.write_text("index\tcompartment\n1\tstriosome\n2\tmatrix\n")
    calls = []
    monkeypatch.setattr(
        qc,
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

    identity = qc._verify_compartment_manifest_identity(
        manifest, label_map, "mrtrix"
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
    assert identity["source_manifest_schema_version"] == (
        "neurosnake-compartment-manifest-v3"
    )
    assert identity["p3_seal_sha256"] == "a" * 64
    assert identity["p3_seal_path"] == "p3_bundle_seal.json"
    assert "matrix=" in identity["source_raw_sha256"]
    assert "indexed_voxels" in identity["source_result_sha256"]


def test_weighted_fsl_qc_reverifies_v2_bundle_and_propagates_identity(
    tmp_path,
    monkeypatch,
):
    result = (
        tmp_path
        / "S1"
        / "fsl_tract"
        / "tractography_ct_left_ants_competitive_weight-path_length_results"
    )
    result.mkdir(parents=True)
    label_map = result / "left_compartments_indexed_voxels.nii.gz"
    label_map.write_bytes(b"map")
    compartments = ("striosome", "matrix")
    raw_paths = []
    ratio_paths = []
    voxel_paths = []
    raw_receipts = []
    for compartment in compartments:
        raw = result / f"left_{compartment}_raw.nii.gz"
        ratio = result / f"left_{compartment}_ratio.nii.gz"
        voxel = result / f"left_{compartment}_voxels.nii.gz"
        raw_receipt = result / f"left_{compartment}_raw_derivation.json"
        for path in (raw, ratio, voxel, raw_receipt):
            path.write_bytes(path.name.encode())
        raw_paths.append(raw)
        ratio_paths.append(ratio)
        voxel_paths.append(voxel)
        raw_receipts.append(raw_receipt)
    bundle = result / "fsl_compartment_bundle.json"
    bundle.write_text("{}\n")
    manifest = result / "compartment_voxels_manifest.tsv"
    manifest.write_text(
        "index\tcompartment\traw_path\tratio_path\tvoxels_path\t"
        "connectivity_weighting\traw_unit\n"
        "1\tstriosome\tleft_striosome_raw.nii.gz\t"
        "left_striosome_ratio.nii.gz\tleft_striosome_voxels.nii.gz\t"
        "path_length\tprobtrackx_path_distance_weighted_contribution\n"
        "2\tmatrix\tleft_matrix_raw.nii.gz\tleft_matrix_ratio.nii.gz\t"
        "left_matrix_voxels.nii.gz\tpath_length\t"
        "probtrackx_path_distance_weighted_contribution\n"
    )
    calls = []
    monkeypatch.setattr(
        qc,
        "verify_fsl_compartment_bundle",
        lambda path, **kwargs: calls.append((path, kwargs))
        or SimpleNamespace(
            configured_compartments=compartments,
            random_seed=42,
            source_map_ledger_sha256="a" * 64,
            raw_derivation_receipt_paths=tuple(raw_receipts),
            raw_paths=tuple(raw_paths),
            ratio_paths=tuple(ratio_paths),
            voxel_paths=tuple(voxel_paths),
            indexed_voxels_path=label_map,
            manifest_path=manifest,
        ),
    )

    identity = qc._verify_compartment_manifest_identity(
        manifest,
        label_map,
        "fsl",
        expected_random_seed=42,
    )

    assert calls[0][0] == bundle
    assert calls[0][1]["expected_random_seed"] == 42
    assert calls[0][1]["expected_raw_derivation_receipt_paths"] == raw_receipts
    assert identity["connectivity_weighting"] == "path_length"
    assert identity["raw_unit"] == (
        "probtrackx_path_distance_weighted_contribution"
    )
    assert identity["fsl_bundle_schema_version"] == (
        "neurosnake.fsl-compartment-bundle.v2"
    )
    assert identity["fsl_random_seed"] == 42
    assert "raw_derivation_receipt:matrix" in identity["source_result_sha256"]


def test_weighted_qc_rejects_ambiguous_engine_identity(tmp_path):
    result = tmp_path / "copied_weight-unit_results"
    result.mkdir()
    label_map = result / "left_compartments_indexed_voxels.nii.gz"
    label_map.write_bytes(b"map")
    manifest = result / "compartment_voxels_manifest.tsv"
    manifest.write_text(
        "manifest_schema_version\tindex\tcompartment\tconnectivity_weighting\n"
        "neurosnake-compartment-manifest-v3\t1\tstriosome\tunit\n"
    )

    with pytest.raises(ValueError, match="engine identity"):
        qc._verify_compartment_manifest_identity(manifest, label_map, "unknown")


def test_fsl_qc_rejects_mrtrix_p3_claims(tmp_path):
    result = tmp_path / "left_ants_competitive_weight-unit_results"
    result.mkdir()
    label_map = result / "left_compartments_indexed_voxels.nii.gz"
    label_map.write_bytes(b"map")
    manifest = result / "compartment_voxels_manifest.tsv"
    manifest.write_text(
        "index\tcompartment\tconnectivity_weighting\traw_unit\t"
        "p3_seal_sha256\n"
        "1\tstriosome\tunit\tprobtrackx_unit_sample_contribution\t"
        f"{'a' * 64}\n"
    )

    with pytest.raises(ValueError, match="cannot claim MRtrix P3"):
        qc._verify_compartment_manifest_identity(manifest, label_map, "fsl")
