import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import read_compartment_quant as reader  # noqa: E402


def _identity():
    return SimpleNamespace(
        schema_version=reader.CURRENT_CT_MANIFEST_SCHEMA,
        connectivity_weighting="unit",
        raw_unit="mrtrix_first_union_unit_hit_per_attempt",
        p3_seal_path="p3_bundle_seal.json",
        p3_seal_sha256="a" * 64,
        raw_sha256_by_compartment={"striosome": "b" * 64, "matrix": "c" * 64},
        result_sha256_by_role={"indexed_voxels": "d" * 64},
        is_current=True,
    )


def _write_current_ratio_qc(tmp_path: Path, seal_sha256="a" * 64) -> Path:
    results = (
        tmp_path
        / "S1"
        / "mrtrix_tract_ct"
        / "left_ants_competitive_weight-unit_results"
    )
    results.mkdir(parents=True)
    (results / "compartment_voxels_manifest.tsv").write_text("placeholder\n")
    sidecar = results / "compartment_ratio_qc.tsv"
    sidecar.write_text(
        "engine\tconnectivity_weighting\tsource_manifest_schema_version\t"
        "p3_seal_path\tp3_seal_sha256\tsource_raw_sha256\t"
        "source_result_sha256\tmatrix_fraction\n"
        f"mrtrix\tunit\t{reader.CURRENT_CT_MANIFEST_SCHEMA}\t"
        f"p3_bundle_seal.json\t{seal_sha256}\t"
        f"{json.dumps(_identity().raw_sha256_by_compartment, separators=(',', ':'))}\t"
        f"{json.dumps(_identity().result_sha256_by_role, separators=(',', ':'))}"
        "\t0.85\n"
    )
    return sidecar


def test_report_reader_reverifies_current_p3_identity(tmp_path, monkeypatch):
    sidecar = _write_current_ratio_qc(tmp_path)
    calls = []
    monkeypatch.setattr(
        reader,
        "verify_mrtrix_ct_compartment_manifest",
        lambda path, **kwargs: calls.append((path, kwargs)) or _identity(),
    )

    frame = reader.collect(str(tmp_path / "S1"))

    assert len(frame) == 1
    assert frame.iloc[0]["p3_seal_sha256"] == "a" * 64
    assert calls == [
        (
            sidecar.parent / "compartment_voxels_manifest.tsv",
            {
                "expected_weighting": "unit",
                "expected_artifact_identity": {
                    "subject": "S1",
                    "hemisphere": "left",
                    "registration_backend": "ants",
                },
                "allow_legacy": False,
            },
        )
    ]


def test_report_reader_rejects_sidecar_seal_drift(tmp_path, monkeypatch):
    _write_current_ratio_qc(tmp_path, seal_sha256="d" * 64)
    monkeypatch.setattr(
        reader,
        "verify_mrtrix_ct_compartment_manifest",
        lambda *args, **kwargs: _identity(),
    )

    with pytest.raises(ValueError, match="seal differs"):
        reader.collect(str(tmp_path / "S1"))


def test_report_reader_keeps_unclaimed_legacy_rows(tmp_path):
    results = tmp_path / "S1" / "mrtrix_tract_ct" / "left_ants_competitive_results"
    results.mkdir(parents=True)
    (results / "compartment_ratio_qc.tsv").write_text(
        "engine\tmatrix_fraction\nmrtrix\t0.85\n"
    )

    frame = reader.collect(str(tmp_path / "S1"))

    assert len(frame) == 1


def test_report_reader_rejects_mixed_blank_and_current_identity(tmp_path):
    results = (
        tmp_path
        / "S1"
        / "mrtrix_tract_ct"
        / "left_ants_competitive_weight-unit_results"
    )
    results.mkdir(parents=True)
    (results / "compartment_voxels_manifest.tsv").write_text("placeholder\n")
    (results / "compartment_voxels_manifest_tail.tsv").write_text(
        "engine\tcompartment\tconnectivity_weighting\t"
        "source_manifest_schema_version\tp3_seal_path\tp3_seal_sha256\t"
        "source_raw_sha256\n"
        f"mrtrix\tstriosome\tunit\t{reader.CURRENT_CT_MANIFEST_SCHEMA}\t"
        f"p3_bundle_seal.json\t{'a' * 64}\t{'b' * 64}\n"
        f"mrtrix\tmatrix\tunit\t\tp3_bundle_seal.json\t{'a' * 64}\t"
        f"{'c' * 64}\n"
    )

    with pytest.raises(ValueError, match="mixes source_manifest_schema_version"):
        reader.collect(str(tmp_path / "S1"))


def _write_current_fsl_ratio_qc(tmp_path: Path):
    results = (
        tmp_path
        / "S1"
        / "fsl_tract"
        / "tractography_ct_left_ants_competitive_weight-unit_results"
    )
    results.mkdir(parents=True)
    compartments = ("striosome", "matrix")
    raw_paths = tuple(results / f"left_{name}_raw.nii.gz" for name in compartments)
    ratio_paths = tuple(
        results / f"left_{name}_ratio.nii.gz" for name in compartments
    )
    voxel_paths = tuple(
        results / f"left_{name}_voxels.nii.gz" for name in compartments
    )
    raw_receipts = tuple(
        results / f"left_{name}_raw_derivation.json" for name in compartments
    )
    indexed = results / "left_compartments_indexed_voxels.nii.gz"
    bundle = results / "fsl_compartment_bundle.json"
    for path in (*raw_paths, *ratio_paths, *voxel_paths, *raw_receipts, indexed):
        path.write_bytes(path.name.encode())
    bundle.write_text("{}\n")
    manifest = results / "compartment_voxels_manifest.tsv"
    manifest.write_text(
        "compartment\tindex\traw_path\tratio_path\tvoxels_path\n"
        "striosome\t1\tleft_striosome_raw.nii.gz\t"
        "left_striosome_ratio.nii.gz\tleft_striosome_voxels.nii.gz\n"
        "matrix\t2\tleft_matrix_raw.nii.gz\tleft_matrix_ratio.nii.gz\t"
        "left_matrix_voxels.nii.gz\n"
    )
    raw_hashes = {
        compartment: reader.fsl_sha256_file(path)
        for compartment, path in zip(compartments, raw_paths, strict=True)
    }
    result_hashes = {
        **{
            f"raw:{compartment}": reader.fsl_sha256_file(path)
            for compartment, path in zip(compartments, raw_paths, strict=True)
        },
        **{
            f"ratio:{compartment}": reader.fsl_sha256_file(path)
            for compartment, path in zip(compartments, ratio_paths, strict=True)
        },
        **{
            f"voxels:{compartment}": reader.fsl_sha256_file(path)
            for compartment, path in zip(compartments, voxel_paths, strict=True)
        },
        **{
            f"raw_derivation_receipt:{compartment}": reader.fsl_sha256_file(path)
            for compartment, path in zip(compartments, raw_receipts, strict=True)
        },
        "indexed_voxels": reader.fsl_sha256_file(indexed),
        "manifest": reader.fsl_sha256_file(manifest),
    }
    sidecar = results / "compartment_ratio_qc.tsv"
    sidecar.write_text(
        "engine\tconnectivity_weighting\tfsl_bundle_schema_version\t"
        "fsl_bundle_path\tfsl_bundle_sha256\t"
        "fsl_source_map_ledger_sha256\tfsl_random_seed\t"
        "source_raw_sha256\tsource_result_sha256\tmatrix_fraction\n"
        "fsl\tunit\tneurosnake.fsl-compartment-bundle.v2\t"
        f"{bundle.name}\t{reader.fsl_sha256_file(bundle)}\t{'a' * 64}\t42\t"
        f"{json.dumps(raw_hashes, separators=(',', ':'))}\t"
        f"{json.dumps(result_hashes, separators=(',', ':'))}\t0.85\n"
    )
    verified = SimpleNamespace(
        configured_compartments=compartments,
        random_seed=42,
        source_map_ledger_sha256="a" * 64,
        raw_derivation_receipt_paths=raw_receipts,
        raw_paths=raw_paths,
        ratio_paths=ratio_paths,
        voxel_paths=voxel_paths,
        indexed_voxels_path=indexed,
        manifest_path=manifest,
    )
    return sidecar, bundle, verified


def test_report_reader_reverifies_current_fsl_v2_bundle(tmp_path, monkeypatch):
    sidecar, bundle, verified = _write_current_fsl_ratio_qc(tmp_path)
    calls = []
    monkeypatch.setattr(
        reader,
        "verify_fsl_compartment_bundle",
        lambda path, **kwargs: calls.append((path, kwargs)) or verified,
    )

    frame = reader.collect(
        str(tmp_path / "S1"),
        expected_random_seed=42,
    )

    assert len(frame) == 1
    assert calls[0][0] == bundle
    assert calls[0][1]["expected_random_seed"] == 42
    assert calls[0][1]["expected_raw_derivation_receipt_paths"] == list(
        verified.raw_derivation_receipt_paths
    )
    assert calls[0][1]["expected_raw_paths"] == list(verified.raw_paths)
    assert calls[0][1]["expected_ratio_paths"] == list(verified.ratio_paths)
    assert calls[0][1]["expected_voxel_paths"] == list(verified.voxel_paths)
    assert calls[0][1]["expected_indexed_voxels_path"] == (
        verified.indexed_voxels_path
    )
    assert calls[0][1]["expected_manifest_path"] == verified.manifest_path
    assert calls[0][1]["rehash_sources"] is False
    assert frame.iloc[0]["fsl_random_seed"] == 42
    assert sidecar.name == "compartment_ratio_qc.tsv"


def test_report_reader_rejects_current_fsl_without_expected_seed(
    tmp_path,
    monkeypatch,
):
    _sidecar, _bundle, verified = _write_current_fsl_ratio_qc(tmp_path)
    monkeypatch.setattr(
        reader,
        "verify_fsl_compartment_bundle",
        lambda *args, **kwargs: verified,
    )

    with pytest.raises(ValueError, match="requires expected random seed"):
        reader.collect(str(tmp_path / "S1"))


def test_report_reader_rejects_current_fsl_config_seed_drift(tmp_path, monkeypatch):
    _sidecar, _bundle, verified = _write_current_fsl_ratio_qc(tmp_path)
    monkeypatch.setattr(
        reader,
        "verify_fsl_compartment_bundle",
        lambda *args, **kwargs: verified,
    )

    with pytest.raises(ValueError, match="random seed differs from expected config"):
        reader.collect(str(tmp_path / "S1"), expected_random_seed=41)


def test_report_reader_rejects_current_fsl_bundle_digest_drift(
    tmp_path,
    monkeypatch,
):
    sidecar, _bundle, verified = _write_current_fsl_ratio_qc(tmp_path)
    sidecar.write_text(sidecar.read_text().replace(reader.fsl_sha256_file(_bundle), "f" * 64))
    monkeypatch.setattr(
        reader,
        "verify_fsl_compartment_bundle",
        lambda *args, **kwargs: verified,
    )

    with pytest.raises(ValueError, match="bundle digest identity differs"):
        reader.collect(str(tmp_path / "S1"), expected_random_seed=42)


def test_fsl_cq_source_result_resolution_covers_all_sidecar_layouts(tmp_path):
    subject = tmp_path / "S1"
    expected = (
        subject
        / "fsl_tract"
        / "tractography_ct_left_ants_competitive_weight-unit_results"
    )
    assert reader._fsl_result_dir_for_sidecar(
        expected / "compartment_ratio_qc.tsv"
    ) == expected
    assert reader._fsl_result_dir_for_sidecar(
        subject
        / "fsl_tract"
        / "tractography_ct_left_ants_competitive_weight-unit_equalvol"
        / "compartment_microstructure.tsv"
    ) == expected
    assert reader._fsl_result_dir_for_sidecar(
        subject
        / "reverse_quant"
        / "fsl_left_ants_competitive_weight-unit_connectivity.tsv"
    ) == expected
