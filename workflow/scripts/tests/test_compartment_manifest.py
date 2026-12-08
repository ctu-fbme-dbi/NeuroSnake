import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake import compartment_manifest as cm  # noqa: E402


ARTIFACT_IDENTITY = {
    "subject": "S1",
    "hemisphere": "left",
    "registration_backend": "ants",
}
COMPARTMENTS = ("striosome", "matrix")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode()
    ).hexdigest()


def _write_tsv(path: Path, fields, rows) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_result(path: Path, content: str) -> tuple[str, str]:
    path.write_bytes(content.encode())
    return path.name, _sha256(path)


def _write_current(tmp_path: Path, *, source_prefix: str = ""):
    seal_path = tmp_path / "p3_bundle_seal.json"
    seal_path.write_bytes(b"sealed-source-evidence\n")
    seal_sha256 = _sha256(seal_path)
    seed_name = "seed_left_from_mni_in_DWI_ants_corrected.mif"
    seed_record = {
        "role": "seed_mif",
        "path": f"/source/{seed_name}",
        "size_bytes": 137,
        "sha256": "e" * 64,
    }

    source_records = {}
    for index, compartment in enumerate(COMPARTMENTS, start=1):
        source_name = f"{compartment}.first_hit_arc_sum_over_attempts_mm.nii.gz"
        source_records[compartment] = {
            "path": f"{source_prefix}/{source_name}" if source_prefix else source_name,
            "size_bytes": 200 + index,
            "sha256": f"{index + 2:x}" * 64,
        }

    source_input_records = [
        {
            "role": "seed_mif",
            "path": seed_name,
            "size_bytes": seed_record["size_bytes"],
            "sha256": seed_record["sha256"],
        },
        {
            "role": "p3_seal",
            "path": seal_path.name,
            "size_bytes": seal_path.stat().st_size,
            "sha256": seal_sha256,
        },
        *(
            {
                "role": f"source_map:{compartment}",
                **source_records[compartment],
            }
            for compartment in COMPARTMENTS
        ),
    ]
    source_ledger_sha256 = _canonical_sha256(source_input_records)
    seal = {
        "selected_inputs": {"files": [seed_record]},
        "postanalysis": {"file_ledger": list(source_records.values())},
    }

    raw_paths = []
    derived_paths = []
    per_compartment = {}
    for compartment in COMPARTMENTS:
        raw = tmp_path / f"left_{compartment}_raw.mif"
        ratio = tmp_path / f"left_{compartment}_ratio.mif"
        voxels = tmp_path / f"left_{compartment}_voxels.mif"
        per_compartment[compartment] = {
            "raw": _write_result(raw, f"raw-{compartment}"),
            "ratio": _write_result(ratio, f"ratio-{compartment}"),
            "voxels": _write_result(voxels, f"voxels-{compartment}"),
        }
        raw_paths.append(raw)
        derived_paths.extend((ratio, voxels))

    shared = {}
    for role, name in (
        ("indexed_voxels", "left_compartments_indexed_voxels.mif"),
        ("density_total", "density_total.mif"),
        ("dominant_ratio", "dominant_ratio.mif"),
        ("wta_max", "wta_max_final.mif"),
    ):
        artifact = tmp_path / name
        shared[role] = _write_result(artifact, role)
        derived_paths.append(artifact)

    rows = []
    for index, compartment in enumerate(COMPARTMENTS, start=1):
        row = {
            "manifest_schema_version": cm.CURRENT_CT_MANIFEST_SCHEMA,
            "compartment": compartment,
            "index": index,
            **ARTIFACT_IDENTITY,
            "mode": "competitive",
            "mode_suffix": "_competitive_weight-path_length",
            "connectivity_weighting": "path_length",
            "raw_unit": "mrtrix_first_union_arc_length_mm_per_attempt",
            "source_map_path": source_records[compartment]["path"],
            "source_map_sha256": source_records[compartment]["sha256"],
            "raw_path": per_compartment[compartment]["raw"][0],
            "raw_sha256": per_compartment[compartment]["raw"][1],
            "ratio_path": per_compartment[compartment]["ratio"][0],
            "ratio_sha256": per_compartment[compartment]["ratio"][1],
            "voxels_path": per_compartment[compartment]["voxels"][0],
            "voxels_sha256": per_compartment[compartment]["voxels"][1],
            "seed_mif_path": seed_name,
            "seed_mif_sha256": seed_record["sha256"],
            "source_input_ledger_sha256_pre": source_ledger_sha256,
            "source_input_ledger_sha256_post": source_ledger_sha256,
            "source_inputs_stable": "true",
            "derivation_contract_version": "neurosnake-mrtrix-ct-derived-v1",
            "wta_min_ratio": "0.5",
            "tie_policy": "unassigned",
            "tie_tolerance": "1e-6",
            "tie_comparison": "exclusive",
            "positive_total_threshold": "0",
            "positive_total_comparison": "exclusive",
            "assignment_contract_version": "neurosnake-categorical-assignment-v1",
            "p3_seal_path": seal_path.name,
            "p3_seal_sha256": seal_sha256,
        }
        for role, (name, digest) in shared.items():
            row[f"{role}_path"] = name
            row[f"{role}_sha256"] = digest
        rows.append(row)

    manifest = tmp_path / "compartment_voxels_manifest.tsv"
    _write_tsv(manifest, cm.CURRENT_CT_MANIFEST_HEADER, rows)
    return manifest, raw_paths, derived_paths, seal


def _patch_seal(monkeypatch, seal, calls=None):
    def verify(*args, **kwargs):
        if calls is not None:
            calls.append((args, kwargs))
        return seal

    monkeypatch.setattr(cm.p3_maps, "verify_p3_seal_reference", verify)


def test_current_manifest_rehashes_seal_source_ledger_and_all_results(
    tmp_path, monkeypatch
):
    manifest, raw_paths, derived_paths, seal = _write_current(tmp_path)
    calls = []
    _patch_seal(monkeypatch, seal, calls)

    identity = cm.verify_mrtrix_ct_compartment_manifest(
        manifest,
        expected_weighting="path_length",
        expected_raw_maps=raw_paths,
        expected_derived_maps=derived_paths,
        expected_compartments=COMPARTMENTS,
        expected_artifact_identity=ARTIFACT_IDENTITY,
        allow_legacy=False,
    )

    assert identity.is_current
    assert identity.raw_paths == tuple(path.resolve() for path in raw_paths)
    assert identity.derived_paths == tuple(path.resolve() for path in derived_paths)
    assert set(identity.raw_sha256_by_compartment) == set(COMPARTMENTS)
    assert set(identity.source_map_sha256_by_compartment) == set(COMPARTMENTS)
    assert len(identity.result_sha256_by_role) == 10
    assert calls == [
        (
            (manifest.parent.resolve(), "p3_bundle_seal.json", _sha256(manifest.parent / "p3_bundle_seal.json")),
            {
                "expected_weighting": "path_length",
                "expected_tractography_type": "ct",
                "expected_target_ids": COMPARTMENTS,
                "expected_artifact_identity": ARTIFACT_IDENTITY,
            },
        )
    ]


def test_current_manifest_accepts_exact_nested_bundle_relative_source_paths(
    tmp_path, monkeypatch
):
    manifest, _, _, seal = _write_current(tmp_path, source_prefix="target_maps")
    _patch_seal(monkeypatch, seal)

    identity = cm.verify_mrtrix_ct_compartment_manifest(
        manifest,
        expected_artifact_identity=ARTIFACT_IDENTITY,
        allow_legacy=False,
    )

    assert identity.source_input_ledger_sha256 == identity.rows[0][
        "source_input_ledger_sha256_pre"
    ]


def test_current_manifest_rejects_duplicate_header_names(tmp_path):
    manifest = tmp_path / "compartment_voxels_manifest.tsv"
    manifest.write_text("index\tindex\tcompartment\n1\t1\tstriosome\n")

    with pytest.raises(ValueError, match="duplicate columns"):
        cm.verify_mrtrix_ct_compartment_manifest(manifest)


def test_current_manifest_rejects_noncanonical_header_order(tmp_path, monkeypatch):
    manifest, _, _, seal = _write_current(tmp_path)
    rows = list(csv.DictReader(manifest.open(newline=""), delimiter="\t"))
    fields = list(cm.CURRENT_CT_MANIFEST_HEADER)
    fields[0], fields[1] = fields[1], fields[0]
    _write_tsv(manifest, fields, rows)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="header is incompatible"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )


@pytest.mark.parametrize("kind", ["raw", "ratio", "voxels", "shared"])
def test_current_manifest_rejects_tampered_result(tmp_path, monkeypatch, kind):
    manifest, raw_paths, derived_paths, seal = _write_current(tmp_path)
    _patch_seal(monkeypatch, seal)
    target = {
        "raw": raw_paths[0],
        "ratio": derived_paths[0],
        "voxels": derived_paths[1],
        "shared": derived_paths[-1],
    }[kind]
    target.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )


def test_current_manifest_rejects_duplicate_result_path(tmp_path, monkeypatch):
    manifest, raw_paths, _, seal = _write_current(tmp_path)
    rows = list(csv.DictReader(manifest.open(newline=""), delimiter="\t"))
    rows[1]["raw_path"] = rows[0]["raw_path"]
    rows[1]["raw_sha256"] = rows[0]["raw_sha256"]
    _write_tsv(manifest, cm.CURRENT_CT_MANIFEST_HEADER, rows)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="reuses a result map"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )

    assert raw_paths[1].is_file()


def test_current_manifest_allows_equal_hashes_for_distinct_result_files(
    tmp_path, monkeypatch
):
    manifest, raw_paths, _, seal = _write_current(tmp_path)
    raw_paths[1].write_bytes(raw_paths[0].read_bytes())
    rows = list(csv.DictReader(manifest.open(newline=""), delimiter="\t"))
    rows[1]["raw_sha256"] = rows[0]["raw_sha256"]
    _write_tsv(manifest, cm.CURRENT_CT_MANIFEST_HEADER, rows)
    _patch_seal(monkeypatch, seal)

    identity = cm.verify_mrtrix_ct_compartment_manifest(
        manifest, expected_artifact_identity=ARTIFACT_IDENTITY
    )

    assert len(set(identity.raw_paths)) == 2
    assert len(set(identity.raw_sha256_by_compartment.values())) == 1


@pytest.mark.parametrize("replace_with_symlink", [False, True])
def test_current_manifest_rejects_missing_or_symlink_result(
    tmp_path, monkeypatch, replace_with_symlink
):
    manifest, raw_paths, _, seal = _write_current(tmp_path)
    raw_paths[0].unlink()
    if replace_with_symlink:
        outside = tmp_path.parent / f"{tmp_path.name}-outside.mif"
        outside.write_bytes(b"raw-striosome")
        raw_paths[0].symlink_to(outside)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="not a regular file"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )


@pytest.mark.parametrize("raw_path", ["../outside.mif", "/tmp/outside.mif"])
def test_current_manifest_rejects_nonlocal_result_path(
    tmp_path, monkeypatch, raw_path
):
    manifest, _, _, seal = _write_current(tmp_path)
    rows = list(csv.DictReader(manifest.open(newline=""), delimiter="\t"))
    rows[0]["raw_path"] = raw_path
    _write_tsv(manifest, cm.CURRENT_CT_MANIFEST_HEADER, rows)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="basename"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )


def test_current_manifest_rejects_wrong_sealed_weighting_channel(
    tmp_path, monkeypatch
):
    manifest, _, _, seal = _write_current(tmp_path)
    rows = list(csv.DictReader(manifest.open(newline=""), delimiter="\t"))
    rows[0]["source_map_path"] = "striosome.unit_hit_over_attempts.nii.gz"
    _write_tsv(manifest, cm.CURRENT_CT_MANIFEST_HEADER, rows)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="sealed path_length channel"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )


@pytest.mark.parametrize(
    "source_path",
    [
        "../striosome.first_hit_arc_sum_over_attempts_mm.nii.gz",
        "/tmp/striosome.first_hit_arc_sum_over_attempts_mm.nii.gz",
        "target_maps//striosome.first_hit_arc_sum_over_attempts_mm.nii.gz",
        "target_maps\\striosome.first_hit_arc_sum_over_attempts_mm.nii.gz",
    ],
)
def test_current_manifest_rejects_noncanonical_source_path(
    tmp_path, monkeypatch, source_path
):
    manifest, _, _, seal = _write_current(tmp_path)
    rows = list(csv.DictReader(manifest.open(newline=""), delimiter="\t"))
    rows[0]["source_map_path"] = source_path
    _write_tsv(manifest, cm.CURRENT_CT_MANIFEST_HEADER, rows)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="bundle-relative POSIX path"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )


def test_current_manifest_rejects_source_ledger_drift(tmp_path, monkeypatch):
    manifest, _, _, seal = _write_current(tmp_path)
    rows = list(csv.DictReader(manifest.open(newline=""), delimiter="\t"))
    rows[0]["source_input_ledger_sha256_post"] = "f" * 64
    rows[1]["source_input_ledger_sha256_post"] = "f" * 64
    _write_tsv(manifest, cm.CURRENT_CT_MANIFEST_HEADER, rows)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="stability ledger"):
        cm.verify_mrtrix_ct_compartment_manifest(
            manifest, expected_artifact_identity=ARTIFACT_IDENTITY
        )


def test_current_manifest_requires_caller_artifact_identity(tmp_path, monkeypatch):
    manifest, _, _, seal = _write_current(tmp_path)
    _patch_seal(monkeypatch, seal)

    with pytest.raises(ValueError, match="requires caller artifact identity"):
        cm.verify_mrtrix_ct_compartment_manifest(manifest)


def test_legacy_manifest_readable_but_cannot_claim_weighting(tmp_path):
    manifest = tmp_path / "compartment_voxels_manifest.tsv"
    fields = ["compartment", "index", "raw_path", "connectivity_weighting", "raw_unit"]
    rows = [
        {
            "compartment": "striosome",
            "index": 1,
            "raw_path": "/historical/raw.mif",
            "connectivity_weighting": "",
            "raw_unit": "sift2_weighted_endpoint_density",
        }
    ]
    _write_tsv(manifest, fields, rows)
    identity = cm.verify_mrtrix_ct_compartment_manifest(manifest)
    assert not identity.is_current
    assert identity.raw_unit == "sift2_weighted_endpoint_density"

    rows[0]["connectivity_weighting"] = "unit"
    _write_tsv(manifest, fields, rows)
    with pytest.raises(ValueError, match="cannot claim current"):
        cm.verify_mrtrix_ct_compartment_manifest(manifest)
