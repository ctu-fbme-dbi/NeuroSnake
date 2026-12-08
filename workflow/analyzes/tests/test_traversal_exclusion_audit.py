import csv
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_LIB = ROOT / "workflow/lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from p3prod.masks import load_mask  # noqa: E402
import neurosnake.traversal_exclusion_audit as audit_module  # noqa: E402
from neurosnake.traversal_exclusion_audit import (  # noqa: E402
    _classify,
    _cpp_round_away_from_zero,
    _extract_track,
    _first_densified_contact,
    _parse_container_validation,
    _stored_membership_summary,
)


MRTRIX_COMMIT = "4de85a4381f01a15e2f9c52e48f056f55ce1b83b"


def _mask(tmp_path: Path):
    data = np.zeros((3, 3, 3), dtype=np.uint8)
    data[1, 1, 1] = 1
    path = tmp_path / "exclude.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    return load_mask(str(path), "exclusion")


def _record(path: Path) -> dict:
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _write_container_validation(path: Path, container: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "container",
                "fsl_version",
                "ptx2_version",
                "probtrackx2_gpu",
                "mrtrix_version",
                "status",
            )
        )
        writer.writerow(
            (
                container,
                "6.0.7.22",
                "2602.0",
                "/opt/fsl/bin/probtrackx2_gpu",
                MRTRIX_COMMIT,
                "accepted",
            )
        )


def test_cpp_round_uses_half_away_from_zero():
    values = np.asarray([-1.5, -0.5, -0.49, 0.49, 0.5, 1.5])
    assert _cpp_round_away_from_zero(values).tolist() == [-2, -1, 0, 0, 1, 2]


def test_densified_chord_contact_is_separate_from_stored_vertices(tmp_path):
    mask = _mask(tmp_path)
    streamline = np.asarray([[0.4, 1, 1], [1.6, 1, 1]], dtype=np.float64)
    stored = _stored_membership_summary(mask, streamline)
    contact = _first_densified_contact(mask, streamline)

    assert stored["consumer_float64_nearest"]["intersection"] is False
    assert (
        stored["mrtrix_float32_nearest_emulation_non_authoritative"][
            "intersection"
        ]
        is False
    )
    assert contact is not None
    assert contact["segment_index"] == 0
    assert contact["is_stored_vertex"] is False
    assert contact["consumer_rounded_index"] == [1, 1, 1]
    assert contact["mask_value"] is True
    assert contact["nearest_voxel_face_distance_mm"] > 0


@pytest.mark.parametrize(
    (
        "native_avoids",
        "consumer_stored",
        "emulated_stored",
        "densified",
        "expected",
    ),
    [
        (
            True,
            False,
            False,
            True,
            "native_compliant_densified_chord_only_contact",
        ),
        (True, False, False, False, "reported_contact_not_reproduced"),
        (True, True, False, True, "native_consumer_boundary_disagreement"),
        (False, True, True, True, "native_stored_vertex_contact"),
        (
            False,
            False,
            False,
            True,
            "native_contact_without_stored_vertex_emulation",
        ),
    ],
)
def test_classification_is_explicit(
    native_avoids,
    consumer_stored,
    emulated_stored,
    densified,
    expected,
):
    assert (
        _classify(
            native_avoids=native_avoids,
            consumer_stored_intersection=consumer_stored,
            emulated_stored_intersection=emulated_stored,
            densified_intersection=densified,
        )
        == expected
    )


def test_extract_track_uses_zero_based_index(tmp_path):
    tracks = [
        np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
        np.asarray([[2, 0, 0], [3, 0, 0]], dtype=np.float32),
    ]
    path = tmp_path / "tracks.tck"
    nib.streamlines.save(
        nib.streamlines.Tractogram(tracks, affine_to_rasmm=np.eye(4)), path
    )
    selected, count, header = _extract_track(path, 1)
    assert count == 2
    assert selected.tolist() == tracks[1].astype(np.float64).tolist()
    assert int(header["count"]) == 2


def test_container_validation_is_exact_and_bound_to_image(tmp_path):
    container = tmp_path / "mrtrix.sif"
    container.write_bytes(b"image")
    validation = tmp_path / "validation.tsv"
    _write_container_validation(validation, container)
    row = _parse_container_validation(
        validation,
        container_path=container,
        expected_mrtrix_commit=MRTRIX_COMMIT,
    )
    assert row["mrtrix_version"] == MRTRIX_COMMIT


def test_end_to_end_audit_publishes_only_diagnostic_evidence(
    tmp_path, monkeypatch
):
    subject = "900002"
    hemisphere = "left"
    backend = "fsl"
    traversal_commit = "a" * 40
    source_commit = "b" * 40

    fod = tmp_path / "wm_fod_norm.mif"
    fod.write_bytes(b"fod")
    seed_mask = tmp_path / "seed.nii.gz"
    exclusion_mask = tmp_path / "exclude.nii.gz"
    seed_data = np.zeros((3, 3, 3), dtype=np.uint8)
    seed_data[0, 1, 1] = 1
    exclusion_data = np.zeros((3, 3, 3), dtype=np.uint8)
    exclusion_data[1, 1, 1] = 1
    nib.save(nib.Nifti1Image(seed_data, np.eye(4)), seed_mask)
    nib.save(nib.Nifti1Image(exclusion_data, np.eye(4)), exclusion_mask)

    tck = tmp_path / "cell.tck"
    nib.streamlines.save(
        nib.streamlines.Tractogram(
            [np.asarray([[0.4, 1, 1], [1.6, 1, 1]], dtype=np.float32)],
            affine_to_rasmm=np.eye(4),
        ),
        tck,
    )
    seeds = tmp_path / "cell_seeds.csv"
    seeds.write_text(
        "# Track_index, Seed_index, Pos_x, Pos_y, Pos_z\n"
        "0,0,0.4,1,1\n",
        encoding="utf-8",
    )
    tckinfo = tmp_path / "cell_stats.txt"
    tckinfo.write_text("count: 1\n", encoding="utf-8")
    artifact = tmp_path / "artifact_validation.json"
    artifact.write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.artifact-validation.v1",
                "status": "passed",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    provenance = tmp_path / "cell_provenance.json"
    provenance.write_text("{}\n", encoding="utf-8")
    container = tmp_path / "mrtrix.sif"
    container.write_bytes(b"container")
    validation = tmp_path / "container-validation.tsv"
    _write_container_validation(validation, container)

    receipt = {
        "source": {"branch": "main", "commit": traversal_commit},
        "inputs": {
            "fod": _record(fod),
            "seed": _record(seed_mask),
            "exclude": _record(exclusion_mask),
        },
        "outputs": {
            "tck": _record(tck),
            "seeds": _record(seeds),
            "tckinfo": _record(tckinfo),
            "artifact_validation": _record(artifact),
        },
        "container": _record(container),
    }
    monkeypatch.setattr(
        audit_module,
        "_verify_cell_provenance",
        lambda *args, **kwargs: receipt,
    )

    def native_probe(**kwargs):
        return {
            "authority": "test-native",
            "extracted_count": 1,
            "exclude_accepted_count": 1,
            "include_violation_count": 0,
            "avoids_exclusion": True,
            "commands": [],
        }

    monkeypatch.setattr(audit_module, "_native_probe", native_probe)
    scratch = tmp_path / "scratch"
    destination = tmp_path / "published"
    result = audit_module.run_exclusion_audit(
        fod_path=str(fod),
        tck_path=str(tck),
        seeds_path=str(seeds),
        tckinfo_path=str(tckinfo),
        artifact_validation_path=str(artifact),
        cell_provenance_path=str(provenance),
        seed_mask_path=str(seed_mask),
        exclusion_mask_path=str(exclusion_mask),
        identity={
            "subject": subject,
            "hemisphere": hemisphere,
            "registration_backend": backend,
        },
        source_commit=source_commit,
        traversal_source_commit=traversal_commit,
        expected_mrtrix_commit=MRTRIX_COMMIT,
        container_path=str(container),
        container_validation_path=str(validation),
        runtime="singularity",
        track_index=0,
        trigger_job_id="12345678.pbs-server.example",
        scratch_dir=scratch,
        output_dir=destination,
    )
    assert result["interpretation"]["classification"] == (
        "native_compliant_densified_chord_only_contact"
    )
    assert result["scope"]["scientific_map_outputs_created_or_modified"] is False
    assert (destination / "audit.json").is_file()
    assert (destination / "complete.json").is_file()
    assert not list(destination.rglob("*.nii*"))
    complete = json.loads((destination / "complete.json").read_text())
    assert complete["complete"] is True
    for record in complete["file_ledger"]:
        path = destination / record["path"]
        assert path.stat().st_size == record["size_bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
