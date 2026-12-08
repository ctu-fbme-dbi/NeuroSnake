import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_thalamic_nuclei_reference import (  # noqa: E402
    export_reference,
    identify_label_encoding,
    read_compression_lut,
)


def _write_image(path, values):
    nib.save(
        nib.Nifti1Image(np.asarray(values, dtype=np.int16), np.eye(4)),
        path,
    )


def _fixture_files(tmp_path, values):
    segmentation = tmp_path / "ThalamicNuclei.v13.T1.mgz"
    fsvoxel = tmp_path / "ThalamicNuclei.v13.T1.FSvoxelSpace.mgz"
    _write_image(segmentation, values)
    _write_image(fsvoxel, values)
    lut = tmp_path / "lut.txt"
    lut.write_text(
        "0 0 Unknown 0 0 0 255\n"
        "8103 37 Left-AV 0 85 0 255\n"
        "8203 62 Right-AV 0 85 0 255\n"
        "3 1 Left-Cerebral-Cortex 1 1 1 255\n"
    )
    files = {}
    for name in ("volumes", "left", "right", "version", "command"):
        path = tmp_path / f"{name}.txt"
        path.write_text(f"{name}\n")
        files[name] = path
    posteriors = tmp_path / "posteriors"
    posteriors.mkdir()
    (posteriors / "disabled.txt").write_text("disabled\n")
    return segmentation, fsvoxel, lut, files, posteriors


def test_detects_original_and_compressed_label_encodings(tmp_path):
    lut = tmp_path / "lut.txt"
    lut.write_text("8103 37 Left-AV 0 0 0 0\n8203 62 Right-AV 0 0 0 0\n")
    rows = read_compression_lut(lut)
    assert identify_label_encoding(np.array([8103, 8203]), rows) == "original_id"
    assert identify_label_encoding(np.array([37, 62]), rows) == "compressed_id"


def test_export_splits_hemispheres_and_writes_manifest(tmp_path):
    values = np.array([[[8103, 8203, 3, 0]]], dtype=np.int16)
    segmentation, fsvoxel, lut, files, posteriors = _fixture_files(tmp_path, values)
    out = tmp_path / "reference"
    export_reference(
        segmentation_path=segmentation,
        fsvoxel_segmentation_path=fsvoxel,
        volumes_path=files["volumes"],
        left_stats_path=files["left"],
        right_stats_path=files["right"],
        lut_path=lut,
        posterior_dir=posteriors,
        freesurfer_version_path=files["version"],
        command_path=files["command"],
        out_dir=out,
        subject="900001",
        atlas_version="v13",
        reconstruction_mode="existing",
        source_subject_dir="/reference/subjects/900001",
        container_image="freesurfer.sif",
    )

    left = np.asarray(
        nib.load(out / "thalamic_nuclei_left_labels_highres.nii.gz").dataobj
    )
    right = np.asarray(
        nib.load(out / "thalamic_nuclei_right_labels_highres.nii.gz").dataobj
    )
    assert left.ravel().tolist() == [8103, 0, 0, 0]
    assert right.ravel().tolist() == [0, 8203, 0, 0]
    with (out / "thalamic_nuclei_label_manifest.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["name"] for row in rows] == ["Left-AV", "Right-AV"]
    assert all(row["present"] == "true" for row in rows)
    provenance = (out / "reference_provenance.json").read_text()
    assert '"reconstruction_mode": "existing"' in provenance
    assert '"container_image": "freesurfer.sif"' in provenance
    assert (out / ".complete").is_file()
