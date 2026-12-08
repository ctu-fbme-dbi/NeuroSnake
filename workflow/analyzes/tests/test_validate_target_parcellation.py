import csv
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ANALYSIS_DIR.parent / "scripts"
for directory in (ANALYSIS_DIR, SCRIPTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from test_parcellation_io import (  # noqa: E402
    _build_weighted_fsl_target_artifact,
)
from validate_target_parcellation import validate_artifact  # noqa: E402


def _artifact(tmp_path):
    return _build_weighted_fsl_target_artifact(tmp_path)


def test_validator_recomputes_complete_artifact(tmp_path):
    result = validate_artifact(_artifact(tmp_path), expected_random_seed=42)
    assert result["status"] == "pass"
    assert result["failures"] == []
    assert result["metrics"]["assigned_voxels"] == 2
    assert result["identity"] == {
        "manifest_schema_version": "neurosnake-target-manifest-v3",
        "engine": "fsl",
        "hemisphere": "left",
        "registration_backend": "ants",
        "mode": "competitive",
        "connectivity_weighting": "unit",
        "raw_unit": "probtrackx_unit_sample_contribution",
    }
    assert all(item["passed"] for item in result["comparisons"].values())


def test_validator_rejects_changed_probability_map(tmp_path):
    artifact = _artifact(tmp_path)
    path = artifact / "probability" / "motor.nii.gz"
    image = nib.load(path)
    changed = np.asarray(image.dataobj).copy()
    changed[0, 0, 0] = 0.25
    nib.save(nib.Nifti1Image(changed, image.affine, image.header), path)

    result = validate_artifact(artifact, expected_random_seed=42)
    assert result["status"] == "fail"
    assert any("digest" in failure or "hash" in failure for failure in result["failures"])


def test_validator_supports_portable_artifact_without_source_maps(tmp_path):
    artifact = _artifact(tmp_path)
    provenance = json.loads(
        (artifact / "target_parcellation_provenance.json").read_text()
    )
    with (artifact / "target_manifest.tsv").open(newline="") as handle:
        source_paths = [
            Path(row["source_raw_map_path"])
            for row in csv.DictReader(handle, delimiter="\t")
        ]
    declared_seed = Path(provenance["seed_mask_path"])
    subject_root = tmp_path / "download" / "output" / "S1"
    portable = (
        subject_root
        / "target_parcellation"
        / "fsl"
        / "left_ants_competitive_weight-unit"
    )
    portable.parent.mkdir(parents=True)
    shutil.move(artifact, portable)
    seed_dir = subject_root / "masks_dwi" / "seed_masks"
    seed_dir.mkdir(parents=True)
    shutil.copy(
        declared_seed,
        seed_dir / "seed_left_from_mni_in_DWI_ants_corrected.nii.gz",
    )
    declared_seed.unlink()
    for source_path in source_paths:
        source_path.unlink()

    result = validate_artifact(portable, expected_random_seed=42)
    assert result["status"] == "pass_with_warnings"
    assert result["failures"] == []
    assert result["inputs"]["seed_resolution"] == "portable_subject_relative"
    assert result["inputs"]["source_verification"] == "internal_artifact_only"
    assert all(item["passed"] for item in result["comparisons"].values())

    strict = validate_artifact(
        portable,
        require_source_inputs=True,
        expected_random_seed=42,
    )
    assert strict["status"] == "fail"
    assert any("source raw map" in failure for failure in strict["failures"])


def test_validator_rejects_weighting_raw_unit_mismatch(tmp_path):
    artifact = _artifact(tmp_path)
    manifest = artifact / "target_manifest.tsv"
    manifest.write_text(
        manifest.read_text().replace(
            "probtrackx_unit_sample_contribution",
            "probtrackx_path_distance_weighted_contribution",
        )
    )

    result = validate_artifact(artifact, expected_random_seed=42)
    assert result["status"] == "fail"
    assert any("manifest" in failure.lower() for failure in result["failures"])


@pytest.mark.parametrize("expected_random_seed", [None, 41])
def test_validator_requires_current_fsl_config_seed(tmp_path, expected_random_seed):
    result = validate_artifact(
        _artifact(tmp_path),
        expected_random_seed=expected_random_seed,
    )

    assert result["status"] == "fail"
    assert any("random seed" in failure.lower() for failure in result["failures"])
