import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parcellation_metrics as pm  # noqa: E402


def _save(path, data, affine=None):
    nib.save(
        nib.Nifti1Image(
            np.asarray(data), np.eye(4) if affine is None else np.asarray(affine)
        ),
        path,
    )


def test_wta_fallback_leaves_zero_signal_and_ties_unassigned():
    matrix = np.asarray(
        [
            [0.0, 0.0],
            [0.5, 0.5],
            [0.8, 0.2],
            [0.1, 0.9],
        ]
    )
    labels = pm.compute_wta_parcellation(matrix)
    assert labels.tolist() == [0, 0, 1, 2]


def test_label_metrics_use_full_grid_and_canonicalize_both_operands(tmp_path):
    labels_a = np.asarray([1, 2, 0, 1], dtype=np.int16).reshape(4, 1, 1)
    labels_b = np.asarray([2, 1, 0, 2], dtype=np.int16).reshape(4, 1, 1)
    path_a = tmp_path / "a.nii.gz"
    path_b = tmp_path / "b.nii.gz"
    _save(path_a, labels_a)
    _save(path_b, labels_b)

    result = pm.compute_label_comparison_metrics(
        path_a,
        path_b,
        name_map_a={1: "motor", 2: "visual"},
        name_map_b={1: "visual", 2: "motor"},
    )
    assert result["error"] is None
    assert result["ari"] == 1.0
    assert result["nmi"] == 1.0
    assert result["kappa"] == 1.0


def test_label_metrics_detect_equal_shape_affine_difference(tmp_path):
    labels = np.asarray([0, 1, 2, 0], dtype=np.int16).reshape(4, 1, 1)
    path_a = tmp_path / "a.nii.gz"
    path_b = tmp_path / "b.nii.gz"
    shifted = np.eye(4)
    shifted[0, 3] = 1.0
    _save(path_a, labels)
    _save(path_b, labels, shifted)

    result = pm.compute_label_comparison_metrics(path_a, path_b, auto_resample=False)
    assert "Grid mismatch" in result["error"]

    undeclared = pm.compute_label_comparison_metrics(
        path_a,
        path_b,
        auto_resample=True,
        assume_common_numeric_labels=True,
    )
    assert "declared resampling policy" in undeclared["error"]

    declared = pm.compute_label_comparison_metrics(
        path_a,
        path_b,
        auto_resample=True,
        assume_common_numeric_labels=True,
        resample_reference="a",
        resample_reason="known-coordinate test",
    )
    assert declared["error"] is None
    assert declared["resampled"] is True


def test_label_metrics_require_canonical_identity_or_explicit_numeric_contract(
    tmp_path,
):
    labels = np.asarray([0, 1, 2], dtype=np.int16).reshape(3, 1, 1)
    path_a = tmp_path / "a.nii.gz"
    path_b = tmp_path / "b.nii.gz"
    _save(path_a, labels)
    _save(path_b, labels)

    rejected = pm.compute_label_comparison_metrics(path_a, path_b)
    assert "requires both canonical name maps" in rejected["error"]

    accepted = pm.compute_label_comparison_metrics(
        path_a, path_b, assume_common_numeric_labels=True
    )
    assert accepted["error"] is None
    assert accepted["label_identity_policy"] == "explicit_common_numeric_codes"
