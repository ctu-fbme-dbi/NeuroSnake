import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import overlap_metrics as om


def _cube(shape, sl):
    a = np.zeros(shape, np.uint8)
    a[sl] = 1
    return a


def test_volume_similarity_identical():
    a = _cube((10, 10, 10), np.s_[2:5, 2:5, 2:5])
    assert om.volume_similarity(a, a) == 1.0


def test_volume_similarity_formula():
    a = _cube((10, 10, 10), np.s_[0:4, 0:1, 0:1])  # 4 vox
    b = _cube((10, 10, 10), np.s_[0:2, 0:1, 0:1])  # 2 vox
    assert abs(om.volume_similarity(a, b) - (1 - 2 / 6)) < 1e-9


def test_centroid_shift_zero_and_positive():
    a = _cube((10, 10, 10), np.s_[5:6, 5:6, 5:6])
    b = _cube((10, 10, 10), np.s_[5:6, 5:6, 5:6])
    assert om.centroid_shift(a, b) == 0.0
    c = _cube((10, 10, 10), np.s_[8:9, 5:6, 5:6])
    assert abs(om.centroid_shift(a, c) - 3.0) < 1e-9


def test_directional_containment():
    a = _cube((10, 10, 10), np.s_[0:4, 0:1, 0:1])
    b = _cube((10, 10, 10), np.s_[0:2, 0:1, 0:1])
    assert om.directional_containment(b, a) == 1.0
    assert om.directional_containment(a, b) == 0.5


def test_adjusted_rand_index_identical():
    lab = np.zeros((6, 6, 6), np.int16)
    lab[0:3] = 1
    lab[3:6] = 2
    assert abs(om.adjusted_rand_index(lab, lab, mask=lab > 0) - 1.0) < 1e-9


def test_confusion_matrix_counts():
    a = np.array([1, 1, 2, 2])
    b = np.array([1, 2, 2, 2])
    cm, labels = om.confusion_matrix(a, b, labels=[1, 2])
    assert labels == [0, 1, 2]
    assert cm.tolist() == [[0, 0, 0], [0, 1, 1], [0, 0, 2]]


def test_resample_preserves_labels(tmp_path):
    import nibabel as nib

    lab = np.zeros((4, 4, 4), np.int16)
    lab[0:2] = 1
    lab[2:4] = 2
    img = nib.Nifti1Image(lab, np.eye(4))
    out = om.resample_to_reference(lab, img, img, binarise=False)
    assert set(np.unique(out).tolist()) == {0, 1, 2} or set(
        np.unique(out).tolist()
    ) == {1, 2}


def test_overlap_resamples_equal_shape_changed_affine_in_world_space(tmp_path):
    import nibabel as nib

    reference = np.zeros((5, 3, 3), dtype=np.uint8)
    source = np.zeros_like(reference)
    reference[1, 1, 1] = 1
    source[2, 1, 1] = 1
    reference_affine = np.eye(4)
    reference_affine[0, 3] = 1.0
    path_a = tmp_path / "a.nii.gz"
    path_b = tmp_path / "b.nii.gz"
    nib.save(nib.Nifti1Image(reference, reference_affine), path_a)
    nib.save(nib.Nifti1Image(source, np.eye(4)), path_b)

    result = om.compute_overlap_metrics(
        path_a,
        path_b,
        auto_resample=True,
        resample_reference="a",
        resample_reason="known-coordinate test",
    )
    assert result["error"] is None
    assert result["resampled"] is True
    assert result["dice"] == 1.0
    assert result["centroid_distance_mm"] == 0.0

    strict = om.compute_overlap_metrics(path_a, path_b, auto_resample=False)
    assert "Grid mismatch" in strict["error"]

    undeclared = om.compute_overlap_metrics(path_a, path_b, auto_resample=True)
    assert "declared resampling policy" in undeclared["error"]
