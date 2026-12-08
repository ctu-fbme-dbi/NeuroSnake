"""Pre-compute input audit: phase-pair volume parity, pairing and header class.

Fixtures reproduce what an audit of raw HCP data found: LR/RL series of different length, and DWI headers whose qform
is only the float32-quaternion encoding of the sform.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake import input_audit as audit  # noqa: E402

# Synthetic oblique affines.
AFFINE_NEAR_180 = np.array(  # quaternion a = 0.0004: qform matrix error 9.9e-4
    [[-1.2499096, 0.014658361, -0.0033340848, 90.0],
     [0.014971218, 1.1887329, -0.38625128, -40.0],
     [0.0013587795, 0.38626328, 1.1888225, -80.0],
     [0, 0, 0, 1]]
)
AFFINE_REGULAR = np.array(  # quaternion a = 0.014: qform matrix error 8.6e-7
    [[-1.2494201, 0.0067407002, -0.037468525, 88.0],
     [0.022483622, 1.1234319, -0.54762688, -30.0],
     [-0.030721559, 0.54804679, 1.123032, -120.0],
     [0, 0, 0, 1]]
)


def _series(base: Path, phase: str, volumes: int, affine=AFFINE_REGULAR, *, seed=0, qform=None, shape=(4, 4, 3)):
    base.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.zeros((*shape, volumes), np.int16), affine)
    image.set_sform(affine, 1)
    image.set_qform(affine if qform is None else qform, 1)
    nib.save(image, base / f"{phase}.nii.gz")
    rng = np.random.default_rng(seed)
    bvals = np.array([0.0] + [1000.0, 2000.0, 3000.0] * volumes)[:volumes]
    bvecs = rng.normal(size=(3, volumes))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, bvals == 0] = 0
    np.savetxt(base / f"{phase}.bval", bvals[None, :], fmt="%g")
    np.savetxt(base / f"{phase}.bvec", bvecs, fmt="%.6f")


@pytest.fixture(autouse=True)
def _tiny_fixtures_are_not_an_acquisition_problem(monkeypatch):
    """These fixtures hold a dozen volumes on a 4 x 4 x 3 grid; the acquisition checks have their own tests."""
    monkeypatch.setattr(audit, "MIN_DIRECTIONS_FAIL", 0)
    monkeypatch.setattr(audit, "MIN_DIRECTIONS_WARN", 0)
    monkeypatch.setattr(audit, "HALF_SPHERE_MEAN_NORM", 2.0)


def _audit(base: Path, **kwargs):
    kwargs.setdefault("min_fov_mm", 0.0)
    return audit.audit_phase_pair(subject="s", base_dir=str(base), phases=("LR", "RL"), **kwargs)


def _codes(result, severity=audit.FAIL):
    return sorted(item["code"] for item in result["findings"] if item["severity"] == severity)


def test_equal_paired_series_pass(tmp_path):
    _series(tmp_path, "LR", 12)
    _series(tmp_path, "RL", 12)
    result = _audit(tmp_path)
    assert result["verdict"] == "PASS"
    assert result["series"]["LR"]["volumes"] == 12
    assert _codes(result, audit.INFO) == ["INPUT_ODD_SPATIAL_AXIS", "INPUT_ODD_SPATIAL_AXIS"]


def test_odd_total_is_the_dwifslpreproc_even_number_failure(tmp_path):
    """LR 176, RL 191 -> 'input image must contain an even number of volumes'."""
    _series(tmp_path, "LR", 11)
    _series(tmp_path, "RL", 12)
    result = _audit(tmp_path)
    assert result["verdict"] == audit.FAIL
    (item,) = [f for f in result["findings"] if f["code"] == "INPUT_PHASE_VOLUME_MISMATCH"]
    assert "even number of volumes" in item["message"]
    assert item["details"]["counts"] == {"LR": 11, "RL": 12}


def test_even_total_with_unequal_halves_is_caught_although_mrtrix_accepts_it(tmp_path):
    """LR 191, RL 269 (total 460) passes the MRtrix check and mislabels volumes."""
    _series(tmp_path, "LR", 10)
    _series(tmp_path, "RL", 14)
    result = _audit(tmp_path)
    (item,) = [f for f in result["findings"] if f["code"] == "INPUT_PHASE_VOLUME_MISMATCH"]
    assert item["severity"] == audit.FAIL
    assert "wrong phase encoding to 2 volumes" in item["message"]


def test_missing_run_is_named(tmp_path):
    """RL has dir95, dir96, dir97; LR lacks dir97."""
    _series(tmp_path, "LR", 4)
    _series(tmp_path, "RL", 6)
    for phase, runs in (("LR", {"dir95": 2, "dir96": 2}), ("RL", {"dir95": 2, "dir96": 2, "dir97": 2})):
        for label, count in runs.items():
            (tmp_path / f"{phase}_{label}.bval").write_text(" ".join(["1000"] * count) + "\n")
    (item,) = [f for f in _audit(tmp_path)["findings"] if f["code"] == "INPUT_PHASE_VOLUME_MISMATCH"]
    assert item["details"]["unpaired_runs"] == ["dir97: LR=absent RL=2"]


def test_equal_counts_with_different_gradients_fail(tmp_path):
    _series(tmp_path, "LR", 12, seed=1)
    _series(tmp_path, "RL", 12, seed=2)
    result = _audit(tmp_path)
    assert _codes(result) == ["INPUT_PHASE_GRADIENT_MISMATCH"]
    assert _audit(tmp_path, rpe_mode="split")["verdict"] == audit.WARNING


def test_image_and_gradient_counts_must_agree(tmp_path):
    _series(tmp_path, "LR", 12)
    _series(tmp_path, "RL", 12)
    (tmp_path / "RL.bval").write_text(" ".join(["0"] + ["1000"] * 10) + "\n")
    assert "INPUT_COUNT_MISMATCH" in _codes(_audit(tmp_path))


def test_float32_quaternion_qform_is_classified_not_called_a_conflict(tmp_path):
    """|qform - sform| = 9.9e-4 purely from the float32 quaternion (a ~ 0)."""
    _series(tmp_path, "LR", 4, AFFINE_NEAR_180)
    _series(tmp_path, "RL", 4, AFFINE_NEAR_180)
    result = _audit(tmp_path)
    relation = result["series"]["LR"]["qform_sform"]
    assert relation["relation"] == audit.QFORM_QUATERNION_PRECISION
    assert relation["max_abs_difference"] > 1e-4
    assert relation["quaternion_a"] < 1e-3
    assert _codes(result) == ["INPUT_QFORM_SFORM_CONFLICT", "INPUT_QFORM_SFORM_CONFLICT"]
    assert relation["reader"] == "nibabel"
    accepted = _audit(tmp_path, qform_quaternion_precision="accept")
    assert accepted["verdict"] == "PASS"


def test_without_the_pipeline_reader_a_precision_header_is_a_warning(tmp_path, monkeypatch):
    _series(tmp_path, "LR", 4, AFFINE_NEAR_180)
    _series(tmp_path, "RL", 4, AFFINE_NEAR_180)
    monkeypatch.setattr(audit, "reader_qform", lambda path: None)
    result = _audit(tmp_path)
    assert result["verdict"] == audit.WARNING
    assert result["series"]["LR"]["qform_sform"]["relation"] == audit.QFORM_QUATERNION_PRECISION


def test_regular_rotation_is_consistent(tmp_path):
    _series(tmp_path, "LR", 4)
    _series(tmp_path, "RL", 4)
    assert _audit(tmp_path)["series"]["LR"]["qform_sform"]["relation"] == audit.QFORM_CONSISTENT


@pytest.mark.parametrize("affine", [AFFINE_NEAR_180, AFFINE_REGULAR])
def test_a_different_qform_stays_a_conflict_even_when_precision_is_accepted(tmp_path, affine):
    shifted = affine.copy()
    shifted[:3, 3] += [0.0, 0.5, 0.0]
    _series(tmp_path, "LR", 4, affine, qform=shifted)
    _series(tmp_path, "RL", 4, affine, qform=shifted)
    result = _audit(tmp_path, qform_quaternion_precision="accept")
    assert result["series"]["LR"]["qform_sform"]["relation"] == audit.QFORM_CONFLICT
    assert result["verdict"] == audit.FAIL


def test_rotated_qform_is_a_conflict(tmp_path):
    angle = np.deg2rad(0.05)
    turn = np.array([[np.cos(angle), -np.sin(angle), 0, 0], [np.sin(angle), np.cos(angle), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    _series(tmp_path, "LR", 4, AFFINE_NEAR_180, qform=turn @ AFFINE_NEAR_180)
    _series(tmp_path, "RL", 4, AFFINE_NEAR_180, qform=turn @ AFFINE_NEAR_180)
    assert _audit(tmp_path)["series"]["LR"]["qform_sform"]["relation"] == audit.QFORM_CONFLICT


def test_classification_matches_nibabel_for_random_rotations():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(7)
    for index in range(200):
        rotation = Rotation.random(random_state=rng).as_matrix()
        if index % 2:
            # near 180 degrees: tiny quaternion a
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            rotation = Rotation.from_rotvec(axis * (np.pi - rng.uniform(0, 2e-3))).as_matrix()
        affine = np.eye(4)
        affine[:3, :3] = rotation * 1.25 @ np.diag([-1 if index % 3 == 0 else 1, 1, 1])
        affine[:3, 3] = rng.uniform(-120, 120, size=3)
        affine = affine.astype(np.float32).astype(float)
        image = nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), affine)
        image.set_sform(affine, 1)
        image.set_qform(affine, 1)
        header = image.header
        relation = audit.classify_qform_sform(
            sform=header.get_sform()[:3], sform_code=1,
            quatern=[float(header[f"quatern_{k}"]) for k in "bcd"],
            qoffset=[float(header[f"qoffset_{k}"]) for k in "xyz"],
            pixdim=[float(v) for v in header["pixdim"]], qform_code=1,
        )
        fields = dict(
            sform=header.get_sform()[:3], sform_code=1,
            quatern=[float(header[f"quatern_{k}"]) for k in "bcd"],
            qoffset=[float(header[f"qoffset_{k}"]) for k in "xyz"],
            pixdim=[float(v) for v in header["pixdim"]], qform_code=1,
        )
        assert relation["relation"] in (audit.QFORM_CONSISTENT, audit.QFORM_QUATERNION_PRECISION), (index, relation)
        # With the reader's own qform the matrix test is exactly the pipeline's np.allclose.
        seen = audit.classify_qform_sform(qform_matrix=header.get_qform()[:3], **fields)
        expected = float(np.abs(header.get_qform()[:3] - header.get_sform()[:3]).max())
        assert seen["max_abs_difference"] == pytest.approx(expected, abs=1e-12)
        pipeline_consistent = bool(np.allclose(header.get_qform(), header.get_sform(), atol=1e-5, rtol=1e-5))
        assert (seen["relation"] == audit.QFORM_CONSISTENT) == pipeline_consistent
        assert seen["relation"] != audit.QFORM_CONFLICT
        # Reader-independent verdict never calls consistent what one reader rejects.
        if relation["relation"] == audit.QFORM_CONSISTENT:
            assert pipeline_consistent


def test_unmerged_runs_are_compared_by_run(tmp_path):
    for phase, runs in (("LR", {"dir95": 3, "dir96": 2}), ("RL", {"dir95": 3, "dir96": 3})):
        for label, count in runs.items():
            (tmp_path / f"{phase}_{label}.bval").write_text(" ".join(["1000"] * count) + "\n")
    result = _audit(tmp_path)
    assert _codes(result) == ["INPUT_PHASE_VOLUME_MISMATCH"]


def test_cli_runs_isolated_and_reports_a_table(tmp_path):
    for subject, (lr, rl) in {"100": (91, 91), "200": (90, 91)}.items():
        _series(tmp_path / subject / "base", "LR", lr)
        _series(tmp_path / subject / "base", "RL", rl)
    table, record = tmp_path / "audit.tsv", tmp_path / "audit.json"
    done = subprocess.run(
        [sys.executable, "-I", str(LIB / "neurosnake/input_audit.py"), "--input-dir", str(tmp_path),
         "--subjects", "100,200", "300", "--min-fov-mm", "0", "--tsv", str(table), "--json", str(record)],
        text=True, capture_output=True,
    )
    assert done.returncode == 3, done.stderr
    rows = {line.split("\t")[0]: line.split("\t") for line in table.read_text().splitlines()[1:]}
    assert rows["100"][1] == "PASS" and rows["200"][1] == "FAIL" and rows["300"][1] == "FAIL"
    summary = json.loads(record.read_text())["summary"]
    assert summary["fail_subjects_by_code"] == {"INPUT_MISSING": ["300"], "INPUT_PHASE_VOLUME_MISMATCH": ["200"]}
    assert "INPUT_AUDIT_SUMMARY=" in done.stdout
    assert subprocess.run(
        [sys.executable, "-I", str(LIB / "neurosnake/input_audit.py"), "--input-dir", str(tmp_path), "--all", "--min-fov-mm", "0", "--report-only", "--quiet"],
        text=True, capture_output=True,
    ).returncode == 0


def test_b_values_near_a_rounding_boundary_are_one_shell(tmp_path):
    """1049 and 1051 round to different hundreds but are the same nominal weighting."""
    _series(tmp_path, "LR", 6)
    _series(tmp_path, "RL", 6)
    (tmp_path / "LR.bval").write_text("0 1049 2000 3000 1049 2000\n")
    (tmp_path / "RL.bval").write_text("0 1051 2000 3000 1051 2000\n")
    assert _audit(tmp_path)["verdict"] == "PASS"
    (tmp_path / "RL.bval").write_text("0 2000 2000 3000 1051 2000\n")
    assert _codes(_audit(tmp_path)) == ["INPUT_PHASE_GRADIENT_MISMATCH"]


def test_subject_identifiers_may_contain_dots(tmp_path):
    _series(tmp_path / "sub.01" / "base", "LR", 4)
    _series(tmp_path / "sub.01" / "base", "RL", 4)
    assert audit.main(["--input-dir", str(tmp_path), "--subjects", "sub.01", "--quiet"]) == 0


def _fields(header):
    return dict(
        sform=header.get_sform()[:3], sform_code=1,
        quatern=[float(header[f"quatern_{k}"]) for k in "bcd"],
        qoffset=[float(header[f"qoffset_{k}"]) for k in "xyz"],
        pixdim=[float(v) for v in header["pixdim"]], qform_code=1,
        qform_matrix=header.get_qform()[:3],
    )


@pytest.mark.parametrize("shear", [1e-3, 2e-3, 1e-4])
def test_sheared_sform_is_a_conflict_not_quaternion_precision(shear):
    """A quaternion cannot hold shear; the qform of a sheared sform is another transform."""
    sheared = AFFINE_NEAR_180.copy()
    sheared[:3, :3] = sheared[:3, :3] @ np.array([[1, shear, 0], [shear, 1, 0], [0, 0, 1.0]])
    image = nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), sheared)
    image.set_sform(sheared, 1)
    image.set_qform(sheared, 1)  # nibabel strips the shear
    relation = audit.classify_qform_sform(**_fields(image.header))
    assert relation["relation"] == audit.QFORM_CONFLICT
    assert relation["sform_non_orthogonality"] > audit.SFORM_ORTHOGONALITY_ATOL


def test_negated_quaternion_away_from_a_zero_is_a_conflict():
    """(-b, -c, -d) is the same rotation only when a is zero within reader precision."""
    from scipy.spatial.transform import Rotation

    axis = np.array([0.1, 0.99, 0.05])
    axis /= np.linalg.norm(axis)
    rotation = Rotation.from_rotvec(axis * (np.pi - 2 * 9e-4)).as_matrix()  # a = 9e-4
    affine = np.eye(4)
    affine[:3, :3] = rotation * 1.25
    affine = affine.astype(np.float32).astype(float)
    image = nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), affine)
    image.set_sform(affine, 1)
    image.set_qform(affine, 1)
    header = image.header
    for key in "bcd":
        header[f"quatern_{key}"] = -header[f"quatern_{key}"]
    relation = audit.classify_qform_sform(**_fields(header))
    assert relation["relation"] == audit.QFORM_CONFLICT
