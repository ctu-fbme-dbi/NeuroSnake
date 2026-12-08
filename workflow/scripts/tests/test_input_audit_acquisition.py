"""Acquisition checks of the input audit: what a clinical cohort can bring.

Every fixture is synthetic: a header, a gradient table and, where needed, a
JSON sidecar. A 2 mm, 60-direction AP/PA acquisition with a 1 mm T1 is the
passing case; each test changes one property.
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

RAS_2MM = np.diag([2.0, 2.0, 2.0, 1.0])


def _sphere(count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, 3))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _dwi(base: Path, phase: str, *, bvals=None, bvecs=None, shape=(96, 96, 60), affine=RAS_2MM, sidecar=None):
    base.mkdir(parents=True, exist_ok=True)
    if bvals is None:
        bvals = np.array([0.0] + [1000.0] * 60)
    if bvecs is None:
        bvecs = np.vstack([np.zeros((1, 3)), _sphere(len(bvals) - 1)])
    # Only the header is read: one voxel of data per volume keeps the fixture small.
    header = nib.Nifti1Header()
    header.set_data_shape((*shape, len(bvals)))
    header.set_data_dtype(np.uint8)
    header.set_sform(affine, 1)
    header.set_qform(affine, 1)
    with open(base / f"{phase}.nii", "wb") as handle:
        header.write_to(handle)
    np.savetxt(base / f"{phase}.bval", np.asarray(bvals)[None, :], fmt="%g")
    np.savetxt(base / f"{phase}.bvec", np.asarray(bvecs).T, fmt="%.6f")
    if sidecar is not None:
        (base / f"{phase}.json").write_text(json.dumps(sidecar))


def _t1(base: Path, *, shape=(176, 256, 256), voxel=(1.0, 1.0, 1.0), volumes=None, name="T1"):
    header = nib.Nifti1Header()
    header.set_data_shape(shape if volumes is None else (*shape, volumes))
    header.set_data_dtype(np.uint8)
    affine = np.diag([*voxel, 1.0])
    header.set_sform(affine, 1)
    header.set_qform(affine, 1)
    with open(base / f"{name}.nii", "wb") as handle:
        header.write_to(handle)


def _cohort_subject(root: Path, subject: str, **kwargs):
    base = root / subject / "base"
    _dwi(base, "AP", sidecar={"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05}, **kwargs)
    _dwi(base, "PA", sidecar={"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05}, **kwargs)
    _t1(base)
    return base


def _audit(base: Path, **kwargs):
    return audit.audit_phase_pair(subject="sub-01_ses-1", base_dir=str(base), phases=("AP", "PA"), **kwargs)


def _codes(result, severity):
    return sorted({item["code"] for item in result["findings"] if item["severity"] == severity})


def test_a_regular_clinical_acquisition_passes(tmp_path):
    result = _audit(_cohort_subject(tmp_path, "sub-01_ses-1"))
    assert result["verdict"] == "PASS", result["findings"]
    assert result["series"]["AP"]["orientation"] == "RAS"
    assert result["series"]["AP"]["fov_mm"] == [192.0, 192.0, 120.0]
    assert result["series"]["AP"]["directions_per_shell"] == {"1000": 60}
    assert result["t1"]["voxel_mm"] == [1.0, 1.0, 1.0]
    assert "volumes 61" in result["protocol"] and "T1[1.0x1.0x1.0 mm]" in result["protocol"]


def test_reverse_series_with_only_b0_is_named_as_the_rpe_pair_design(tmp_path):
    base = tmp_path / "s" / "base"
    _dwi(base, "AP")
    _dwi(base, "PA", bvals=np.zeros(3), bvecs=np.zeros((3, 3)))
    result = _audit(base)
    assert "INPUT_REVERSE_B0_ONLY" in _codes(result, audit.FAIL)
    assert "INPUT_PHASE_VOLUME_MISMATCH" in _codes(result, audit.FAIL)
    assert "INPUT_REVERSE_B0_ONLY" not in _codes(_audit(base, rpe_mode="split"), audit.FAIL)


def test_a_single_reference_volume_matched_as_the_series_fails(tmp_path):
    """A reference image matched as the series: one b=0 volume and no diffusion weighting."""
    base = tmp_path / "s" / "base"
    for phase in ("AP", "PA"):
        _dwi(base, phase, bvals=np.zeros(1), bvecs=np.zeros((1, 3)))
    result = _audit(base)
    assert "INPUT_NO_DIFFUSION_WEIGHTING" in _codes(result, audit.FAIL)


def test_sequence_timing_from_the_sidecar_separates_protocols(tmp_path):
    """The same grid with another echo time and readout time is another protocol."""
    first = _cohort_subject(tmp_path, "a")
    second = _cohort_subject(tmp_path, "b")
    for phase, direction in (("AP", "j-"), ("PA", "j")):
        (second / f"{phase}.json").write_text(json.dumps({"PhaseEncodingDirection": direction, "EchoTime": 0.09, "TotalReadoutTime": 0.06}))
        (first / f"{phase}.json").write_text(json.dumps({"PhaseEncodingDirection": direction, "EchoTime": 0.08, "TotalReadoutTime": 0.05}))
    results = audit.audit_cohort(str(tmp_path), ["a", "b"], phases=("AP", "PA"))
    assert results[0]["protocol"] != results[1]["protocol"]
    assert "EchoTime 0.08" in results[0]["protocol"]
    assert "COHORT_PROTOCOL_MIXED" in {item["code"] for item in audit.cohort_findings(results)}


def test_series_without_a_b0_volume_fails(tmp_path):
    base = tmp_path / "s" / "base"
    for phase in ("AP", "PA"):
        _dwi(base, phase, bvals=np.full(60, 1000.0), bvecs=_sphere(60))
    assert "INPUT_NO_B0" in _codes(_audit(base), audit.FAIL)


def test_non_finite_gradient_table_fails(tmp_path):
    base = tmp_path / "s" / "base"
    vectors = np.vstack([np.zeros((1, 3)), _sphere(60)])
    vectors[5, 1] = np.nan
    _dwi(base, "AP", bvecs=vectors)
    _dwi(base, "PA")
    assert "INPUT_GRADIENT_TABLE_INVALID" in _codes(_audit(base), audit.FAIL)


@pytest.mark.parametrize(("directions", "severity"), [(5, audit.FAIL), (20, audit.WARNING), (30, None)])
def test_direction_count_per_shell(tmp_path, directions, severity):
    base = tmp_path / "s" / "base"
    bvals = np.array([0.0] + [1000.0] * directions)
    for phase in ("AP", "PA"):
        _dwi(base, phase, bvals=bvals, bvecs=np.vstack([np.zeros((1, 3)), _sphere(directions)]))
    result = _audit(base)
    found = {item["severity"] for item in result["findings"] if item["code"] == "INPUT_FEW_DIRECTIONS"}
    assert found == ({severity} if severity else set())


def test_a_small_low_b_shell_beside_a_full_shell_is_not_a_failure(tmp_path):
    base = tmp_path / "s" / "base"
    bvals = np.array([0.0] + [100.0] * 3 + [1000.0] * 60)
    for phase in ("AP", "PA"):
        _dwi(base, phase, bvals=bvals, bvecs=np.vstack([np.zeros((1, 3)), _sphere(63)]))
    result = _audit(base)
    assert "INPUT_FEW_DIRECTIONS" not in _codes(result, audit.FAIL)
    assert "INPUT_FEW_DIRECTIONS" in _codes(result, audit.WARNING)


def test_repeated_and_antipodal_directions_count_once(tmp_path):
    base = tmp_path / "s" / "base"
    unique = _sphere(10)
    vectors = np.vstack([np.zeros((1, 3)), unique, -unique, unique])
    bvals = np.array([0.0] + [1000.0] * 30)
    for phase in ("AP", "PA"):
        _dwi(base, phase, bvals=bvals, bvecs=vectors)
    assert _audit(base)["series"]["AP"]["directions_per_shell"] == {"1000": 10}


def test_half_sphere_scheme_is_information_and_non_unit_vectors_a_warning(tmp_path):
    base = tmp_path / "s" / "base"
    half = _sphere(60)
    half[:, 2] = np.abs(half[:, 2])
    scaled = _sphere(60) * 0.7
    _dwi(base, "AP", bvecs=np.vstack([np.zeros((1, 3)), half]))
    _dwi(base, "PA", bvecs=np.vstack([np.zeros((1, 3)), scaled]))
    result = _audit(base, rpe_mode="split")
    by_phase = {(item["code"], item["details"].get("phase"), item["severity"]) for item in result["findings"]}
    assert ("INPUT_GRADIENTS_HALF_SPHERE", "AP", audit.INFO) in by_phase
    assert ("INPUT_GRADIENT_NOT_UNIT", "PA", audit.WARNING) in by_phase
    assert not any(code == "INPUT_GRADIENTS_HALF_SPHERE" and phase == "PA" for code, phase, _ in by_phase)


def test_both_eddy_rules_pass_the_option_the_half_sphere_note_relies_on():
    for name in ("preprocess_ms.smk", "preprocess_ss.smk"):
        assert "--slm=linear" in (ROOT / "workflow/rules_singularity/preprocess" / name).read_text(), name


def test_different_slice_count_between_the_two_series_fails(tmp_path):
    base = tmp_path / "s" / "base"
    _dwi(base, "AP", shape=(96, 96, 60))
    _dwi(base, "PA", shape=(96, 96, 58))
    result = _audit(base)
    assert "INPUT_GRID_MISMATCH" in _codes(result, audit.FAIL)


def test_flipped_orientation_between_the_two_series_fails(tmp_path):
    base = tmp_path / "s" / "base"
    flipped = RAS_2MM.copy()
    flipped[0, 0] = -2.0
    flipped[0, 3] = 190.0
    _dwi(base, "AP")
    _dwi(base, "PA", affine=flipped)
    result = _audit(base)
    assert "INPUT_GRID_MISMATCH" in _codes(result, audit.FAIL)
    assert result["series"]["PA"]["orientation"] == "LAS"


def test_re_prescribed_slice_block_is_a_warning(tmp_path):
    base = tmp_path / "s" / "base"
    moved = RAS_2MM.copy()
    moved[2, 3] = 4.0
    _dwi(base, "AP")
    _dwi(base, "PA", affine=moved)
    assert "INPUT_PHASE_GRID_SHIFT" in _codes(_audit(base), audit.WARNING)


def test_thin_slab_and_thick_slices_are_warnings(tmp_path):
    base = tmp_path / "s" / "base"
    thick = np.diag([2.0, 2.0, 5.0, 1.0])
    for phase in ("AP", "PA"):
        _dwi(base, phase, shape=(96, 96, 20), affine=thick)
    codes = _codes(_audit(base), audit.WARNING)
    assert "INPUT_FIELD_OF_VIEW_SMALL" in codes and "INPUT_VOXEL_ANISOTROPIC" in codes


def test_oblique_grid_is_measured_not_rejected(tmp_path):
    base = tmp_path / "s" / "base"
    angle = np.deg2rad(20.0)
    rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    oblique = np.eye(4)
    oblique[:3, :3] = rotation * 2.0
    for phase in ("AP", "PA"):
        _dwi(base, phase, affine=oblique)
    result = _audit(base)
    assert result["series"]["AP"]["obliquity_deg"] == pytest.approx(20.0, abs=0.01)
    assert result["verdict"] == "PASS", result["findings"]


def test_same_phase_encoding_direction_in_both_sidecars_fails(tmp_path):
    base = tmp_path / "s" / "base"
    _dwi(base, "AP", sidecar={"PhaseEncodingDirection": "j-"})
    _dwi(base, "PA", sidecar={"PhaseEncodingDirection": "j-"})
    assert "INPUT_PHASE_ENCODING_NOT_OPPOSED" in _codes(_audit(base), audit.FAIL)


def test_phase_encoding_on_another_axis_than_the_label_is_reported(tmp_path):
    base = tmp_path / "s" / "base"
    _dwi(base, "AP", sidecar={"PhaseEncodingDirection": "i-"})
    _dwi(base, "PA", sidecar={"PhaseEncodingDirection": "i"})
    result = _audit(base)
    assert "INPUT_PHASE_LABEL_AXIS_MISMATCH" in _codes(result, audit.WARNING)
    assert "INPUT_PHASE_ENCODING_NOT_OPPOSED" not in _codes(result, audit.FAIL)


def test_axis_without_polarity_is_information_only(tmp_path):
    base = tmp_path / "s" / "base"
    _dwi(base, "AP", sidecar={"PhaseEncodingAxis": "j"})
    _dwi(base, "PA", sidecar={"PhaseEncodingAxis": "j"})
    result = _audit(base)
    assert "INPUT_PHASE_ENCODING_POLARITY_UNKNOWN" in _codes(result, audit.INFO)
    assert result["verdict"] == "PASS"


def test_t1_variants(tmp_path):
    base = tmp_path / "s" / "base"
    _dwi(base, "AP")
    _dwi(base, "PA")
    _t1(base, shape=(256, 256, 30), voxel=(0.9, 0.9, 5.0))
    codes = _codes(_audit(base), audit.WARNING)
    assert "INPUT_T1_RESOLUTION" in codes
    _t1(base, volumes=3)
    assert "INPUT_T1_NOT_3D" in _codes(_audit(base), audit.FAIL)
    _t1(base, shape=(100, 256, 256))
    assert "INPUT_T1_FIELD_OF_VIEW_SMALL" in _codes(_audit(base), audit.WARNING)


def test_unsafe_subject_identifier_is_reported(tmp_path):
    base = _cohort_subject(tmp_path, "x")
    result = audit.audit_phase_pair(subject="patient 7,b", base_dir=str(base), phases=("AP", "PA"))
    assert "INPUT_SUBJECT_ID_UNSAFE" in _codes(result, audit.WARNING)


def test_cohort_findings_and_aggregate_carry_no_identifier(tmp_path):
    _cohort_subject(tmp_path, "PATIENTA_ses-1")
    _cohort_subject(tmp_path, "PATIENTA_ses-2")
    _cohort_subject(tmp_path, "PATIENTB_ses-1", shape=(96, 96, 50))
    single = np.array([0.0] + [1000.0] * 30 + [2000.0] * 30)
    _cohort_subject(tmp_path, "PATIENTC", bvals=single)
    results = audit.audit_cohort(str(tmp_path), sorted(p.name for p in tmp_path.iterdir()), phases=("AP", "PA"))
    cohort = {item["code"]: item for item in audit.cohort_findings(results)}
    assert cohort["COHORT_PROTOCOL_MIXED"]["details"]["subjects_per_protocol"] == [2, 1, 1]
    assert cohort["COHORT_SHELL_MODE_MIXED"]["severity"] == audit.FAIL
    assert cohort["COHORT_SESSION_SUFFIX_MIXED"]["details"] == {"with_session": 3, "total": 4}
    assert cohort["COHORT_REPEATED_SESSIONS"]["details"] == {"sessions": 3, "subjects": 2}

    report = tmp_path.parent / "aggregate.json"
    done = subprocess.run(
        [sys.executable, "-I", str(LIB / "neurosnake/input_audit.py"), "--input-dir", str(tmp_path), "--all",
         "--phase-pair", "AP", "PA", "--aggregate-only", "--json", str(report)],
        text=True, capture_output=True,
    )
    assert done.returncode == 3, done.stderr
    text = done.stdout + done.stderr + report.read_text()
    assert "PATIENT" not in text and str(tmp_path) not in text
    data = json.loads(report.read_text())
    assert data["subjects"] == 4
    assert [item["subjects"] for item in data["protocols"]] == [2, 1, 1]
    assert data["series"]["AP"]["volumes"] == {"n": 4, "min": 61, "median": 61, "max": 61}
    assert data["series"]["AP"]["counts"]["orientation=RAS"] == 4
    assert data["t1"]["found"] == 4


def test_case_only_identifier_difference_is_a_collision(tmp_path):
    _cohort_subject(tmp_path, "abc")
    results = audit.audit_cohort(str(tmp_path), ["abc"], phases=("AP", "PA"))
    results.append({**results[0], "subject": "ABC"})
    assert "COHORT_SUBJECT_ID_COLLISION" in {item["code"] for item in audit.cohort_findings(results)}
