"""Unit and integration tests for demo/run_fault_injection.py."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
WORKFLOW_LIB = ROOT / "workflow" / "lib"
for _p in (WORKFLOW_LIB, DEMO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_fault_injection as fi  # noqa: E402
import verify_demo  # noqa: E402
from neurosnake import failure_taxonomy, input_audit, stage_qc, subject_qc  # noqa: E402


def test_qc_catalog_dynamically_matches_live_stages_taxonomy_input_audit_and_verifier() -> None:
    catalog = fi.build_qc_check_catalog()

    # Must NOT hardcode 13 stages; must dynamically match STAGE_ORDER (currently 14)!
    stage_entries = catalog["stage_qc_stages"]
    assert catalog["stage_qc_stage_count"] == len(stage_qc.STAGE_ORDER)
    assert [s["stage_id"] for s in stage_entries] == list(stage_qc.STAGE_ORDER)
    assert len(stage_entries) == 14

    # Report sections include all subject_qc._SECTION_ORDER (including probability_uncertainty)
    section_ids = [s["section_id"] for s in catalog["subject_qc_sections"]]
    assert section_ids == list(subject_qc._SECTION_ORDER)
    assert "probability_uncertainty" in section_ids
    assert "ventricle_correction" in section_ids

    # Failure taxonomy entries match live _entries() exactly
    tax_codes = {entry["code"] for entry in catalog["failure_taxonomy"]["entries"]}
    assert tax_codes == set(failure_taxonomy.REGISTRY.keys())
    for code, live in failure_taxonomy.REGISTRY.items():
        matching = next(e for e in catalog["failure_taxonomy"]["entries"] if e["code"] == code)
        assert matching["failure_class"] == live.failure_class
        assert matching["detected_at"] == live.detected_at
        assert matching["retriable"] == failure_taxonomy.is_retriable(code)

    # Input audit thresholds and finding codes match live constants
    ia = catalog["input_audit"]
    assert ia["thresholds"]["B0_THRESHOLD"] == input_audit.B0_THRESHOLD
    assert ia["thresholds"]["MIN_DIRECTIONS_FAIL"] == input_audit.MIN_DIRECTIONS_FAIL
    assert ia["thresholds"]["MIN_DIRECTIONS_WARN"] == input_audit.MIN_DIRECTIONS_WARN
    assert ia["thresholds"]["BVEC_NORM_TOLERANCE"] == input_audit.BVEC_NORM_TOLERANCE
    assert ia["thresholds"]["HALF_SPHERE_MEAN_NORM"] == input_audit.HALF_SPHERE_MEAN_NORM
    ia_codes = {item["code"] for item in ia["findings"]}
    assert {
        "INPUT_COUNT_MISMATCH",
        "INPUT_GRADIENT_TABLE_INVALID",
        "INPUT_PHASE_ENCODING_NOT_OPPOSED",
        "INPUT_QFORM_SFORM_CONFLICT",
        "INPUT_PHASE_VOLUME_MISMATCH",
        "INPUT_PHASE_GRADIENT_MISMATCH",
    }.issubset(ia_codes)

    # Artifact validation & verifier thresholds
    av_codes = {item["code"] for item in catalog["artifact_validation"]["codes"]}
    assert {
        "ARTIFACT_INVENTORY_MISMATCH",
        "ARTIFACT_COUNT_MISMATCH",
        "ARTIFACT_SEMANTIC_EMPTY",
    }.issubset(av_codes)
    assert catalog["verifier_thresholds"]["threshold_count"] == verify_demo.build_verifier_threshold_catalog(
        profile="full"
    )["threshold_count"]


def test_fault_injection_suite_executes_all_five_real_faults_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "fault_results"
    completed = subprocess.run(
        [
            sys.executable,
            str(DEMO / "run_fault_injection.py"),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"

    json_path = out_dir / "qc_checks_and_faults.json"
    md_path = out_dir / "qc_checks_and_faults.md"
    assert json_path.is_file()
    assert md_path.is_file()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert report["overall_status"] == "PASS"
    assert report["evidence_grade"] == "synthetic_host_fake"
    assert report["all_faults_caught"] is True
    assert report["positive_baseline_control"]["passed"] is True

    faults = {f["fault_id"]: f for f in report["fault_injections"]}
    assert set(faults.keys()) == {
        "fault_1_gradient_bvec_corruptions",
        "fault_2_phase_encoding_and_qform_conflict",
        "fault_3_target_mask_empty_and_shifted",
        "fault_4_tampered_and_truncated_tck",
        "fault_5_zero_hit_pocket_and_ventricle_warning",
    }
    assert all(f["caught_as_expected"] is True for f in faults.values())

    # Fault 1: INPUT_COUNT_MISMATCH & INPUT_GRADIENT_TABLE_INVALID
    f1_codes = set(faults["fault_1_gradient_bvec_corruptions"]["observed_codes"])
    assert "INPUT_COUNT_MISMATCH" in f1_codes
    assert "INPUT_GRADIENT_TABLE_INVALID" in f1_codes
    assert faults["fault_1_gradient_bvec_corruptions"]["failure_class"] == "input"
    assert all(
        probe["exit_code"] != 0
        for probe in faults["fault_1_gradient_bvec_corruptions"]["probes"]
    )

    # Fault 2: INPUT_PHASE_ENCODING_NOT_OPPOSED & INPUT_QFORM_SFORM_CONFLICT
    f2_codes = set(faults["fault_2_phase_encoding_and_qform_conflict"]["observed_codes"])
    assert "INPUT_PHASE_ENCODING_NOT_OPPOSED" in f2_codes
    assert "INPUT_QFORM_SFORM_CONFLICT" in f2_codes
    assert faults["fault_2_phase_encoding_and_qform_conflict"]["failure_class"] == "input"
    assert all(
        probe["exit_code"] != 0
        for probe in faults["fault_2_phase_encoding_and_qform_conflict"]["probes"]
    )

    # Fault 3: Empty / shifted target_c caught by QC and verify_demo.py
    f3_codes = set(faults["fault_3_target_mask_empty_and_shifted"]["observed_codes"])
    assert {"bilateral_targets", "expected_winners", "integrity"} & f3_codes
    assert any(
        probe["entrypoint"] == "demo/verify_demo.py" and probe["exit_code"] != 0
        for probe in faults["fault_3_target_mask_empty_and_shifted"]["probes"]
    )

    # Fault 4: Truncated / tampered .tck caught by artifact_validation, immutability, & bundle seal
    f4_codes = set(faults["fault_4_tampered_and_truncated_tck"]["observed_codes"])
    assert "ARTIFACT_COUNT_MISMATCH" in f4_codes
    assert "TRACTOGRAM_IMMUTABILITY_MISMATCH" in f4_codes
    assert "TRAVERSAL_BUNDLE_DIGEST_MISMATCH" in f4_codes

    # Fault 5: Ventricle 0-removal WARNING + zero-hit pocket unassigned + full zero-hit seed FAIL
    f5 = faults["fault_5_zero_hit_pocket_and_ventricle_warning"]
    assert "ventricle.seed.1" in set(f5["observed_codes"])
    assert "WARNING" in set(f5["observed_grades"])
    assert "FAIL" in set(f5["observed_grades"])
    assert f5["details"]["pocket_zero_hit_state"]["all_pocket_label_zero"] is True
    assert f5["details"]["pocket_zero_hit_state"]["assign_winners_state_name"] == "unassigned_no_signal"

    # Explicit gradient sign-flip / dwigradcheck note present in JSON and Markdown
    scope_note = report["gradient_orientation_scope_note"]
    assert "dwigradcheck" in scope_note["orientation_sign_flip_detection"]
    assert "dwigradcheck" in md_text
    assert "verify_demo.py" in md_text


def test_fault_suite_fails_closed_when_any_detector_is_bypassed() -> None:
    mock_faults = [
        {
            "fault_id": "fault_1_gradient_bvec_corruptions",
            "caught_as_expected": True,
            "probes": [{"name": "p1", "passed_expectation": True, "exit_code": 3}],
        },
        {
            "fault_id": "fault_2_phase_encoding_and_qform_conflict",
            "caught_as_expected": False,  # Simulated detector bypass!
            "probes": [{"name": "p2", "passed_expectation": False, "exit_code": 0}],
        },
    ]
    verdict = fi.evaluate_fault_suite_verdict(
        positive_control_passed=True,
        fault_results=mock_faults,
    )
    assert verdict["overall_status"] == "FAIL"
    assert verdict["all_faults_caught"] is False
    assert "fault_2_phase_encoding_and_qform_conflict" in verdict["uncaught_faults"]

    verdict_bad_baseline = fi.evaluate_fault_suite_verdict(
        positive_control_passed=False,
        fault_results=[copy.deepcopy(mock_faults[0])],
    )
    assert verdict_bad_baseline["overall_status"] == "FAIL"


def test_fault_injection_runner_is_executable() -> None:
    assert bool((ROOT / "demo" / "run_fault_injection.py").stat().st_mode & 0o100)
