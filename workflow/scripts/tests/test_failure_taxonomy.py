"""The rule behind the taxonomy: a blocking failure code has a check and a regression test.

A new INPUT_/COHORT_/ENV_ code in the guarded modules fails this file until it
is registered in ``neurosnake.failure_taxonomy`` with the function that detects
it and the test that reproduces it. Codes that existed before the rule are
listed once in ``LEGACY_UNREGISTERED``; that list may only shrink.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake import failure_taxonomy as taxonomy  # noqa: E402
from neurosnake import run_contract  # noqa: E402
from neurosnake.errors import PreflightError  # noqa: E402

GUARDED = ("input_audit.py", "inputs.py", "cli.py", "snakemake_compat.py", "limits_canary.py", "preflight.py",
           "subject_skip.py")
LEGACY_UNREGISTERED = {
    "INPUT_COHORT_HETEROGENEOUS",
    "INPUT_MATCH_AMBIGUOUS",
    "INPUT_MATCH_MISSING",
    "INPUT_PROVIDER_CONFLICT",
    "INPUT_PROVIDER_UNAVAILABLE",
    "INPUT_PROVIDER_UNKNOWN",
    "INPUT_SEMANTIC_EMPTY",
    "INPUT_VALIDATION_DEPENDENCY",
}
_RAISED = re.compile(r"(?:Error|finding)\(\s*\"([A-Z][A-Z0-9_]{4,})\"(?:,\s*(FAIL|WARNING|INFO)\b)?")
_BRACKET = re.compile(r"\[([A-Z][A-Z0-9_]{6,})\]")


def _codes_in_source() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for name in GUARDED:
        text = (LIB / "neurosnake" / name).read_text()
        for code, severity in _RAISED.findall(text):
            if severity in ("WARNING", "INFO"):
                continue
            found.setdefault(code, set()).add(name)
        for code in _BRACKET.findall(text):
            found.setdefault(code, set()).add(name)
    return found


def test_registry_entries_point_at_an_existing_check_and_test():
    assert taxonomy.REGISTRY, "empty registry"
    for entry in taxonomy.REGISTRY.values():
        assert entry.failure_class in taxonomy.CLASSES, entry
        assert entry.detected_at in taxonomy.DETECTION_POINTS, entry
        check_file, marker = entry.check.split("::")
        assert (ROOT / check_file).is_file(), entry.check
        assert marker in (ROOT / check_file).read_text(), entry.check
        test_file, test_name = entry.test.split("::")
        assert (ROOT / test_file).is_file(), entry.test
        assert re.search(rf"^def {re.escape(test_name)}\(", (ROOT / test_file).read_text(), re.M), entry.test


def test_every_blocking_code_in_the_guarded_modules_has_a_class():
    unclassified = sorted(code for code in _codes_in_source() if taxonomy.classify(code) == taxonomy.UNCLASSIFIED)
    assert unclassified == [], f"add these codes to failure_taxonomy: {unclassified}"


def test_a_new_input_or_environment_code_needs_a_check_and_a_test():
    missing = sorted(
        code for code in _codes_in_source()
        if taxonomy.must_be_registered(code) and code not in taxonomy.REGISTRY and code not in LEGACY_UNREGISTERED
    )
    assert missing == [], (
        "register these codes in neurosnake.failure_taxonomy with the detecting function and a regression test: "
        f"{missing}"
    )


def test_legacy_list_only_holds_codes_that_still_exist_unregistered():
    source = _codes_in_source()
    stale = sorted(code for code in LEGACY_UNREGISTERED if code in taxonomy.REGISTRY)
    assert stale == [], f"registered now, remove from LEGACY_UNREGISTERED: {stale}"
    gone = sorted(LEGACY_UNREGISTERED - set(source))
    assert gone == [], f"no longer raised, remove from LEGACY_UNREGISTERED: {gone}"


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("INPUT_PHASE_VOLUME_MISMATCH", taxonomy.INPUT),
        ("ENV_LIMITS_NOT_ENFORCED", taxonomy.ENVIRONMENT),
        ("P3_TCKGEN_CORES_INSUFFICIENT", taxonomy.RESOURCE),
        ("P3_SEED_OUTSIDE_MASK", taxonomy.SCIENTIFIC_CONTRACT),
        ("NIFTI_QFORM_SFORM_CONFLICT", taxonomy.SCIENTIFIC_CONTRACT),
        ("SEED_DESTINATION_NOT_EMPTY", taxonomy.SCHEDULER),
        ("CONFIG_FILE_NOT_FOUND", taxonomy.CONFIGURATION),
        ("WORKFLOW_FAILED", taxonomy.WORKFLOW),
        ("SOMETHING_NEW", taxonomy.UNCLASSIFIED),
    ],
)
def test_classification(code, expected):
    assert taxonomy.classify(code) == expected


def test_an_envelope_error_takes_the_class_of_its_first_cause():
    from neurosnake import cli

    error = PreflightError(
        "PREFLIGHT_FAILED", "1 preflight check(s) failed.",
        details=[{"code": "INPUT_PHASE_VOLUME_MISMATCH", "message": "LR 176, RL 191"}],
    )
    assert cli._failure_class(error) == taxonomy.INPUT
    assert cli._failure_class(PreflightError("ENV_LIMITS_NOT_ENFORCED", "x")) == taxonomy.ENVIRONMENT


def test_run_contract_groups_checks_by_class_and_carries_the_frozen_parameters():
    record = run_contract.build_run_contract(
        preflight_checks=[
            {"name": "schema", "status": "ok", "message": "m"},
            {"name": "inputs", "status": "ok", "message": "m"},
            {"name": "python:nibabel", "status": "ok", "message": "m"},
            {"name": "interface:fsl.eddy", "status": "warn", "message": "m"},
        ],
        subjects=3, cores=48, memory_mb=155648, gpu_count=1, gpu_slots=1,
        limits_canary={"passed": True, "peak": {"threads": 35}},
        frozen={"p3_seed_mask_boundary_tolerance_mm": 1e-4, "qform_quaternion_precision": "error"},
        git_commit="abc", version="x",
    )
    assert record["schema_version"] == "neurosnake.run-contract.v1"
    assert record["verdict"] == "pass"
    assert record["summary_by_class"]["environment"] == {"pass": 2, "warning": 1, "fail": 0, "skipped": 0}
    assert record["summary_by_class"]["input"]["pass"] == 1 and record["summary_by_class"]["resource"]["pass"] == 1
    assert record["frozen_parameters"]["p3_seed_mask_boundary_tolerance_mm"] == 1e-4
    assert record["limits"] == {"cores": 48, "mem_mb": 155648, "gpu": 1, "gpu_slots": 1}
    failed = run_contract.build_run_contract(
        preflight_checks=[], subjects=None, cores=4, memory_mb=None, gpu_count=0, gpu_slots=0,
        limits_canary={"passed": False, "problems": ["x"]}, frozen={}, git_commit=None, version="x",
    )
    assert failed["verdict"] == "fail" and failed["summary_by_class"]["environment"]["fail"] == 1
    assert all("path" not in check for check in record["checks"]), "no input paths in the contract record"
