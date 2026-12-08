"""A subject whose own input data are unfit is skipped, logged and recorded; the others run.

Decision D3: raw HCP subjects whose LR and RL series differ in
length are excluded, never repaired. The same rule covers every per-subject,
input-class finding of the audit: the job continues with the remaining
subjects, the skip is written to ``<output>/.neurosnake/skipped_subjects*`` and
to the log, and the exit status is 65 only when no subject is left or
``--fail-on-skip`` is set.

Every fixture is synthetic: headers, gradient tables and sidecars only.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake import failure_taxonomy as taxonomy  # noqa: E402
from neurosnake import input_audit as audit  # noqa: E402
from neurosnake import subject_skip as skip  # noqa: E402

RAS_2MM = np.diag([2.0, 2.0, 2.0, 1.0])
# Synthetic oblique affine: quaternion a = 0.0004, qform matrix error 9.9e-4.
AFFINE_NEAR_180 = np.array(
    [[-1.2499096, 0.014658361, -0.0033340848, 90.0],
     [0.014971218, 1.1887329, -0.38625128, -40.0],
     [0.0013587795, 0.38626328, 1.1888225, -80.0],
     [0, 0, 0, 1]]
)


def _sphere(count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, 3))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _dwi(base: Path, phase: str, *, bvals=None, bvecs=None, shape=(96, 96, 60), affine=RAS_2MM, qform=None, sidecar=None):
    base.mkdir(parents=True, exist_ok=True)
    if bvals is None:
        bvals = np.array([0.0] + [1000.0] * 60)
    if bvecs is None:
        bvecs = np.vstack([np.zeros((1, 3)), _sphere(len(bvals) - 1)])
    header = nib.Nifti1Header()
    header.set_data_shape((*shape, len(bvals)))
    header.set_data_dtype(np.uint8)
    header.set_sform(affine, 1)
    header.set_qform(affine if qform is None else qform, 1)
    with open(base / f"{phase}.nii", "wb") as handle:
        header.write_to(handle)
    np.savetxt(base / f"{phase}.bval", np.asarray(bvals)[None, :], fmt="%g")
    np.savetxt(base / f"{phase}.bvec", np.asarray(bvecs).T, fmt="%.6f")
    if sidecar is not None:
        (base / f"{phase}.json").write_text(json.dumps(sidecar))


def _t1(base: Path, *, volumes=None):
    header = nib.Nifti1Header()
    header.set_data_shape((176, 256, 256) if volumes is None else (176, 256, 256, volumes))
    header.set_data_dtype(np.uint8)
    header.set_sform(np.eye(4), 1)
    header.set_qform(np.eye(4), 1)
    with open(base / "T1.nii", "wb") as handle:
        header.write_to(handle)


def _fit(root: Path, subject: str, **kwargs) -> Path:
    base = root / subject / "base"
    _dwi(base, "LR", sidecar={"PhaseEncodingDirection": "i-"}, **kwargs)
    _dwi(base, "RL", sidecar={"PhaseEncodingDirection": "i"}, **kwargs)
    _t1(base)
    return base


def _volume_mismatch(base: Path) -> None:
    """A raw HCP subject in miniature: LR 51 volumes, RL 61."""
    _dwi(base, "LR", bvals=np.array([0.0] + [1000.0] * 50), sidecar={"PhaseEncodingDirection": "i-"})


def _gradient_mismatch(base: Path) -> None:
    _dwi(base, "RL", bvecs=np.vstack([np.zeros((1, 3)), _sphere(60, seed=7)]), sidecar={"PhaseEncodingDirection": "i"})


def _qform_precision(base: Path) -> None:
    for phase, direction in (("LR", "i-"), ("RL", "i")):
        _dwi(base, phase, affine=AFFINE_NEAR_180, sidecar={"PhaseEncodingDirection": direction})


def _qform_conflict(base: Path) -> None:
    shifted = RAS_2MM.copy()
    shifted[1, 3] += 0.5
    for phase, direction in (("LR", "i-"), ("RL", "i")):
        _dwi(base, phase, qform=shifted, sidecar={"PhaseEncodingDirection": direction})


def _count_mismatch(base: Path) -> None:
    (base / "RL.bval").write_text(" ".join(["0"] + ["1000"] * 55) + "\n")


def _grid_mismatch(base: Path) -> None:
    _dwi(base, "RL", shape=(96, 96, 58), sidecar={"PhaseEncodingDirection": "i"})


def _no_b0(base: Path) -> None:
    for phase, direction in (("LR", "i-"), ("RL", "i")):
        _dwi(base, phase, bvals=np.full(60, 1000.0), bvecs=_sphere(60), sidecar={"PhaseEncodingDirection": direction})


def _no_diffusion_weighting(base: Path) -> None:
    for phase, direction in (("LR", "i-"), ("RL", "i")):
        _dwi(base, phase, bvals=np.zeros(1), bvecs=np.zeros((1, 3)), sidecar={"PhaseEncodingDirection": direction})


def _reverse_b0_only(base: Path) -> None:
    _dwi(base, "RL", bvals=np.zeros(3), bvecs=np.zeros((3, 3)), sidecar={"PhaseEncodingDirection": "i"})


def _gradient_table_invalid(base: Path) -> None:
    vectors = np.vstack([np.zeros((1, 3)), _sphere(60)])
    vectors[5, 1] = np.nan
    _dwi(base, "LR", bvecs=vectors, sidecar={"PhaseEncodingDirection": "i-"})


def _few_directions(base: Path) -> None:
    for phase, direction in (("LR", "i-"), ("RL", "i")):
        _dwi(base, phase, bvals=np.array([0.0] + [1000.0] * 5), bvecs=np.vstack([np.zeros((1, 3)), _sphere(5)]),
             sidecar={"PhaseEncodingDirection": direction})


def _phase_encoding_not_opposed(base: Path) -> None:
    (base / "RL.json").write_text(json.dumps({"PhaseEncodingDirection": "i-"}))


def _t1_not_3d(base: Path) -> None:
    _t1(base, volumes=3)


# One synthetic fixture per skippable code: (code, mutation, qform policy).
UNFIT = {
    "INPUT_PHASE_VOLUME_MISMATCH": (_volume_mismatch, "error"),
    "INPUT_PHASE_GRADIENT_MISMATCH": (_gradient_mismatch, "error"),
    "INPUT_QFORM_SFORM_CONFLICT": (_qform_precision, "error"),
    "INPUT_COUNT_MISMATCH": (_count_mismatch, "error"),
    "INPUT_GRID_MISMATCH": (_grid_mismatch, "error"),
    "INPUT_NO_B0": (_no_b0, "error"),
    "INPUT_NO_DIFFUSION_WEIGHTING": (_no_diffusion_weighting, "error"),
    "INPUT_REVERSE_B0_ONLY": (_reverse_b0_only, "error"),
    "INPUT_GRADIENT_TABLE_INVALID": (_gradient_table_invalid, "error"),
    "INPUT_FEW_DIRECTIONS": (_few_directions, "error"),
    "INPUT_PHASE_ENCODING_NOT_OPPOSED": (_phase_encoding_not_opposed, "error"),
    "INPUT_T1_NOT_3D": (_t1_not_3d, "error"),
}


def _cohort(root: Path, subjects, policy="error"):
    return audit.audit_cohort(str(root), subjects, phases=("LR", "RL"), qform_quaternion_precision=policy)


# --------------------------------------------------------------------------- the rule


def test_the_skippable_codes_are_registered_per_subject_input_codes_with_a_fixture_here():
    assert set(UNFIT) == set(taxonomy.SUBJECT_SKIPPABLE), "one fixture per skippable code, no more and no less"
    for code in taxonomy.SUBJECT_SKIPPABLE:
        entry = taxonomy.REGISTRY[code]
        assert entry.failure_class == taxonomy.INPUT, code
        assert not code.startswith("COHORT_"), code
        assert taxonomy.is_subject_skippable(code)


@pytest.mark.parametrize(
    "code",
    [
        "INPUT_MISSING",             # absent file: a wrong path or a storage fault looks the same
        "INPUT_PROVIDER_INVALID",    # unreadable header: the same
        "COHORT_SHELL_MODE_MIXED",   # a property of the cohort, not of one subject
        "COHORT_SUBJECT_ID_COLLISION",
        "ENV_STORAGE_UNAVAILABLE",
        "ENV_LIMITS_NOT_ENFORCED",
        "P3_SEED_OUTSIDE_MASK",
        "NIFTI_QFORM_SFORM_CONFLICT",
        "RUN_DEADLINE_REACHED",
        "P3_TCKGEN_CORES_INSUFFICIENT",
        "CONFIG_FILE_NOT_FOUND",
    ],
)
def test_only_measured_per_subject_input_failures_are_skippable(code):
    assert not taxonomy.is_subject_skippable(code)


def test_the_skip_exit_status_is_its_own_and_not_the_retriable_one():
    assert taxonomy.EXIT_SUBJECTS_SKIPPED == skip.EXIT_CODE == 65
    assert skip.EXIT_CODE not in (0, 1, 2, 3, 4, 5, 6, 66, 70, 75, 130, 143)
    for code in ("COHORT_NO_SUBJECT_LEFT", "COHORT_SUBJECT_SKIPPED"):
        assert taxonomy.classify(code) == taxonomy.INPUT
        assert not taxonomy.is_retriable(code)
        assert not taxonomy.is_subject_skippable(code)


# --------------------------------------------------------------------------- one regression test per code


@pytest.mark.parametrize("code", sorted(UNFIT))
def test_a_subject_with_this_finding_is_skipped_and_the_fit_subject_stays(tmp_path, code):
    mutate, policy = UNFIT[code]
    _fit(tmp_path, "fit")
    mutate(_fit(tmp_path, "unfit"))

    decision = skip.partition_audit(_cohort(tmp_path, ["fit", "unfit"], policy), requested=["fit", "unfit"])

    assert decision.blocking == [], decision.blocking
    assert decision.remaining == ["fit"]
    (item,) = decision.skipped
    assert item["subject"] == "unfit"
    assert code in item["codes"], item
    record = skip.build_record(item, detected_at=taxonomy.JOB_START, mode="run", job="1.sched", source_commit="abc123")
    assert record["failure_class"] == "input"
    assert record["code"] in taxonomy.SUBJECT_SKIPPABLE
    fixed = skip.log_lines(record)[-1]
    assert fixed.startswith(f"NEUROSNAKE_SUBJECT_SKIPPED code={record['code']} subject=unfit")


def test_unequal_phase_series_are_skipped_with_the_measured_volume_counts(tmp_path):
    """D3: raw HCP series of unequal length (for example LR 100, RL 110)."""
    _fit(tmp_path, "fit")
    _volume_mismatch(_fit(tmp_path, "unfit"))

    decision = skip.partition_audit(_cohort(tmp_path, ["fit", "unfit"]), requested=["fit", "unfit"])
    record = skip.build_record(decision.skipped[0], detected_at=taxonomy.JOB_START, mode="plan", job="7.sched", source_commit="abc123")

    assert record["code"] == "INPUT_PHASE_VOLUME_MISMATCH"
    assert record["measured"]["volume_counts"] == {"LR": 51, "RL": 61}
    assert "D3" in record["rule"]
    warning, fixed = skip.log_lines(record)
    assert warning.startswith("WARNING [INPUT_PHASE_VOLUME_MISMATCH] subject unfit is skipped")
    assert "LR=51" in warning and "RL=61" in warning and record["rule"] in warning
    assert fixed == "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=unfit class=input detected_at=job_start"


def test_a_precision_class_qform_is_admitted_under_accept_and_skipped_under_error(tmp_path):
    """D2: a raw HCP header. Under accept it is not a finding; under error the subject is excluded."""
    _fit(tmp_path, "fit")
    _qform_precision(_fit(tmp_path, "near180"))

    accepted = skip.partition_audit(_cohort(tmp_path, ["fit", "near180"], "accept"), requested=["fit", "near180"])
    assert accepted.remaining == ["fit", "near180"] and accepted.skipped == []

    strict = skip.partition_audit(_cohort(tmp_path, ["fit", "near180"], "error"), requested=["fit", "near180"])
    assert strict.remaining == ["fit"]
    record = skip.build_record(strict.skipped[0], detected_at=taxonomy.JOB_START, mode="run", job=None, source_commit="abc")
    assert record["code"] == "INPUT_QFORM_SFORM_CONFLICT"
    assert record["measured"]["relation"] == audit.QFORM_QUATERNION_PRECISION
    assert 1e-5 < record["measured"]["max_abs_difference"] < 2e-3
    assert "D2" in record["rule"]


def test_a_real_qform_conflict_is_never_admitted_by_accept(tmp_path):
    """A shifted origin is a different transform: the subject is excluded under either policy."""
    _fit(tmp_path, "fit")
    _qform_conflict(_fit(tmp_path, "shifted"))

    for policy in ("accept", "error"):
        decision = skip.partition_audit(_cohort(tmp_path, ["fit", "shifted"], policy), requested=["fit", "shifted"])
        assert decision.remaining == ["fit"], policy
        assert decision.skipped[0]["code"] == "INPUT_QFORM_SFORM_CONFLICT"
        assert decision.skipped[0]["measured"]["relation"] == audit.QFORM_CONFLICT


# --------------------------------------------------------------------------- what is not skipped


def test_a_missing_subject_blocks_the_job_instead_of_being_skipped(tmp_path):
    _fit(tmp_path, "fit")

    decision = skip.partition_audit(_cohort(tmp_path, ["fit", "absent"]), requested=["fit", "absent"])

    assert decision.skipped == []
    assert [(item["subject"], item["code"]) for item in decision.blocking] == [("absent", "INPUT_MISSING")]


def test_a_subject_with_a_skippable_and_a_blocking_finding_blocks(tmp_path):
    base = _fit(tmp_path, "both")
    _volume_mismatch(base)
    (base / "RL.nii").write_bytes(b"short")

    decision = skip.partition_audit(_cohort(tmp_path, ["both"]), requested=["both"])

    assert decision.skipped == []
    assert "INPUT_PROVIDER_INVALID" in {item["code"] for item in decision.blocking}


def test_a_cohort_failure_among_the_remaining_subjects_blocks(tmp_path):
    _fit(tmp_path, "single")
    multishell = np.array([0.0] + [1000.0] * 30 + [3000.0] * 30)
    _fit(tmp_path, "multi", bvals=multishell)

    decision = skip.partition_audit(_cohort(tmp_path, ["single", "multi"]), requested=["single", "multi"])

    assert decision.skipped == []
    assert [item["code"] for item in decision.blocking] == ["COHORT_SHELL_MODE_MIXED"]


def test_a_cohort_failure_caused_only_by_a_skipped_subject_does_not_block(tmp_path):
    _fit(tmp_path, "single")
    multishell = np.array([0.0] + [1000.0] * 30 + [3000.0] * 30)
    base = _fit(tmp_path, "multi-unfit", bvals=multishell)
    _dwi(base, "LR", bvals=multishell[:51], sidecar={"PhaseEncodingDirection": "i-"})

    decision = skip.partition_audit(_cohort(tmp_path, ["single", "multi-unfit"]), requested=["single", "multi-unfit"])

    assert decision.blocking == []
    assert decision.remaining == ["single"]


def test_subjects_that_were_not_audited_stay_in_the_job(tmp_path):
    """A hook still has to build their phase files; the run preflight audits them later."""
    _volume_mismatch(_fit(tmp_path, "unfit"))

    decision = skip.partition_audit(_cohort(tmp_path, ["unfit"]), requested=["later-a", "unfit", "later-b"])

    assert decision.remaining == ["later-a", "later-b"]


def test_a_preflight_issue_becomes_the_same_record(tmp_path):
    issue = {
        "subject": "900001", "code": "INPUT_PHASE_VOLUME_MISMATCH",
        "message": "lr.nifti has 100 volumes and rl.nifti has 109. dwifslpreproc -rpe_all stops on the odd total.",
        "path": "/scratch/job/Data/input/900001/base/LR.nii.gz",
        "details": {"subject": "900001", "volume_counts": {"lr.nifti": 100, "rl.nifti": 109}},
    }
    record = skip.build_record(
        skip.item_from_issue(issue), detected_at=taxonomy.RUN_PREFLIGHT, mode="run", job=None, source_commit="abc",
    )
    assert record["measured"] == {"volume_counts": {"lr.nifti": 100, "rl.nifti": 109}}
    assert "/scratch" not in json.dumps(record), "no absolute input path in the record"
    assert skip.log_lines(record)[-1].endswith("subject=900001 class=input detected_at=run_preflight")


# --------------------------------------------------------------------------- the record


def _record(subject: str, job: str | None = "1.sched", code: str = "INPUT_PHASE_VOLUME_MISMATCH", **kwargs):
    item = {
        "subject": subject, "code": code, "codes": [code], "message": "LR has 100 volumes and RL has 109.",
        "measured": {"volume_counts": {"LR": 100, "RL": 109}},
    }
    return skip.build_record(item, detected_at=taxonomy.JOB_START, mode="run", job=job, source_commit="abc1234", **kwargs)


def test_record_is_schema_versioned_and_complete(tmp_path):
    record = _record("900001")
    (path,) = skip.write_records(tmp_path, [record])

    assert path.parent == tmp_path / ".neurosnake" / "skipped_subjects"
    stored = json.loads(path.read_text())
    assert stored == record
    assert stored["schema_version"] == "neurosnake.skipped-subject.v1"
    assert stored["subject"] == "900001" and stored["code"] == "INPUT_PHASE_VOLUME_MISMATCH"
    assert stored["failure_class"] == "input"
    assert stored["source_commit"] == "abc1234"
    assert stored["detected_at"] == "job_start" and stored["mode"] == "run" and stored["job"] == "1.sched"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", stored["timestamp"])
    assert stored["rule"]

    index = json.loads((tmp_path / ".neurosnake" / "skipped_subjects.json").read_text())
    assert index["schema_version"] == "neurosnake.skipped-subjects.v1"
    assert index["count"] == 1 and index["subjects"] == ["900001"]
    assert index["records"] == [record]


def test_records_of_other_jobs_are_kept(tmp_path):
    skip.write_records(tmp_path, [_record("900001", job="1.sched")])
    skip.write_records(tmp_path, [_record("900002", job="2.sched")])

    index = skip.read_index(tmp_path)
    assert index["subjects"] == ["900001", "900002"]
    assert [item["job"] for item in index["records"]] == ["1.sched", "2.sched"]


def test_an_index_overwritten_by_an_older_copy_is_rebuilt_from_the_event_files(tmp_path):
    """Copy-back merges trees without --delete: event files survive, the merged view is rebuilt."""
    skip.write_records(tmp_path, [_record("900001", job="1.sched")])
    stale = (tmp_path / ".neurosnake" / "skipped_subjects.json").read_text()
    skip.write_records(tmp_path, [_record("900002", job="2.sched")])
    (tmp_path / ".neurosnake" / "skipped_subjects.json").write_text(stale)

    assert skip.reindex(tmp_path)["subjects"] == ["900001", "900002"]
    assert skip.read_index(tmp_path)["count"] == 2


def test_concurrent_writers_lose_no_record(tmp_path):
    def write(index: int) -> None:
        skip.write_records(tmp_path, [_record(f"s{index:02d}", job=f"{index}.sched")])

    threads = [threading.Thread(target=write, args=(index,)) for index in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(list((tmp_path / ".neurosnake" / "skipped_subjects").glob("*.json"))) == 16
    assert skip.reindex(tmp_path)["subjects"] == [f"s{index:02d}" for index in range(16)]


def test_the_same_subject_skipped_twice_counts_once(tmp_path):
    """--touch-then-run validates the inputs once per phase."""
    skip.write_records(tmp_path, [_record("900001", now="2026-12-05T18:00:00Z")])
    skip.write_records(tmp_path, [_record("900001", now="2026-12-05T18:00:07Z")])

    assert skip.skipped_subjects(tmp_path) == ["900001"]
    assert skip.read_index(tmp_path)["count"] == 2, "both events stay in the log"


def test_unsafe_identifier_does_not_escape_the_record_directory(tmp_path):
    (path,) = skip.write_records(tmp_path, [_record("../../etc/x y")])
    assert path.parent == tmp_path / ".neurosnake" / "skipped_subjects"
    assert json.loads(path.read_text())["subject"] == "../../etc/x y"


def test_summary_line_is_fixed():
    assert skip.summary_line(processed=18, skipped=2) == "NEUROSNAKE_SKIP_SUMMARY processed=18 skipped=2"


# --------------------------------------------------------------------------- command line (used by cluster/job.sh)


def _audit_json(tmp_path: Path, root: Path, subjects, policy="error") -> Path:
    results = _cohort(root, subjects, policy)
    path = tmp_path / "input_audit.json"
    path.write_text(json.dumps({"summary": audit.summarise(results), "results": results}))
    return path


def _from_audit(tmp_path: Path, audit_json: Path, requested, *extra):
    return subprocess.run(
        [
            sys.executable, "-m", "neurosnake.subject_skip", "from-audit",
            "--audit-json", str(audit_json), "--output-root", str(tmp_path / "out"),
            "--subjects", *requested, "--mode", "run", "--job", "9.sched", "--source-commit", "abc123",
            "--remaining-file", str(tmp_path / "remaining.txt"), *extra,
        ],
        env={"PYTHONPATH": str(LIB), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
    )


def test_from_audit_skips_records_and_names_the_remaining_subjects(tmp_path):
    root = tmp_path / "in"
    _fit(root, "fit")
    _volume_mismatch(_fit(root, "unfit"))

    result = _from_audit(tmp_path, _audit_json(tmp_path, root, ["fit", "unfit"]), ["fit", "unfit"])

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "remaining.txt").read_text().split() == ["fit"]
    assert "WARNING [INPUT_PHASE_VOLUME_MISMATCH] subject unfit is skipped" in result.stdout
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=unfit" in result.stdout
    index = skip.read_index(tmp_path / "out")
    assert index["subjects"] == ["unfit"]
    assert index["records"][0]["job"] == "9.sched" and index["records"][0]["source_commit"] == "abc123"


def test_from_audit_exits_65_when_no_subject_is_left_and_still_records(tmp_path):
    root = tmp_path / "in"
    _volume_mismatch(_fit(root, "unfit"))

    result = _from_audit(tmp_path, _audit_json(tmp_path, root, ["unfit"]), ["unfit"])

    assert result.returncode == 65, result.stderr
    assert "COHORT_NO_SUBJECT_LEFT" in result.stderr
    assert (tmp_path / "remaining.txt").read_text().split() == []
    assert skip.read_index(tmp_path / "out")["subjects"] == ["unfit"]


def test_from_audit_exits_3_and_records_nothing_when_a_finding_blocks(tmp_path):
    root = tmp_path / "in"
    _fit(root, "fit")
    _volume_mismatch(_fit(root, "unfit"))

    result = _from_audit(tmp_path, _audit_json(tmp_path, root, ["fit", "unfit", "absent"]), ["fit", "unfit", "absent"])

    assert result.returncode == 3, result.stderr
    assert "INPUT_MISSING" in result.stderr
    assert not (tmp_path / "out").exists(), "a blocked job writes no skip record"
    assert "NEUROSNAKE_SUBJECT_SKIPPED" not in result.stdout


def test_count_and_reindex_commands(tmp_path):
    skip.write_records(tmp_path, [_record("900001"), _record("900002")])
    common = {"env": {"PYTHONPATH": str(LIB), "PATH": "/usr/bin:/bin"}, "capture_output": True, "text": True}

    counted = subprocess.run(
        [sys.executable, "-m", "neurosnake.subject_skip", "count", "--output-root", str(tmp_path)], **common
    )
    assert counted.returncode == 0 and counted.stdout.strip() == "2"
    empty = subprocess.run(
        [sys.executable, "-m", "neurosnake.subject_skip", "count", "--output-root", str(tmp_path / "none")], **common
    )
    assert empty.returncode == 0 and empty.stdout.strip() == "0"
    (tmp_path / ".neurosnake" / "skipped_subjects.json").unlink()
    rebuilt = subprocess.run(
        [sys.executable, "-m", "neurosnake.subject_skip", "reindex", "--output-root", str(tmp_path)], **common
    )
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert skip.read_index(tmp_path)["subjects"] == ["900001", "900002"]
