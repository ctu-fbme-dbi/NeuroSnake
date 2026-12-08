"""``neurosnake validate|plan|run`` with a subject whose own input data are unfit.

The cohort is resolved for real from synthetic headers and gradient tables.
Host checks, the run identity, Snakemake and the QC report are stand-ins:
this file is about which subjects reach the workflow, what is logged and
recorded, and the exit status.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

import neurosnake.cli as neurosnake_cli  # noqa: E402
from neurosnake import subject_skip  # noqa: E402
from neurosnake.planning import ExecutionPlan  # noqa: E402
from neurosnake.preflight import Check  # noqa: E402

PROFILE = str(ROOT / "profiles/singularity/gpu")


def _image(path: Path, shape: tuple[int, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4)), path)


def _subject(root: Path, subject: str, *, reverse_volumes: int = 2) -> None:
    base = root / subject / "base"
    for phase, volumes in (("AP", 2), ("PA", reverse_volumes)):
        _image(base / f"{phase}.nii.gz", (2, 2, 2, volumes))
        (base / f"{phase}.bval").write_text(" ".join(["0"] + ["1000"] * (volumes - 1)) + "\n")
        (base / f"{phase}.bvec").write_text("\n".join(" ".join("0" for _ in range(volumes)) for _ in range(3)) + "\n")
        (base / f"{phase}.json").write_text('{"TotalReadoutTime": 0.05}\n')
    _image(base / "T1.nii.gz", (2, 2, 2))


class Study:
    def __init__(self, tmp_path: Path, monkeypatch, subjects: dict[str, int]):
        self.input = tmp_path / "input"
        self.output = tmp_path / "output"
        for subject, reverse_volumes in subjects.items():
            _subject(self.input, subject, reverse_volumes=reverse_volumes)
        raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
        raw["input_path"] = str(self.input)
        raw["output_path"] = str(self.output)
        raw["pipeline_settings"]["subjects"] = list(subjects)
        self.config = tmp_path / "run.yaml"
        self.config.write_text(yaml.safe_dump(raw), encoding="utf-8")
        self.streams: list[list[str]] = []
        self.plans: list[dict] = []

        def stream(argv, **kwargs):
            self.streams.append(list(argv))
            return self.stream_status

        def make_plan(args, root, resolved, effective, input_manifest=None):
            self.plans.append({
                "manifest": json.loads(Path(input_manifest).read_text()) if input_manifest else None,
                "effective": yaml.safe_load(Path(effective).read_text()),
            })
            return ExecutionPlan(
                snakefile="NeuroSnake.smk", config_layers=[], profile=PROFILE, cores=4, enabled_stages=[],
                execution_scope={"boundary": "configured_outputs"}, command=["snakemake"], job_counts={"all": 1}, total_jobs=1,
            )

        self.stream_status = 0
        monkeypatch.setattr(neurosnake_cli, "full_checks", lambda *args, **kwargs: [])
        monkeypatch.setattr(neurosnake_cli, "_environment_readable", lambda resolved: Check("environment:readable", "ok", "stand-in"))
        monkeypatch.setattr(
            neurosnake_cli, "build_run_identity",
            lambda *args, **kwargs: {"release_version": "test", "git_commit": "abc123", "containers": [], "inputs": [], "git_dirty": False},
        )
        monkeypatch.setattr(neurosnake_cli, "_run_stream", stream)
        monkeypatch.setattr(neurosnake_cli, "_make_plan", make_plan)
        monkeypatch.setattr(neurosnake_cli, "finalize_subject_reports", lambda **kwargs: [])
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        monkeypatch.delenv(subject_skip.FAIL_ON_SKIP_ENV, raising=False)

    def main(self, command: str, *extra: str) -> int:
        argv = [command, "--config", str(self.config)]
        if command in ("plan", "run"):
            argv += ["--profile", PROFILE]
        if command == "run":
            argv += ["--skip-limits-canary"]
        return neurosnake_cli.main([*argv, *extra])

    def attempts(self) -> list[Path]:
        root = self.output / ".neurosnake" / "attempts"
        return sorted(root.iterdir()) if root.is_dir() else []

    def index(self) -> dict:
        return subject_skip.read_index(self.output)


@pytest.fixture
def mixed(tmp_path, monkeypatch):
    """Two fit subjects around one whose reverse series is one volume longer (a raw HCP subject in miniature)."""
    return Study(tmp_path, monkeypatch, {"fit-a": 2, "short-run": 3, "fit-b": 2})


def test_run_skips_the_unfit_subject_and_runs_the_rest(mixed, capsys):
    status = mixed.main("run")
    out = capsys.readouterr().out

    assert status == 0
    assert len(mixed.streams) == 1, "the workflow ran once, for the remaining subjects"
    assert "WARNING [INPUT_PHASE_VOLUME_MISMATCH] subject short-run is skipped" in out
    assert "ap.nifti=2" in out and "pa.nifti=3" in out
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=short-run class=input detected_at=run_preflight" in out
    assert out.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=2 skipped=1"

    (attempt,) = mixed.attempts()
    manifest = json.loads((attempt / "input-manifest.json").read_text())
    assert manifest["subjects"] == ["fit-a", "fit-b"] and set(manifest["subject_manifests"]) == {"fit-a", "fit-b"}
    assert yaml.safe_load((attempt / "effective-config.yaml").read_text())["pipeline_settings"]["subjects"] == ["fit-a", "fit-b"]
    metadata = json.loads((attempt / "attempt.json").read_text())
    assert metadata["status"] == "succeeded" and metadata["skipped_subjects"] == ["short-run"]

    index = mixed.index()
    assert index["subjects"] == ["short-run"]
    (record,) = index["records"]
    assert record["code"] == "INPUT_PHASE_VOLUME_MISMATCH" and record["failure_class"] == "input"
    assert record["detected_at"] == "run_preflight" and record["mode"] == "run"
    assert record["measured"]["volume_counts"] == {"ap.nifti": 2, "pa.nifti": 3}
    assert record["source_commit"] and record["timestamp"]
    assert str(mixed.input) not in json.dumps(index), "no input path in the record"


def test_run_with_no_subject_left_exits_65_and_never_starts_the_workflow(tmp_path, monkeypatch, capsys):
    study = Study(tmp_path, monkeypatch, {"short-run": 3})

    status = study.main("run")
    captured = capsys.readouterr()

    assert status == 65
    assert study.streams == [] and study.attempts() == []
    assert "ERROR [COHORT_NO_SUBJECT_LEFT]" in captured.err and "failure class: input" in captured.err
    assert "retriable" not in captured.err
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=short-run" in captured.out
    assert captured.out.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=0 skipped=1"
    assert study.index()["subjects"] == ["short-run"], "the record survives although nothing ran"


@pytest.mark.parametrize("how", ["flag", "environment"])
def test_fail_on_skip_processes_the_rest_and_exits_65(mixed, monkeypatch, capsys, how):
    if how == "environment":
        monkeypatch.setenv(subject_skip.FAIL_ON_SKIP_ENV, "1")
    status = mixed.main("run", *(["--fail-on-skip"] if how == "flag" else []))
    captured = capsys.readouterr()

    assert status == 65
    assert len(mixed.streams) == 1, "the remaining subjects are still processed"
    assert json.loads((mixed.attempts()[0] / "attempt.json").read_text())["status"] == "succeeded"
    assert "ERROR [COHORT_SUBJECT_SKIPPED]" in captured.err and "failure class: input" in captured.err
    assert "NEUROSNAKE_SKIP_SUMMARY processed=2 skipped=1" in captured.out


def test_a_failed_workflow_keeps_its_own_exit_status(mixed, capsys):
    mixed.stream_status = 1
    status = mixed.main("run", "--fail-on-skip")
    captured = capsys.readouterr()

    assert status == 5
    assert "WORKFLOW_FAILED" in captured.err
    assert "NEUROSNAKE_SKIP_SUMMARY processed=2 skipped=1" in captured.out


def test_no_skip_writes_no_record_and_the_summary_says_zero(tmp_path, monkeypatch, capsys):
    study = Study(tmp_path, monkeypatch, {"fit-a": 2, "fit-b": 2})

    status = study.main("run", "--fail-on-skip")
    out = capsys.readouterr().out

    assert status == 0
    assert "NEUROSNAKE_SUBJECT_SKIPPED" not in out
    assert out.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=2 skipped=0"
    assert not (study.output / ".neurosnake" / "skipped_subjects").exists()
    assert not (study.output / ".neurosnake" / "skipped_subjects.json").exists()
    assert "skipped_subjects" not in json.loads((study.attempts()[0] / "attempt.json").read_text())


def test_a_missing_file_still_stops_the_run(tmp_path, monkeypatch, capsys):
    study = Study(tmp_path, monkeypatch, {"fit-a": 2, "short-run": 3})
    (study.input / "incomplete" / "base").mkdir(parents=True)
    raw = yaml.safe_load(study.config.read_text())
    raw["pipeline_settings"]["subjects"].append("incomplete")
    study.config.write_text(yaml.safe_dump(raw))

    status = study.main("run")
    captured = capsys.readouterr()

    assert status == 3
    assert "INPUT_SUBJECT_INCOMPLETE" in captured.err
    assert study.streams == []
    assert "NEUROSNAKE_SUBJECT_SKIPPED" not in captured.out
    assert not (study.output / ".neurosnake").exists()


def test_plan_skips_records_and_plans_the_rest(mixed, capsys):
    status = mixed.main("plan")
    out = capsys.readouterr().out

    assert status == 0
    (plan,) = mixed.plans
    assert plan["manifest"]["subjects"] == ["fit-a", "fit-b"]
    assert plan["effective"]["pipeline_settings"]["subjects"] == ["fit-a", "fit-b"]
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=short-run class=input detected_at=run_preflight" in out
    assert out.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=2 skipped=1"
    (record,) = mixed.index()["records"]
    assert record["mode"] == "plan" and record["subject"] == "short-run"


def test_plan_json_output_stays_json_and_lists_the_skips(mixed, capsys):
    status = mixed.main("plan", "--format", "json")
    captured = capsys.readouterr()

    assert status == 0
    payload = json.loads(captured.out)
    assert [item["subject"] for item in payload["skipped_subjects"]] == ["short-run"]
    assert payload["input_manifest"]["subjects"] == ["fit-a", "fit-b"]
    assert "NEUROSNAKE_SUBJECT_SKIPPED" in captured.err and "NEUROSNAKE_SKIP_SUMMARY processed=2 skipped=1" in captured.err


def test_plan_with_no_subject_left_exits_65_without_planning(tmp_path, monkeypatch, capsys):
    study = Study(tmp_path, monkeypatch, {"short-run": 3})

    assert study.main("plan") == 65
    assert study.plans == []
    assert study.index()["subjects"] == ["short-run"]
    assert "ERROR [COHORT_NO_SUBJECT_LEFT]" in capsys.readouterr().err


def test_plan_still_works_when_the_record_cannot_be_written(mixed, monkeypatch, capsys):
    """A plan is read-only towards a protected output root; the log still names the skip."""

    def refuse(*args, **kwargs):
        raise PermissionError("read-only output root")

    monkeypatch.setattr(subject_skip, "write_records", refuse)
    status = mixed.main("plan")
    captured = capsys.readouterr()

    assert status == 0
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=short-run" in captured.out
    assert "skip record could not be written" in captured.err


def test_run_stops_when_the_record_cannot_be_written(mixed, monkeypatch, capsys):
    """A run must not leave a subject out without a record."""

    def refuse(*args, **kwargs):
        raise PermissionError("read-only output root")

    monkeypatch.setattr(subject_skip, "write_records", refuse)
    status = mixed.main("run")

    assert status != 0
    assert mixed.streams == []
    assert "SKIP_RECORD_NOT_WRITTEN" in capsys.readouterr().err


def test_validate_reports_the_skip_and_writes_nothing(mixed, capsys):
    status = mixed.main("validate")
    out = capsys.readouterr().out

    assert status == 0
    assert "WARN" in out and "short-run" in out and "INPUT_PHASE_VOLUME_MISMATCH" in out
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=short-run" in out
    assert not mixed.output.exists(), "validate never writes into the output root"


def test_summary_includes_the_subjects_the_launcher_skipped_before_staging(tmp_path, monkeypatch, capsys):
    """cluster/job.sh skips at job start and tells the CLI how many, so both summary lines agree."""
    study = Study(tmp_path, monkeypatch, {"fit-a": 2, "short-run": 3})
    monkeypatch.setenv("NEUROSNAKE_SKIPPED_BEFORE_STAGING", "2")

    assert study.main("run") == 0
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=3"


def test_launcher_skips_alone_do_not_trigger_fail_on_skip_in_the_cli(tmp_path, monkeypatch, capsys):
    """The launcher owns the exit status of its own skips."""
    study = Study(tmp_path, monkeypatch, {"fit-a": 2})
    monkeypatch.setenv("NEUROSNAKE_SKIPPED_BEFORE_STAGING", "1")

    assert study.main("run", "--fail-on-skip") == 0
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=1"
