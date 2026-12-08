"""Environment readable: a storage fault stops a run in seconds, classed as retriable infrastructure.

A job ended after 40 s with ``.../bin/python: Stale file handle`` (exit 126). Nothing
detected it and nothing said that the data and the code were not the cause.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake import environment_check as check  # noqa: E402
from neurosnake import failure_taxonomy as taxonomy  # noqa: E402

SCRIPT = LIB / "neurosnake/environment_check.py"


def _tree(tmp_path: Path) -> dict:
    (tmp_path / "containers").mkdir(exist_ok=True)
    (tmp_path / "containers/fsl.sif").write_bytes(b"sif")
    (tmp_path / "licence.txt").write_text("licence\n")
    (tmp_path / "masks/avoid").mkdir(parents=True, exist_ok=True)
    (tmp_path / "masks/seed.nii.gz").write_bytes(b"\x1f\x8b")
    (tmp_path / "input/s1").mkdir(parents=True, exist_ok=True)
    return {
        "input_path": str(tmp_path / "input"),
        "masks": {"path": str(tmp_path / "masks"), "exclusion_mask_dir": {"path": str(tmp_path / "masks/avoid")}},
        "singularity": {
            "enabled": True, "fsl": str(tmp_path / "containers/fsl.sif"), "fs_license": str(tmp_path / "licence.txt"),
            "ants": "docker://example/ants:1", "mrtrix": "/<path_to_scratch>/mrtrix.sif",
        },
    }


class Faulty:
    """Stands in for storage: the named path raises ``error`` for the first ``times`` probes."""

    def __init__(self, monkeypatch, path: str, error: int, times: int):
        self.path, self.error, self.left, self.calls = path, error, times, 0
        real = os.stat

        def stat(target, *args, **kwargs):
            if str(target) == self.path:
                self.calls += 1
                if self.left > 0:
                    self.left -= 1
                    raise OSError(self.error, os.strerror(self.error), self.path)
            return real(target, *args, **kwargs)

        monkeypatch.setattr(check.os, "stat", stat)


def test_config_targets_are_the_host_paths_a_run_reads(tmp_path):
    labels = dict(check.config_targets(_tree(tmp_path), ["s1"]))
    assert set(labels) == {
        "singularity.fsl", "singularity.fs_license", "masks.path", "masks.exclusion_mask_dir.path",
        "input_path", "input_path/s1",
    }, "image URIs and placeholders are not host paths"
    disabled = dict(_tree(tmp_path), singularity={"enabled": False, "fsl": "/x/fsl.sif"})
    assert not [label for label, _ in check.config_targets(disabled) if label.startswith("singularity.")]


def test_readable_environment_passes_in_one_round(tmp_path):
    record = check.check_environment(check.config_targets(_tree(tmp_path), ["s1"]), wait=0)
    assert record["verdict"] == "pass" and record["rounds"] == 1 and record["code"] is None
    assert {probe["outcome"] for probe in record["probes"]} == {"ok"}
    assert check.exit_status(record) == 0


def test_a_stale_handle_that_clears_is_retried_and_reported(tmp_path, monkeypatch):
    config = _tree(tmp_path)
    Faulty(monkeypatch, config["singularity"]["fsl"], errno.ESTALE, times=2)
    waits: list[float] = []
    record = check.check_environment(check.config_targets(config), attempts=4, wait=7, sleep=waits.append)
    assert record["verdict"] == "pass" and record["rounds"] == 3 and waits == [7, 7]
    assert record["recovered"] == ["singularity.fsl"]
    probe = next(item for item in record["probes"] if item["label"] == "singularity.fsl")
    assert probe["faults"] == ["ESTALE", "ESTALE"] and probe["attempts"] == 3
    others = [item for item in record["probes"] if item["label"] != "singularity.fsl"]
    assert all(item["attempts"] == 1 for item in others), "a readable path is not probed again"


def test_a_fault_that_stays_is_retriable_and_bounded(tmp_path, monkeypatch):
    config = _tree(tmp_path)
    Faulty(monkeypatch, config["singularity"]["fs_license"], errno.ESTALE, times=99)
    waits: list[float] = []
    record = check.check_environment(check.config_targets(config), attempts=3, wait=2, sleep=waits.append)
    assert record["verdict"] == "fail" and record["code"] == "ENV_STORAGE_UNAVAILABLE"
    assert record["failure_class"] == "environment" and record["retriable"] is True
    assert record["rounds"] == 3 and waits == [2, 2], "bounded: no wait after the last attempt"
    assert check.exit_status(record) == 75
    message = check.failure_message(record)
    assert "singularity.fs_license" in message and "ESTALE" in message
    assert "not a data or method error" in message and "Submit the same job again" in message
    assert taxonomy.classify(record["code"]) == taxonomy.ENVIRONMENT and taxonomy.is_retriable(record["code"])


def test_permission_refused_blocks_at_once_without_retry(tmp_path, monkeypatch):
    config = _tree(tmp_path)
    Faulty(monkeypatch, config["masks"]["path"], errno.EACCES, times=99)
    waits: list[float] = []
    record = check.check_environment(check.config_targets(config), attempts=4, wait=5, sleep=waits.append)
    assert record["code"] == "ENV_PATH_UNREADABLE" and record["retriable"] is False
    assert record["rounds"] == 1 and waits == []
    assert check.exit_status(record) == 2
    assert taxonomy.classify(record["code"]) == taxonomy.ENVIRONMENT and not taxonomy.is_retriable(record["code"])


def test_a_missing_path_is_left_to_the_configuration_preflight(tmp_path):
    config = _tree(tmp_path)
    config["singularity"]["fsl"] = str(tmp_path / "containers/absent.sif")
    record = check.check_environment(check.config_targets(config), wait=0)
    assert record["verdict"] == "pass" and record["missing"] == ["singularity.fsl"] and record["rounds"] == 1


def test_a_mount_that_does_not_answer_is_a_fault_after_the_time_limit(tmp_path, monkeypatch):
    config = _tree(tmp_path)
    blocked = config["input_path"]
    real = os.stat

    def stat(target, *args, **kwargs):
        if str(target) == blocked:
            time.sleep(30)
        return real(target, *args, **kwargs)

    monkeypatch.setattr(check.os, "stat", stat)
    started = time.monotonic()
    record = check.check_environment([("input_path", blocked)], attempts=2, wait=0, timeout=0.3)
    assert time.monotonic() - started < 5
    assert record["code"] == "ENV_STORAGE_UNAVAILABLE" and record["probes"][0]["error"] == "TIMEOUT"


def test_interpreter_that_cannot_start_is_a_fault(tmp_path):
    stale = tmp_path / "python"
    stale.write_text("#!/bin/sh\necho 'python: Stale file handle' >&2\nexit 126\n")
    stale.chmod(0o755)
    record = check.check_environment([], interpreters=[("interpreter", str(stale))], attempts=2, wait=0)
    assert record["code"] == "ENV_STORAGE_UNAVAILABLE" and record["retriable"]
    probe = record["probes"][0]
    assert probe["error"] == "EXIT_126" and "Stale file handle" in probe["message"]
    good = check.check_environment([], interpreters=[("interpreter", sys.executable)], wait=0)
    assert good["verdict"] == "pass"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True, timeout=120)


def test_command_line_passes_and_writes_a_record(tmp_path):
    import yaml

    study = tmp_path / "study.yaml"
    study.write_text(yaml.safe_dump(_tree(tmp_path)))
    done = _run("--config", str(study), "--subjects", "s1", "--path", f"checkout={ROOT / 'workflow'}",
                "--interpreter", sys.executable, "--json", str(tmp_path / "record.json"), "--wait", "0")
    assert done.returncode == 0, done.stderr
    assert "NEUROSNAKE_ENVIRONMENT_CHECK=pass" in done.stdout and "ok=9" in done.stdout
    record = json.loads((tmp_path / "record.json").read_text())
    assert record["schema_version"] == "neurosnake.environment-check.v1" and record["verdict"] == "pass"


def test_command_line_fails_in_seconds_with_exit_75_on_a_failing_path(tmp_path):
    """The fake failing path: an interpreter on 'storage' that answers with a stale handle."""
    stale = tmp_path / "python"
    stale.write_text("#!/bin/sh\necho 'python: Stale file handle' >&2\nexit 126\n")
    stale.chmod(0o755)
    started = time.monotonic()
    done = _run("--interpreter", str(stale), "--attempts", "3", "--wait", "1")
    elapsed = time.monotonic() - started
    assert done.returncode == 75, done.stderr
    assert elapsed < 20, f"took {elapsed:.1f} s"
    assert "ERROR [ENV_STORAGE_UNAVAILABLE]" in done.stderr
    assert "failure class: environment (retriable infrastructure fault)" in done.stderr
    assert "NEUROSNAKE_ENVIRONMENT_CHECK=fail" in done.stdout and "rounds=3" in done.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_command_line_exits_2_for_a_path_it_may_not_read(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "mask.nii.gz").write_bytes(b"x")
    locked.chmod(0)
    try:
        done = _run("--path", f"masks={locked}", "--wait", "0")
    finally:
        locked.chmod(0o755)
    assert done.returncode == 2 and "ERROR [ENV_PATH_UNREADABLE]" in done.stderr


def test_run_preflight_stops_with_exit_75_before_inputs_are_read(tmp_path, monkeypatch):
    from neurosnake import cli
    from neurosnake.errors import EnvironmentUnavailableError

    class Spec:
        def runtime_dict(self):
            return _tree(tmp_path)

    config = _tree(tmp_path)
    Faulty(monkeypatch, config["singularity"]["fsl"], errno.EIO, times=99)
    monkeypatch.setenv("NEUROSNAKE_ENVIRONMENT_CHECK_ATTEMPTS", "2")
    monkeypatch.setenv("NEUROSNAKE_ENVIRONMENT_CHECK_WAIT", "0")
    with pytest.raises(EnvironmentUnavailableError) as raised:
        cli._environment_readable(Spec())
    error = raised.value
    assert error.exit_code == 75 and error.record.code == "ENV_STORAGE_UNAVAILABLE"
    assert cli._failure_class(error) == taxonomy.ENVIRONMENT and cli._is_retriable(error)


def test_run_preflight_records_a_recovered_fault_as_a_warning(tmp_path, monkeypatch):
    from neurosnake import cli

    class Spec:
        def runtime_dict(self):
            return _tree(tmp_path)

    Faulty(monkeypatch, _tree(tmp_path)["singularity"]["fsl"], errno.ESTALE, times=1)
    monkeypatch.setenv("NEUROSNAKE_ENVIRONMENT_CHECK_WAIT", "0")
    result = cli._environment_readable(Spec())
    assert result.name == "environment:readable" and result.status == "warn"
    assert "answered only after a retry" in result.message
