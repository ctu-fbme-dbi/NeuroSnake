from __future__ import annotations

import importlib.util
import json
import stat
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "workflow" / "scripts" / "run_traversal_cell.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "run_traversal_cell", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cell_cli_requires_campaign(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_module()
    argv = [
        "run_traversal_cell.py",
        "--subject-dir", "/data/subject",
        "--subject", "sub-01",
        "--hemisphere", "left",
        "--alg", "ants",
        "--results", "/data/results",
        "--scratch", "/scratch/cell",
        "--container", "/containers/mrtrix.sif",
        "--expected-source-commit", "0" * 40,
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit):
        module.main()


def test_failure_record_is_atomic_and_group_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    monkeypatch.setenv("PBS_JOBID", "12345.meta")

    destination = module._write_failure_record(
        tmp_path, "subject_left_ants", {"complete": False}
    )

    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "complete": False
    }
    assert stat.S_IMODE(destination.stat().st_mode) == 0o660
    assert not list(destination.parent.glob(f".{destination.name}.*.tmp"))

    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        module._write_failure_record(
            tmp_path, "subject_left_ants", {"complete": False}
        )


def test_an_empty_precreated_cell_directory_is_not_a_published_cell(tmp_path: Path) -> None:
    # Snakemake creates output parent directories before the job runs.
    module = _load_module()
    out_dir = tmp_path / "demo_left_ants"
    out_dir.mkdir()

    assert module._claim_unpublished_cell(out_dir) is None
    assert not out_dir.exists()
    assert module._claim_unpublished_cell(out_dir) is None


def test_a_non_empty_cell_directory_is_never_overwritten(tmp_path: Path) -> None:
    module = _load_module()
    out_dir = tmp_path / "demo_left_ants"
    out_dir.mkdir()
    (out_dir / "demo_left_ants.tck").write_bytes(b"published")

    message = module._claim_unpublished_cell(out_dir)

    assert message is not None and "refusing to overwrite published cell" in message
    assert (out_dir / "demo_left_ants.tck").read_bytes() == b"published"


def test_a_file_in_place_of_the_cell_directory_is_refused(tmp_path: Path) -> None:
    module = _load_module()
    out_dir = tmp_path / "demo_left_ants"
    out_dir.write_text("not a directory", encoding="utf-8")

    assert module._claim_unpublished_cell(out_dir) is not None
    assert out_dir.is_file()


def test_source_identity_without_git_records_the_release_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    lib = tmp_path / "workflow" / "lib"
    (lib / "neurosnake").mkdir(parents=True)
    (tmp_path / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    monkeypatch.setattr(module, "_neurosnake_lib", lambda: lib)

    assert module._source_identity("") == {"branch": "", "commit": "", "release_version": "1.0.0"}
    with pytest.raises(RuntimeError, match="differs"):
        module._source_identity("0" * 40)
