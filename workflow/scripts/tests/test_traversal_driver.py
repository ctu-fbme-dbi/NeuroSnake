"""Tractogram immutability and evidence in the traversal post-analysis driver.

The driver's subprocess steps are replaced with fakes, so these tests cover the
driver's own sequence: cell digest, before/after digests, the declared record
and the failure record in ``failed/``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1]
WORKFLOW_LIB = SCRIPTS.parent / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.traversal_route import sha256_file  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
CELL = "S1_left_ants"


def _load_driver():
    spec = importlib.util.spec_from_file_location(
        "run_traversal_mrtrix_postanalysis", SCRIPTS / "run_traversal_mrtrix_postanalysis.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def driver():
    return _load_driver()


@pytest.fixture
def cell(tmp_path):
    """A completed cell: tractogram plus provenance recording its digest."""
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    tck = cell_dir / f"{CELL}.tck"
    tck.write_bytes(b"tractogram-as-produced-by-tckgen")
    (cell_dir / "cell_provenance.json").write_text(
        json.dumps(
            {
                "complete": True,
                "outputs": {"tck": {"sha256": sha256_file(tck), "size_bytes": tck.stat().st_size}},
            }
        ),
        encoding="utf-8",
    )
    return cell_dir


def _argv(tmp_path, cell_dir):
    return [
        "--subject-dir", str(tmp_path / "subject"),
        "--cell-dir", str(cell_dir),
        "--subject", "S1",
        "--hemisphere", "left",
        "--alg", "ants",
        "--output-dir", str(tmp_path / "bundle"),
        "--evidence-dir", str(tmp_path / "evidence"),
        "--container", str(tmp_path / "mrtrix.sif"),
        "--runtime", "singularity",
        "--threads", "4",
        "--starts-per-voxel", "5000",
        "--campaign", "neurosnake-mrtrix-traversal-v1",
        "--expected-source-commit", COMMIT,
        "--target", "target_a=/unused/target_a.nii.gz",
    ]


def _fake_run(monkeypatch, driver, *, during_postanalysis=None):
    """Replace subprocess steps; the validator writes a one-row TSV."""
    labels = []

    def run(argv, label):
        labels.append(label)
        if label == "container-validation":
            output = Path(argv[argv.index("--output") + 1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                "container\tmrtrix_version\tstatus\n"
                f"/mrtrix.sif\t{COMMIT}\taccepted\n",
                encoding="utf-8",
            )
        elif label == "postanalysis" and during_postanalysis is not None:
            during_postanalysis()

    monkeypatch.setattr(driver, "_run", run)
    return labels


def _declared(tmp_path):
    return tmp_path / "evidence" / "tractogram_immutability.json"


def _failed(tmp_path):
    return tmp_path / "evidence" / "failed" / "tractogram_immutability.json"


def test_unchanged_tractogram_writes_the_declared_record_with_all_three_digests(
    tmp_path, cell, driver, monkeypatch
):
    labels = _fake_run(monkeypatch, driver)

    assert driver.main(_argv(tmp_path, cell)) == 0

    record = json.loads(_declared(tmp_path).read_text(encoding="utf-8"))
    digest = sha256_file(cell / f"{CELL}.tck")
    assert record["unchanged"] is True
    assert record["sha256_cell"] == record["sha256_before"] == record["sha256_after"] == digest
    assert labels == ["container-validation", "postanalysis"]
    assert not _failed(tmp_path).exists()


def test_tractogram_swapped_after_the_cell_is_refused_before_any_step(
    tmp_path, cell, driver, monkeypatch
, capsys):
    labels = _fake_run(monkeypatch, driver)
    (cell / f"{CELL}.tck").write_bytes(b"swapped after the cell finished")

    assert driver.main(_argv(tmp_path, cell)) == 1
    assert "differs from the cell record before" in capsys.readouterr().err

    assert labels == []
    assert not _declared(tmp_path).exists()
    failure = json.loads(_failed(tmp_path).read_text(encoding="utf-8"))
    assert failure["unchanged"] is False
    assert failure["sha256_cell"] != failure["sha256_before"]
    assert failure["sha256_after"] is None


def test_tractogram_changed_during_postanalysis_leaves_failure_evidence(
    tmp_path, cell, driver, monkeypatch
, capsys):
    tck = cell / f"{CELL}.tck"
    _fake_run(
        monkeypatch,
        driver,
        during_postanalysis=lambda: tck.write_bytes(b"rewritten by post-analysis"),
    )

    assert driver.main(_argv(tmp_path, cell)) == 1
    assert "changed during post-analysis" in capsys.readouterr().err

    assert not _declared(tmp_path).exists()
    failure = json.loads(_failed(tmp_path).read_text(encoding="utf-8"))
    assert failure["sha256_cell"] == failure["sha256_before"] != failure["sha256_after"]
    assert failure["unchanged"] is False


def test_postanalysis_failure_is_recorded_and_re_raised(tmp_path, cell, driver, monkeypatch):
    def fail():
        raise SystemExit("ERROR: postanalysis exited 1")

    _fake_run(monkeypatch, driver, during_postanalysis=fail)

    with pytest.raises(SystemExit, match="postanalysis exited 1"):
        driver.main(_argv(tmp_path, cell))

    failure = json.loads(_failed(tmp_path).read_text(encoding="utf-8"))
    assert failure["sha256_cell"] == failure["sha256_before"]
    assert failure["sha256_after"] is None
    assert not _declared(tmp_path).exists()


def test_missing_cell_record_still_leaves_failure_evidence(tmp_path, cell, driver, monkeypatch, capsys):
    _fake_run(monkeypatch, driver)
    (cell / "cell_provenance.json").unlink()

    assert driver.main(_argv(tmp_path, cell)) == 1
    assert "cannot read cell provenance" in capsys.readouterr().err

    failure = json.loads(_failed(tmp_path).read_text(encoding="utf-8"))
    assert failure["sha256_cell"] is None
    assert failure["unchanged"] is False


def test_empty_bundle_directory_precreated_by_snakemake_is_removed_first(
    tmp_path, cell, driver, monkeypatch
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    seen = []
    _fake_run(monkeypatch, driver, during_postanalysis=lambda: seen.append(bundle.exists()))

    assert driver.main(_argv(tmp_path, cell)) == 0
    assert seen == [False]


def test_completed_bundle_is_left_for_the_writer_to_refuse(
    tmp_path, cell, driver, monkeypatch
):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "complete.json").write_text("{}", encoding="utf-8")
    gate = tmp_path / "evidence" / "native_gate"
    gate.mkdir(parents=True)
    (gate / "receipt.json").write_text("{}", encoding="utf-8")
    labels = _fake_run(monkeypatch, driver)

    assert driver.main(_argv(tmp_path, cell)) == 1

    assert labels == []
    assert (bundle / "complete.json").read_text(encoding="utf-8") == "{}"
    assert (gate / "receipt.json").is_file()
    assert not (tmp_path / "evidence" / "superseded").exists()


def test_bundle_without_its_receipt_is_moved_aside_not_deleted(
    tmp_path, cell, driver, monkeypatch
):
    # Snakemake deletes only the declared files before a rerun.
    bundle = tmp_path / "bundle"
    (bundle / "state").mkdir(parents=True)
    (bundle / "state" / "old.nii.gz").write_bytes(b"previous attempt")
    seen = []
    _fake_run(monkeypatch, driver, during_postanalysis=lambda: seen.append(bundle.exists()))

    assert driver.main(_argv(tmp_path, cell)) == 0

    assert seen == [False]
    moved = list((tmp_path / "evidence" / "superseded").glob("bundle-*"))
    assert len(moved) == 1
    assert (moved[0] / "state" / "old.nii.gz").read_bytes() == b"previous attempt"
