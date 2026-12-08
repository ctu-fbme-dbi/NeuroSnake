"""Semantic tractography validation receipts."""

from __future__ import annotations

import sys
import stat
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake.artifact_validation import (  # noqa: E402
    ARTIFACT_VALIDATION_SCHEMA,
    ArtifactValidationError,
    collect_artifact_validation,
    validate_mrtrix_group,
    validate_probtrackx_run,
)


def _image(path: Path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.full((2, 2, 2), value, dtype=np.float32), np.eye(4)), path)


def _probtrackx_fixture(tmp_path: Path, values=(1.0, 0.0)) -> dict[str, Path]:
    targets = tmp_path / "targets"
    run = tmp_path / "run"
    targets.mkdir()
    run.mkdir()
    target_paths = []
    map_paths = []
    for index, value in enumerate(values, start=1):
        target = targets / f"target-{index}.nii.gz"
        _image(target, 1)
        target_paths.append(target)
        output = run / f"seeds_to_{target.name}"
        _image(output, value)
        map_paths.append(output)
    target_list = tmp_path / "targets.txt"
    target_list.write_text("".join(f"{path}\n" for path in target_paths))
    output_seeds = run / "output_seeds.txt"
    output_seeds.write_text("".join(f"{path.name}\n" for path in map_paths))
    waytotal = run / "waytotal"
    waytotal.write_text("17\n")
    fdt = run / "fdt_paths.nii.gz"
    _image(fdt, 1)
    return {
        "run": run,
        "target_list": target_list,
        "output_seeds": output_seeds,
        "waytotal": waytotal,
        "fdt": fdt,
    }


def test_probtrackx_requires_exact_inventory_and_positive_aggregate(tmp_path: Path):
    fixture = _probtrackx_fixture(tmp_path)
    receipt_path = tmp_path / "artifact_validation.json"
    receipt = validate_probtrackx_run(
        output_seeds_path=fixture["output_seeds"],
        target_list_path=fixture["target_list"],
        run_dir=fixture["run"],
        waytotal_path=fixture["waytotal"],
        fdt_paths_path=fixture["fdt"],
        receipt_path=receipt_path,
        identity={"subject": "S1"},
    )
    assert receipt["schema_version"] == ARTIFACT_VALIDATION_SCHEMA
    assert receipt["status"] == "passed_with_warnings"
    assert receipt["metrics"]["zero_target_artifact_count"] == 1
    assert receipt["metrics"]["waytotal"] == 17
    assert stat.S_IMODE(receipt_path.stat().st_mode) == 0o660
    assert "accepted_seed_count" not in receipt["metrics"]
    summary = collect_artifact_validation(tmp_path)
    assert summary["probtrackx_waytotal"] == 17
    assert summary["accepted_seed_count"] == 0

    fixture["output_seeds"].write_text(
        fixture["output_seeds"].read_text() + "unexpected.nii.gz\n"
    )
    with pytest.raises(ArtifactValidationError) as caught:
        validate_probtrackx_run(
            output_seeds_path=fixture["output_seeds"],
            target_list_path=fixture["target_list"],
            run_dir=fixture["run"],
            waytotal_path=fixture["waytotal"],
            fdt_paths_path=fixture["fdt"],
            receipt_path=receipt_path,
            identity={},
        )
    assert caught.value.code == "ARTIFACT_INVENTORY_MISMATCH"


def test_probtrackx_zero_waytotal_and_zero_aggregate_fail(tmp_path: Path):
    fixture = _probtrackx_fixture(tmp_path, values=(0.0, 0.0))
    fixture["waytotal"].write_text("0\n")
    with pytest.raises(ArtifactValidationError) as caught:
        validate_probtrackx_run(
            output_seeds_path=fixture["output_seeds"],
            target_list_path=fixture["target_list"],
            run_dir=fixture["run"],
            waytotal_path=fixture["waytotal"],
            fdt_paths_path=fixture["fdt"],
            receipt_path=tmp_path / "receipt.json",
            identity={},
        )
    assert caught.value.code == "ARTIFACT_SEMANTIC_EMPTY"


def test_probtrackx_rejects_unlisted_extra_result_map(tmp_path: Path):
    fixture = _probtrackx_fixture(tmp_path, values=(1.0, 1.0))
    _image(fixture["run"] / "seeds_to_unexpected.nii.gz", 1)
    with pytest.raises(ArtifactValidationError) as caught:
        validate_probtrackx_run(
            output_seeds_path=fixture["output_seeds"],
            target_list_path=fixture["target_list"],
            run_dir=fixture["run"],
            waytotal_path=fixture["waytotal"],
            fdt_paths_path=fixture["fdt"],
            receipt_path=tmp_path / "receipt.json",
            identity={},
        )
    assert caught.value.code == "ARTIFACT_INVENTORY_MISMATCH"


def test_header_only_tck_fails_by_count_not_byte_size(tmp_path: Path):
    tck = tmp_path / "header-only.tck"
    tck.write_bytes(b"x" * 1968)
    info = tmp_path / "header-only.stats"
    info.write_text("count: 0\n")
    seeds = tmp_path / "header-only_seeds.csv"
    seeds.write_text("")
    with pytest.raises(ArtifactValidationError) as caught:
        validate_mrtrix_group(
            tck_paths=[tck],
            tckinfo_paths=[info],
            seed_paths=[seeds],
            receipt_path=tmp_path / "receipt.json",
            identity={},
        )
    assert caught.value.code == "ARTIFACT_SEMANTIC_EMPTY"


def test_mrtrix_count_conservation_and_individual_zero_warning(tmp_path: Path):
    tcks, infos, seeds = [], [], []
    for name, count in (("hit", 2), ("miss", 0)):
        tck = tmp_path / f"{name}.tck"
        tck.write_bytes(b"tck")
        info = tmp_path / f"{name}.stats"
        info.write_text(f"count: {count}\n")
        ledger = tmp_path / f"{name}_seeds.csv"
        ledger.write_text(
            "# tckgen command history\n"
            "#Track_index,Seed_index,Pos_x,Pos_y,Pos_z,\n"
            + "".join(f"{index},0,0,0,0,\n" for index in range(count))
        )
        tcks.append(tck)
        infos.append(info)
        seeds.append(ledger)
    receipt_path = tmp_path / "artifact_validation.json"
    receipt = validate_mrtrix_group(
        tck_paths=tcks,
        tckinfo_paths=infos,
        seed_paths=seeds,
        receipt_path=receipt_path,
        identity={"mode": "independent"},
    )
    assert receipt["status"] == "passed_with_warnings"
    assert receipt["metrics"]["streamline_count"] == 2
    summary = collect_artifact_validation(tmp_path)
    assert summary["receipt_count"] == 1
    assert summary["streamline_count"] == 2

    seeds[0].write_text(
        "# tckgen command history\n"
        "#Track_index,Seed_index,Pos_x,Pos_y,Pos_z,\n"
        "0,0,0,0,0,\n"
    )
    with pytest.raises(ArtifactValidationError) as caught:
        validate_mrtrix_group(
            tck_paths=tcks,
            tckinfo_paths=infos,
            seed_paths=seeds,
            receipt_path=receipt_path,
            identity={},
        )
    assert caught.value.code == "ARTIFACT_COUNT_MISMATCH"


def test_mrtrix_seed_ledger_still_rejects_nonnumeric_data_after_comments(
    tmp_path: Path,
):
    tck = tmp_path / "tracks.tck"
    tck.write_bytes(b"tck")
    info = tmp_path / "tracks.stats"
    info.write_text("count: 1\n")
    seeds = tmp_path / "tracks_seeds.csv"
    seeds.write_text(
        "# tckgen command history\n"
        "#Track_index,Seed_index,Pos_x,Pos_y,Pos_z,\n"
        "0,0,not-a-number,0,0,\n"
    )
    with pytest.raises(ArtifactValidationError) as caught:
        validate_mrtrix_group(
            tck_paths=[tck],
            tckinfo_paths=[info],
            seed_paths=[seeds],
            receipt_path=tmp_path / "receipt.json",
            identity={},
        )
    assert caught.value.code == "ARTIFACT_COUNT_MISMATCH"
    assert caught.value.details["line"] == 3


def test_mrtrix_rejects_unlisted_extra_tractogram(tmp_path: Path):
    expected = tmp_path / "to_expected.tck"
    extra = tmp_path / "to_unexpected.tck"
    expected.write_bytes(b"tck")
    extra.write_bytes(b"tck")
    info = tmp_path / "to_expected_stats.txt"
    info.write_text("count: 1\n")
    seeds = tmp_path / "to_expected_seeds.csv"
    seeds.write_text("0,0,0\n")
    with pytest.raises(ArtifactValidationError) as caught:
        validate_mrtrix_group(
            tck_paths=[expected],
            tckinfo_paths=[info],
            seed_paths=[seeds],
            receipt_path=tmp_path / "receipt.json",
            identity={},
            inventory_root=tmp_path,
            inventory_pattern="to_*.tck",
        )
    assert caught.value.code == "ARTIFACT_INVENTORY_MISMATCH"
    assert caught.value.details["extra"] == [str(extra.resolve())]
