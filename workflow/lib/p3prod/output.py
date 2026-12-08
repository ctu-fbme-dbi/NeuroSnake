"""Atomic NPZ, NIfTI, and aggregate-JSON output materialization."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .analysis import AnalysisResult
from .constants import AnalysisError


def _dense(
    result: AnalysisResult, values: np.ndarray, *, dtype: np.dtype
) -> np.ndarray:
    dense = np.zeros(result.seed_shape, dtype=dtype)
    voxel = result.seed_voxels
    dense[voxel[:, 0], voxel[:, 1], voxel[:, 2]] = values
    return dense


def _write_nifti(
    path: Path,
    result: AnalysisResult,
    values: np.ndarray,
    *,
    dtype: np.dtype,
) -> None:
    dense = _dense(result, values, dtype=dtype)
    image = nib.Nifti1Image(dense, result.seed_affine)
    image.set_qform(result.seed_affine, code=1)
    image.set_sform(result.seed_affine, code=1)
    nib.save(image, str(path))


def _json_dump(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def write_outputs(result: AnalysisResult, output_dir: str | Path) -> Path:
    """Write a complete output bundle by atomic directory rename."""

    destination = Path(output_dir)
    if destination.exists():
        raise AnalysisError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=str(destination.parent),
        )
    )
    try:
        npz_path = temporary / "seed_maps.npz"
        with npz_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.asarray(result.npz_schema_version),
                target_ids=np.asarray(result.target_ids),
                seed_voxels=result.seed_voxels,
                target_counts=result.target_counts,
                target_arc_sums_mm=result.target_arc_sums_mm,
                attempts=result.attempts,
                accepted_counts=result.accepted_counts,
                nearest_core_target_counts=result.nearest_core_target_counts,
                nearest_core_arc_sums_mm=result.nearest_core_arc_sums_mm,
                conditional_proportions=result.conditional_proportions,
                wta_label_index=result.wta_label_index,
                wta_state=result.wta_state,
                wta_tied_targets=result.wta_tied_targets,
            )

        manifest: dict[str, object] = {
            "npz": npz_path.name,
            "target_maps": {},
            "state_maps": {},
        }
        attempts = result.attempts.astype(np.float64)
        target_manifest: dict[str, dict[str, str]] = {}
        for target_index, target in enumerate(result.target_ids):
            maps = {
                "unit_hit_over_attempts": (
                    f"{target}.unit_hit_over_attempts.nii.gz"
                ),
                "first_hit_arc_sum_over_attempts_mm": (
                    f"{target}.first_hit_arc_sum_over_attempts_mm.nii.gz"
                ),
                "conditional_proportion": (
                    f"{target}.conditional_proportion.nii.gz"
                ),
                "nearest_core_unit_hit_over_attempts": (
                    f"{target}.nearest_core_unit_hit_over_attempts.nii.gz"
                ),
                "nearest_core_arc_sum_over_attempts_mm": (
                    f"{target}.nearest_core_arc_sum_over_attempts_mm.nii.gz"
                ),
            }
            _write_nifti(
                temporary / maps["unit_hit_over_attempts"],
                result,
                result.target_counts[:, target_index] / attempts,
                dtype=np.float32,
            )
            _write_nifti(
                temporary / maps["first_hit_arc_sum_over_attempts_mm"],
                result,
                result.target_arc_sums_mm[:, target_index] / attempts,
                dtype=np.float32,
            )
            _write_nifti(
                temporary / maps["conditional_proportion"],
                result,
                result.conditional_proportions[:, target_index],
                dtype=np.float32,
            )
            _write_nifti(
                temporary / maps["nearest_core_unit_hit_over_attempts"],
                result,
                result.nearest_core_target_counts[:, target_index] / attempts,
                dtype=np.float32,
            )
            _write_nifti(
                temporary / maps["nearest_core_arc_sum_over_attempts_mm"],
                result,
                result.nearest_core_arc_sums_mm[:, target_index] / attempts,
                dtype=np.float32,
            )
            target_manifest[target] = maps
        manifest["target_maps"] = target_manifest

        accepted_count_name = "accepted_counts.nii.gz"
        _write_nifti(
            temporary / accepted_count_name,
            result,
            result.accepted_counts,
            dtype=np.int32,
        )
        accepted_name = "accepted_over_attempts.nii.gz"
        _write_nifti(
            temporary / accepted_name,
            result,
            result.accepted_counts.astype(np.float64) / attempts,
            dtype=np.float32,
        )
        nohit_name = "nohit_state.nii.gz"
        tie_name = "wta_tie_state.nii.gz"
        wta_name = "wta_labels.nii.gz"
        _write_nifti(
            temporary / nohit_name,
            result,
            result.wta_state == 0,
            dtype=np.uint8,
        )
        _write_nifti(
            temporary / tie_name,
            result,
            result.wta_state == 2,
            dtype=np.uint8,
        )
        nifti_wta = np.zeros(len(result.wta_label_index), dtype=np.int16)
        nifti_wta[result.wta_label_index == -2] = -1
        unique = result.wta_label_index >= 0
        nifti_wta[unique] = result.wta_label_index[unique] + 1
        _write_nifti(
            temporary / wta_name,
            result,
            nifti_wta,
            dtype=np.int16,
        )
        manifest["state_maps"] = {
            "accepted_counts": accepted_count_name,
            "accepted_over_attempts": accepted_name,
            "nohit": nohit_name,
            "tie": tie_name,
            "wta": wta_name,
            "wta_nifti_labels": {
                "-1": "tie",
                "0": "no_hit",
                **{
                    str(index + 1): target
                    for index, target in enumerate(result.target_ids)
                },
            },
        }
        summary = dict(result.metadata)
        summary["output_manifest"] = manifest
        _json_dump(temporary / "summary.json", summary)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination
