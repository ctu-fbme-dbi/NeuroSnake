"""
overlap_metrics.py — Core library for binary-mask overlap computation.

Provides Dice score, Jaccard index, and related volumetric statistics
for pairs of binary NIfTI (.nii/.nii.gz) or MRtrix (.mif) mask files.

Dependencies (must be installed in the active Python environment):
    pip install nibabel numpy          # required
    pip install scipy                  # required for auto-resampling
    pip install pandas                 # optional – richer CSV output in run_overlap.py

MIF support requires `mrconvert` (MRtrix3) to be accessible on PATH.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.labels import LabelManifest, build_transition_artifact  # noqa: E402
from neurosnake.spatial import (  # noqa: E402
    SPATIAL_CONTRACT_VERSION,
    GridSpec,
    centroid_displacement_mm,
    compare_grids,
    resample_to_grid,
)

try:
    import nibabel as nib
except ImportError as _e:
    raise ImportError(
        "nibabel is required.  Install it with:\n"
        "    pip install nibabel\n"
        "or add it to your conda environment."
    ) from _e


# ── Low-level I/O ─────────────────────────────────────────────────────────────


def load_mask(
    path: str | Path,
    threshold: float = 0.5,
) -> tuple[np.ndarray, nib.Nifti1Image]:
    """
    Load a binary mask from a NIfTI or MRtrix MIF file.

    Parameters
    ----------
    path      : file path (.nii, .nii.gz, or .mif)
    threshold : values above this are treated as foreground (default 0.5)

    Returns
    -------
    (binary_array  uint8 ndarray,
     nibabel_image  carries the affine / header for resampling)
    """
    path = str(path)
    if path.endswith(".mif"):
        img = _load_mif_as_nifti(path)
    else:
        img = nib.load(path)

    data = np.asarray(img.dataobj, dtype=np.float32)
    binary = (data > threshold).astype(np.uint8)
    # Squeeze 4-D single-volume masks to 3-D
    if binary.ndim == 4 and binary.shape[3] == 1:
        binary = binary[..., 0]
    return binary, img


def _load_mif_as_nifti(mif_path: str) -> nib.Nifti1Image:
    """Convert a .mif file to a temporary NIfTI and load it."""
    tmp = tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False)
    tmp.close()
    try:
        subprocess.run(
            ["mrconvert", mif_path, tmp.name, "-force", "-quiet"],
            check=True,
            capture_output=True,
            text=True,
        )
        # Materialise into memory BEFORE the temp file is unlinked below:
        # nibabel uses a lazy array proxy, so returning nib.load(tmp.name)
        # would dangle once the finally-block deletes tmp.name.
        loaded = nib.load(tmp.name)
        data = np.asarray(loaded.dataobj)
        return nib.Nifti1Image(data, loaded.affine, loaded.header)
    except FileNotFoundError:
        raise RuntimeError(
            "mrconvert (MRtrix3) not found on PATH — required for .mif files."
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"mrconvert failed for {mif_path}:\n{e.stderr}") from e
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def load_image_data(
    path: str | Path,
) -> tuple[np.ndarray, nib.Nifti1Image]:
    """
    Load an image without binarization or implicit dtype conversion.
    Use for connectivity maps, label maps, or any non-binary image.

    Returns (native_dtype_array, nibabel_image).
    """
    path = str(path)
    img = _load_mif_as_nifti(path) if path.endswith(".mif") else nib.load(path)
    data = np.asarray(img.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(
            f"Expected a 3-D image or one trailing singleton volume, got {data.shape}: {path}"
        )
    return data, img


# ── Resampling ─────────────────────────────────────────────────────────────────


def resample_to_reference(
    source_mask: np.ndarray,
    source_img: nib.Nifti1Image,
    ref_img: nib.Nifti1Image,
    binarise: bool = True,
) -> np.ndarray:
    """
    Resample *source_mask* (defined in *source_img* voxel space) into the
    voxel grid of *ref_img* using nearest-neighbour interpolation.

    This is a pure affine resample — no registration is performed.
    Use only when both images are already in the same world coordinate system
    (e.g., both in DWI subject space, or both in MNI space) but have
    different grid resolutions or bounding boxes.

    When *binarise* is True (default), the result is thresholded at 0.5 and
    returned as uint8 — appropriate for binary masks.  When False, the
    nearest-neighbour-resampled integer labels are preserved (no thresholding),
    which is required for label/parcellation maps with values > 1.

    Requires scipy.
    """
    source_grid = GridSpec.from_image(source_img)
    reference_grid = GridSpec.from_image(ref_img)
    resampled = resample_to_grid(
        source_mask,
        source_grid,
        reference_grid,
        kind="binary" if binarise else "label",
        interpolation="nearest",
        fill_value=0,
    ).data
    if binarise:
        return (resampled > 0.5).astype(np.uint8)
    return resampled.astype(source_mask.dtype, copy=False)


# ── Metric functions ───────────────────────────────────────────────────────────


def dice_score(a: np.ndarray, b: np.ndarray) -> float:
    """Sørensen–Dice coefficient: 2|A∩B| / (|A| + |B|)"""
    a, b = a.astype(bool), b.astype(bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return float("nan")
    return float(2 * np.logical_and(a, b).sum() / denom)


def jaccard_index(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard similarity: |A∩B| / |A∪B|"""
    a, b = a.astype(bool), b.astype(bool)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return float("nan")
    return float(np.logical_and(a, b).sum() / union)


def sensitivity(a: np.ndarray, b: np.ndarray) -> float:
    """Recall / sensitivity of B w.r.t. A as reference: |A∩B| / |A|"""
    a, b = a.astype(bool), b.astype(bool)
    ref = int(a.sum())
    return float(np.logical_and(a, b).sum() / ref) if ref > 0 else float("nan")


def precision(a: np.ndarray, b: np.ndarray) -> float:
    """Precision of B w.r.t. A as reference: |A∩B| / |B|"""
    a, b = a.astype(bool), b.astype(bool)
    pred = int(b.sum())
    return float(np.logical_and(a, b).sum() / pred) if pred > 0 else float("nan")


def volume_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = int(a.sum()), int(b.sum())
    if va + vb == 0:
        return float("nan")
    return float(1.0 - abs(va - vb) / (va + vb))


def _centroid(a: np.ndarray) -> np.ndarray:
    idx = np.argwhere(a > 0)
    return idx.mean(axis=0) if idx.size else np.full(a.ndim, np.nan)


def centroid_shift(a: np.ndarray, b: np.ndarray) -> float:
    """Legacy array-only centroid distance in voxel-index units.

    Corrected production callers use :func:`centroid_displacement_mm` with a
    declared grid.  This compatibility helper remains for old array-only code.
    """
    ca, cb = _centroid(a), _centroid(b)
    return float(np.linalg.norm(ca - cb))


def directional_containment(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of A's foreground that is also foreground in B."""
    va = int(a.sum())
    if va == 0:
        return float("nan")
    return float(np.logical_and(a, b).sum() / va)


def adjusted_rand_index(lab_a: np.ndarray, lab_b: np.ndarray, mask=None) -> float:
    from sklearn.metrics import adjusted_rand_score

    if mask is None:
        mask = (lab_a > 0) | (lab_b > 0)
    return float(adjusted_rand_score(lab_a[mask].ravel(), lab_b[mask].ravel()))


def confusion_matrix(
    lab_a: np.ndarray,
    lab_b: np.ndarray,
    labels: list[int],
    *,
    include_unassigned: bool = True,
):
    """Return a complete label transition matrix without silently dropped voxels."""
    labels = list(labels)
    if include_unassigned and 0 not in labels:
        labels = [0, *labels]
    name_map = {int(label): str(label) for label in labels if int(label) != 0}
    manifest = LabelManifest.from_name_map(name_map, namespace="confusion")
    artifact = build_transition_artifact(lab_a, lab_b, manifest)
    expected = tuple(labels)
    if artifact.confusion_codes != expected:
        order = [artifact.confusion_codes.index(value) for value in expected]
        matrix = artifact.confusion[np.ix_(order, order)]
    else:
        matrix = artifact.confusion
    return matrix, labels


# ── Main public function ───────────────────────────────────────────────────────


def compute_overlap_metrics(
    path_a: str | Path,
    path_b: str | Path,
    auto_resample: bool = False,
    threshold: float = 0.5,
    *,
    resample_reference: str | None = None,
    resample_reason: str | None = None,
) -> dict[str, Any]:
    """
    Compute a full set of overlap metrics between two binary mask files.

    Grid mismatch fails by default. When *auto_resample* is explicitly enabled,
    ``resample_reference='a'`` and a non-empty ``resample_reason`` are required;
    mask B is then resampled to mask A with nearest-neighbour interpolation.

    Returns a flat dict suitable for one CSV row:

        dice            Dice / F1 score
        jaccard         Jaccard index
        sensitivity     recall of B relative to A
        precision       precision of B relative to A
        vol_a_vox       foreground voxel count of A
        vol_b_vox       foreground voxel count of B
        intersection_vox
        union_vox
        resampled       True if B was resampled to A's grid
        shape_a         voxel grid shape of A
        shape_b         voxel grid shape of B (before any resampling)
        error           None on success, string message on failure
    """
    result: dict[str, Any] = {
        "metric_version": "neurosnake-binary-overlap-v2",
        "spatial_contract_version": SPATIAL_CONTRACT_VERSION,
        "dice": float("nan"),
        "jaccard": float("nan"),
        "sensitivity": float("nan"),
        "precision": float("nan"),
        "vol_a_vox": None,
        "vol_b_vox": None,
        "intersection_vox": None,
        "union_vox": None,
        "vol_a_mm3": None,
        "vol_b_mm3": None,
        "centroid_distance_mm": float("nan"),
        "centroid_delta_r_mm": float("nan"),
        "centroid_delta_a_mm": float("nan"),
        "centroid_delta_s_mm": float("nan"),
        "centroid_status": None,
        "resampled": False,
        "shape_a": None,
        "shape_b": None,
        "grid_a": None,
        "grid_b": None,
        "resample_record": None,
        "error": None,
    }

    try:
        mask_a, img_a = load_mask(path_a, threshold)
        mask_b, img_b = load_mask(path_b, threshold)

        result["shape_a"] = str(mask_a.shape)
        result["shape_b"] = str(mask_b.shape)
        grid_a = GridSpec.from_image(img_a)
        grid_b = GridSpec.from_image(img_b)
        result["grid_a"] = json.dumps(grid_a.to_record(), sort_keys=True)
        result["grid_b"] = json.dumps(grid_b.to_record(), sort_keys=True)

        comparison = compare_grids(grid_a, grid_b)
        if not comparison.equivalent:
            if not auto_resample:
                result["error"] = (
                    f"Grid mismatch ({', '.join(comparison.reasons)}). "
                    "Enable auto_resample or provide co-registered masks."
                )
                return result
            if resample_reference != "a" or not str(resample_reason or "").strip():
                result["error"] = (
                    "Grid mismatch requires a declared resampling policy: "
                    "resample_reference='a' and a non-empty resample_reason."
                )
                return result
            resampled = resample_to_grid(
                mask_b,
                grid_b,
                grid_a,
                kind="binary",
                interpolation="nearest",
                fill_value=0,
            )
            mask_b = resampled.data.astype(np.uint8, copy=False)
            result["resample_record"] = json.dumps(
                {
                    "contract_version": resampled.record.contract_version,
                    "kind": resampled.record.kind,
                    "interpolation": resampled.record.interpolation,
                    "fill_value": resampled.record.fill_value,
                    "reference_to_source_voxel": resampled.record.reference_to_source_voxel,
                    "world_overlap": resampled.record.world_overlap,
                    "reference_operand": "a",
                    "reason": str(resample_reason).strip(),
                },
                sort_keys=True,
            )
            result["resampled"] = True

        intersection = int(np.logical_and(mask_a, mask_b).sum())
        union = int(np.logical_or(mask_a, mask_b).sum())
        voxel_volume = float(abs(np.linalg.det(grid_a.affine[:3, :3])))
        displacement = centroid_displacement_mm(mask_a, grid_a, mask_b, grid_a)
        delta = displacement.delta_ras_mm or (float("nan"),) * 3

        result.update(
            {
                "dice": dice_score(mask_a, mask_b),
                "jaccard": jaccard_index(mask_a, mask_b),
                "sensitivity": sensitivity(mask_a, mask_b),
                "precision": precision(mask_a, mask_b),
                "vol_a_vox": int(mask_a.sum()),
                "vol_b_vox": int(mask_b.sum()),
                "intersection_vox": intersection,
                "union_vox": union,
                "vol_a_mm3": float(mask_a.sum()) * voxel_volume,
                "vol_b_mm3": float(mask_b.sum()) * voxel_volume,
                "centroid_distance_mm": displacement.distance_mm,
                "centroid_delta_r_mm": delta[0],
                "centroid_delta_a_mm": delta[1],
                "centroid_delta_s_mm": delta[2],
                "centroid_status": displacement.status,
            }
        )

    except FileNotFoundError as exc:
        result["error"] = f"FileNotFoundError: {exc}"
    except Exception as exc:  # noqa: BLE001
        result["error"] = type(exc).__name__ + ": " + str(exc)

    return result


def compute_label_overlap(
    lab_a,
    lab_b,
    name_map: dict[int, str],
    *,
    grid: GridSpec | None = None,
    comparison_mask: np.ndarray | None = None,
) -> list[dict]:
    """
    Per-label Dice/Jaccard/volume-similarity/centroid-shift over a shared set of
    integer labels, plus a whole-map ARI row (label='__all__').
    name_map maps integer label -> target name (alignment is by NAME upstream).
    Returns a list of {label, metric, value} dicts (long format).
    """
    rows: list[dict] = []
    if comparison_mask is None:
        comparison_mask = np.ones(np.asarray(lab_a).shape, dtype=bool)
    else:
        comparison_mask = np.asarray(comparison_mask, dtype=bool)
        if comparison_mask.shape != np.asarray(lab_a).shape:
            raise ValueError("comparison_mask must match label-map shape.")
    for lbl, name in sorted(name_map.items()):
        ba = ((lab_a == lbl) & comparison_mask).astype(np.uint8)
        bb = ((lab_b == lbl) & comparison_mask).astype(np.uint8)
        for metric, fn, unit in (
            ("dice", dice_score, "fraction"),
            ("jaccard", jaccard_index, "fraction"),
            ("volume_similarity", volume_similarity, "fraction"),
        ):
            rows.append(
                {
                    "label": name,
                    "metric": metric,
                    "value": fn(ba, bb),
                    "unit": unit,
                    "metric_version": "neurosnake-label-overlap-v2",
                }
            )
        if grid is None:
            geometry = [
                (
                    "centroid_shift_vox",
                    centroid_shift(ba, bb),
                    "voxel_index",
                    "neurosnake-label-overlap-voxel-v1",
                )
            ]
        else:
            displacement = centroid_displacement_mm(ba, grid, bb, grid)
            delta = displacement.delta_ras_mm or (float("nan"),) * 3
            geometry = [
                (
                    "centroid_distance_mm",
                    displacement.distance_mm,
                    "mm",
                    "neurosnake-label-overlap-v2",
                ),
                (
                    "centroid_delta_r_mm",
                    delta[0],
                    "mm",
                    "neurosnake-label-overlap-v2",
                ),
                (
                    "centroid_delta_a_mm",
                    delta[1],
                    "mm",
                    "neurosnake-label-overlap-v2",
                ),
                (
                    "centroid_delta_s_mm",
                    delta[2],
                    "mm",
                    "neurosnake-label-overlap-v2",
                ),
            ]
        for metric, value, unit, metric_version in geometry:
            rows.append(
                {
                    "label": name,
                    "metric": metric,
                    "value": value,
                    "unit": unit,
                    "metric_version": metric_version,
                }
            )
    labels = sorted(name_map)
    mask = comparison_mask & (
        np.isin(lab_a, labels) | np.isin(lab_b, labels)
    )
    rows.append(
        {
            "label": "__all__",
            "metric": "adjusted_rand_index",
            "value": adjusted_rand_index(lab_a, lab_b, mask=mask),
            "unit": "unitless",
            "metric_version": "neurosnake-label-overlap-v2",
        }
    )
    return rows
