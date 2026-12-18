#!/usr/bin/env python3
"""Identify the CSF posterior from an unordered three-class Atropos result.

Atropos class numbers are implementation details, not tissue labels.  This
module identifies CSF primarily from its low T1 intensity.  When two classes
have nearly indistinguishable intensities, a centrally located, plausibly
sized connected component inside the eroded brain mask breaks the tie.

The ventricle mask that later trims the seeds is, by default, all selected CSF
inside the brain mask eroded by one voxel (``interior_csf``).  The erosion only
removes the outer rim of the brain mask, where scalp or extracerebral signal can
be classified as CSF.  ``largest_component`` keeps only the largest connected
piece of that CSF, the rule before 1.0.0: when the two lateral
ventricles are not connected in the segmentation, it can drop one of them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
from scipy import ndimage


VENTRICLE_MASKS = ("interior_csf", "largest_component")


class CsfSelectionError(RuntimeError):
    """Raised when the tissue classes cannot be identified safely."""


@dataclass(frozen=True)
class SelectionThresholds:
    """Explicit thresholds used for automatic selection and quality control."""

    posterior_threshold: float = 0.55
    intensity_tie_fraction: float = 0.03
    warn_min_intensity_separation_fraction: float = 0.05
    warn_min_csf_fraction: float = 0.005
    warn_max_csf_fraction: float = 0.50
    warn_max_component_fraction: float = 0.20
    fail_min_class_voxels: int = 32
    fail_min_ventricle_voxels: int = 8
    fail_min_spatial_score_margin: float = 0.02

    def validate(self) -> None:
        if not 0.0 < self.posterior_threshold < 1.0:
            raise ValueError("posterior_threshold must be between 0 and 1")
        if self.intensity_tie_fraction < 0.0:
            raise ValueError("intensity_tie_fraction must be non-negative")
        if self.warn_min_intensity_separation_fraction < 0.0:
            raise ValueError(
                "warn_min_intensity_separation_fraction must be non-negative"
            )
        if not 0.0 <= self.warn_min_csf_fraction < self.warn_max_csf_fraction <= 1.0:
            raise ValueError("CSF warning fractions must satisfy 0 <= min < max <= 1")
        if not 0.0 < self.warn_max_component_fraction <= 1.0:
            raise ValueError("warn_max_component_fraction must be in (0, 1]")
        if self.fail_min_class_voxels < 1:
            raise ValueError("fail_min_class_voxels must be positive")
        if self.fail_min_ventricle_voxels < 1:
            raise ValueError("fail_min_ventricle_voxels must be positive")
        if self.fail_min_spatial_score_margin < 0.0:
            raise ValueError("fail_min_spatial_score_margin must be non-negative")


def _load_3d(path: str | Path) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3:
        raise CsfSelectionError(f"Expected a 3-D image at {path}, got {data.shape}")
    return image, np.asarray(data)


def _require_same_grid(
    reference: nib.spatialimages.SpatialImage,
    image: nib.spatialimages.SpatialImage,
    path: str | Path,
) -> None:
    if image.shape != reference.shape:
        raise CsfSelectionError(
            f"Grid mismatch for {path}: shape {image.shape} != {reference.shape}"
        )
    if not np.allclose(image.affine, reference.affine, rtol=1e-5, atol=1e-4):
        raise CsfSelectionError(f"Grid mismatch for {path}: affine differs from T1")


def _largest_component(binary: np.ndarray) -> tuple[np.ndarray, int, np.ndarray | None]:
    structure = ndimage.generate_binary_structure(rank=3, connectivity=1)
    labels, component_count = ndimage.label(binary, structure=structure)
    if component_count == 0:
        return np.zeros(binary.shape, dtype=bool), 0, None
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    largest_label = int(np.argmax(counts))
    component = labels == largest_label
    return component, int(counts[largest_label]), np.mean(np.argwhere(component), axis=0)


def _component_spatial_score(
    centroid: np.ndarray | None,
    component_voxels: int,
    brain_coordinates: np.ndarray,
    voxel_sizes: np.ndarray,
) -> tuple[float, float, float]:
    """Return spatial score, normalized centrality, and brain-volume fraction."""
    brain_voxels = int(brain_coordinates.shape[0])
    fraction = component_voxels / brain_voxels
    if centroid is None or component_voxels == 0:
        return 0.0, 0.0, fraction

    brain_mm = brain_coordinates * voxel_sizes
    centroid_mm = centroid * voxel_sizes
    brain_center = np.mean(brain_mm, axis=0)
    half_extent = (np.ptp(brain_mm, axis=0) + voxel_sizes) / 2.0
    normalized_offset = (centroid_mm - brain_center) / np.maximum(half_extent, 1e-6)
    normalized_distance = float(np.linalg.norm(normalized_offset) / np.sqrt(3.0))
    centrality = max(0.0, 1.0 - normalized_distance)

    # A ventricular component should not be a handful of noise voxels or most
    # of the brain.  The wide plateau accommodates both small and enlarged
    # ventricles; this term is only a tie-breaker after T1 intensity.
    if fraction < 0.0001:
        size_plausibility = fraction / 0.0001
    elif fraction <= 0.10:
        size_plausibility = 1.0
    else:
        size_plausibility = max(0.0, 1.0 - (fraction - 0.10) / 0.30)
    score = 0.70 * centrality + 0.30 * size_plausibility
    return float(score), float(centrality), float(fraction)


def _atomic_save_nifti(
    data: np.ndarray,
    reference: nib.spatialimages.SpatialImage,
    destination: str | Path,
    dtype: np.dtype[Any] | type[np.generic],
) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    output_image = nib.Nifti1Image(np.asarray(data, dtype=dtype), reference.affine, header)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".nii.gz", dir=destination.parent
    )
    os.close(file_descriptor)
    try:
        nib.save(output_image, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _atomic_write_json(payload: dict[str, Any], destination: str | Path) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".json", dir=destination.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def select_atropos_csf(
    *,
    t1_path: str | Path,
    brain_mask_path: str | Path,
    posterior_paths: Sequence[str | Path],
    csf_posterior_output: str | Path,
    csf_binary_output: str | Path,
    brain_interior_output: str | Path,
    csf_interior_output: str | Path,
    ventricle_output: str | Path,
    qc_output: str | Path,
    thresholds: SelectionThresholds = SelectionThresholds(),
    ventricle_mask: str = "interior_csf",
) -> dict[str, Any]:
    """Select CSF, create ventricular products, and return the QC report."""
    thresholds.validate()
    if ventricle_mask not in VENTRICLE_MASKS:
        raise ValueError(
            f"ventricle_mask must be one of {', '.join(VENTRICLE_MASKS)}; "
            f"got {ventricle_mask!r}"
        )
    if len(posterior_paths) != 3:
        raise ValueError("Exactly three Atropos posterior images are required")

    t1_image, raw_t1 = _load_3d(t1_path)
    mask_image, raw_mask = _load_3d(brain_mask_path)
    _require_same_grid(t1_image, mask_image, brain_mask_path)

    posterior_images: list[nib.spatialimages.SpatialImage] = []
    posteriors: list[np.ndarray] = []
    for posterior_path in posterior_paths:
        image, data = _load_3d(posterior_path)
        _require_same_grid(t1_image, image, posterior_path)
        posterior_images.append(image)
        posteriors.append(np.asarray(data, dtype=np.float64))

    t1 = np.asarray(raw_t1, dtype=np.float64)
    brain_mask = np.asarray(raw_mask) > 0
    brain_mask &= np.isfinite(t1)
    brain_voxels = int(np.count_nonzero(brain_mask))
    if brain_voxels < 3 * thresholds.fail_min_class_voxels:
        raise CsfSelectionError(
            f"Brain mask has only {brain_voxels} usable voxels; at least "
            f"{3 * thresholds.fail_min_class_voxels} are required"
        )

    posterior_stack = np.stack(posteriors, axis=0)
    if not np.all(np.isfinite(posterior_stack[:, brain_mask])):
        raise CsfSelectionError("Atropos posterior images contain non-finite brain voxels")
    posterior_min = float(np.min(posterior_stack[:, brain_mask]))
    posterior_max = float(np.max(posterior_stack[:, brain_mask]))
    if posterior_min < -1e-4 or posterior_max > 1.0001:
        raise CsfSelectionError(
            "Atropos posterior probabilities fall outside [0, 1]: "
            f"min={posterior_min:.6g}, max={posterior_max:.6g}"
        )
    posterior_stack = np.clip(posterior_stack, 0.0, 1.0)

    brain_intensity = t1[brain_mask]
    intensity_low, intensity_high = np.percentile(brain_intensity, [2.0, 98.0])
    robust_intensity_range = float(intensity_high - intensity_low)
    if not np.isfinite(robust_intensity_range) or robust_intensity_range <= 1e-8:
        raise CsfSelectionError("T1 has no usable robust intensity range inside the brain")

    hard_assignment = np.argmax(posterior_stack, axis=0)
    structure = ndimage.generate_binary_structure(rank=3, connectivity=1)
    brain_interior = ndimage.binary_erosion(brain_mask, structure=structure, iterations=1)
    if not np.any(brain_interior):
        raise CsfSelectionError("One-voxel erosion leaves an empty brain interior")

    brain_coordinates = np.argwhere(brain_mask)
    voxel_sizes = np.asarray(nib.affines.voxel_sizes(t1_image.affine), dtype=float)
    class_metrics: list[dict[str, Any]] = []
    class_arrays: list[dict[str, np.ndarray]] = []
    for class_offset, posterior in enumerate(posterior_stack):
        winner = brain_mask & (hard_assignment == class_offset)
        winning_voxels = int(np.count_nonzero(winner))
        if winning_voxels < thresholds.fail_min_class_voxels:
            raise CsfSelectionError(
                f"Atropos class {class_offset + 1:02d} has {winning_voxels} winning "
                f"voxels; fail_min_class_voxels={thresholds.fail_min_class_voxels}"
            )

        class_intensity = t1[winner]
        thresholded = brain_mask & (posterior >= thresholds.posterior_threshold)
        interior = thresholded & brain_interior
        largest, largest_voxels, centroid = _largest_component(interior)
        spatial_score, centrality, component_fraction = _component_spatial_score(
            centroid,
            largest_voxels,
            brain_coordinates,
            voxel_sizes,
        )
        class_metrics.append(
            {
                "class_index": class_offset + 1,
                "posterior_path": str(posterior_paths[class_offset]),
                "median_t1_intensity": float(np.median(class_intensity)),
                "q25_t1_intensity": float(np.percentile(class_intensity, 25.0)),
                "q75_t1_intensity": float(np.percentile(class_intensity, 75.0)),
                "winning_voxels": winning_voxels,
                "winning_fraction": winning_voxels / brain_voxels,
                "posterior_mass_fraction": float(np.sum(posterior[brain_mask]) / brain_voxels),
                "thresholded_voxels": int(np.count_nonzero(thresholded)),
                "interior_voxels": int(np.count_nonzero(interior)),
                "largest_component_voxels": largest_voxels,
                "largest_component_fraction": component_fraction,
                "largest_component_centrality": centrality,
                "spatial_plausibility_score": spatial_score,
            }
        )
        class_arrays.append(
            {
                "posterior": posterior,
                "thresholded": thresholded,
                "interior": interior,
                "largest": largest,
            }
        )

    intensity_order = sorted(
        range(3), key=lambda index: class_metrics[index]["median_t1_intensity"]
    )
    darkest_index = intensity_order[0]
    darkest_intensity = class_metrics[darkest_index]["median_t1_intensity"]
    tie_limit = darkest_intensity + (
        thresholds.intensity_tie_fraction * robust_intensity_range
    )
    tie_candidates = [
        index
        for index in intensity_order
        if class_metrics[index]["median_t1_intensity"] <= tie_limit
    ]

    selection_method = "lowest_robust_t1_intensity"
    spatial_score_margin: float | None = None
    if len(tie_candidates) == 1:
        selected_index = darkest_index
    else:
        selection_method = "low_t1_intensity_with_spatial_connectivity_tiebreak"
        spatial_order = sorted(
            tie_candidates,
            key=lambda index: (
                class_metrics[index]["spatial_plausibility_score"],
                -class_metrics[index]["median_t1_intensity"],
            ),
            reverse=True,
        )
        selected_index = spatial_order[0]
        spatial_score_margin = float(
            class_metrics[spatial_order[0]]["spatial_plausibility_score"]
            - class_metrics[spatial_order[1]]["spatial_plausibility_score"]
        )
        if spatial_score_margin < thresholds.fail_min_spatial_score_margin:
            candidate_labels = [index + 1 for index in tie_candidates]
            raise CsfSelectionError(
                "Ambiguous CSF identity: low-intensity classes "
                f"{candidate_labels} have spatial score margin "
                f"{spatial_score_margin:.6g}, below "
                "fail_min_spatial_score_margin="
                f"{thresholds.fail_min_spatial_score_margin:.6g}"
            )

    selected_metrics = class_metrics[selected_index]
    selected_arrays = class_arrays[selected_index]
    ventricle = selected_arrays[
        "interior" if ventricle_mask == "interior_csf" else "largest"
    ]
    ventricle_voxels = int(np.count_nonzero(ventricle))
    if ventricle_voxels < thresholds.fail_min_ventricle_voxels:
        raise CsfSelectionError(
            f"Selected class {selected_index + 1:02d} has only "
            f"{ventricle_voxels} voxels in its ventricle mask "
            f"(ventricle_mask={ventricle_mask}); fail_min_ventricle_voxels="
            f"{thresholds.fail_min_ventricle_voxels}"
        )

    intensity_separation_fraction = float(
        (
            class_metrics[intensity_order[1]]["median_t1_intensity"]
            - class_metrics[intensity_order[0]]["median_t1_intensity"]
        )
        / robust_intensity_range
    )
    warnings: list[str] = []
    if (
        intensity_separation_fraction
        < thresholds.warn_min_intensity_separation_fraction
    ):
        warnings.append(
            "The two darkest classes are separated by only "
            f"{intensity_separation_fraction:.4f} of the robust T1 range "
            "(warning threshold "
            f"{thresholds.warn_min_intensity_separation_fraction:.4f})."
        )
    selected_fraction = float(selected_metrics["winning_fraction"])
    if selected_fraction < thresholds.warn_min_csf_fraction:
        warnings.append(
            f"Selected CSF fraction {selected_fraction:.4f} is below "
            f"warn_min_csf_fraction={thresholds.warn_min_csf_fraction:.4f}."
        )
    if selected_fraction > thresholds.warn_max_csf_fraction:
        warnings.append(
            f"Selected CSF fraction {selected_fraction:.4f} exceeds "
            f"warn_max_csf_fraction={thresholds.warn_max_csf_fraction:.4f}."
        )
    selected_component_fraction = float(
        selected_metrics["largest_component_fraction"]
    )
    if selected_component_fraction > thresholds.warn_max_component_fraction:
        warnings.append(
            "Largest interior CSF component fraction "
            f"{selected_component_fraction:.4f} exceeds "
            "warn_max_component_fraction="
            f"{thresholds.warn_max_component_fraction:.4f}."
        )

    posterior_sum = np.sum(posterior_stack[:, brain_mask], axis=0)
    median_posterior_sum = float(np.median(posterior_sum))
    if abs(median_posterior_sum - 1.0) > 0.05:
        warnings.append(
            f"Median sum of class posteriors is {median_posterior_sum:.4f}, "
            "outside the expected 1.00 +/- 0.05 range."
        )

    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "warning" if warnings else "pass",
        "selected_class_index": selected_index + 1,
        "selected_posterior_path": str(posterior_paths[selected_index]),
        "selection_method": selection_method,
        "intensity_order_dark_to_bright": [index + 1 for index in intensity_order],
        "intensity_tie_candidates": [index + 1 for index in tie_candidates],
        "robust_t1_percentiles": {
            "p02": float(intensity_low),
            "p98": float(intensity_high),
            "range": robust_intensity_range,
        },
        "darkest_class_separation_fraction": intensity_separation_fraction,
        "spatial_score_margin": spatial_score_margin,
        "brain_voxels": brain_voxels,
        "median_posterior_sum": median_posterior_sum,
        "thresholds": asdict(thresholds),
        "ventricle_mask": ventricle_mask,
        "ventricle_voxels": ventricle_voxels,
        "classes": class_metrics,
        "warnings": warnings,
    }

    _atomic_save_nifti(
        selected_arrays["posterior"],
        posterior_images[selected_index],
        csf_posterior_output,
        np.float32,
    )
    _atomic_save_nifti(
        selected_arrays["thresholded"], t1_image, csf_binary_output, np.uint8
    )
    _atomic_save_nifti(brain_interior, t1_image, brain_interior_output, np.uint8)
    _atomic_save_nifti(
        selected_arrays["interior"], t1_image, csf_interior_output, np.uint8
    )
    _atomic_save_nifti(ventricle, t1_image, ventricle_output, np.uint8)
    _atomic_write_json(report, qc_output)

    print(
        "Selected Atropos class "
        f"{selected_index + 1:02d} as CSF using {selection_method}; "
        f"ventricle mask {ventricle_mask} has {ventricle_voxels} voxels; "
        f"QC status={report['status']}."
    )
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t1", required=True)
    parser.add_argument("--brain-mask", required=True)
    parser.add_argument("--posteriors", nargs=3, required=True)
    parser.add_argument("--csf-posterior-output", required=True)
    parser.add_argument("--csf-binary-output", required=True)
    parser.add_argument("--brain-interior-output", required=True)
    parser.add_argument("--csf-interior-output", required=True)
    parser.add_argument("--ventricle-output", required=True)
    parser.add_argument("--qc-output", required=True)
    parser.add_argument(
        "--ventricle-mask", choices=VENTRICLE_MASKS, default="interior_csf"
    )
    parser.add_argument("--posterior-threshold", type=float, default=0.55)
    parser.add_argument("--intensity-tie-fraction", type=float, default=0.03)
    parser.add_argument(
        "--warn-min-intensity-separation-fraction", type=float, default=0.05
    )
    parser.add_argument("--warn-min-csf-fraction", type=float, default=0.005)
    parser.add_argument("--warn-max-csf-fraction", type=float, default=0.50)
    parser.add_argument("--warn-max-component-fraction", type=float, default=0.20)
    parser.add_argument("--fail-min-class-voxels", type=int, default=32)
    parser.add_argument("--fail-min-ventricle-voxels", type=int, default=8)
    parser.add_argument("--fail-min-spatial-score-margin", type=float, default=0.02)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    thresholds = SelectionThresholds(
        posterior_threshold=args.posterior_threshold,
        intensity_tie_fraction=args.intensity_tie_fraction,
        warn_min_intensity_separation_fraction=(
            args.warn_min_intensity_separation_fraction
        ),
        warn_min_csf_fraction=args.warn_min_csf_fraction,
        warn_max_csf_fraction=args.warn_max_csf_fraction,
        warn_max_component_fraction=args.warn_max_component_fraction,
        fail_min_class_voxels=args.fail_min_class_voxels,
        fail_min_ventricle_voxels=args.fail_min_ventricle_voxels,
        fail_min_spatial_score_margin=args.fail_min_spatial_score_margin,
    )
    try:
        select_atropos_csf(
            t1_path=args.t1,
            brain_mask_path=args.brain_mask,
            posterior_paths=args.posteriors,
            csf_posterior_output=args.csf_posterior_output,
            csf_binary_output=args.csf_binary_output,
            brain_interior_output=args.brain_interior_output,
            csf_interior_output=args.csf_interior_output,
            ventricle_output=args.ventricle_output,
            qc_output=args.qc_output,
            thresholds=thresholds,
            ventricle_mask=args.ventricle_mask,
        )
    except (CsfSelectionError, ValueError) as error:
        print(f"ERROR: automatic Atropos CSF selection failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
