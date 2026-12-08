"""Early check that every recorded tckgen seed resolves to the seed mask.

The P3 post-analysis maps each accepted seed to a seed-mask voxel and stops on
the first seed it cannot place. That step runs for hours per cell. This check
reads the same ledger with the same resolver right after ``tckgen`` and takes
about a minute, so a geometry problem stops the cell before the post-analysis
starts.

Background (oblique DWI grid): ``tckgen`` computes seed positions in float32, so a
seed can fall a few float32 steps (millionths of a millimetre) outside its voxel. A
tolerance below the float32 step of the coordinates cannot hold on such a grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from p3prod.constants import AnalysisError
from p3prod.ledger import iter_seed_events
from p3prod.masks import Mask, load_mask

# Rounding of a float32 voxel-to-scanner transform: three products and three sums.
FLOAT32_STEPS_REQUIRED = 4.0


class SeedGeometryError(ValueError):
    """Recorded seeds cannot be placed in the seed mask within the tolerance."""


def _support_distance_mm(mask: Mask, point: np.ndarray, reach_voxels: float = 2.5) -> float:
    """Distance from a point to the closed box of the nearest active voxel."""

    voxel = mask.inverse_affine[:3, :3] @ point + mask.inverse_affine[:3, 3]
    shape = np.asarray(mask.data.shape)
    lower = np.maximum(0, np.floor(voxel - reach_voxels).astype(np.int64))
    upper = np.minimum(shape - 1, np.ceil(voxel + reach_voxels).astype(np.int64))
    if np.any(lower > upper):
        return float("inf")
    block = mask.data[lower[0]:upper[0] + 1, lower[1]:upper[1] + 1, lower[2]:upper[2] + 1]
    active = np.argwhere(block) + lower
    if len(active) == 0:
        return float("inf")
    offsets = voxel[None, :] - active
    delta = np.sign(offsets) * np.maximum(np.abs(offsets) - 0.5, 0.0)
    return float(np.min(np.linalg.norm(delta @ mask.affine_linear.T, axis=1)))


def audit_seed_ledger(
    seeds_path: str,
    seed_mask_path: str,
    tolerance_mm: float,
    *,
    chunk_rows: int = 500_000,
) -> dict[str, Any]:
    """Count recorded seeds by how they resolve to the seed mask."""

    mask = load_mask(seed_mask_path, "seed")
    shape = np.asarray(mask.data.shape, dtype=np.int64)
    total = outside_nearest = resolved = 0
    unresolved: list[float] = []
    largest_resolved = 0.0
    largest_coordinate = 0.0
    first_unresolved_track: int | None = None

    def consume(tracks: list[int], points: list[tuple[float, float, float]]) -> None:
        nonlocal total, outside_nearest, resolved, largest_resolved, largest_coordinate, first_unresolved_track
        xyz = np.asarray(points, dtype=np.float64)
        total += len(xyz)
        largest_coordinate = max(largest_coordinate, float(np.max(np.abs(xyz))))
        voxel = xyz @ mask.inverse_affine[:3, :3].T + mask.inverse_affine[:3, 3]
        index = np.floor(voxel + 0.5).astype(np.int64)
        inside = np.all((index >= 0) & (index < shape), axis=1)
        active = np.zeros(len(index), dtype=bool)
        hit = index[inside]
        active[inside] = mask.data[hit[:, 0], hit[:, 1], hit[:, 2]]
        for row in np.flatnonzero(~active):
            outside_nearest += 1
            placed, _ = mask.resolve_active_index(xyz[row], tolerance_mm)
            distance = _support_distance_mm(mask, xyz[row])
            if placed is None:
                unresolved.append(distance)
                if first_unresolved_track is None:
                    first_unresolved_track = int(tracks[row])
            else:
                resolved += 1
                largest_resolved = max(largest_resolved, distance)

    tracks: list[int] = []
    points: list[tuple[float, float, float]] = []
    try:
        for row in iter_seed_events(seeds_path):
            tracks.append(row.track_index)
            points.append(row.xyz)
            if len(points) >= chunk_rows:
                consume(tracks, points)
                tracks, points = [], []
    except AnalysisError as exc:
        raise SeedGeometryError(f"accepted-seed ledger cannot be read: {exc}") from exc
    if points:
        consume(tracks, points)

    float32_step = float(np.spacing(np.float32(largest_coordinate))) if total else 0.0
    finite = [value for value in unresolved if np.isfinite(value)]
    return {
        "seed_rows": total,
        "nearest_index_outside_mask": outside_nearest,
        "resolved_by_boundary_tolerance": resolved,
        "unresolved": len(unresolved),
        "first_unresolved_track": first_unresolved_track,
        "largest_resolved_distance_mm": largest_resolved,
        "largest_unresolved_distance_mm": max(finite) if finite else (float("inf") if unresolved else None),
        "largest_abs_coordinate_mm": largest_coordinate,
        "float32_step_mm": float32_step,
        "tolerance_mm": float(tolerance_mm),
        "required_tolerance_mm": FLOAT32_STEPS_REQUIRED * float32_step,
    }


def require_seed_ledger_in_mask(seeds_path: str, seed_mask_path: str, tolerance_mm: float) -> dict[str, Any]:
    """Raise before the post-analysis when it could not place every seed."""

    summary = audit_seed_ledger(seeds_path, seed_mask_path, tolerance_mm)
    if summary["unresolved"]:
        raise SeedGeometryError(
            f"{summary['unresolved']} of {summary['seed_rows']} recorded seeds lie farther than "
            f"{tolerance_mm:g} mm from the seed mask (first track {summary['first_unresolved_track']}, "
            f"largest distance {summary['largest_unresolved_distance_mm']:.3g} mm; float32 step at these "
            f"coordinates {summary['float32_step_mm']:.3g} mm). The P3 post-analysis would stop on the "
            "first of them. Distances of a few float32 steps mean the tolerance is too small for this "
            "grid; larger ones mean the seed mask is not the one tckgen used."
        )
    # Not an error by itself: every seed of this run was placed. A tolerance
    # below the float32 rounding of the coordinates only means a rerun may not be.
    summary["tolerance_covers_float32_rounding"] = bool(
        not summary["seed_rows"] or tolerance_mm >= summary["required_tolerance_mm"]
    )
    return summary
