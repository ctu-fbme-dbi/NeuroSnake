"""NIfTI mask sampling and nearest non-overlap target-core indexing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np

from .constants import AnalysisError, GRID_AFFINE_TOLERANCE


@dataclass
class Mask:
    name: str
    path: str
    data: np.ndarray
    affine: np.ndarray
    inverse_affine: np.ndarray
    affine_linear: np.ndarray
    _smallest_singular_value: float | None = field(
        default=None, init=False, repr=False
    )

    def smallest_singular_value(self) -> float:
        """Return the constant voxel-to-world scale bound for this mask."""

        if self._smallest_singular_value is None:
            singular_values = np.linalg.svd(
                self.affine_linear, compute_uv=False
            )
            smallest = float(np.min(singular_values))
            if not math.isfinite(smallest) or smallest <= 0:
                raise AnalysisError(
                    f"mask {self.name} has a degenerate transform"
                )
            self._smallest_singular_value = smallest
        return self._smallest_singular_value

    def membership(self, world_points: np.ndarray) -> np.ndarray:
        if world_points.size == 0:
            return np.zeros(0, dtype=bool)
        points = np.asarray(world_points, dtype=np.float64)
        voxel = nib.affines.apply_affine(self.inverse_affine, points)
        index = np.floor(voxel + 0.5).astype(np.int64)
        shape = np.asarray(self.data.shape, dtype=np.int64)
        inside = np.all((index >= 0) & (index < shape), axis=1)
        result = np.zeros(len(index), dtype=bool)
        if np.any(inside):
            valid = index[inside]
            result[inside] = self.data[valid[:, 0], valid[:, 1], valid[:, 2]]
        return result

    def resolve_active_index(
        self, world_point: np.ndarray, boundary_tolerance_mm: float
    ) -> tuple[tuple[int, int, int] | None, bool]:
        """Resolve a point to active closed voxel support deterministically.

        MRtrix writes ``-output_seeds`` coordinates with finite decimal
        precision. A seed generated inside an active voxel can therefore land
        exactly on, or microscopically across, a voxel face after text
        round-tripping. Half-up nearest-index rounding alone can select the
        inactive voxel on the other side of that face. The fast path preserves
        nearest-index behavior; the boundary path considers only active voxel
        boxes whose physical support is within the declared tolerance.
        """

        if (
            not math.isfinite(boundary_tolerance_mm)
            or boundary_tolerance_mm < 0
        ):
            raise AnalysisError(
                "seed-mask boundary tolerance must be finite and non-negative"
            )
        point = np.asarray(world_point, dtype=np.float64)
        point_voxel = nib.affines.apply_affine(self.inverse_affine, point)
        nearest = np.floor(point_voxel + 0.5).astype(np.int64)
        shape = np.asarray(self.data.shape, dtype=np.int64)
        if np.all((nearest >= 0) & (nearest < shape)) and bool(
            self.data[tuple(nearest)]
        ):
            return (
                int(nearest[0]),
                int(nearest[1]),
                int(nearest[2]),
            ), False

        smallest = self.smallest_singular_value()
        radius = boundary_tolerance_mm / smallest + 1.5
        lower = np.maximum(0, np.floor(point_voxel - radius).astype(np.int64))
        upper = np.minimum(
            shape - 1,
            np.ceil(point_voxel + radius).astype(np.int64),
        )
        if np.any(lower > upper):
            return None, False
        block = self.data[
            lower[0] : upper[0] + 1,
            lower[1] : upper[1] + 1,
            lower[2] : upper[2] + 1,
        ]
        active = np.argwhere(block).astype(np.int64) + lower[None, :]
        if len(active) == 0:
            return None, False
        offsets = point_voxel[None, :] - active.astype(np.float64)
        box_delta_voxel = np.sign(offsets) * np.maximum(
            np.abs(offsets) - 0.5, 0.0
        )
        box_delta_world = box_delta_voxel.dot(self.affine_linear.T)
        support_distance = np.linalg.norm(box_delta_world, axis=1)
        eligible = np.flatnonzero(
            support_distance <= boundary_tolerance_mm
        )
        if len(eligible) == 0:
            return None, False
        centre_delta_world = offsets.dot(self.affine_linear.T)
        centre_distance = np.linalg.norm(centre_delta_world, axis=1)
        chosen = min(
            eligible,
            key=lambda index: (
                float(support_distance[index]),
                float(centre_distance[index]),
                int(active[index, 0]),
                int(active[index, 1]),
                int(active[index, 2]),
            ),
        )
        index = active[chosen]
        return (int(index[0]), int(index[1]), int(index[2])), True

    def distance_to_mask_mm(
        self, world_point: np.ndarray, search_limit_mm: float
    ) -> float:
        """Distance to active voxel physical support within a finite radius."""

        if not math.isfinite(search_limit_mm) or search_limit_mm < 0:
            raise AnalysisError("mask search limit must be finite and non-negative")
        point = np.asarray(world_point, dtype=np.float64)
        point_voxel = nib.affines.apply_affine(self.inverse_affine, point)
        smallest = self.smallest_singular_value()
        radius = search_limit_mm / smallest + 1.5
        lower = np.maximum(0, np.floor(point_voxel - radius).astype(np.int64))
        upper = np.minimum(
            np.asarray(self.data.shape, dtype=np.int64) - 1,
            np.ceil(point_voxel + radius).astype(np.int64),
        )
        if np.any(lower > upper):
            return math.inf
        block = self.data[
            lower[0] : upper[0] + 1,
            lower[1] : upper[1] + 1,
            lower[2] : upper[2] + 1,
        ]
        active = np.argwhere(block)
        if len(active) == 0:
            return math.inf
        centres = active.astype(np.float64) + lower[None, :]
        offsets = point_voxel[None, :] - centres
        box_delta_voxel = np.sign(offsets) * np.maximum(
            np.abs(offsets) - 0.5, 0.0
        )
        box_delta_world = box_delta_voxel.dot(self.affine_linear.T)
        return float(np.min(np.linalg.norm(box_delta_world, axis=1)))


def load_mask(path: str, name: str) -> Mask:
    image = nib.load(path)
    data = np.asanyarray(image.dataobj)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise AnalysisError(f"mask {name} must be 3-D, got shape {data.shape}")
    if not np.all(np.isfinite(data)):
        raise AnalysisError(f"mask {name} contains non-finite values")
    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise AnalysisError(f"mask {name} has an invalid affine")
    try:
        inverse = np.linalg.inv(affine)
    except np.linalg.LinAlgError as exc:
        raise AnalysisError(f"mask {name} has a singular affine") from exc
    return Mask(
        name=name,
        path=str(Path(path)),
        data=np.asarray(data != 0, dtype=bool),
        affine=affine,
        inverse_affine=inverse,
        affine_linear=affine[:3, :3],
    )


@dataclass(frozen=True)
class CoreChoice:
    selected_index: int | None
    tied_indices: tuple[int, ...]
    minimum_distance_mm: float | None


class NearestNonOverlapCore:
    """World-centre nearest-core sensitivity with explicit tie order."""

    def __init__(self, targets: Sequence[Mask]):
        # SciPy is needed only for the P3 nearest-core sensitivity. Keeping the
        # import local lets the traversal estimator use the shared exact mask
        # geometry in lightweight environments without silently changing P3.
        from scipy.spatial import cKDTree

        if not targets:
            raise AnalysisError("nearest-core index needs target masks")
        reference = targets[0]
        for target in targets[1:]:
            if target.data.shape != reference.data.shape or not np.allclose(
                target.affine,
                reference.affine,
                rtol=0.0,
                atol=GRID_AFFINE_TOLERANCE,
            ):
                raise AnalysisError(
                    "nearest non-overlap target-core sensitivity requires "
                    "all target masks on one grid"
                )
        stacked = np.stack([target.data for target in targets], axis=0)
        degree = np.sum(stacked, axis=0)
        self.core_voxel_counts: list[int] = []
        self._trees: list[cKDTree | None] = []
        for target_index, target in enumerate(targets):
            core = stacked[target_index] & (degree == 1)
            voxel = np.argwhere(core)
            self.core_voxel_counts.append(int(len(voxel)))
            if len(voxel) == 0:
                self._trees.append(None)
                continue
            centres = nib.affines.apply_affine(
                target.affine, voxel.astype(np.float64)
            )
            self._trees.append(cKDTree(centres))

    def query(
        self, world_point: np.ndarray, *, tie_tolerance_mm: float
    ) -> CoreChoice:
        if not math.isfinite(tie_tolerance_mm) or tie_tolerance_mm < 0:
            raise AnalysisError(
                "nearest-core tie tolerance must be finite and non-negative"
            )
        point = np.asarray(world_point, dtype=np.float64)
        distances: list[float] = []
        for tree in self._trees:
            if tree is None:
                distances.append(math.inf)
            else:
                distance, _ = tree.query(point, k=1)
                distances.append(float(distance))
        finite = [value for value in distances if math.isfinite(value)]
        if not finite:
            return CoreChoice(None, (), None)
        minimum = min(finite)
        tied = tuple(
            index
            for index, distance in enumerate(distances)
            if math.isfinite(distance)
            and abs(distance - minimum) <= tie_tolerance_mm
        )
        return CoreChoice(tied[0], tied, minimum)
