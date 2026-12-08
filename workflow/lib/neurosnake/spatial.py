"""Versioned spatial-grid, resampling, and world-geometry contracts.

The functions in this module operate only on already co-registered images.  A
resample changes voxel sampling; it never estimates an anatomical registration.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from itertools import product
from typing import Literal

import nibabel as nib
import numpy as np


SPATIAL_CONTRACT_VERSION = "neurosnake-spatial-v1"


class SpatialContractError(ValueError):
    """Raised when an image violates the declared spatial contract."""


@dataclass(frozen=True)
class GridPolicy:
    """Numerical policy used when interpreting and comparing image grids."""

    policy_id: str = "neurosnake-grid-policy-v1"
    affine_atol_mm: float = 1e-5
    affine_rtol: float = 1e-5
    unknown_spatial_unit: Literal["assume_mm", "error"] = "assume_mm"
    qform_sform_conflict: Literal["error", "record"] = "error"
    uncoded_affine: Literal["recorded_base_affine", "error"] = "recorded_base_affine"
    # A qform whose stored quaternion is the float32 encoding of the sform can
    # still differ from it in matrix form (error ~ 1/a near 180 degrees, and
    # reader-dependent). "error" keeps the v1 matrix test; "accept" treats that
    # one case as agreement. A different transform is a conflict either way.
    qform_quaternion_precision: Literal["error", "accept"] = "error"


QFORM_QUATERNION_PRECISION_ENV = "NEUROSNAKE_QFORM_QUATERNION_PRECISION"
QFORM_QUATERNION_PRECISION_POLICY_ID = (
    "neurosnake-grid-policy-v1+qform-quaternion-precision"
)


def grid_policy_from_setting(value: str | None) -> GridPolicy:
    """Grid policy for ``quality_control.qform_quaternion_precision``."""

    setting = (value or "error").strip().lower()
    if setting == "error":
        return GridPolicy()
    if setting == "accept":
        return GridPolicy(
            policy_id=QFORM_QUATERNION_PRECISION_POLICY_ID,
            qform_quaternion_precision="accept",
        )
    raise SpatialContractError(
        f"Unsupported qform quaternion-precision setting: {value!r} (use error or accept)."
    )


# Rule scripts run as child processes of Snakemake; the Snakefile exports the
# configured setting so every one of them reads the same policy.
DEFAULT_GRID_POLICY = grid_policy_from_setting(
    os.environ.get(QFORM_QUATERNION_PRECISION_ENV)
)


def _qform_is_quaternion_encoding_of_sform(image, policy: GridPolicy, scale: float = 1.0) -> bool:
    from .input_audit import QFORM_QUATERNION_PRECISION, classify_qform_sform

    header = getattr(image, "header", None)
    try:
        sform, sform_code = image.get_sform(coded=True)
        fields = {
            "quatern": [float(header[f"quatern_{axis}"]) for axis in "bcd"],
            "qoffset": [float(header[f"qoffset_{axis}"]) * scale for axis in "xyz"],
            "pixdim": [
                float(value) * (scale if 1 <= index <= 3 else 1.0)
                for index, value in enumerate(header["pixdim"])
            ],
            "qform_code": int(header["qform_code"]),
        }
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return False
    relation = classify_qform_sform(
        sform=[[float(value) * scale for value in row] for row in sform[:3]],
        sform_code=int(sform_code or 0),
        atol_mm=policy.affine_atol_mm,
        rtol=policy.affine_rtol,
        qform_matrix=[
            [float(value) * scale for value in row]
            for row in image.get_qform(coded=True)[0][:3]
        ],
        **fields,
    )
    return relation["relation"] == QFORM_QUATERNION_PRECISION


def _matrix_tuple(matrix: np.ndarray | None):
    if matrix is None:
        return None
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _spatial_shape(shape) -> tuple[int, int, int]:
    shape = tuple(int(value) for value in shape)
    if len(shape) == 3:
        spatial = shape
    elif len(shape) == 4 and shape[3] == 1:
        spatial = shape[:3]
    else:
        raise SpatialContractError(
            "Expected exactly three spatial dimensions or one trailing "
            f"singleton volume, got shape {shape}."
        )
    if any(value <= 0 for value in spatial):
        raise SpatialContractError(f"Grid dimensions must be positive, got {spatial}.")
    return spatial


def _unit_scale_to_mm(image, policy: GridPolicy) -> tuple[str, float, bool]:
    unit = "unknown"
    header = getattr(image, "header", None)
    if header is not None and hasattr(header, "get_xyzt_units"):
        unit = str(header.get_xyzt_units()[0] or "unknown").lower()
    scales = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
    if unit in scales:
        return unit, scales[unit], False
    if policy.unknown_spatial_unit == "error":
        raise SpatialContractError(
            "NIfTI spatial units are unknown; the active grid policy requires "
            "an explicit millimetre, metre, or micron declaration."
        )
    return unit, 1.0, True


def _to_mm_affine(affine, scale: float, *, name: str) -> np.ndarray:
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise SpatialContractError(f"{name} must be a finite 4x4 affine.")
    conversion = np.diag([scale, scale, scale, 1.0])
    affine_mm = conversion @ affine
    if abs(float(np.linalg.det(affine_mm[:3, :3]))) < 1e-12:
        raise SpatialContractError(
            f"{name} is singular and cannot define a voxel grid."
        )
    return affine_mm


@dataclass(frozen=True)
class GridSpec:
    """Complete, JSON-serializable description of a three-dimensional grid."""

    shape: tuple[int, int, int]
    affine_mm: tuple[tuple[float, float, float, float], ...]
    orientation: tuple[str, str, str]
    voxel_sizes_mm: tuple[float, float, float]
    source_spatial_unit: str
    spatial_unit_scale_to_mm: float
    spatial_unit_assumed: bool
    selected_affine: str
    qform_code: int
    sform_code: int
    qform_mm: tuple[tuple[float, float, float, float], ...] | None
    sform_mm: tuple[tuple[float, float, float, float], ...] | None
    qform_sform_consistent: bool | None
    policy_id: str
    contract_version: str = SPATIAL_CONTRACT_VERSION

    @property
    def affine(self) -> np.ndarray:
        return np.asarray(self.affine_mm, dtype=np.float64)

    @classmethod
    def from_image(
        cls,
        image,
        *,
        policy: GridPolicy = DEFAULT_GRID_POLICY,
    ) -> "GridSpec":
        if policy.unknown_spatial_unit not in {"assume_mm", "error"}:
            raise SpatialContractError(
                f"Unsupported unknown-spatial-unit policy: {policy.unknown_spatial_unit!r}."
            )
        if policy.qform_quaternion_precision not in {"error", "accept"}:
            raise SpatialContractError(
                "Unsupported qform quaternion-precision policy: "
                f"{policy.qform_quaternion_precision!r}."
            )
        if policy.qform_sform_conflict not in {"error", "record"}:
            raise SpatialContractError(
                f"Unsupported qform/sform conflict policy: {policy.qform_sform_conflict!r}."
            )
        if policy.uncoded_affine not in {"recorded_base_affine", "error"}:
            raise SpatialContractError(
                f"Unsupported uncoded-affine policy: {policy.uncoded_affine!r}."
            )
        if (
            not np.isfinite(policy.affine_atol_mm)
            or not np.isfinite(policy.affine_rtol)
            or policy.affine_atol_mm < 0
            or policy.affine_rtol < 0
        ):
            raise SpatialContractError(
                "Grid affine tolerances must be finite and non-negative."
            )
        shape = _spatial_shape(image.shape)
        unit, scale, assumed = _unit_scale_to_mm(image, policy)
        base = _to_mm_affine(image.affine, scale, name="Base image affine")

        qform_raw = qform_code = sform_raw = sform_code = None
        if hasattr(image, "get_qform"):
            qform_raw, qform_code = image.get_qform(coded=True)
        if hasattr(image, "get_sform"):
            sform_raw, sform_code = image.get_sform(coded=True)
        qform_code = int(qform_code or 0)
        sform_code = int(sform_code or 0)
        if qform_code > 0 and qform_raw is None:
            raise SpatialContractError(
                "NIFTI_QFORM_INVALID: qform is coded but has no valid matrix."
            )
        if sform_code > 0 and sform_raw is None:
            raise SpatialContractError(
                "NIFTI_SFORM_INVALID: sform is coded but has no valid matrix."
            )
        qform = (
            _to_mm_affine(qform_raw, scale, name="NIfTI qform")
            if qform_code > 0 and qform_raw is not None
            else None
        )
        sform = (
            _to_mm_affine(sform_raw, scale, name="NIfTI sform")
            if sform_code > 0 and sform_raw is not None
            else None
        )

        qform_sform_consistent = None
        if qform is not None and sform is not None:
            qform_sform_consistent = bool(
                np.allclose(
                    qform,
                    sform,
                    atol=policy.affine_atol_mm,
                    rtol=policy.affine_rtol,
                )
            )
            if not qform_sform_consistent and policy.qform_sform_conflict == "error":
                precision_only = _qform_is_quaternion_encoding_of_sform(image, policy, scale)
                if not (
                    precision_only
                    and policy.qform_quaternion_precision == "accept"
                ):
                    worst = float(np.max(np.abs(qform - sform)))
                    raise SpatialContractError(
                        "NIFTI_QFORM_SFORM_CONFLICT: coded qform and sform disagree "
                        "beyond the active grid-policy tolerance. "
                        f"Largest element difference {worst:.3g}; "
                        + (
                            "the qform is the float32-quaternion encoding of the "
                            "same sform (quality_control.qform_quaternion_precision: "
                            "accept admits exactly this case)."
                            if precision_only
                            else "the two transforms are different."
                        )
                    )
            selected = sform
            selected_name = "sform"
        elif sform is not None:
            selected = sform
            selected_name = "sform"
        elif qform is not None:
            selected = qform
            selected_name = "qform"
        else:
            if policy.uncoded_affine == "error":
                raise SpatialContractError(
                    "NIFTI_AFFINE_UNCODED: neither qform nor sform has a valid code."
                )
            selected = base
            selected_name = "base"

        orientation_values = nib.aff2axcodes(selected)
        if any(value is None for value in orientation_values):
            raise SpatialContractError("Affine does not define three anatomical axes.")
        orientation = tuple(str(value) for value in orientation_values)
        voxel_sizes = tuple(float(value) for value in nib.affines.voxel_sizes(selected))

        return cls(
            shape=shape,
            affine_mm=_matrix_tuple(selected),
            orientation=orientation,
            voxel_sizes_mm=voxel_sizes,
            source_spatial_unit=unit,
            spatial_unit_scale_to_mm=scale,
            spatial_unit_assumed=assumed,
            selected_affine=selected_name,
            qform_code=qform_code,
            sform_code=sform_code,
            qform_mm=_matrix_tuple(qform),
            sform_mm=_matrix_tuple(sform),
            qform_sform_consistent=qform_sform_consistent,
            policy_id=policy.policy_id,
        )

    def to_record(self) -> dict:
        world_min, world_max = _world_bounds(self)
        record = {
            "contract_version": self.contract_version,
            "policy_id": self.policy_id,
            "shape": list(self.shape),
            "affine_mm": [list(row) for row in self.affine_mm],
            "orientation": list(self.orientation),
            "voxel_sizes_mm": list(self.voxel_sizes_mm),
            "source_spatial_unit": self.source_spatial_unit,
            "spatial_unit_scale_to_mm": self.spatial_unit_scale_to_mm,
            "spatial_unit_assumed": self.spatial_unit_assumed,
            "selected_affine": self.selected_affine,
            "qform_code": self.qform_code,
            "sform_code": self.sform_code,
            "qform_mm": None
            if self.qform_mm is None
            else [list(row) for row in self.qform_mm],
            "sform_mm": None
            if self.sform_mm is None
            else [list(row) for row in self.sform_mm],
            "qform_sform_consistent": self.qform_sform_consistent,
            "world_bounds_mm": {
                "minimum": [float(value) for value in world_min],
                "maximum": [float(value) for value in world_max],
            },
        }
        record["grid_sha256"] = hashlib.sha256(
            json.dumps(
                record,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        return record


@dataclass(frozen=True)
class GridComparison:
    equivalent: bool
    same_shape: bool
    same_affine: bool
    same_orientation: bool
    reasons: tuple[str, ...]


def compare_grids(
    a: GridSpec,
    b: GridSpec,
    *,
    policy: GridPolicy = DEFAULT_GRID_POLICY,
) -> GridComparison:
    same_shape = a.shape == b.shape
    same_affine = bool(
        np.allclose(
            a.affine,
            b.affine,
            atol=policy.affine_atol_mm,
            rtol=policy.affine_rtol,
        )
    )
    same_orientation = a.orientation == b.orientation
    reasons = []
    if not same_shape:
        reasons.append(f"shape:{a.shape}!={b.shape}")
    if not same_affine:
        reasons.append("affine_mm")
    if not same_orientation:
        reasons.append(f"orientation:{a.orientation}!={b.orientation}")
    return GridComparison(
        equivalent=same_shape and same_affine,
        same_shape=same_shape,
        same_affine=same_affine,
        same_orientation=same_orientation,
        reasons=tuple(reasons),
    )


def require_same_grid(
    reference: GridSpec,
    candidate: GridSpec,
    *,
    context: str = "paired images",
    policy: GridPolicy = DEFAULT_GRID_POLICY,
) -> None:
    comparison = compare_grids(reference, candidate, policy=policy)
    if not comparison.equivalent:
        raise SpatialContractError(
            f"Grid mismatch for {context}: {', '.join(comparison.reasons)}."
        )


def _world_bounds(grid: GridSpec) -> tuple[np.ndarray, np.ndarray]:
    corners = np.asarray(
        list(product(*[(-0.5, size - 0.5) for size in grid.shape])),
        dtype=np.float64,
    )
    world = nib.affines.apply_affine(grid.affine, corners)
    return world.min(axis=0), world.max(axis=0)


def classify_world_overlap(source: GridSpec, reference: GridSpec) -> str:
    """Classify exact affine-parallelepiped FOV overlap as full/partial/none."""
    src_min, src_max = _world_bounds(source)
    ref_min, ref_max = _world_bounds(reference)
    if np.any(src_max < ref_min) or np.any(ref_max < src_min):
        return "none"

    reference_corners = np.asarray(
        list(product(*[(-0.5, size - 0.5) for size in reference.shape])),
        dtype=np.float64,
    )
    reference_world = nib.affines.apply_affine(
        reference.affine, reference_corners
    )
    reference_in_source = nib.affines.apply_affine(
        np.linalg.inv(source.affine), reference_world
    )
    source_lower = np.full(3, -0.5, dtype=np.float64)
    source_upper = np.asarray(source.shape, dtype=np.float64) - 0.5
    boundary_atol = 1e-9
    if np.all(reference_in_source >= source_lower - boundary_atol) and np.all(
        reference_in_source <= source_upper + boundary_atol
    ):
        return "full"

    try:
        from scipy.optimize import linprog
    except ImportError as exc:  # pragma: no cover - scipy is a runtime dependency
        raise ImportError("scipy is required for exact FOV intersection checks") from exc

    source_linear = source.affine[:3, :3]
    reference_linear = reference.affine[:3, :3]
    equality_matrix = np.concatenate(
        (source_linear, -reference_linear), axis=1
    )
    equality_offset = reference.affine[:3, 3] - source.affine[:3, 3]
    bounds = [
        (-0.5, float(size) - 0.5)
        for size in (*source.shape, *reference.shape)
    ]
    feasibility = linprog(
        np.zeros(6, dtype=np.float64),
        A_eq=equality_matrix,
        b_eq=equality_offset,
        bounds=bounds,
        method="highs",
    )
    if feasibility.status == 2:
        return "none"
    if not feasibility.success:
        raise SpatialContractError(
            "Could not determine exact world-space FOV overlap: "
            f"{feasibility.message}"
        )
    return "partial"


@dataclass(frozen=True)
class ResampleRecord:
    applied: bool
    kind: str
    interpolation: str
    fill_value: float
    reference_to_source_voxel: tuple[tuple[float, float, float, float], ...]
    world_overlap: str
    contract_version: str = SPATIAL_CONTRACT_VERSION


@dataclass(frozen=True)
class ResampleResult:
    data: np.ndarray
    grid: GridSpec
    record: ResampleRecord


def _validate_spatial_array(
    data: np.ndarray, grid: GridSpec, *, name: str
) -> np.ndarray:
    data = np.asarray(data)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3 or tuple(data.shape) != grid.shape:
        raise SpatialContractError(
            f"{name} shape {data.shape} does not match declared grid {grid.shape}."
        )
    if not np.isfinite(data).all():
        raise SpatialContractError(f"{name} contains NaN or infinite values.")
    return data


def resample_to_grid(
    data: np.ndarray,
    source: GridSpec,
    reference: GridSpec,
    *,
    kind: Literal["binary", "label", "continuous"],
    interpolation: Literal["nearest", "linear", "cubic"] | None = None,
    fill_value: int | float = 0,
    require_world_overlap: bool = True,
    policy: GridPolicy = DEFAULT_GRID_POLICY,
) -> ResampleResult:
    """Resample data using the required reference-voxel to source-voxel map."""
    data = _validate_spatial_array(data, source, name="Source data")
    if kind not in {"binary", "label", "continuous"}:
        raise SpatialContractError(f"Unsupported resampling kind: {kind!r}.")

    if kind in {"binary", "label"}:
        if interpolation not in {None, "nearest"}:
            raise SpatialContractError(
                f"Categorical {kind} data require nearest-neighbour interpolation."
            )
        interpolation = "nearest"
        rounded = np.rint(data)
        if not np.allclose(data, rounded, atol=1e-7, rtol=0.0):
            raise SpatialContractError(
                f"Categorical {kind} data contain non-integer values."
            )
        if kind == "binary" and not set(np.unique(rounded)).issubset({0.0, 1.0}):
            raise SpatialContractError("Binary data contain values other than 0 and 1.")
        if not float(fill_value).is_integer():
            raise SpatialContractError("Categorical fill values must be integers.")
    elif interpolation is None:
        raise SpatialContractError(
            "Continuous resampling requires an explicit interpolation choice."
        )
    else:
        data = data.astype(np.float64, copy=False)

    orders = {"nearest": 0, "linear": 1, "cubic": 3}
    overlap = classify_world_overlap(source, reference)
    if overlap == "none" and require_world_overlap:
        raise SpatialContractError(
            "Source and reference fields of view do not overlap in world space."
        )

    transform = np.linalg.inv(source.affine) @ reference.affine
    comparison = compare_grids(source, reference, policy=policy)
    if comparison.equivalent:
        output = data.copy()
        applied = False
    else:
        try:
            from scipy.ndimage import affine_transform
        except (
            ImportError
        ) as exc:  # pragma: no cover - environment contract covers this
            raise ImportError("scipy is required for affine resampling") from exc
        output = affine_transform(
            data,
            matrix=transform[:3, :3],
            offset=transform[:3, 3],
            output_shape=reference.shape,
            order=orders[interpolation],
            mode="constant",
            cval=float(fill_value),
            prefilter=orders[interpolation] > 1,
        )
        applied = True

    if kind in {"binary", "label"}:
        allowed = set(np.unique(data).tolist()) | {fill_value}
        observed = set(np.unique(output).tolist())
        if not observed.issubset(allowed):
            raise SpatialContractError(
                "Nearest-neighbour categorical resampling emitted undeclared values: "
                f"{sorted(observed.difference(allowed))}."
            )
        output = output.astype(data.dtype, copy=False)

    return ResampleResult(
        data=output,
        grid=reference,
        record=ResampleRecord(
            applied=applied,
            kind=kind,
            interpolation=interpolation,
            fill_value=float(fill_value),
            reference_to_source_voxel=_matrix_tuple(transform),
            world_overlap=overlap,
        ),
    )


@dataclass(frozen=True)
class CentroidDisplacement:
    centroid_a_ras_mm: tuple[float, float, float] | None
    centroid_b_ras_mm: tuple[float, float, float] | None
    delta_ras_mm: tuple[float, float, float] | None
    distance_mm: float
    status: Literal["ok", "a_empty", "b_empty", "both_empty"]


def centroid_world(mask: np.ndarray, grid: GridSpec) -> np.ndarray | None:
    mask = _validate_spatial_array(mask, grid, name="Centroid mask") > 0
    indices = np.argwhere(mask)
    if not indices.size:
        return None
    return nib.affines.apply_affine(grid.affine, indices.mean(axis=0))


def centroid_displacement_mm(
    mask_a: np.ndarray,
    grid_a: GridSpec,
    mask_b: np.ndarray,
    grid_b: GridSpec,
) -> CentroidDisplacement:
    centroid_a = centroid_world(mask_a, grid_a)
    centroid_b = centroid_world(mask_b, grid_b)
    if centroid_a is None and centroid_b is None:
        status = "both_empty"
    elif centroid_a is None:
        status = "a_empty"
    elif centroid_b is None:
        status = "b_empty"
    else:
        status = "ok"
    if status != "ok":
        return CentroidDisplacement(
            None if centroid_a is None else tuple(centroid_a),
            None if centroid_b is None else tuple(centroid_b),
            None,
            float("nan"),
            status,
        )
    delta = centroid_b - centroid_a
    return CentroidDisplacement(
        centroid_a_ras_mm=tuple(float(value) for value in centroid_a),
        centroid_b_ras_mm=tuple(float(value) for value in centroid_b),
        delta_ras_mm=tuple(float(value) for value in delta),
        distance_mm=float(np.linalg.norm(delta)),
        status="ok",
    )
