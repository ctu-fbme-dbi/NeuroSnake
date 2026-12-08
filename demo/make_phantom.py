#!/usr/bin/env python3
"""Generate the NeuroSnake demo phantom: a small, fully synthetic diffusion dataset.

The phantom lets anyone run the mask-driven NeuroSnake route on a laptop, without
HCP credentials, a GPU or hours of compute. It is a diagnostic benchmark, not an
anatomical model: it checks that the software behaves as designed. The data are
synthetic and carry no biological claim.

Each hemisphere has three seed subregions (S1, S2, S3) and an isotropic pocket:

    - Zone 1 (S1) runs anteriorly (+y) through target A and ends in target B.
      Traversal counts both targets; first-entry stops at A. Comparing the two
      readouts from the same tractogram is the point of this zone.
    - Zone 2 (S2) is wide-angle (64.8 deg) two-fibre tissue: 75% of its signal
      runs anteriorly (+y) to B and 25% runs laterally-posteriorly (-x/-y on the
      left, +x/-y on the right) to C. The 64.8 deg crossing exceeds single-shell
      CSD lobe width (>= 60 deg) while staying within FSL probtrackx2's default
      curvature threshold (--cthr=0.2, 78.5 deg). B wins the typed label while C
      keeps positive, smaller connectivity. This is the sub-dominant case.
    - Zone 3 (S3) runs laterally-posteriorly (-x/-y on the left, +x/-y on the
      right) to C alone, separated in z from S2's lateral bundle so C has a clean
      territory.
    - The pocket is isotropic and enclosed by a shell that joins the exclusion
      mask. No streamline should reach it, so its label stays unassigned (0).

Because the wiring is known, the expectations are declared in the manifest
before any run, and the verifier reads them from there.

Geometry (2 mm isotropic, 40 x 32 x 24): x runs left to right, y posterior to
anterior, z inferior to superior. The midline is x = 20; the left hemisphere is
x < 20 and the right is its exact mirror, x' = 39 - x.

Signal model: a sum of tensors per voxel, Rician noise at a fixed seed. Written
by `--seed`, default 20260804, so the dataset is byte-reproducible from this
script alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

GENERATOR = Path(__file__).resolve()
SHAPE = (40, 32, 24)
VOXEL_MM = 2.0
MIDLINE = SHAPE[0] // 2  # first right-hemisphere column; the left is x < MIDLINE
N_B0 = 4
N_DIRECTIONS = 60
BVAL = 1500.0
SH_LMAX = 8
S0 = 1000.0
S0_GM = 1350.0
S0_CSF = 2200.0
# Typical white-matter eigenvalues (mm^2/s).
LAMBDA_PARALLEL = 1.7e-3
LAMBDA_PERPENDICULAR = 0.2e-3
LAMBDA_ISOTROPIC = 0.7e-3
NOISE_SIGMA = 15.0
T1_CSF = 150.0
T1_GM = 600.0
T1_WM = 900.0
T1_NOISE_SIGMA = 5.0
TUBE_RADIUS = 1.5
MAIN_FRACTION = 0.75
SECONDARY_FRACTION = 0.25
# Extra voxels beyond S2 along each S2 tube that carry two fibres (0 keeps tubes
# outside S2 pure single-fibre so bedpostx/CSD do not split secondary branches).
ROOT_DEPTH = 0.0
# Posterior (-y) offset at lateral_end so S2 crosses at 64.80 deg (>= 60 deg CSD
# separation floor, < 78.46 deg FSL probtrackx2 --cthr=0.2 curvature limit).
LATERAL_POSTERIOR_OFFSET = 4.0
# Voxels inside the far face of a target where a tube ends.
END_INSET = 2
MIN_AXIS_ANGLE_DEG = 60.0
MIN_LATERAL_SEPARATION_VOXELS = 4.0
MIN_MIDLINE_CLEARANCE_VOXELS = 4
BVEC_CONVENTION = "FSL (x negated for positive-determinant affine)"
# Subject id used in the emitted input tree and the demo config.
DEMO_SUBJECT = "demo"

ZONE_NAMES = ("S1", "S2", "S3")
TARGET_NAMES = ("target_a", "target_b", "target_c")
TUBE_NAMES = ("zone1", "zone2_main", "zone2_secondary", "zone3")
LABELS = {"unassigned": 0, "target_a": 1, "target_b": 2, "target_c": 3}

# Every box is a half-open [lo, hi) voxel range along (x, y, z), left hemisphere
# unless stated otherwise. Monkeypatching these is how the self-checks are tested.
GEOMETRY = {
    "seed_x": (11, 15),
    "seed_y": (14, 18),
    "seed_z": {"S1": (6, 9), "S2": (10, 13), "S3": (14, 17)},
    "pocket": ((11, 14), (15, 17), (19, 20)),
    "pocket_shell_box": ((10, 15), (14, 18), (18, 21)),
    "midline": (MIDLINE - 1, MIDLINE + 1),
    "target_a": ((9, 17), (21, 24), (5, 10)),
    "target_b": ((9, 17), (27, 31), (4, 19)),
    "target_c": ((2, 6), (8, 18), (8, 19)),
    "ventricle": ((16, 19), (12, 21), (10, 15)),
    "brain": ((1, SHAPE[0] - 1), (1, SHAPE[1] - 1), (2, SHAPE[2] - 2)),
}


# Grid helpers


def _box(ranges) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=bool)
    (x0, x1), (y0, y1), (z0, z1) = ranges
    mask[x0:x1, y0:y1, z0:z1] = True
    return mask


def _mirror(array: np.ndarray) -> np.ndarray:
    """Exact mirror across the midline: index x maps to 39 - x."""
    return np.flip(array, axis=0).copy()


def _mirror_field(field: np.ndarray) -> np.ndarray:
    """Mirror a (3, x, y, z) direction field: flip x and negate its component."""
    mirrored = np.flip(field, axis=1).copy()
    mirrored[0] *= -1.0
    return mirrored


def _require_left(mask: np.ndarray, name: str) -> None:
    if mask[MIDLINE:].any():
        raise ValueError(f"{name} crosses the midline (x >= {MIDLINE})")


def _dilate26(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1)
    nx, ny, nz = SHAPE
    grown = np.zeros_like(mask)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            for dz in (0, 1, 2):
                grown |= padded[dx : dx + nx, dy : dy + ny, dz : dz + nz]
    return grown


def _flood26(seed: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """Voxels 26-connected to `seed` without entering `blocked`."""
    reached = seed & ~blocked
    while True:
        grown = _dilate26(reached) & ~blocked
        if np.array_equal(grown, reached):
            return reached
        reached = grown


def _centroid(mask: np.ndarray) -> np.ndarray:
    return np.array([axis.mean() for axis in np.nonzero(mask)], dtype=float)


def _tube(start: np.ndarray, end: np.ndarray) -> dict:
    """Straight cylinder from `start` to `end`: voxels with projection in [0, length]."""
    axis = end - start
    length = float(np.linalg.norm(axis))
    unit = axis / length
    coords = np.stack(
        np.meshgrid(*[np.arange(n, dtype=float) for n in SHAPE], indexing="ij")
    )
    offset = coords - start.reshape(3, 1, 1, 1)
    projection = np.tensordot(unit, offset, axes=(0, 0))
    perpendicular = offset - unit.reshape(3, 1, 1, 1) * projection
    distance = np.linalg.norm(perpendicular, axis=0)
    mask = (projection >= 0.0) & (projection <= length) & (distance <= TUBE_RADIUS)
    return {"mask": mask, "projection": projection, "unit": unit}


# Gradient table and real spherical harmonics


def golden_spiral_directions(count: int) -> np.ndarray:
    """Return `count` roughly uniform unit vectors on the hemisphere."""
    indices = np.arange(count, dtype=float) + 0.5
    z = 1.0 - indices / count
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = np.pi * (1.0 + 5.0**0.5)
    theta = golden_angle * indices
    vectors = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _associated_legendre(degree: int, order: int, x: np.ndarray) -> np.ndarray:
    """P_degree^order(x) with the Condon-Shortley phase, for 0 <= order <= degree."""
    pmm = np.ones_like(x)
    somx2 = np.sqrt(np.clip(1.0 - x * x, 0.0, None))
    fact = 1.0
    for _ in range(order):
        pmm = -fact * somx2 * pmm
        fact += 2.0
    if degree == order:
        return pmm
    pmmp1 = x * (2 * order + 1) * pmm
    if degree == order + 1:
        return pmmp1
    for ll in range(order + 2, degree + 1):
        pll = ((2 * ll - 1) * x * pmmp1 - (ll + order - 1) * pmm) / (ll - order)
        pmm, pmmp1 = pmmp1, pll
    return pmmp1


def real_sh_basis(vectors: np.ndarray, lmax: int) -> np.ndarray:
    """Real, even-order spherical harmonics up to `lmax` at unit vectors (rows)."""
    cos_theta = np.clip(vectors[:, 2], -1.0, 1.0)
    phi = np.arctan2(vectors[:, 1], vectors[:, 0])
    columns = []
    for degree in range(0, lmax + 1, 2):
        for order in range(-degree, degree + 1):
            m = abs(order)
            norm = math.sqrt(
                (2 * degree + 1)
                / (4 * math.pi)
                * math.factorial(degree - m)
                / math.factorial(degree + m)
            )
            legendre = _associated_legendre(degree, m, cos_theta)
            if order == 0:
                columns.append(norm * legendre)
            elif order > 0:
                columns.append(math.sqrt(2) * norm * legendre * np.cos(m * phi))
            else:
                columns.append(math.sqrt(2) * norm * legendre * np.sin(m * phi))
    return np.column_stack(columns)


def real_sh_count(lmax: int) -> int:
    return sum(2 * degree + 1 for degree in range(0, lmax + 1, 2))


def build_gradient() -> tuple[np.ndarray, np.ndarray, dict]:
    """Single-shell scheme: N_B0 b0 volumes, then N_DIRECTIONS at BVAL."""
    directions = golden_spiral_directions(N_DIRECTIONS)
    bvecs = np.zeros((3, N_B0 + N_DIRECTIONS))
    bvals = np.zeros(N_B0 + N_DIRECTIONS)
    bvecs[:, N_B0:] = directions.T
    bvals[N_B0:] = BVAL

    rank = int(np.linalg.matrix_rank(real_sh_basis(directions, SH_LMAX)))
    coefficients = real_sh_count(SH_LMAX)
    if rank != coefficients:
        raise ValueError(
            f"gradient design matrix has rank {rank} < {coefficients} "
            f"needed for even SH up to lmax {SH_LMAX}"
        )
    gradient = {
        "b_values": sorted({float(value) for value in bvals}),
        "n_directions": N_DIRECTIONS,
        "n_b0": N_B0,
        "sh_lmax": SH_LMAX,
        "sh_coefficients": coefficients,
        "sh_rank": rank,
        "full_rank": rank == coefficients,
        "bvec_convention": BVEC_CONVENTION,
    }
    return bvecs, bvals, gradient


def _fsl_bvecs(bvecs: np.ndarray) -> np.ndarray:
    """Bvecs as written to disk: x negated.

    The affine has a positive determinant, which FSL and MRtrix read as
    radiological, so they interpret bvec x flipped relative to voxel axes. The
    signal is synthesised in voxel axes; writing x negated makes the files agree
    with that interpretation, so the fibre axes the pipeline recovers line up
    with the tube geometry.
    """
    return bvecs * np.array([[-1.0], [1.0], [1.0]])


# Geometry


def _build_left_hemisphere() -> dict:
    """Every left-hemisphere structure, as arrays that are empty for x >= MIDLINE."""
    g = GEOMETRY
    zones = {
        name: _box((g["seed_x"], g["seed_y"], g["seed_z"][name])) for name in ZONE_NAMES
    }
    pocket = _box(g["pocket"])
    shell = _box(g["pocket_shell_box"]) & ~pocket
    targets = {name: _box(g[name]) for name in TARGET_NAMES}
    ventricle = _box(g["ventricle"])

    for name, mask in {**zones, "pocket": pocket, "shell": shell, **targets,
                       "ventricle": ventricle}.items():
        _require_left(mask, name)

    centre = {name: _centroid(zones[name]) for name in ZONE_NAMES}
    anterior_end = g["target_b"][1][1] - 1 - END_INSET
    lateral_end = g["target_c"][0][0] + END_INSET
    s1, s2, s3 = centre["S1"], centre["S2"], centre["S3"]
    plan = {
        "zone1": (s1, np.array([s1[0], anterior_end, s1[2]])),
        "zone2_main": (s2, np.array([s2[0], anterior_end, s2[2]])),
        "zone2_secondary": (
            s2,
            np.array([lateral_end, s2[1] - LATERAL_POSTERIOR_OFFSET, s2[2]]),
        ),
        "zone3": (
            s3,
            np.array([lateral_end, s3[1] - LATERAL_POSTERIOR_OFFSET, s3[2]]),
        ),
    }
    tubes = {name: _tube(start, end) for name, (start, end) in plan.items()}
    for name, tube in tubes.items():
        _require_left(tube["mask"], f"tube {name}")

    # Voxels that carry both S2 fibres: all of S2 and any overlap of the two S2
    # tubes at S2's origin, plus optional ROOT_DEPTH along each S2 tube.
    root = zones["S2"] | (tubes["zone2_main"]["mask"] & tubes["zone2_secondary"]["mask"])
    for name in ("zone2_main", "zone2_secondary"):
        root |= tubes[name]["mask"] & (tubes[name]["projection"] < ROOT_DEPTH)
    _require_left(root, "S2 two-fibre root")

    frac1 = np.zeros(SHAPE)
    frac2 = np.zeros(SHAPE)
    dir1 = np.zeros((3, *SHAPE))
    dir2 = np.zeros((3, *SHAPE))
    for name in TUBE_NAMES:
        region = tubes[name]["mask"] & ~root
        frac1[region] = 1.0
        dir1[:, region] = tubes[name]["unit"].reshape(3, 1)
    main = tubes["zone2_main"]["unit"]
    secondary = tubes["zone2_secondary"]["unit"]
    frac1[root] = MAIN_FRACTION
    dir1[:, root] = main.reshape(3, 1)
    frac2[root] = SECONDARY_FRACTION
    dir2[:, root] = secondary.reshape(3, 1)
    # Every S1 and S3 seed voxel is single-fibre along its zone's axis, whether or
    # not the tube mask reaches it, so no seed voxel is isotropic.
    for zone, tube_name in (("S1", "zone1"), ("S3", "zone3")):
        frac1[zones[zone]] = 1.0
        dir1[:, zones[zone]] = tubes[tube_name]["unit"].reshape(3, 1)

    left = {
        "seed": zones["S1"] | zones["S2"] | zones["S3"] | pocket,
        "S1": zones["S1"],
        "S2": zones["S2"],
        "S3": zones["S3"],
        "pocket": pocket,
        "shell": shell,
        "target_a": targets["target_a"],
        "target_b": targets["target_b"],
        "target_c": targets["target_c"],
        "ventricle": ventricle,
        "root": root,
        "frac1": frac1,
        "dir1": dir1,
        "frac2": frac2,
        "dir2": dir2,
        "unit_zone1": tubes["zone1"]["unit"],
        "unit_zone2_main": main,
        "unit_zone2_secondary": secondary,
        "unit_zone3": tubes["zone3"]["unit"],
    }
    for name in TUBE_NAMES:
        left[f"tube_{name}"] = tubes[name]["mask"]
    return left


def _mirror_hemisphere(left: dict) -> dict:
    right = {}
    for key, value in left.items():
        if key.startswith("dir"):
            right[key] = _mirror_field(value)
        elif key.startswith("unit"):
            right[key] = value * np.array([-1.0, 1.0, 1.0])
        else:
            right[key] = _mirror(value)
    return right


def _combine(left_value: np.ndarray, right_value: np.ndarray) -> np.ndarray:
    if left_value.dtype == bool:
        return left_value | right_value
    return left_value + right_value


def _check_mirror(left: dict, right: dict) -> None:
    """Right must equal the x-reversed left, computed by slicing rather than flip.

    `full` is `left | right`, so checking `full` against its own mirror could not
    fail. Comparing `right` with an independently sliced reference can.
    """
    for key, value in left.items():
        if key.startswith("dir"):
            expected = value[:, ::-1].copy()
            expected[0] *= -1.0
        elif key.startswith("unit"):
            expected = value * np.array([-1.0, 1.0, 1.0])
        else:
            expected = value[::-1].copy()
        if not np.array_equal(right[key], expected):
            raise ValueError(f"mirror is not exact for {key}")


def _axis_angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    cosine = float(np.clip(np.dot(first, second), -1.0, 1.0))
    angle = math.degrees(math.acos(cosine))
    return min(angle, 180.0 - angle)


def build_phantom() -> dict:
    """Build both hemispheres and run every geometry self-check. Raises ValueError."""
    left = _build_left_hemisphere()
    right = _mirror_hemisphere(left)
    full = {key: _combine(left[key], right[key]) for key in left if not key.startswith("unit")}

    # Mirror: every structure is symmetric about x = 19.5 (index x <-> 39 - x).
    _check_mirror(left, right)

    # The S2 pair must be genuinely different directions, or the sub-dominant
    # case degenerates into one fibre.
    axis_angle = _axis_angle_deg(left["unit_zone2_main"], left["unit_zone2_secondary"])
    if axis_angle < MIN_AXIS_ANGLE_DEG:
        raise ValueError(
            f"zone 2 main and secondary axes are {axis_angle:.1f} deg apart; "
            f"need at least {MIN_AXIS_ANGLE_DEG:.0f} deg"
        )

    lateral_separation = abs(_centroid(left["S3"])[2] - _centroid(left["S2"])[2])
    if lateral_separation < MIN_LATERAL_SEPARATION_VOXELS:
        raise ValueError(
            f"lateral bundle centreline separation is {lateral_separation:g} voxels; "
            f"need at least {MIN_LATERAL_SEPARATION_VOXELS:g}"
        )

    # Tubes may meet only inside the S2 two-fibre root, and only as the S2 pair.
    tube_masks = {}
    for hemisphere, side in (("left", left), ("right", right)):
        for name in TUBE_NAMES:
            tube_masks[f"{hemisphere}:{name}"] = side[f"tube_{name}"]
    keys = sorted(tube_masks)
    for first_index, first in enumerate(keys):
        for second in keys[first_index + 1 :]:
            shared = tube_masks[first] & tube_masks[second]
            same_s2_pair = (
                first.split(":")[0] == second.split(":")[0]
                and {first.split(":")[1], second.split(":")[1]}
                == {"zone2_main", "zone2_secondary"}
            )
            allowed = full["root"] if same_s2_pair else np.zeros(SHAPE, dtype=bool)
            stray = shared & ~allowed
            if stray.any():
                raise ValueError(
                    f"tubes {first} and {second} intersect at {int(stray.sum())} "
                    "voxels outside the zone 2 two-fibre root"
                )
    for hemisphere, side in (("left", left), ("right", right)):
        for name in ("zone1", "zone3"):
            if (side[f"tube_{name}"] & full["root"]).any():
                raise ValueError(f"{hemisphere} zone {name} tube enters the S2 root")

    # Targets are exclusive of each other, of the seeds and of the exclusion mask.
    midline = _box((GEOMETRY["midline"], GEOMETRY["brain"][1], GEOMETRY["brain"][2]))
    exclusion = midline | full["shell"]
    seed = full["seed"]
    # Reverse medial arms (+x on left, -x on right) must leave the seed into
    # low-FOD isotropic tissue rather than immediately hitting the midline exclusion.
    clearance_start = int(np.nonzero(left["seed"])[0].max()) + 1
    clearance_stop = GEOMETRY["midline"][0]
    right_clearance_start = GEOMETRY["midline"][1]
    right_clearance_stop = int(np.nonzero(right["seed"])[0].min())
    clearance = min(
        clearance_stop - clearance_start,
        right_clearance_stop - right_clearance_start,
    )
    if clearance < MIN_MIDLINE_CLEARANCE_VOXELS:
        raise ValueError(
            f"midline clearance is {clearance} voxels; "
            f"need at least {MIN_MIDLINE_CLEARANCE_VOXELS}"
        )
    for c_lo, c_hi in (
        (clearance_start, clearance_stop),
        (right_clearance_start, right_clearance_stop),
    ):
        if (
            full["frac1"][c_lo:c_hi].any()
            or full["frac2"][c_lo:c_hi].any()
            or exclusion[c_lo:c_hi].any()
        ):
            raise ValueError(
                "midline clearance must be pure isotropic tissue without exclusions"
            )
    targets = {name: full[name] for name in TARGET_NAMES}
    for first_index, first in enumerate(TARGET_NAMES):
        for second in TARGET_NAMES[first_index + 1 :]:
            shared = int((targets[first] & targets[second]).sum())
            if shared:
                raise ValueError(f"targets overlap: {first} and {second} share {shared} voxels")
    for name in TARGET_NAMES:
        if (targets[name] & seed).any():
            raise ValueError(f"{name} overlaps the seed mask")
        if (targets[name] & exclusion).any():
            raise ValueError(f"{name} overlaps the exclusion mask")
    if (seed & exclusion).any():
        raise ValueError("seed mask overlaps the exclusion mask")

    # Each target must be reached by the tubes its zone design requires, and no others.
    full_tube = {name: _combine(left[f"tube_{name}"], right[f"tube_{name}"]) for name in TUBE_NAMES}
    if not (targets["target_a"] & full_tube["zone1"]).any():
        raise ValueError("target_a does not intersect the zone 1 tube")
    if (targets["target_a"] & full_tube["zone2_main"]).any():
        raise ValueError("target_a intersects the zone 2 main tube (A must lie on S1's path only)")
    for forbidden in ("zone2_secondary", "zone3"):
        if (targets["target_a"] & full_tube[forbidden]).any():
            raise ValueError(
                f"target_a intersects lateral tube {forbidden} "
                "(A must lie on S1's path only)"
            )
    if not (targets["target_b"] & full_tube["zone1"]).any():
        raise ValueError("target_b does not intersect the zone 1 tube")
    if not (targets["target_b"] & full_tube["zone2_main"]).any():
        raise ValueError("target_b does not intersect the zone 2 main tube")
    for forbidden in ("zone2_secondary", "zone3"):
        if (targets["target_b"] & full_tube[forbidden]).any():
            raise ValueError(f"target_b intersects lateral tube {forbidden}")
    if not (targets["target_c"] & full_tube["zone2_secondary"]).any():
        raise ValueError("target_c does not intersect the zone 2 secondary tube")
    if not (targets["target_c"] & full_tube["zone3"]).any():
        raise ValueError("target_c does not intersect the zone 3 tube")
    for forbidden in ("zone1", "zone2_main"):
        if (targets["target_c"] & full_tube[forbidden]).any():
            raise ValueError(f"target_c intersects anterior tube {forbidden}")

    # The pocket is enclosed by its shell (26-connectivity) and touched by no tube.
    pocket = full["pocket"]
    shell = full["shell"]
    if (_flood26(pocket, blocked=shell) & ~pocket).any():
        raise ValueError("pocket is not enclosed by its shell (26-connectivity leaks)")
    pocket_zone = _dilate26(pocket | shell)
    for name in TUBE_NAMES:
        if (full_tube[name] & pocket_zone).any():
            raise ValueError(f"tube {name} touches the pocket or its shell")

    brain = _box(GEOMETRY["brain"])
    covered = {**targets, "seed": seed, "shell": shell, "exclusion": exclusion,
               "root": full["root"], **{f"tube {name}": full_tube[name] for name in TUBE_NAMES}}
    for name, mask in covered.items():
        if (mask & ~brain).any():
            raise ValueError(f"brain mask does not cover {name}")

    ventricle = full["ventricle"]
    for name, mask in {**targets, "seed": seed, "exclusion": exclusion,
                       "root": full["root"], **{f"tube {n}": full_tube[n] for n in TUBE_NAMES}}.items():
        if (ventricle & mask).any():
            raise ValueError(f"ventricle overlaps {name}")

    return {
        "left": left,
        "right": right,
        "full": full,
        "full_tube": full_tube,
        "brain": brain,
        "exclusion": exclusion,
        "axis_angle_deg": axis_angle,
        "lateral_centreline_separation_voxels": lateral_separation,
        "midline_clearance_voxels": clearance,
        "compartments": (full["frac1"], full["dir1"], full["frac2"], full["dir2"]),
        "fibre_mask": (full["frac1"] + full["frac2"]) > 0,
    }


# Signal


def _s0_map(
    fibre_mask: np.ndarray,
    ventricle: np.ndarray,
    brain: np.ndarray,
) -> np.ndarray:
    """Build a T2-weighted b0 baseline map (1000 WM, 1350 GM, 2200 CSF, 0 outside).

    Giving b=0 realistic T2 tissue contrast (CSF > GM > WM) across the exact
    same 3-class anatomy as `synthesize_t1` keeps every WM voxel at `S0 = 1000`
    while providing the positive GM-over-WM boundary step that FSL `epi_reg`
    (boundary-based registration) and ANTs MI rigid registration require.
    """
    brain_mask = brain.astype(bool)
    csf_mask = ventricle.astype(bool) & brain_mask
    wm_mask = _structural_wm_mask(fibre_mask, ventricle, brain_mask)
    gm_mask = brain_mask & ~csf_mask & ~wm_mask

    s0 = np.zeros(SHAPE, dtype=np.float64)
    s0[wm_mask] = S0
    s0[gm_mask] = S0_GM
    s0[csf_mask] = S0_CSF
    return s0


def synthesize_dwi(compartments, brain, bvecs, bvals, rng, s0_map=None) -> np.ndarray:
    """Sum-of-tensors signal per voxel, with Rician noise and a brain mask."""
    frac1, dir1, frac2, dir2 = compartments
    background = 1.0 - frac1 - frac2
    baseline = S0 if s0_map is None else s0_map
    data = np.zeros((*SHAPE, bvals.size), dtype=np.float32)

    for index in range(bvals.size):
        gradient = bvecs[:, index]
        b = bvals[index]
        signal = background * np.exp(-b * LAMBDA_ISOTROPIC)
        for frac, direction in ((frac1, dir1), (frac2, dir2)):
            cosine = np.tensordot(gradient, direction, axes=(0, 0))
            adc = LAMBDA_PERPENDICULAR + (LAMBDA_PARALLEL - LAMBDA_PERPENDICULAR) * cosine**2
            signal = signal + frac * np.exp(-b * adc)
        signal = baseline * signal

        # Rician noise: magnitude of a complex Gaussian.
        real = signal + rng.normal(0.0, NOISE_SIGMA, SHAPE)
        imaginary = rng.normal(0.0, NOISE_SIGMA, SHAPE)
        data[..., index] = np.sqrt(real**2 + imaginary**2) * brain
    return data


def _structural_wm_mask(
    fibre_mask: np.ndarray,
    ventricle: np.ndarray,
    brain: np.ndarray,
) -> np.ndarray:
    """Build a 3-axis-symmetric cerebral WM core (~44% of brain) enclosing all tracts.

    When T1 WM is restricted to the 3.7% fibre skeleton (`y >= 10`),
    N4BiasFieldCorrection treats the anterior-lateral WM cluster around `y = 14`
    as a localized RF coil hotspot against the 95% GM background (`bias ~ 1.50`),
    erasing the `y = 14` WM edge in `T1_debiased` and inducing a ~2 mm anterior
    SyN shift on the posterior seed face. Surrounding a symmetric subcortical WM
    core (`x in [4, 18)` / `[22, 36)`, `y in [3, 29)`, `z in [5, 19)`) with a
    cortical and interhemispheric GM ribbon (~55%) and ventricular CSF (~1.2%)
    balances the WM/GM histogram modes for N4, Atropos, FAST, and SynthMorph and
    keeps every seed (`S1`, `S2`, `S3`) deep inside uniform WM, 11 voxels away
    from anterior/posterior WM-GM interfaces.
    """
    brain_mask = brain.astype(bool)
    csf_mask = ventricle.astype(bool) & brain_mask
    core = np.zeros(SHAPE, dtype=bool)
    core[4 : MIDLINE - 2, 3 : SHAPE[1] - 3, 5 : SHAPE[2] - 5] = True
    core[MIDLINE + 2 : SHAPE[0] - 4, 3 : SHAPE[1] - 3, 5 : SHAPE[2] - 5] = True
    return (core | fibre_mask.astype(bool)) & brain_mask & ~csf_mask


def synthesize_t1(
    fibre_mask: np.ndarray,
    ventricle: np.ndarray,
    brain: np.ndarray,
    rng: np.random.Generator,
    noise_sigma: float = T1_NOISE_SIGMA,
) -> np.ndarray:
    """Build a crisp, 3-axis-symmetric 3-class T1 (~150 CSF, ~600 GM, ~900 WM, 0 outside).

    Combines balanced cerebral WM/GM proportions with spatially flat within-class
    intensities so N4BiasFieldCorrection, ANTs (Atropos + SyN), FSL
    (FAST/epi_reg/FLIRT/FNIRT), and FreeSurfer SynthMorph see well-conditioned
    tissue modes and symmetric boundaries that register near identity.
    """
    brain_mask = brain.astype(bool)
    csf_mask = ventricle.astype(bool) & brain_mask
    wm_mask = _structural_wm_mask(fibre_mask, ventricle, brain_mask)
    gm_mask = brain_mask & ~csf_mask & ~wm_mask

    base = np.zeros(SHAPE, dtype=np.float64)
    base[gm_mask] = T1_GM
    base[wm_mask] = T1_WM
    base[csf_mask] = T1_CSF

    if noise_sigma > 0.0:
        base = base + rng.normal(0.0, noise_sigma, SHAPE)
    return np.where(brain_mask, np.clip(base, 1.0, None), 0.0).astype(np.float32)


# Outputs


def _affine() -> np.ndarray:
    affine = np.eye(4) * VOXEL_MM
    affine[3, 3] = 1.0
    # Centre the field of view on the origin so the midline sits at x = 0.
    affine[:3, 3] = -0.5 * VOXEL_MM * np.array(SHAPE)
    return affine


def _indices(mask: np.ndarray) -> list[list[int]]:
    return [[int(i), int(j), int(k)] for i, j, k in np.argwhere(mask)]


def _as_box_list(ranges) -> list[list[int]]:
    return [[int(lo), int(hi)] for lo, hi in ranges]


def _mirror_box(ranges) -> list[list[int]]:
    (x0, x1), (y0, y1), (z0, z1) = ranges
    return [
        [int(SHAPE[0] - x1), int(SHAPE[0] - x0)],
        [int(y0), int(y1)],
        [int(z0), int(z1)],
    ]


def _geometry_manifest(phantom: dict) -> dict:
    g = GEOMETRY
    left_boxes = {
        **{
            zone_name: _as_box_list((g["seed_x"], g["seed_y"], g["seed_z"][zone_name]))
            for zone_name in ZONE_NAMES
        },
        "pocket": _as_box_list(g["pocket"]),
        "pocket_shell_box": _as_box_list(g["pocket_shell_box"]),
        **{target_name: _as_box_list(g[target_name]) for target_name in TARGET_NAMES},
        "ventricle": _as_box_list(g["ventricle"]),
    }
    right_boxes = {name: _mirror_box(box) for name, box in left_boxes.items()}
    return {
        "axis_angle_deg": round(phantom["axis_angle_deg"], 2),
        "min_axis_angle_deg": MIN_AXIS_ANGLE_DEG,
        "lateral_centreline_separation_voxels": phantom["lateral_centreline_separation_voxels"],
        "midline_clearance_voxels": phantom["midline_clearance_voxels"],
        "ventricle_voxels": {
            hemisphere: int(phantom[hemisphere]["ventricle"].sum())
            for hemisphere in ("left", "right")
        },
        "exclusion_voxels": int(phantom["exclusion"].sum()),
        "boxes": {
            "left": left_boxes,
            "right": right_boxes,
            "midline": _as_box_list((g["midline"], g["brain"][1], g["brain"][2])),
            "brain": _as_box_list(g["brain"]),
        },
    }


def _expected(axis_angle_deg: float) -> dict:
    """Design expectations, declared before any run."""
    return {
        "declaration": (
            "These are design expectations declared before any run. The verifier "
            "reads them from this manifest and must not tune them to a result."
        ),
        "labels": dict(LABELS),
        "zone2": {
            "axis_angle_deg": round(axis_angle_deg, 2),
            "fractions": {"main": MAIN_FRACTION, "secondary": SECONDARY_FRACTION},
        },
        "sub_dominant": {"S2": {"dominant": "target_b", "sub_dominant": "target_c"}},
        "fsl_visit_count": {
            "S1": {"winner": "target_a", "positive": ["target_b"],
                   "not_above_winner": ["target_b"]},
            "S2": {"winner": "target_b", "positive": ["target_c"]},
            "S3": {"winner": "target_c"},
            "pocket": {"winner": "unassigned"},
        },
        "mrtrix_first_entry": {
            "S1": {"winner": "target_a"},
            "S2": {"winner": "target_b", "positive": ["target_c"]},
            "S3": {"winner": "target_c"},
            "pocket": {"winner": "unassigned"},
        },
        "mrtrix_traversal": {
            "S1": {"positive": ["target_a", "target_b"],
                   "min_ratio": {"target_b_over_target_a": 0.5}},
            "S2": {"winner": "target_b", "positive": ["target_c"]},
            "S3": {"winner": "target_c"},
            "pocket": {"winner": "unassigned"},
        },
        "contrast": {
            "zone1_b_traversal_over_first_entry_min": 5.0,
            "zone1_b_over_a_first_entry_max": 0.1,
        },
    }


def five_tt_volumes(fibre: np.ndarray, ventricle: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Return a crisp 5TT array (cGM, sGM, WM, CSF, pathological) for the phantom.

    Every brain voxel holds exactly one tissue with fraction 1; voxels outside
    the brain are all zero, as `5ttcheck` requires.
    """
    brain = brain.astype(bool)
    csf = ventricle.astype(bool) & brain
    wm = fibre.astype(bool) & brain & ~csf
    cgm = brain & ~csf & ~wm
    volumes = np.zeros(brain.shape + (5,), dtype=np.float32)
    volumes[..., 0] = cgm
    volumes[..., 2] = wm
    volumes[..., 3] = csf
    return volumes


def write_five_tt(path: Path, fibre, ventricle, brain, affine) -> None:
    nib.save(nib.Nifti1Image(five_tt_volumes(fibre, ventricle, brain), affine), path)


def generator_sha256() -> str:
    """Digest of this script. The manifest records it so a changed generator is detected."""
    return hashlib.sha256(GENERATOR.read_bytes()).hexdigest()


def is_current(destination: Path) -> bool:
    """True when the manifest exists and was written by the current generator."""
    manifest_path = destination / "phantom_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return manifest.get("generator_sha256") == generator_sha256()


def write_outputs(destination: Path, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    affine = _affine()
    destination.mkdir(parents=True, exist_ok=True)
    masks_dir = destination / "masks"
    masks_dir.mkdir(exist_ok=True)

    phantom = build_phantom()
    bvecs, bvals, gradient = build_gradient()
    brain = phantom["brain"].astype(float)
    s0_map = _s0_map(phantom["fibre_mask"], phantom["full"]["ventricle"], phantom["brain"])
    data = synthesize_dwi(phantom["compartments"], brain, bvecs, bvals, rng, s0_map=s0_map)

    nib.save(nib.Nifti1Image(data, affine), destination / "dwi.nii.gz")
    written_bvecs = _fsl_bvecs(bvecs)
    np.savetxt(destination / "dwi.bvec", written_bvecs, fmt="%.6f")
    np.savetxt(destination / "dwi.bval", bvals.reshape(1, -1), fmt="%.1f")

    # Full reversed phase-encode series, not a b0 pair. The pipeline invokes
    # dwifslpreproc with -rpe_all, which requires a matching reversed volume
    # for EVERY DWI volume. Reusing the same signal is fine here because the
    # phantom has no real susceptibility distortion to correct: this exercises
    # the code path, not the physics.
    reverse = data.copy()
    nib.save(nib.Nifti1Image(reverse, affine), destination / "dwi_reverse_b0.nii.gz")
    nib.save(nib.Nifti1Image(brain.astype(np.uint8), affine),
             destination / "nodif_brain_mask.nii.gz")

    # Crisp, spatially flat 3-class T1 contrast: bright WM fibre bundles (~900),
    # GM (~600), and dark CSF ventricles (~150), strictly zero outside the brain
    # mask so N4 debiasing leaves the T1 matched to the template across ANTs,
    # FSL (FAST/epi_reg/FLIRT/FNIRT), and FreeSurfer SynthMorph.
    brain_mask = phantom["brain"]
    ventricle = phantom["full"]["ventricle"]
    t1 = synthesize_t1(phantom["fibre_mask"], ventricle, brain_mask, rng)
    nib.save(nib.Nifti1Image(t1, affine), destination / "T1.nii.gz")

    # A five-tissue-type image on the T1 grid, from the same tissue layout as the
    # T1 contrast: fibre tissue is white matter, the ventricles are CSF and the
    # rest of the brain is cortical grey matter. FSL FIRST cannot segment this
    # synthetic T1, so the full demo mode reads this image (`five_tt.source:
    # provided`) instead of running `5ttgen fsl`. The P3 tracking route does not
    # use ACT, so the image feeds only the 5TT/GMWMI chain and its QC.
    write_five_tt(destination / "5TT.nii.gz", phantom["fibre_mask"], ventricle, brain, affine)

    # Lay the masks out as `masks:` in a NeuroSnake config expects: per-hemisphere
    # seeds, per-hemisphere target directories and an exclusion directory.
    hemispheres = {
        "left": phantom["left"],
        "right": phantom["right"],
    }
    (masks_dir / "seeds").mkdir(exist_ok=True)
    (masks_dir / "avoid").mkdir(exist_ok=True)

    def _save(mask: np.ndarray, path: Path) -> None:
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), path)

    for hemisphere, side in hemispheres.items():
        (masks_dir / "targets" / hemisphere).mkdir(parents=True, exist_ok=True)
        _save(side["seed"], masks_dir / "seeds" / f"seed_{hemisphere}.nii.gz")
        # Each target gets its OWN directory: NeuroSnake competes targets across
        # compartments, and one directory per target keeps them separate.
        for target_name in TARGET_NAMES:
            target_dir = masks_dir / "targets" / hemisphere / target_name
            target_dir.mkdir(parents=True, exist_ok=True)
            _save(side[target_name], target_dir / f"{target_name}.nii.gz")
    _save(phantom["exclusion"], masks_dir / "avoid" / "exclusion_midline.nii.gz")

    # Emit the `input_layout: custom` tree the pipeline reads, so the demo runs
    # the real preprocessing path (topup/eddy). AP carries the full series; PA is
    # the reverse phase-encode series that topup needs.
    base = destination / "input" / DEMO_SUBJECT / "base"
    base.mkdir(parents=True, exist_ok=True)

    nib.save(nib.Nifti1Image(data, affine), base / "AP.nii.gz")
    np.savetxt(base / "AP.bvec", written_bvecs, fmt="%.6f")
    np.savetxt(base / "AP.bval", bvals.reshape(1, -1), fmt="%.1f")

    nib.save(nib.Nifti1Image(reverse, affine), base / "PA.nii.gz")
    np.savetxt(base / "PA.bvec", written_bvecs, fmt="%.6f")
    np.savetxt(base / "PA.bval", bvals.reshape(1, -1), fmt="%.1f")

    nib.save(nib.Nifti1Image(t1.astype(np.float32), affine), base / "T1.nii.gz")

    # The custom input layout reads a JSON sidecar next to each image. The
    # values are nominal because the phantom has no real distortion.
    sidecars = {
        "AP.json": {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05},
        "PA.json": {"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05},
        "T1.json": {"Modality": "MR", "MRAcquisitionType": "3D"},
    }
    for name, payload in sidecars.items():
        payload = {**payload, "Synthetic": True, "GeneratedBy": "demo/make_phantom.py"}
        (base / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # NeuroSnake is mask-driven from a standard space. The demo ships a
    # standard-space template that is the phantom's own T1 on the same grid, so
    # registration runs while every transform stays close to identity across
    # ANTs, FSL (FLIRT/FNIRT), and FreeSurfer SynthMorph.
    template_dir = destination / "template"
    template_dir.mkdir(exist_ok=True)
    brain_u8 = brain_mask.astype(np.uint8)
    brain_f32 = brain_mask.astype(np.float32)
    brain_dil_u8 = _dilate26(brain_mask).astype(np.uint8)
    t1_brain_f32 = (t1 * brain_f32).astype(np.float32)

    template_volumes: dict[str, np.ndarray] = {
        "template_T1.nii.gz": t1,
        "template_brain_mask.nii.gz": brain_u8,
        # antsBrainExtraction expects the OASIS naming convention; the
        # registration mask is deliberately the whole field of view.
        "T_template0.nii.gz": t1,
        "T_template0_BrainCerebellumProbabilityMask.nii.gz": brain_f32,
        "T_template0_BrainCerebellumRegistrationMask.nii.gz": np.ones(SHAPE, dtype=np.uint8),
        "T_template0_BrainCerebellumMask.nii.gz": brain_u8,
        "T_template0_BrainCerebellum.nii.gz": t1_brain_f32,
        # ANTs, FSL (FLIRT/FNIRT), and SynthMorph look for FSL MNI152 names,
        # including brain-extracted and dilated-mask variants.
        "MNI152_T1_1mm.nii.gz": t1,
        "MNI152_T1_2mm.nii.gz": t1,
        "MNI152_T1_1mm_brain.nii.gz": t1_brain_f32,
        "MNI152_T1_2mm_brain.nii.gz": t1_brain_f32,
        "MNI152_T1_1mm_brain_mask.nii.gz": brain_u8,
        "MNI152_T1_2mm_brain_mask.nii.gz": brain_u8,
        "MNI152_T1_1mm_brain_mask_dil.nii.gz": brain_dil_u8,
        "MNI152_T1_2mm_brain_mask_dil.nii.gz": brain_dil_u8,
    }
    for filename, array in template_volumes.items():
        nib.save(nib.Nifti1Image(array, affine), template_dir / filename)
    template_inventory = sorted(f"template/{filename}" for filename in template_volumes)

    manifest = {
        "generator": "demo/make_phantom.py",
        "generator_sha256": generator_sha256(),
        "seed": seed,
        "shape": list(SHAPE),
        "voxel_size_mm": VOXEL_MM,
        "synthetic": True,
        "not_anatomical": (
            "Fully synthetic geometry. Valid for software verification only; "
            "it carries no anatomical or biological meaning."
        ),
        "subject": DEMO_SUBJECT,
        "fibre_voxels": int(phantom["fibre_mask"].sum()),
        "gradient": gradient,
        "geometry": _geometry_manifest(phantom),
        "zones": {
            hemisphere: {
                "S1": _indices(side["S1"]),
                "S2": _indices(side["S2"]),
                "S3": _indices(side["S3"]),
                "pocket": _indices(side["pocket"]),
            }
            for hemisphere, side in hemispheres.items()
        },
        "targets": {
            hemisphere: {name: int(side[name].sum()) for name in TARGET_NAMES}
            for hemisphere, side in hemispheres.items()
        },
        "expected": _expected(phantom["axis_angle_deg"]),
        "input_layout": f"input/{DEMO_SUBJECT}/base/{{AP,PA,T1}}",
        "standard_space_template": "template/template_T1.nii.gz",
        "templates": template_inventory,
        "five_tt": "5TT.nii.gz",
        "mask_layout": {
            "seeds": "masks/seeds/seed_<hemisphere>.nii.gz",
            "targets": "masks/targets/<hemisphere>/<target>/<target>.nii.gz",
            "exclusion": "masks/avoid/exclusion_midline.nii.gz",
        },
    }
    (destination / "phantom_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "phantom",
        help="destination directory (default: demo/phantom)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260804,
        help="RNG seed; fixed so the dataset is reproducible",
    )
    parser.add_argument(
        "--if-stale",
        action="store_true",
        help="regenerate only when the manifest is missing or was written by a different generator",
    )
    args = parser.parse_args()

    if args.if_stale and is_current(args.output):
        print(f"phantom is current in {args.output}; reusing it")
        return 0
    manifest = write_outputs(args.output, args.seed)
    print(f"phantom written to {args.output}")
    print(f"  shape={manifest['shape']} b-values={manifest['gradient']['b_values']}")
    print(f"  directions={manifest['gradient']['n_directions']} b0={manifest['gradient']['n_b0']}")
    print(f"  fibre voxels={manifest['fibre_voxels']}")
    for hemisphere, counts in manifest["targets"].items():
        for name, count in counts.items():
            print(f"  {hemisphere} {name}: {count} voxels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
