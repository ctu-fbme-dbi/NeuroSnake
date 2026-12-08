"""Seed ledger vs seed mask: the float32 seed round-off on an oblique grid, in a minute.

The fixture emulates ``tckgen -seed_random_per_voxel``: a float32 voxel position
inside an active voxel, transformed to scanner space in float32 with the DWI
affine of an oblique grid.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from p3prod.constants import (  # noqa: E402
    DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM,
    TRAVERSAL_SEED_MASK_BOUNDARY_TOLERANCE_MM,
)
from neurosnake.seed_geometry import (  # noqa: E402
    SeedGeometryError,
    audit_seed_ledger,
    require_seed_ledger_in_mask,
)

OBLIQUE = np.array(
    [[-1.2499096, 0.014658361, -0.0033340848, 90.0],
     [0.014971218, 1.1887329, -0.38625128, -40.0],
     [0.0013587795, 0.38626328, 1.1888225, -80.0],
     [0, 0, 0, 1]]
).astype(np.float32).astype(np.float64)
AXIS_ALIGNED = np.diag([1.25, 1.25, 1.25, 1.0])
AXIS_ALIGNED[:3, 3] = [-90.0, -126.0, -72.0]


def _fixture(tmp_path: Path, affine: np.ndarray, per_voxel: int = 3000, extra=()):
    mask = np.zeros((144, 168, 111), np.uint8)
    mask[60:70, 80:90, 50:60] = 1
    mask_path = tmp_path / "seed.nii.gz"
    image = nib.Nifti1Image(mask, affine)
    image.set_sform(affine, 1)
    nib.save(image, mask_path)
    rng = np.random.default_rng(20261201)
    voxels = np.argwhere(mask).astype(np.float32)
    position = np.repeat(voxels, per_voxel, axis=0)
    position = position + rng.random(position.shape, dtype=np.float32) - np.float32(0.5)
    affine32 = affine.astype(np.float32)
    world = (position @ affine32[:3, :3].T + affine32[:3, 3]).astype(np.float32)
    seeds = tmp_path / "seeds.csv"
    with seeds.open("w") as handle:
        handle.write("#Track_index,Seed_index,Pos_x,Pos_y,Pos_z,\n")
        for index, point in enumerate(world):
            handle.write(f"{index},0,{point[0]:.9g},{point[1]:.9g},{point[2]:.9g},\n")
        for offset, point in enumerate(extra, start=len(world)):
            handle.write(f"{offset},0,{point[0]:.9g},{point[1]:.9g},{point[2]:.9g},\n")
    return str(seeds), str(mask_path), len(world) + len(extra)


def test_oblique_grid_reproduces_the_production_failure_and_the_fix(tmp_path):
    seeds, mask, rows = _fixture(tmp_path, OBLIQUE)
    strict = audit_seed_ledger(seeds, mask, TRAVERSAL_SEED_MASK_BOUNDARY_TOLERANCE_MM)
    assert strict["seed_rows"] == rows == 3_000_000
    assert strict["nearest_index_outside_mask"] > 0
    assert strict["unresolved"] > 0, "float32 seeds on an oblique grid exceed 1e-6 mm"
    assert strict["largest_unresolved_distance_mm"] < 3 * strict["float32_step_mm"]
    with pytest.raises(SeedGeometryError, match="float32 step"):
        require_seed_ledger_in_mask(seeds, mask, TRAVERSAL_SEED_MASK_BOUNDARY_TOLERANCE_MM)

    released = require_seed_ledger_in_mask(seeds, mask, DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM)
    assert released["unresolved"] == 0
    assert released["resolved_by_boundary_tolerance"] == strict["nearest_index_outside_mask"]
    assert released["largest_resolved_distance_mm"] < 3 * released["float32_step_mm"]
    assert released["tolerance_covers_float32_rounding"] is True
    # The default leaves more than a factor ten over the float32 rounding at these coordinates.
    assert DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM > 10 * released["largest_resolved_distance_mm"]


def test_a_seed_that_is_really_outside_still_stops_the_cell(tmp_path):
    inside = OBLIQUE @ np.array([64.0, 84.0, 54.0, 1.0])
    outside = OBLIQUE @ np.array([69.5 + 0.01, 84.0, 54.0, 1.0])  # 0.0125 mm past the mask face
    seeds, mask, _ = _fixture(tmp_path, OBLIQUE, per_voxel=5, extra=[inside[:3], outside[:3]])
    with pytest.raises(SeedGeometryError) as caught:
        require_seed_ledger_in_mask(seeds, mask, DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM)
    assert "1 of 5002 recorded seeds" in str(caught.value)
    assert "first track 5001" in str(caught.value)


def test_axis_aligned_grid_is_reported_with_its_float32_margin(tmp_path):
    seeds, mask, _ = _fixture(tmp_path, AXIS_ALIGNED, per_voxel=300)
    summary = require_seed_ledger_in_mask(seeds, mask, DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM)
    assert summary["unresolved"] == 0
    assert summary["required_tolerance_mm"] == pytest.approx(4 * summary["float32_step_mm"])
    strict = audit_seed_ledger(seeds, mask, 1e-9)
    assert strict["largest_abs_coordinate_mm"] < 64


def test_gate_is_wired_before_the_postanalysis_for_weighted_cells_only():
    rules = (ROOT / "workflow/rules_singularity/validation/artifacts.smk").read_text()
    assert rules.count("seed_mask=_p3_seed_mask_for_geometry_gate") == 2
    assert rules.count("_require_p3_seeds_in_mask(input.seed_mask, input.seeds)") == 2
    assert 'if "_weight-" not in wc.mode_suffix:\n        return []' in rules
    for name in ("validate_mrtrix_ct_competitive", "validate_mrtrix_st_competitive"):
        body = rules[rules.index(f"rule {name}:"):]
        body = body[: body.index("\nrule ", 10)]
        assert body.index("_require_p3_seeds_in_mask") < body.index("validate_mrtrix_group(")
    st = (ROOT / "workflow/rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_st.smk").read_text()
    postanalysis = st[st.index("rule postanalysis_native_target_stop_mrtrix_st_competitive"):]
    assert "_results/artifact_validation.json" in postanalysis[: postanalysis.index("output:")]
