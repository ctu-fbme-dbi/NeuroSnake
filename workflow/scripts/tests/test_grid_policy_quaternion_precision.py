"""Grid policy: a float32-quaternion qform is not a second transform.

A NIfTI header stores one transform twice. The qform copy of the synthetic header
below has quaternion a = 0.0004, where the matrix rebuilt from float32 b, c, d is
off by 9.9e-4. Many raw HCP headers fall in this class.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake import spatial  # noqa: E402
from neurosnake.spatial import GridSpec, SpatialContractError, grid_policy_from_setting  # noqa: E402

AFFINE_NEAR_180 = np.array(
    [[-1.2499096, 0.014658361, -0.0033340848, 90.0],
     [0.014971218, 1.1887329, -0.38625128, -40.0],
     [0.0013587795, 0.38626328, 1.1888225, -80.0],
     [0, 0, 0, 1]]
)


def _image(qform=None):
    image = nib.Nifti1Image(np.zeros((3, 3, 3), np.uint8), AFFINE_NEAR_180)
    image.set_sform(AFFINE_NEAR_180, 1)
    image.set_qform(AFFINE_NEAR_180 if qform is None else qform, 1)
    return image


def test_default_policy_is_unchanged_and_names_the_case():
    assert spatial.GridPolicy().qform_quaternion_precision == "error"
    assert spatial.GridPolicy().policy_id == "neurosnake-grid-policy-v1"
    with pytest.raises(SpatialContractError, match="NIFTI_QFORM_SFORM_CONFLICT") as caught:
        GridSpec.from_image(_image(), policy=spatial.GridPolicy())
    assert "float32-quaternion encoding" in str(caught.value)
    assert "qform_quaternion_precision" in str(caught.value)


def test_accept_admits_the_encoding_case_and_records_a_distinct_policy():
    policy = grid_policy_from_setting("accept")
    grid = GridSpec.from_image(_image(), policy=policy)
    assert grid.selected_affine == "sform"
    assert grid.qform_sform_consistent is False
    assert grid.policy_id == "neurosnake-grid-policy-v1+qform-quaternion-precision"
    np.testing.assert_allclose(np.asarray(grid.affine_mm), nib.Nifti1Image(np.zeros((1, 1, 1)), AFFINE_NEAR_180).affine, atol=1e-5)


@pytest.mark.parametrize("change", ["shift", "rotate"])
def test_accept_still_rejects_a_different_transform(change):
    other = AFFINE_NEAR_180.copy()
    if change == "shift":
        other[:3, 3] += [0.0, 0.2, 0.0]
    else:
        angle = np.deg2rad(0.05)
        turn = np.eye(4)
        turn[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        other = turn @ other
    with pytest.raises(SpatialContractError, match="two transforms are different"):
        GridSpec.from_image(_image(other), policy=grid_policy_from_setting("accept"))


def test_setting_is_validated():
    assert grid_policy_from_setting(None) == spatial.GridPolicy()
    with pytest.raises(SpatialContractError, match="Unsupported qform quaternion-precision"):
        grid_policy_from_setting("maybe")


@pytest.mark.parametrize("setting, expected", [("accept", "accept"), ("error", "error"), (None, "error")])
def test_child_processes_read_the_policy_from_the_environment(setting, expected):
    env = {k: v for k, v in os.environ.items() if k != spatial.QFORM_QUATERNION_PRECISION_ENV}
    if setting:
        env[spatial.QFORM_QUATERNION_PRECISION_ENV] = setting
    done = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(LIB)!r}); "
         "from neurosnake.spatial import DEFAULT_GRID_POLICY as p; print(p.qform_quaternion_precision)"],
        env=env, text=True, capture_output=True, check=True,
    )
    assert done.stdout.strip() == expected


def test_snakefile_exports_the_configured_setting():
    text = (ROOT / "workflow/NeuroSnake.smk").read_text()
    assert 'os.environ["NEUROSNAKE_QFORM_QUATERNION_PRECISION"]' in text
    assert text.index('os.environ["NEUROSNAKE_QFORM_QUATERNION_PRECISION"]') < text.index('include: "rules_singularity/functions.smk"')
