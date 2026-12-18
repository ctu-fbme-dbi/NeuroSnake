import ast
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "workflow/lib"))
from select_atropos_csf import (  # noqa: E402
    CsfSelectionError,
    SelectionThresholds,
    _parser,
    main,
    select_atropos_csf,
)
from neurosnake.config import AtroposCsfSelection  # noqa: E402

# Two ventricles that do not touch in the segmentation; the left one is larger.
LEFT_VENTRICLE = (slice(8, 16), slice(6, 10), slice(8, 16))
RIGHT_VENTRICLE = (slice(8, 16), slice(13, 16), slice(8, 16))


def _save(path, data):
    nib.save(nib.Nifti1Image(np.asarray(data), np.eye(4)), path)


def _case(
    tmp_path,
    *,
    csf_class,
    csf_intensity=20.0,
    gm_intensity=60.0,
    csf_blocks=((slice(9, 15), slice(8, 16), slice(8, 16)),),
):
    shape = (24, 24, 24)
    brain = np.zeros(shape, dtype=np.uint8)
    brain[2:22, 2:22, 2:22] = 1

    coordinates = np.indices(shape)
    gm = (
        (brain > 0)
        & (
            (coordinates[0] < 5)
            | (coordinates[0] >= 19)
            | (coordinates[1] < 5)
            | (coordinates[1] >= 19)
            | (coordinates[2] < 5)
            | (coordinates[2] >= 19)
        )
    )
    csf = np.zeros(shape, dtype=bool)
    for block in csf_blocks:
        csf[block] = True
    csf &= brain > 0
    gm &= ~csf
    wm = (brain > 0) & ~gm & ~csf

    t1 = np.zeros(shape, dtype=np.float32)
    t1[csf] = csf_intensity
    t1[gm] = gm_intensity
    t1[wm] = 100.0

    tissue_class = {
        "csf": csf_class - 1,
        "gm": (csf_class + 0) % 3,
        "wm": (csf_class + 1) % 3,
    }
    posteriors = np.zeros((3, *shape), dtype=np.float32)
    for tissue, tissue_mask in (("csf", csf), ("gm", gm), ("wm", wm)):
        posteriors[:, tissue_mask] = 0.05
        posteriors[tissue_class[tissue], tissue_mask] = 0.90

    t1_path = tmp_path / "t1.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    _save(t1_path, t1)
    _save(mask_path, brain)
    posterior_paths = []
    for index, posterior in enumerate(posteriors, start=1):
        path = tmp_path / f"post{index:02d}.nii.gz"
        _save(path, posterior)
        posterior_paths.append(path)

    outputs = {
        "csf_posterior_output": tmp_path / "csf_posterior.nii.gz",
        "csf_binary_output": tmp_path / "csf_bin.nii.gz",
        "brain_interior_output": tmp_path / "brain_interior.nii.gz",
        "csf_interior_output": tmp_path / "csf_interior.nii.gz",
        "ventricle_output": tmp_path / "ventricle.nii.gz",
        "qc_output": tmp_path / "qc.json",
    }
    return t1_path, mask_path, posterior_paths, posteriors, csf, outputs


@pytest.mark.parametrize("csf_class", [1, 2, 3])
def test_selects_csf_independently_of_atropos_class_number(tmp_path, csf_class):
    t1, mask, paths, posteriors, expected_csf, outputs = _case(
        tmp_path, csf_class=csf_class
    )

    report = select_atropos_csf(
        t1_path=t1,
        brain_mask_path=mask,
        posterior_paths=paths,
        **outputs,
    )

    assert report["selected_class_index"] == csf_class
    assert report["selection_method"] == "lowest_robust_t1_intensity"
    selected = np.asarray(nib.load(outputs["csf_posterior_output"]).dataobj)
    assert np.allclose(selected, posteriors[csf_class - 1])
    ventricle = np.asarray(nib.load(outputs["ventricle_output"]).dataobj) > 0
    assert np.array_equal(ventricle, expected_csf)
    assert json.loads(outputs["qc_output"].read_text())["selected_class_index"] == csf_class


def test_uses_spatial_connectivity_to_break_close_intensity_tie(tmp_path):
    t1, mask, paths, _, _, outputs = _case(
        tmp_path,
        csf_class=3,
        csf_intensity=25.0,
        gm_intensity=26.0,
    )

    report = select_atropos_csf(
        t1_path=t1,
        brain_mask_path=mask,
        posterior_paths=paths,
        **outputs,
    )

    assert report["selected_class_index"] == 3
    assert (
        report["selection_method"]
        == "low_t1_intensity_with_spatial_connectivity_tiebreak"
    )
    assert report["status"] == "warning"
    assert report["spatial_score_margin"] > 0.02


def test_fails_instead_of_emitting_empty_ventricle_mask(tmp_path):
    t1, mask, paths, _, _, outputs = _case(tmp_path, csf_class=2)
    thresholds = SelectionThresholds(posterior_threshold=0.95)

    with pytest.raises(CsfSelectionError, match="fail_min_ventricle_voxels"):
        select_atropos_csf(
            t1_path=t1,
            brain_mask_path=mask,
            posterior_paths=paths,
            thresholds=thresholds,
            **outputs,
        )

    assert not outputs["ventricle_output"].exists()
    assert not outputs["qc_output"].exists()


def _block_mask(block):
    mask = np.zeros((24, 24, 24), dtype=bool)
    mask[block] = True
    return mask


def _two_ventricle_case(tmp_path):
    return _case(
        tmp_path, csf_class=1, csf_blocks=(LEFT_VENTRICLE, RIGHT_VENTRICLE)
    )


def test_default_ventricle_mask_keeps_every_interior_csf_component(tmp_path):
    t1, mask, paths, _, csf, outputs = _two_ventricle_case(tmp_path)

    report = select_atropos_csf(
        t1_path=t1,
        brain_mask_path=mask,
        posterior_paths=paths,
        **outputs,
    )

    ventricle = np.asarray(nib.load(outputs["ventricle_output"]).dataobj) > 0
    assert np.array_equal(ventricle, csf)
    assert report["ventricle_mask"] == "interior_csf"
    assert report["ventricle_voxels"] == int(np.count_nonzero(csf))
    largest = report["classes"][0]["largest_component_voxels"]
    assert largest == int(np.count_nonzero(_block_mask(LEFT_VENTRICLE)))


def test_largest_component_option_keeps_only_the_largest_csf_component(tmp_path):
    t1, mask, paths, _, _, outputs = _two_ventricle_case(tmp_path)

    report = select_atropos_csf(
        t1_path=t1,
        brain_mask_path=mask,
        posterior_paths=paths,
        ventricle_mask="largest_component",
        **outputs,
    )

    ventricle = np.asarray(nib.load(outputs["ventricle_output"]).dataobj) > 0
    left = _block_mask(LEFT_VENTRICLE)
    assert np.array_equal(ventricle, left)
    assert report["ventricle_mask"] == "largest_component"
    assert report["ventricle_voxels"] == int(np.count_nonzero(left))


def test_rejects_unknown_ventricle_mask_before_writing(tmp_path):
    t1, mask, paths, _, _, outputs = _two_ventricle_case(tmp_path)

    with pytest.raises(ValueError, match="ventricle_mask"):
        select_atropos_csf(
            t1_path=t1,
            brain_mask_path=mask,
            posterior_paths=paths,
            ventricle_mask="largest",
            **outputs,
        )

    assert not outputs["ventricle_output"].exists()
    assert not outputs["qc_output"].exists()


def test_command_line_selects_the_ventricle_mask(tmp_path):
    t1, mask, paths, _, csf, outputs = _two_ventricle_case(tmp_path)
    argv = ["--t1", str(t1), "--brain-mask", str(mask), "--posteriors"]
    argv += [str(path) for path in paths]
    for name, path in outputs.items():
        argv += ["--" + name.replace("_", "-"), str(path)]

    assert main(argv) == 0
    ventricle = np.asarray(nib.load(outputs["ventricle_output"]).dataobj) > 0
    assert np.array_equal(ventricle, csf)

    assert main(argv + ["--ventricle-mask", "largest_component"]) == 0
    ventricle = np.asarray(nib.load(outputs["ventricle_output"]).dataobj) > 0
    assert np.array_equal(ventricle, _block_mask(LEFT_VENTRICLE))
    report = json.loads(outputs["qc_output"].read_text())
    assert report["ventricle_mask"] == "largest_component"


def test_rule_command_line_and_config_defaults_agree():
    rule_text = (
        ROOT / "workflow/rules_singularity/masks_processing/masks_ants.smk"
    ).read_text(encoding="utf-8")
    rule_defaults = dict(
        re.findall(r'_atropos_csf_selection_value\("(\w+)", ([^)]+)\)', rule_text)
    )
    parser = _parser()
    model_defaults = AtroposCsfSelection().model_dump()

    assert model_defaults["ventricle_mask"] == "interior_csf"
    assert set(rule_defaults) == set(model_defaults)
    for name, value in model_defaults.items():
        assert ast.literal_eval(rule_defaults[name]) == value, name
        assert parser.get_default(name) == value, name
        flag = "--" + name.replace("_", "-")
        assert re.search(rf"{flag} \{{params\.{name}(:q)?\}}", rule_text), name
