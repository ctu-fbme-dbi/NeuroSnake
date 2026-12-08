import importlib.util
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "workflow/scripts/build_thalamus_masks.py"
SHIPPED_RECIPE = ROOT / "workflow/configs/masks/thalamus_harvard_oxford_recipe.json"
SPEC = importlib.util.spec_from_file_location("build_thalamus_masks", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

PRESET_TARGETS = {
    "motor",
    "occipital",
    "parietal",
    "prefrontal",
    "premotor",
    "somatosensory",
    "temporal",
}

SHAPE = (7, 4, 4)
# Flipped x like MNI: world x = 3 - i, so voxel i = 3 is the midline plane.
AFFINE = np.array(
    [[-1.0, 0.0, 0.0, 3.0], [0.0, 1.0, 0.0, -2.0], [0.0, 0.0, 1.0, -2.0], [0.0, 0.0, 0.0, 1.0]]
)
CORT_IMAGE = "HarvardOxford-cort-maxprob-thr25-1mm.nii.gz"
CORT_XML = "HarvardOxford-Cortical.xml"
SUB_IMAGE = "HarvardOxford-sub-maxprob-thr25-1mm.nii.gz"
SUB_XML = "HarvardOxford-Subcortical.xml"
CORTICAL_LABELS = [
    "Precentral Gyrus",
    "Paracingulate Gyrus",
    "Frontal Pole",
    "Cuneal Cortex",
]
SUBCORTICAL_LABELS = ["Left Thalamus", "Right Thalamus"]


def _cortical_masks():
    masks = {name: np.zeros(SHAPE, dtype=bool) for name in CORTICAL_LABELS}
    masks["Precentral Gyrus"][:, 0, 0] = True
    masks["Paracingulate Gyrus"][[1, 5], 1, 1] = True
    masks["Frontal Pole"][:, 2, 2] = True
    return masks


def _subcortical_masks():
    masks = {name: np.zeros(SHAPE, dtype=bool) for name in SUBCORTICAL_LABELS}
    masks["Left Thalamus"][4:7, 3, 0] = True
    masks["Right Thalamus"][0:3, 3, 0] = True
    return masks


def _write_image(path, masks, labels, *, probabilistic, affine=AFFINE, shape=SHAPE):
    if probabilistic:
        data = np.zeros(shape + (len(labels),), dtype=np.uint8)
        for index, name in enumerate(labels):
            data[..., index][masks[name]] = 60
        if "Paracingulate Gyrus" in labels:
            # One weak voxel, below the 50 threshold used in the 4-D tests.
            data[1, 1, 1, labels.index("Paracingulate Gyrus")] = 30
    else:
        data = np.zeros(shape, dtype=np.uint8)
        for index, name in enumerate(labels):
            data[masks[name]] = index + 1
    image = nib.Nifti1Image(data, affine)
    image.set_qform(affine, code=2)
    image.set_sform(affine, code=2)
    nib.save(image, path)


def _write_xml(path, labels):
    body = "".join(
        f'<label index="{index}" x="0" y="0" z="0">{name}</label>'
        for index, name in enumerate(labels)
    )
    path.write_text(
        f'<?xml version="1.0" encoding="us-ascii"?>\n<atlas><data>{body}</data></atlas>\n',
        encoding="utf-8",
    )


def _write_atlas(atlas_dir, *, probabilistic=False):
    folder = atlas_dir / "HarvardOxford"
    folder.mkdir(parents=True)
    _write_image(
        folder / CORT_IMAGE, _cortical_masks(), CORTICAL_LABELS, probabilistic=probabilistic
    )
    _write_image(
        folder / SUB_IMAGE, _subcortical_masks(), SUBCORTICAL_LABELS, probabilistic=probabilistic
    )
    _write_xml(atlas_dir / CORT_XML, CORTICAL_LABELS)
    _write_xml(atlas_dir / SUB_XML, SUBCORTICAL_LABELS)
    return atlas_dir


def _recipe(**overrides):
    recipe = {
        "schema_version": "neurosnake.thalamus-mask-recipe.v1",
        "atlas_folder": "HarvardOxford",
        "cortical": {"image": CORT_IMAGE, "xml": CORT_XML},
        "subcortical": {"image": SUB_IMAGE, "xml": SUB_XML},
        "probability_threshold": None,
        "midline_voxels": "exclude",
        "seeds": {"left": "Left Thalamus", "right": "Right Thalamus"},
        "targets": {
            "motor": ["Precentral Gyrus"],
            "premotor": ["Paracingulate Gyrus"],
            "prefrontal": ["Frontal Pole", "Paracingulate Gyrus"],
        },
    }
    recipe.update(overrides)
    return recipe


def _write_recipe(path, recipe):
    path.write_text(json.dumps(recipe), encoding="utf-8")
    return path


def _run(tmp_path, capsys, recipe, *, atlas_dir=None, output=None):
    recipe_path = _write_recipe(tmp_path / "recipe.json", recipe)
    output = output or tmp_path / "out"
    argv = [
        "--atlas-dir",
        str(atlas_dir or tmp_path / "atlas"),
        "--recipe",
        str(recipe_path),
        "--output",
        str(output),
    ]
    code = MODULE.main(argv)
    return code, capsys.readouterr(), output


def _count(output, relative):
    return int(np.count_nonzero(nib.load(output / relative).get_fdata()))


def test_shipped_recipe_parses_and_lists_preset_targets():
    recipe = json.loads(SHIPPED_RECIPE.read_text(encoding="utf-8"))
    assert recipe["schema_version"] == "neurosnake.thalamus-mask-recipe.v1"
    assert set(recipe["targets"]) == PRESET_TARGETS
    for name, labels in recipe["targets"].items():
        assert len(labels) == len(set(labels)), name
    assert recipe["seeds"] == {"left": "Left Thalamus", "right": "Right Thalamus"}
    assert recipe["probability_threshold"] is None
    assert recipe["midline_voxels"] == "right"
    assert recipe["cortical"]["image"] == "HarvardOxford-cort-maxprob-thr25-1mm.nii.gz"
    targets = recipe["targets"]
    assert targets["motor"] == ["Precentral Gyrus"]
    assert "Paracingulate Gyrus" in targets["premotor"]
    assert "Paracingulate Gyrus" in targets["prefrontal"]
    assert "Cingulate Gyrus, posterior division" in targets["parietal"]
    assert {"Central Opercular Cortex", "Parietal Operculum Cortex"} <= set(targets["somatosensory"])
    assert "Temporal Occipital Fusiform Cortex" in targets["occipital"]
    used = {label for labels in targets.values() for label in labels}
    assert "Temporal Fusiform Cortex, anterior division" not in used
    assert "Insular Cortex" not in used


def test_builds_seeds_and_grouped_targets(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    code, captured, output = _run(tmp_path, capsys, _recipe(), atlas_dir=atlas)

    assert code == 0, captured.err
    assert _count(output, "seeds/L_thalamus_seed.nii.gz") == 3
    assert _count(output, "seeds/R_thalamus_seed.nii.gz") == 3
    assert _count(output, "targets/left/mask_motor_L.nii.gz") == 3
    assert _count(output, "targets/right/mask_motor_R.nii.gz") == 3
    # Paracingulate is in premotor and prefrontal: the overlap is kept.
    premotor = nib.load(output / "targets/left/mask_premotor_L.nii.gz").get_fdata() > 0
    prefrontal = nib.load(output / "targets/left/mask_prefrontal_L.nii.gz").get_fdata() > 0
    assert premotor.sum() == 1
    assert np.all(prefrontal[premotor])


@pytest.mark.parametrize(
    ("midline", "left", "right"),
    [("exclude", 3, 3), ("left", 4, 3), ("right", 3, 4)],
)
def test_midline_voxels_follow_setting(tmp_path, capsys, midline, left, right):
    atlas = _write_atlas(tmp_path / "atlas")
    code, captured, output = _run(
        tmp_path, capsys, _recipe(midline_voxels=midline), atlas_dir=atlas
    )

    assert code == 0, captured.err
    assert _count(output, "targets/left/mask_motor_L.nii.gz") == left
    assert _count(output, "targets/right/mask_motor_R.nii.gz") == right


def test_four_d_probability_uses_threshold(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas", probabilistic=True)
    recipe = _recipe(
        probability_threshold=50,
        targets={"prefrontal": ["Frontal Pole", "Paracingulate Gyrus"]},
    )
    code, captured, output = _run(tmp_path, capsys, recipe, atlas_dir=atlas)

    assert code == 0, captured.err
    assert _count(output, "seeds/L_thalamus_seed.nii.gz") == 3
    # The 30-probability voxel of Paracingulate is excluded, the 60 one kept.
    assert _count(output, "targets/left/mask_prefrontal_L.nii.gz") == 4
    assert _count(output, "targets/right/mask_prefrontal_R.nii.gz") == 3


def test_threshold_that_empties_a_target_is_refused(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas", probabilistic=True)
    recipe = _recipe(probability_threshold=50, targets={"premotor": ["Paracingulate Gyrus"]})
    code, captured, output = _run(tmp_path, capsys, recipe, atlas_dir=atlas)

    # On the right only the 30-probability voxel exists, so the threshold empties it.
    assert code == 1
    assert "premotor" in captured.err
    assert not output.exists()


def test_four_d_without_threshold_is_refused(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas", probabilistic=True)
    code, captured, output = _run(tmp_path, capsys, _recipe(), atlas_dir=atlas)

    assert code == 1
    assert "threshold" in captured.err
    assert not output.exists()


def test_three_d_with_threshold_is_refused(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    code, captured, output = _run(
        tmp_path, capsys, _recipe(probability_threshold=25), atlas_dir=atlas
    )

    assert code == 1
    assert "threshold" in captured.err
    assert not output.exists()


def test_unknown_label_is_named(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    recipe = _recipe(targets={"motor": ["Not A Label"]})
    code, captured, output = _run(tmp_path, capsys, recipe, atlas_dir=atlas)

    assert code == 1
    assert "Not A Label" in captured.err
    assert not output.exists()


def test_empty_mask_is_refused(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    recipe = _recipe(targets={"occipital": ["Cuneal Cortex"]})
    code, captured, output = _run(tmp_path, capsys, recipe, atlas_dir=atlas)

    assert code == 1
    assert "occipital" in captured.err
    assert not output.exists()


def test_duplicate_label_in_one_target_is_refused(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    recipe = _recipe(targets={"motor": ["Precentral Gyrus", "Precentral Gyrus"]})
    code, captured, _ = _run(tmp_path, capsys, recipe, atlas_dir=atlas)

    assert code == 1
    assert "Precentral Gyrus" in captured.err


@pytest.mark.parametrize("midline", ["both", None])
def test_invalid_midline_setting_is_refused(tmp_path, capsys, midline):
    atlas = _write_atlas(tmp_path / "atlas")
    code, captured, _ = _run(
        tmp_path, capsys, _recipe(midline_voxels=midline), atlas_dir=atlas
    )

    assert code == 1
    assert "midline_voxels" in captured.err


def test_existing_non_empty_output_is_kept(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("previous run", encoding="utf-8")
    code, captured, _ = _run(tmp_path, capsys, _recipe(), atlas_dir=atlas, output=output)

    assert code == 1
    assert (output / "keep.txt").read_text(encoding="utf-8") == "previous run"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_grid_mismatch_is_refused(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    shifted = np.eye(4)
    shifted[0, 3] = 4.0
    nib.save(
        nib.Nifti1Image(np.zeros(SHAPE, dtype=np.uint8), shifted),
        atlas / "HarvardOxford" / SUB_IMAGE,
    )
    code, captured, output = _run(tmp_path, capsys, _recipe(), atlas_dir=atlas)

    assert code == 1
    assert "grid" in captured.err
    assert not output.exists()


def test_missing_atlas_directory_is_refused(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FSLDIR", raising=False)
    recipe_path = _write_recipe(tmp_path / "recipe.json", _recipe())
    code = MODULE.main(["--recipe", str(recipe_path), "--output", str(tmp_path / "out")])

    captured = capsys.readouterr()
    assert code == 1
    assert "FSLDIR" in captured.err


def test_one_line_error_on_failure(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    code, captured, _ = _run(
        tmp_path, capsys, _recipe(targets={"motor": ["Missing"]}), atlas_dir=atlas
    )

    assert code == 1
    assert len(captured.err.strip().splitlines()) == 1


def test_receipt_records_inputs_and_counts_without_absolute_paths(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    recipe = _recipe()
    code, captured, output = _run(tmp_path, capsys, recipe, atlas_dir=atlas)
    assert code == 0, captured.err

    text = (output / "mask_recipe_receipt.json").read_text(encoding="utf-8")
    receipt = json.loads(text)
    assert receipt["schema"] == "neurosnake.thalamus-mask-receipt.v1"
    assert str(tmp_path) not in text
    assert receipt["recipe"]["content"] == recipe
    assert receipt["recipe"]["sha256"] == hashlib.sha256(
        (tmp_path / "recipe.json").read_bytes()
    ).hexdigest()

    atlas_files = receipt["atlas_files"]
    assert set(atlas_files) == {"cortical_image", "cortical_xml", "subcortical_image", "subcortical_xml"}
    assert atlas_files["cortical_image"]["file"] == CORT_IMAGE
    assert atlas_files["cortical_image"]["sha256"] == hashlib.sha256(
        (atlas / "HarvardOxford" / CORT_IMAGE).read_bytes()
    ).hexdigest()

    masks = receipt["masks"]
    assert masks["seeds"]["left"]["voxels"] == _count(output, "seeds/L_thalamus_seed.nii.gz")
    assert masks["targets"]["left"]["premotor"]["file"] == "targets/left/mask_premotor_L.nii.gz"
    assert masks["targets"]["left"]["premotor"]["voxels"] == _count(
        output, "targets/left/mask_premotor_L.nii.gz"
    )


def test_output_keeps_cortical_affine_and_qform_code(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    code, captured, output = _run(tmp_path, capsys, _recipe(), atlas_dir=atlas)
    assert code == 0, captured.err

    mask = nib.load(output / "targets/left/mask_motor_L.nii.gz")
    cortical = nib.load(atlas / "HarvardOxford" / CORT_IMAGE)
    assert mask.get_data_dtype() == np.float32
    assert np.allclose(mask.affine, cortical.affine)
    assert int(mask.header["qform_code"]) == int(cortical.header["qform_code"])
    assert int(mask.header["sform_code"]) == int(cortical.header["sform_code"])


def test_duplicate_or_malformed_xml_label_fails_closed(tmp_path, capsys):
    atlas = _write_atlas(tmp_path / "atlas")
    xml = atlas / CORT_XML
    text = xml.read_text(encoding="utf-8")
    first = text.index("<label ")
    end = text.index("</label>", first) + len("</label>")
    xml.write_text(text[:end] + text[first:end] + text[end:], encoding="utf-8")
    code, captured, _ = _run(tmp_path, capsys, _recipe(), atlas_dir=atlas)
    assert code == 1
    assert "appears twice" in captured.err

    xml.write_text(text.replace('index="0"', 'index="zero"', 1), encoding="utf-8")
    (tmp_path / "second").mkdir()
    code, captured, _ = _run(tmp_path / "second", capsys, _recipe(), atlas_dir=atlas)
    assert code == 1
    assert "cannot read atlas label file" in captured.err
