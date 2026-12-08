"""Contract tests for the demo phantom generator.

The phantom is a diagnostic benchmark, so its guarantees have to hold: it is
reproducible from a fixed seed, mirror-exact across the midline, and built to a
declared geometry whose self-checks fail loudly. The manifest declares the
expected winners and contrasts before any run, and these tests pin them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "demo/make_phantom.py"

TARGETS = ("target_a", "target_b", "target_c")
EXPECTED_MANIFEST_KEYS = {
    "generator",
    "generator_sha256",
    "seed",
    "shape",
    "voxel_size_mm",
    "synthetic",
    "not_anatomical",
    "subject",
    "fibre_voxels",
    "gradient",
    "geometry",
    "zones",
    "targets",
    "expected",
    "input_layout",
    "standard_space_template",
    "templates",
    "five_tt",
    "mask_layout",
}

EXPECTED_TEMPLATE_FILES = (
    "template/MNI152_T1_1mm.nii.gz",
    "template/MNI152_T1_1mm_brain.nii.gz",
    "template/MNI152_T1_1mm_brain_mask.nii.gz",
    "template/MNI152_T1_1mm_brain_mask_dil.nii.gz",
    "template/MNI152_T1_2mm.nii.gz",
    "template/MNI152_T1_2mm_brain.nii.gz",
    "template/MNI152_T1_2mm_brain_mask.nii.gz",
    "template/MNI152_T1_2mm_brain_mask_dil.nii.gz",
    "template/T_template0.nii.gz",
    "template/T_template0_BrainCerebellum.nii.gz",
    "template/T_template0_BrainCerebellumMask.nii.gz",
    "template/T_template0_BrainCerebellumProbabilityMask.nii.gz",
    "template/T_template0_BrainCerebellumRegistrationMask.nii.gz",
    "template/template_T1.nii.gz",
    "template/template_brain_mask.nii.gz",
)


def _load_generator():
    spec = importlib.util.spec_from_file_location("demo_make_phantom", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def phantom_module():
    return _load_generator()


@pytest.fixture(scope="module")
def phantom(tmp_path_factory, phantom_module):
    destination = tmp_path_factory.mktemp("phantom")
    manifest = phantom_module.write_outputs(destination, seed=20260804)
    return destination, manifest


def _mask(destination: Path, relative: str):
    nibabel = pytest.importorskip("nibabel")
    return nibabel.load(destination / relative).get_fdata().astype(bool)


def _target_mask(destination: Path, hemisphere: str, name: str):
    return _mask(destination, f"masks/targets/{hemisphere}/{name}/{name}.nii.gz")


def _seed_mask(destination: Path, hemisphere: str):
    return _mask(destination, f"masks/seeds/seed_{hemisphere}.nii.gz")


def _shell(phantom_module, pocket_indices):
    import numpy as np

    box = np.zeros(phantom_module.SHAPE, dtype=bool)
    (x0, x1), (y0, y1), (z0, z1) = phantom_module.GEOMETRY["pocket_shell_box"]
    box[x0:x1, y0:y1, z0:z1] = True
    pocket = np.zeros(phantom_module.SHAPE, dtype=bool)
    for i, j, k in pocket_indices:
        pocket[i, j, k] = True
    return box & ~pocket


def test_generator_exists_and_states_it_is_synthetic():
    assert GENERATOR.is_file()
    text = GENERATOR.read_text()
    # The synthetic nature must be stated in the file itself, not only in docs.
    assert "synthetic" in text.lower()


def test_phantom_writes_the_expected_inputs(phantom):
    destination, _ = phantom
    for relative in (
        "dwi.nii.gz",
        "dwi.bvec",
        "dwi.bval",
        "dwi_reverse_b0.nii.gz",
        "nodif_brain_mask.nii.gz",
        "T1.nii.gz",
        "5TT.nii.gz",
        "phantom_manifest.json",
        "masks/seeds/seed_left.nii.gz",
        "masks/seeds/seed_right.nii.gz",
        "masks/targets/left/target_a/target_a.nii.gz",
        "masks/targets/left/target_b/target_b.nii.gz",
        "masks/targets/left/target_c/target_c.nii.gz",
        "masks/targets/right/target_a/target_a.nii.gz",
        "masks/targets/right/target_b/target_b.nii.gz",
        "masks/targets/right/target_c/target_c.nii.gz",
        "masks/avoid/exclusion_midline.nii.gz",
        "input/demo/base/AP.nii.gz",
        "input/demo/base/AP.bvec",
        "input/demo/base/AP.bval",
        "input/demo/base/AP.json",
        "input/demo/base/PA.nii.gz",
        "input/demo/base/PA.bvec",
        "input/demo/base/PA.bval",
        "input/demo/base/PA.json",
        "input/demo/base/T1.nii.gz",
        "input/demo/base/T1.json",
        *EXPECTED_TEMPLATE_FILES,
    ):
        assert (destination / relative).is_file(), relative


def test_phantom_stays_small_enough_to_ship(phantom):
    destination, _ = phantom
    total = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
    # Budget is 100 MB compressed (the raw tree stays under it at 64 volumes).
    assert total < 100 * 1024 * 1024, f"phantom is {total} bytes"


def test_phantom_is_byte_reproducible_from_its_seed(tmp_path, phantom_module):
    first = tmp_path / "a"
    second = tmp_path / "b"
    phantom_module.write_outputs(first, seed=20260804)
    phantom_module.write_outputs(second, seed=20260804)

    def digest(root: Path) -> dict[str, str]:
        return {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }

    assert digest(first) == digest(second)


def test_right_hemisphere_is_the_exact_mirror_of_the_left(phantom):
    numpy = pytest.importorskip("numpy")
    destination, _ = phantom

    # x' = 39 - x is index reversal along the first axis of the 40-voxel grid.
    seed_left = _seed_mask(destination, "left")
    assert numpy.array_equal(_seed_mask(destination, "right"), seed_left[::-1])
    assert not seed_left[20:].any()

    for name in TARGETS:
        left = _target_mask(destination, "left", name)
        right = _target_mask(destination, "right", name)
        assert left.any(), name
        assert numpy.array_equal(right, left[::-1]), name
        assert not left[20:].any(), name

    exclusion = _mask(destination, "masks/avoid/exclusion_midline.nii.gz")
    assert numpy.array_equal(exclusion, exclusion[::-1])


def test_right_fraction_and_direction_fields_are_the_mirror_of_the_left(phantom_module):
    numpy = pytest.importorskip("numpy")
    geometry = phantom_module.build_phantom()
    left, right = geometry["left"], geometry["right"]
    assert set(right) == set(left)
    for key, value in left.items():
        # Written here by slicing, independently of the generator's np.flip.
        if key.startswith("dir"):
            expected = value[:, ::-1].copy()
            expected[0] *= -1.0
        elif key.startswith("unit"):
            expected = value * numpy.array([-1.0, 1.0, 1.0])
        else:
            expected = value[::-1].copy()
        assert numpy.array_equal(right[key], expected), key


def test_generator_rejects_a_right_hemisphere_that_is_not_the_mirror(
    tmp_path, phantom_module, monkeypatch
):
    # A right hemisphere copied rather than mirrored must fail the self-check.
    monkeypatch.setattr(
        phantom_module,
        "_mirror_hemisphere",
        lambda left: {key: value.copy() for key, value in left.items()},
    )
    with pytest.raises(ValueError, match="mirror is not exact"):
        phantom_module.write_outputs(tmp_path / "copied", seed=20260804)


def test_every_zone_voxel_is_anisotropic_along_its_zone_direction(phantom_module):
    numpy = pytest.importorskip("numpy")
    geometry = phantom_module.build_phantom()
    for hemisphere in ("left", "right"):
        side = geometry[hemisphere]
        for zone, direction in (("S1", side["unit_zone1"]), ("S3", side["unit_zone3"])):
            mask = side[zone]
            assert mask.sum() == 48, (hemisphere, zone)
            assert (side["frac1"][mask] == 1.0).all(), (hemisphere, zone)
            assert (side["frac2"][mask] == 0.0).all(), (hemisphere, zone)
            assert numpy.allclose(side["dir1"][:, mask], direction.reshape(3, 1)), (hemisphere, zone)

        s2 = side["S2"]
        assert s2.sum() == 48, hemisphere
        assert (side["frac1"][s2] == phantom_module.MAIN_FRACTION).all(), hemisphere
        assert (side["frac2"][s2] == phantom_module.SECONDARY_FRACTION).all(), hemisphere
        assert numpy.allclose(side["dir1"][:, s2], side["unit_zone2_main"].reshape(3, 1)), hemisphere
        assert numpy.allclose(side["dir2"][:, s2], side["unit_zone2_secondary"].reshape(3, 1)), hemisphere

        pocket = side["pocket"]
        assert pocket.sum() == 6, hemisphere
        assert (side["frac1"][pocket] == 0.0).all(), hemisphere
        assert (side["frac2"][pocket] == 0.0).all(), hemisphere


def test_pocket_is_six_voxels_per_hemisphere_inside_the_seed_mask(phantom):
    destination, manifest = phantom
    for hemisphere in ("left", "right"):
        pocket = manifest["zones"][hemisphere]["pocket"]
        assert len(pocket) == 6, hemisphere
        seed = _seed_mask(destination, hemisphere)
        assert all(seed[i, j, k] for i, j, k in pocket), hemisphere


def test_exclusion_mask_holds_midline_and_both_pocket_shells(phantom, phantom_module):
    numpy = pytest.importorskip("numpy")
    destination, manifest = phantom
    exclusion = _mask(destination, "masks/avoid/exclusion_midline.nii.gz")

    left_shell = _shell(phantom_module, manifest["zones"]["left"]["pocket"])
    expected = numpy.zeros(phantom_module.SHAPE, dtype=bool)
    expected[19:21, 1:31, 2:22] = True
    expected |= left_shell
    expected |= left_shell[::-1]
    assert numpy.array_equal(exclusion, expected)


def test_ventricles_are_disjoint_from_everything(phantom):
    numpy = pytest.importorskip("numpy")
    nibabel = pytest.importorskip("nibabel")
    destination, _ = phantom

    t1 = nibabel.load(destination / "T1.nii.gz").get_fdata()
    brain = _mask(destination, "nodif_brain_mask.nii.gz")
    # Ventricles read about 150 on the T1; fibre tissue reads about 900 and
    # background about 600. Outside the brain the T1 is zero.
    ventricle = brain & (t1 < 300.0)
    fibre_like = brain & (t1 > 750.0)
    assert ventricle.sum() == 2 * 3 * 9 * 5
    assert not (ventricle & fibre_like).any()

    exclusion = _mask(destination, "masks/avoid/exclusion_midline.nii.gz")
    occupied = exclusion.copy()
    for hemisphere in ("left", "right"):
        occupied |= _seed_mask(destination, hemisphere)
        for name in TARGETS:
            occupied |= _target_mask(destination, hemisphere, name)
    assert not (ventricle & occupied).any()
    assert numpy.count_nonzero(ventricle) > 0


def test_gradient_scheme_is_single_shell_and_full_rank_to_lmax_8(phantom, phantom_module):
    numpy = pytest.importorskip("numpy")
    destination, manifest = phantom
    bvals = numpy.loadtxt(destination / "dwi.bval")
    bvecs = numpy.loadtxt(destination / "dwi.bvec")

    assert bvecs.shape == (3, 64)
    assert bvals.shape == (64,)
    assert sorted(set(bvals.tolist())) == [0.0, 1500.0]
    assert int((bvals == 0).sum()) == 4
    assert int((bvals == 1500.0).sum()) == 60
    norms = numpy.linalg.norm(bvecs[:, bvals > 0], axis=0)
    assert numpy.allclose(norms, 1.0, atol=1e-6)

    design = phantom_module.real_sh_basis(bvecs[:, bvals > 0].T, 8)
    assert design.shape == (60, 45)
    assert numpy.linalg.matrix_rank(design) == 45

    assert manifest["gradient"] == {
        "b_values": [0.0, 1500.0],
        "n_directions": 60,
        "n_b0": 4,
        "sh_lmax": 8,
        "sh_coefficients": 45,
        "sh_rank": 45,
        "full_rank": True,
        "bvec_convention": "FSL (x negated for positive-determinant affine)",
    }


def test_written_bvecs_are_x_negated_and_reproduce_the_signal_model(
    phantom, phantom_module, monkeypatch
):
    numpy = pytest.importorskip("numpy")
    destination, _ = phantom
    geometry = phantom_module.build_phantom()
    voxel_bvecs, bvals, _ = phantom_module.build_gradient()

    # The file stores x negated relative to the voxel-axis gradients used for synthesis.
    written = numpy.loadtxt(destination / "dwi.bvec")
    assert numpy.allclose(written[0], -voxel_bvecs[0], atol=1e-6)
    assert numpy.allclose(written[1:], voxel_bvecs[1:], atol=1e-6)

    # Recover the gradients from the file (negate x back) and rebuild the signal
    # of one Zone 2 voxel that carries the secondary fibre, using the known tensor.
    recovered = written * numpy.array([[-1.0], [1.0], [1.0]])
    left = geometry["left"]
    i, j, k = numpy.argwhere(left["tube_zone2_secondary"] & left["root"])[0]
    f1, f2 = geometry["compartments"][0][i, j, k], geometry["compartments"][2][i, j, k]
    d1 = geometry["compartments"][1][:, i, j, k]
    d2 = geometry["compartments"][3][:, i, j, k]
    lp = phantom_module.LAMBDA_PARALLEL
    lperp = phantom_module.LAMBDA_PERPENDICULAR
    liso = phantom_module.LAMBDA_ISOTROPIC
    from_files = phantom_module.S0 * (
        (1.0 - f1 - f2) * numpy.exp(-bvals * liso)
        + f1 * numpy.exp(-bvals * (lperp + (lp - lperp) * (d1 @ recovered) ** 2))
        + f2 * numpy.exp(-bvals * (lperp + (lp - lperp) * (d2 @ recovered) ** 2))
    )

    # The generator's noiseless model, evaluated in voxel axes.
    monkeypatch.setattr(phantom_module, "NOISE_SIGMA", 0.0)
    model = phantom_module.synthesize_dwi(
        geometry["compartments"],
        geometry["brain"].astype(float),
        voxel_bvecs,
        bvals,
        numpy.random.default_rng(0),
    )
    assert numpy.allclose(model[i, j, k], from_files, rtol=1e-5, atol=1e-3)


def test_manifest_records_that_the_phantom_is_not_anatomical(phantom):
    destination, _ = phantom
    manifest = json.loads((destination / "phantom_manifest.json").read_text())
    assert manifest["synthetic"] is True
    assert "not_anatomical" in manifest
    assert manifest["seed"] == 20260804
    assert manifest["shape"] == [40, 32, 24]
    assert manifest["voxel_size_mm"] == 2.0


def test_manifest_schema_has_the_new_contract_and_no_ordering_keys(phantom):
    _, manifest = phantom
    assert set(manifest) == EXPECTED_MANIFEST_KEYS
    assert "expected_target_order" not in manifest
    assert "target_fibre_intersection" not in manifest


def test_manifest_zones_and_targets_match_the_design(phantom):
    _, manifest = phantom
    assert set(manifest["zones"]) == {"left", "right"}
    for hemisphere in ("left", "right"):
        zones = manifest["zones"][hemisphere]
        assert set(zones) == {"S1", "S2", "S3", "pocket"}
        assert len(zones["S1"]) == len(zones["S2"]) == len(zones["S3"]) == 48
        assert len(zones["pocket"]) == 6
        assert manifest["targets"][hemisphere] == {
            "target_a": 120,
            "target_b": 480,
            "target_c": 440,
        }
    # Left-hemisphere indices lie left of the midline, right-hemisphere right of it.
    assert all(i < 20 for i, _, _ in manifest["zones"]["left"]["S1"])
    assert all(i >= 20 for i, _, _ in manifest["zones"]["right"]["S1"])


def test_manifest_expected_block_declares_the_design(phantom):
    _, manifest = phantom
    expected = manifest["expected"]
    assert set(expected) == {
        "declaration",
        "labels",
        "zone2",
        "sub_dominant",
        "fsl_visit_count",
        "mrtrix_first_entry",
        "mrtrix_traversal",
        "contrast",
    }
    assert "design expectations" in expected["declaration"]
    assert "before any run" in expected["declaration"]

    assert expected["labels"] == {"unassigned": 0, "target_a": 1, "target_b": 2, "target_c": 3}
    assert expected["sub_dominant"] == {"S2": {"dominant": "target_b", "sub_dominant": "target_c"}}
    assert expected["zone2"]["axis_angle_deg"] == 64.8
    assert expected["zone2"]["fractions"] == {"main": 0.75, "secondary": 0.25}
    assert expected["fsl_visit_count"] == {
        "S1": {"winner": "target_a", "positive": ["target_b"], "not_above_winner": ["target_b"]},
        "S2": {"winner": "target_b", "positive": ["target_c"]},
        "S3": {"winner": "target_c"},
        "pocket": {"winner": "unassigned"},
    }
    assert expected["mrtrix_first_entry"] == {
        "S1": {"winner": "target_a"},
        "S2": {"winner": "target_b", "positive": ["target_c"]},
        "S3": {"winner": "target_c"},
        "pocket": {"winner": "unassigned"},
    }
    assert expected["mrtrix_traversal"] == {
        "S1": {"positive": ["target_a", "target_b"], "min_ratio": {"target_b_over_target_a": 0.5}},
        "S2": {"winner": "target_b", "positive": ["target_c"]},
        "S3": {"winner": "target_c"},
        "pocket": {"winner": "unassigned"},
    }
    assert expected["contrast"] == {
        "zone1_b_traversal_over_first_entry_min": 5.0,
        "zone1_b_over_a_first_entry_max": 0.1,
    }


def test_zone_tubes_meet_their_targets_as_designed(phantom_module):
    geometry = phantom_module.build_phantom()
    full = geometry["full"]
    tubes = geometry["full_tube"]

    assert (full["target_a"] & tubes["zone1"]).any()
    assert not (full["target_a"] & tubes["zone2_main"]).any()
    assert (full["target_b"] & tubes["zone1"]).any()
    assert (full["target_b"] & tubes["zone2_main"]).any()
    assert (full["target_c"] & tubes["zone2_secondary"]).any()
    assert (full["target_c"] & tubes["zone3"]).any()


def test_zone1_tube_crosses_a_then_b_and_ends_two_voxels_inside_b(phantom_module):
    numpy = pytest.importorskip("numpy")
    geometry = phantom_module.build_phantom()
    left = geometry["left"]
    g = phantom_module.GEOMETRY
    tube = left["tube_zone1"]

    ys_a = numpy.argwhere(tube & left["target_a"])[:, 1]
    ys_b = numpy.argwhere(tube & left["target_b"])[:, 1]
    # The tube runs along +y. It enters A at A's posterior face and B at B's
    # posterior face, so A's first voxel must come first.
    assert ys_a.min() == g["target_a"][1][0]
    assert ys_b.min() == g["target_b"][1][0]
    assert ys_a.min() < ys_b.min()
    # B's far (anterior) face is its last y index; the tube stops END_INSET short.
    far_face_b = g["target_b"][1][1] - 1
    assert ys_b.max() == far_face_b - phantom_module.END_INSET


def test_zone2_main_tube_ends_two_voxels_inside_b(phantom_module):
    numpy = pytest.importorskip("numpy")
    geometry = phantom_module.build_phantom()
    left = geometry["left"]
    g = phantom_module.GEOMETRY

    ys_b = numpy.argwhere(left["tube_zone2_main"] & left["target_b"])[:, 1]
    assert ys_b.max() == (g["target_b"][1][1] - 1) - phantom_module.END_INSET


def test_lateral_tubes_end_two_voxels_inside_c(phantom_module):
    numpy = pytest.importorskip("numpy")
    geometry = phantom_module.build_phantom()
    left = geometry["left"]
    g = phantom_module.GEOMETRY

    # C's far (lateral) face is its first x index; the tube stops END_INSET in.
    far_face_c = g["target_c"][0][0]
    for name in ("zone2_secondary", "zone3"):
        xs_c = numpy.argwhere(left[f"tube_{name}"] & left["target_c"])[:, 0]
        assert xs_c.min() == far_face_c + phantom_module.END_INSET, name


def test_zone2_crossing_is_wide_angle_and_probtrackx_compatible_with_separate_lateral_bundles(
    phantom_module,
):
    import numpy as np

    geometry = phantom_module.build_phantom()
    assert phantom_module.MIN_AXIS_ANGLE_DEG == 60.0
    # 64.80 deg >= 60 deg (single-shell CSD separation) and < 78.46 deg (FSL --cthr=0.2).
    assert geometry["axis_angle_deg"] == pytest.approx(64.80, abs=0.01)
    assert 60.0 <= geometry["axis_angle_deg"] < np.degrees(np.arccos(0.2))
    expected_lat = np.array([-8.5, -4.0, 0.0]) / np.linalg.norm([-8.5, -4.0, 0.0])
    for hemisphere, x_sign in (("left", 1.0), ("right", -1.0)):
        side = geometry[hemisphere]
        np.testing.assert_array_equal(side["unit_zone1"], [0.0, 1.0, 0.0])
        np.testing.assert_array_equal(side["unit_zone2_main"], [0.0, 1.0, 0.0])
        expected_branch = expected_lat * np.array([x_sign, 1.0, 1.0])
        for name in ("zone2_secondary", "zone3"):
            np.testing.assert_allclose(side[f"unit_{name}"], expected_branch, rtol=0.0, atol=1e-12)
        # Outside S2, the secondary branch must be pure single-fibre (no competing y-fibre).
        outside_s2_branch = side["tube_zone2_secondary"] & ~side["S2"]
        assert outside_s2_branch.any()
        assert np.all(side["frac1"][outside_s2_branch] == 1.0)
        assert np.all(side["frac2"][outside_s2_branch] == 0.0)
        # Four-voxel centreline separation, with no overlapping tube voxels.
        z2 = np.argwhere(side["tube_zone2_secondary"])[:, 2]
        z3 = np.argwhere(side["tube_zone3"])[:, 2]
        assert z3.mean() - z2.mean() >= 4
        assert z2.max() < z3.min()
        assert not (side["tube_zone2_secondary"] & side["tube_zone3"]).any()
    # Four full isotropic columns between all medial seed faces and midline in both hemispheres.
    left = geometry["left"]
    right = geometry["right"]
    x0 = np.argwhere(left["seed"])[:, 0].max() + 1
    x1 = phantom_module.GEOMETRY["midline"][0]
    assert x1 - x0 >= 4
    assert not geometry["fibre_mask"][x0:x1].any()
    assert not geometry["exclusion"][x0:x1].any()

    rx0 = phantom_module.GEOMETRY["midline"][1]
    rx1 = np.argwhere(right["seed"])[:, 0].min()
    assert rx1 - rx0 >= 4
    assert not geometry["fibre_mask"][rx0:rx1].any()
    assert not geometry["exclusion"][rx0:rx1].any()


def test_generator_rejects_a_target_that_lies_on_the_zone2_path(
    tmp_path, phantom_module, monkeypatch
):
    # Stretch A upward until it meets the S2 main tube as well as S1's tube.
    monkeypatch.setitem(phantom_module.GEOMETRY, "target_a", ((10, 16), (21, 24), (5, 12)))
    with pytest.raises(ValueError, match="zone 2 main tube"):
        phantom_module.write_outputs(tmp_path / "a_on_s2", seed=20260804)


def test_generator_rejects_a_pocket_shell_with_a_gap(tmp_path, phantom_module, monkeypatch):
    # Dropping the top shell layer lets the pocket leak through 26-connectivity.
    monkeypatch.setitem(phantom_module.GEOMETRY, "pocket_shell_box", ((10, 15), (14, 18), (18, 20)))
    with pytest.raises(ValueError, match="not enclosed"):
        phantom_module.write_outputs(tmp_path / "leaky", seed=20260804)


def test_generator_rejects_a_tube_that_touches_the_pocket_shell(
    tmp_path, phantom_module, monkeypatch
):
    # Raising the shell's floor brings it next to the zone 3 tube.
    monkeypatch.setitem(phantom_module.GEOMETRY, "pocket_shell_box", ((10, 15), (14, 18), (17, 21)))
    with pytest.raises(ValueError, match="touches the pocket or its shell"):
        phantom_module.write_outputs(tmp_path / "touching", seed=20260804)


def test_generator_rejects_overlapping_targets(tmp_path, phantom_module, monkeypatch):
    # A stretched forward into B's slab. No tube end point depends on A's box, so
    # only target exclusivity breaks.
    monkeypatch.setitem(phantom_module.GEOMETRY, "target_a", ((10, 16), (21, 31), (5, 9)))
    with pytest.raises(ValueError, match="targets overlap"):
        phantom_module.write_outputs(tmp_path / "overlap", seed=20260804)


def test_generator_rejects_a_structure_that_crosses_the_midline(
    tmp_path, phantom_module, monkeypatch
):
    monkeypatch.setitem(phantom_module.GEOMETRY, "target_a", ((10, 22), (21, 24), (5, 9)))
    with pytest.raises(ValueError, match="crosses the midline"):
        phantom_module.write_outputs(tmp_path / "midline", seed=20260804)


def test_generator_rejects_zone2_fibres_that_are_too_parallel(
    tmp_path, phantom_module, monkeypatch
):
    import numpy as np

    original = phantom_module._build_left_hemisphere

    def acute_crossing():
        left = original()
        # Antipodally symmetric axes at 59 degrees violate the 60-degree floor.
        angle = np.deg2rad(59.0)
        left["unit_zone2_secondary"] = np.array([-np.sin(angle), np.cos(angle), 0.0])
        return left

    monkeypatch.setattr(phantom_module, "_build_left_hemisphere", acute_crossing)
    with pytest.raises(ValueError, match="apart"):
        phantom_module.write_outputs(tmp_path / "parallel", seed=20260804)


def test_generator_rejects_insufficient_lateral_bundle_separation(phantom_module, monkeypatch):
    monkeypatch.setitem(phantom_module.GEOMETRY["seed_z"], "S3", (13, 16))
    with pytest.raises(ValueError, match="lateral bundle centreline separation"):
        phantom_module.build_phantom()


def test_generator_rejects_insufficient_midline_clearance(phantom_module, monkeypatch):
    monkeypatch.setitem(phantom_module.GEOMETRY, "seed_x", (12, 16))
    with pytest.raises(ValueError, match="midline clearance"):
        phantom_module.build_phantom()


def test_generator_rejects_anisotropic_midline_clearance(phantom_module, monkeypatch):
    original = phantom_module._build_left_hemisphere

    def contaminated_clearance():
        left = original()
        left["frac1"][15, 15, 11] = 1.0
        left["dir1"][:, 15, 15, 11] = [1.0, 0.0, 0.0]
        return left

    monkeypatch.setattr(phantom_module, "_build_left_hemisphere", contaminated_clearance)
    with pytest.raises(ValueError, match="midline clearance.*isotropic"):
        phantom_module.build_phantom()


def test_generator_rejects_a_gradient_that_is_not_full_rank(
    tmp_path, phantom_module, monkeypatch
):
    monkeypatch.setattr(phantom_module, "N_DIRECTIONS", 40)
    with pytest.raises(ValueError, match="rank"):
        phantom_module.write_outputs(tmp_path / "rank", seed=20260804)


def test_generator_rejects_a_brain_mask_that_misses_structures(
    tmp_path, phantom_module, monkeypatch
):
    monkeypatch.setitem(phantom_module.GEOMETRY, "brain", ((1, 20), (1, 31), (2, 22)))
    with pytest.raises(ValueError, match="brain mask does not cover"):
        phantom_module.write_outputs(tmp_path / "brain", seed=20260804)


def test_generator_rejects_a_ventricle_that_overlaps_a_seed(
    tmp_path, phantom_module, monkeypatch
):
    monkeypatch.setitem(phantom_module.GEOMETRY, "ventricle", ((11, 15), (14, 18), (10, 15)))
    with pytest.raises(ValueError, match="ventricle overlaps"):
        phantom_module.write_outputs(tmp_path / "ventricle", seed=20260804)


def test_demo_requires_and_verifies_target_level_parcellations():
    config = yaml.safe_load((ROOT / "demo/config_demo.yaml").read_text())
    assert config["connectivity_parcellation"]["enabled"] is True
    assert config["connectivity_parcellation"]["level"] == "target"

    verifier = (ROOT / "demo/verify_demo.py").read_text()
    assert "target_manifest.tsv" in verifier
    assert "target_parcellation_provenance.json" in verifier
    assert "upstream_receipts" in verifier
    assert "_targets_indexed_voxels.nii.gz" in verifier
    assert 'Path(f"{args.demo_dir}_out")' in verifier


def test_five_tt_image_is_a_crisp_5tt_on_the_t1_grid(phantom):
    """`5ttcheck` rules: 5 volumes, fractions in [0, 1] summing to 1 in the brain, 0 outside."""
    import nibabel as nib
    import numpy as np

    destination, manifest = phantom
    assert manifest["five_tt"] == "5TT.nii.gz"
    five_tt = nib.load(destination / "5TT.nii.gz")
    t1 = nib.load(destination / "T1.nii.gz")
    assert five_tt.shape == t1.shape + (5,)
    assert np.allclose(five_tt.affine, t1.affine)
    data = np.asarray(five_tt.dataobj)
    brain = np.asarray(nib.load(destination / "nodif_brain_mask.nii.gz").dataobj) > 0
    total = data.sum(axis=-1)
    assert set(np.unique(data)) <= {0.0, 1.0}
    assert np.all(total[brain] == 1.0)
    assert np.all(total[~brain] == 0.0)
    # Sub-cortical grey matter and pathological tissue are empty: the phantom has neither.
    assert not data[..., 1].any() and not data[..., 4].any()
    # The tissue layout is the one of the T1 contrast: fibre tissue is the bright class.
    t1_data = np.asarray(t1.dataobj)
    wm = data[..., 2] > 0
    assert wm.sum() == manifest["fibre_voxels"]
    assert t1_data[wm].mean() > t1_data[data[..., 0] > 0].mean() > t1_data[data[..., 3] > 0].mean()


def test_multibackend_template_files_match_t1_and_dilated_brain_mask(phantom, phantom_module):
    import nibabel as nib
    import numpy as np

    destination, manifest = phantom
    assert manifest["templates"] == list(EXPECTED_TEMPLATE_FILES)
    actual_templates = sorted(
        str(p.relative_to(destination))
        for p in (destination / "template").iterdir()
        if p.is_file()
    )
    assert actual_templates == list(EXPECTED_TEMPLATE_FILES)

    t1_img = nib.load(destination / "T1.nii.gz")
    t1 = np.asarray(t1_img.dataobj)
    assert t1.dtype == np.float32
    brain = np.asarray(nib.load(destination / "nodif_brain_mask.nii.gz").dataobj) > 0
    expected_brain_t1 = (t1 * brain).astype(np.float32)
    expected_dilated = phantom_module._dilate26(brain).astype(np.uint8)

    # Dilated mask strictly grows the brain mask while staying binary uint8.
    assert np.all(expected_dilated[brain] == 1)
    assert int(expected_dilated.sum()) > int(brain.sum())
    assert set(np.unique(expected_dilated)) == {0, 1}

    for relative in (
        "input/demo/base/T1.nii.gz",
        "template/template_T1.nii.gz",
        "template/T_template0.nii.gz",
        "template/MNI152_T1_1mm.nii.gz",
        "template/MNI152_T1_2mm.nii.gz",
    ):
        img = nib.load(destination / relative)
        arr = np.asarray(img.dataobj)
        assert arr.dtype == np.float32, relative
        assert np.allclose(img.affine, t1_img.affine), relative
        np.testing.assert_array_equal(arr, t1, err_msg=relative)

    for relative in (
        "template/T_template0_BrainCerebellum.nii.gz",
        "template/MNI152_T1_1mm_brain.nii.gz",
        "template/MNI152_T1_2mm_brain.nii.gz",
    ):
        img = nib.load(destination / relative)
        arr = np.asarray(img.dataobj)
        assert arr.dtype == np.float32, relative
        assert np.allclose(img.affine, t1_img.affine), relative
        np.testing.assert_array_equal(arr, expected_brain_t1, err_msg=relative)

    for relative in (
        "template/template_brain_mask.nii.gz",
        "template/T_template0_BrainCerebellumMask.nii.gz",
        "template/MNI152_T1_1mm_brain_mask.nii.gz",
        "template/MNI152_T1_2mm_brain_mask.nii.gz",
    ):
        img = nib.load(destination / relative)
        arr = np.asarray(img.dataobj)
        assert arr.dtype == np.uint8, relative
        assert np.allclose(img.affine, t1_img.affine), relative
        np.testing.assert_array_equal(arr, brain.astype(np.uint8), err_msg=relative)

    for relative in (
        "template/MNI152_T1_1mm_brain_mask_dil.nii.gz",
        "template/MNI152_T1_2mm_brain_mask_dil.nii.gz",
    ):
        img = nib.load(destination / relative)
        arr = np.asarray(img.dataobj)
        assert arr.dtype == np.uint8, relative
        assert np.allclose(img.affine, t1_img.affine), relative
        np.testing.assert_array_equal(arr, expected_dilated, err_msg=relative)


def test_t1_has_crisp_spatially_flat_three_class_contrast_and_zero_background(
    phantom, phantom_module
):
    import nibabel as nib
    import numpy as np

    destination, _ = phantom
    t1 = np.asarray(nib.load(destination / "T1.nii.gz").dataobj, dtype=np.float64)
    five_tt = np.asarray(nib.load(destination / "5TT.nii.gz").dataobj)
    brain = np.asarray(nib.load(destination / "nodif_brain_mask.nii.gz").dataobj) > 0

    fibre_wm = five_tt[..., 2] > 0
    csf = five_tt[..., 3] > 0
    wm = phantom_module._structural_wm_mask(fibre_wm, csf, brain)
    gm = brain & ~csf & ~wm

    # Every fibre-tract voxel lies inside the symmetric cerebral WM core (~40-50% of brain).
    assert not (fibre_wm & ~wm).any()
    assert 0.35 <= wm.sum() / brain.sum() <= 0.55

    # Background outside brain is strictly 0; brain interior is finite and positive.
    assert np.all(t1[~brain] == 0.0)
    assert np.all(np.isfinite(t1))
    assert np.all(t1[brain] > 0.0)

    # Crisp 3-class histogram separation (~150 CSF, ~600 GM, ~900 WM) with non-zero noise variance.
    assert 140.0 <= t1[csf].mean() <= 160.0
    assert 590.0 <= t1[gm].mean() <= 610.0
    assert 890.0 <= t1[wm].mean() <= 910.0
    assert t1[csf].std() > 2.0
    assert t1[gm].std() > 3.0
    assert t1[wm].std() > 3.0
    assert t1[csf].max() < 300.0 < t1[gm].min()
    assert t1[gm].max() < 750.0 < t1[wm].min()

    # Deterministic noiseless T1 must be mirror-symmetric and spatially flat within
    # each tissue class so N4BiasFieldCorrection fits a flat unit field and does not
    # induce non-linear SyN warping against the template.
    geometry = phantom_module.build_phantom()
    clean_t1 = phantom_module.synthesize_t1(
        geometry["fibre_mask"],
        geometry["full"]["ventricle"],
        geometry["brain"],
        np.random.default_rng(0),
        noise_sigma=0.0,
    )
    assert np.all(clean_t1[~brain] == 0.0)
    np.testing.assert_allclose(clean_t1, clean_t1[::-1], rtol=0.0, atol=1e-6)
    assert np.all(clean_t1[csf] == phantom_module.T1_CSF)
    assert np.all(clean_t1[gm] == phantom_module.T1_GM)
    assert np.all(clean_t1[wm] == phantom_module.T1_WM)


def test_manifest_geometry_boxes_reconstruct_all_masks_and_invariants(
    phantom, phantom_module
):
    import nibabel as nib
    import numpy as np

    destination, manifest = phantom
    geo = manifest["geometry"]
    assert geo["axis_angle_deg"] == 64.8
    assert geo["min_axis_angle_deg"] == 60.0
    assert geo["lateral_centreline_separation_voxels"] >= 4.0
    assert geo["midline_clearance_voxels"] >= 4

    boxes = geo["boxes"]
    five_tt = np.asarray(nib.load(destination / "5TT.nii.gz").dataobj)
    csf = five_tt[..., 3] > 0
    brain = _mask(destination, "nodif_brain_mask.nii.gz")
    exclusion = _mask(destination, "masks/avoid/exclusion_midline.nii.gz")

    np.testing.assert_array_equal(phantom_module._box(boxes["brain"]), brain)

    expected_exclusion = phantom_module._box(boxes["midline"])
    expected_csf = np.zeros(phantom_module.SHAPE, dtype=bool)
    for hemisphere in ("left", "right"):
        hboxes = boxes[hemisphere]
        for zone_name in ("S1", "S2", "S3", "pocket"):
            zone_mask = np.zeros(phantom_module.SHAPE, dtype=bool)
            for i, j, k in manifest["zones"][hemisphere][zone_name]:
                zone_mask[i, j, k] = True
            np.testing.assert_array_equal(phantom_module._box(hboxes[zone_name]), zone_mask)
        for target_name in TARGETS:
            np.testing.assert_array_equal(
                phantom_module._box(hboxes[target_name]),
                _target_mask(destination, hemisphere, target_name),
            )
        pocket_mask = phantom_module._box(hboxes["pocket"])
        shell_mask = phantom_module._box(hboxes["pocket_shell_box"]) & ~pocket_mask
        expected_exclusion |= shell_mask
        expected_csf |= phantom_module._box(hboxes["ventricle"])

    np.testing.assert_array_equal(expected_exclusion, exclusion)
    np.testing.assert_array_equal(expected_csf, csf)
    assert geo["exclusion_voxels"] == int(exclusion.sum())


def test_generator_rejects_cross_axis_target_tube_contamination(
    phantom_module, monkeypatch
):
    original = phantom_module._build_left_hemisphere

    def c_touches_anterior_tube():
        left = original()
        left["target_c"] = left["target_c"].copy()
        left["target_c"][12, 22, 11] = True
        return left

    monkeypatch.setattr(phantom_module, "_build_left_hemisphere", c_touches_anterior_tube)
    with pytest.raises(ValueError, match="target_c"):
        phantom_module.build_phantom()

