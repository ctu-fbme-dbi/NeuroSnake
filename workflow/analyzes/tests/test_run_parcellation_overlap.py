import sys
import csv
import json
import shutil
import subprocess
import numpy as np
import nibabel as nib
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_parcellation_overlap as rpo


def _w(p, arr):
    nib.save(nib.Nifti1Image(arr.astype(np.float32), np.eye(4)), str(p))


def _w_mif(p, arr):
    """Write a real .mif via mrconvert (skips the test if mrconvert is absent)."""
    tmp_nii = Path(p).with_suffix(".nii.gz")
    _w(tmp_nii, arr)
    subprocess.run(["mrconvert", str(tmp_nii), str(p), "-force", "-quiet"], check=True)
    tmp_nii.unlink()


def test_pairwise_identical(tmp_path):
    eng = tmp_path / "S1" / "fsl_tract"
    motor = np.zeros((4, 1, 1))
    motor[0:2] = 9
    occ = np.zeros((4, 1, 1))
    occ[2:4] = 9
    for meth in ["left_ants_competitive", "left_fsl_competitive"]:
        rd = eng / f"tractography_ct_{meth}_results"
        rd.mkdir(parents=True)
        alg, mode = meth.split("_")[1], meth.split("_")[2]
        td = eng / f"tractography_st_left_thalamus_{alg}_{mode}"
        td.mkdir(parents=True)
        _w(td / "seeds_to_mask_motor_L_from_mni_in_DWI_x_thr.nii.gz", motor)
        _w(td / "seeds_to_mask_occipital_L_from_mni_in_DWI_x_thr.nii.gz", occ)
    out = tmp_path / "out.csv"
    engines = [
        {
            "engine": "fsl",
            "engine_subdir": "fsl_tract",
            "target_map_dir_template": "{base}/{subj}/{engine_subdir}/tractography_st_{hemi}_thalamus_{alg}_{mode}",
            "allow_filename_inference": True,
        }
    ]
    rows = rpo.run(
        subjects_base=str(tmp_path),
        subject_ids=["S1"],
        engines=engines,
        hemispheres=["left"],
        out_csv=str(out),
    )
    rows = list(csv.DictReader(open(out)))
    dices = [r for r in rows if r["metric"] == "dice"]
    assert dices and all(float(r["value"]) == 1.0 for r in dices)
    # exactly one method pair (ants vs fsl), within the single engine
    pairs = {(r["engine_a"], r["method_a"], r["engine_b"], r["method_b"]) for r in rows}
    assert len(pairs) == 1
    # never a self-pair
    assert not any(
        r["engine_a"] == r["engine_b"] and r["method_a"] == r["method_b"] for r in rows
    )
    # schema sanity
    assert set(rows[0].keys()) == set(rpo.SCHEMA)
    assert all(r["object_type"] == "parcellation" for r in rows)


def test_cross_engine_pair(tmp_path):
    """Two engines exposing the SAME identical parcellation must produce a
    cross-engine pair (engine_a != engine_b) with dice 1.0, and no self-pair."""
    motor = np.zeros((4, 1, 1))
    motor[0:2] = 9
    occ = np.zeros((4, 1, 1))
    occ[2:4] = 9

    # FSL engine: one method left_ants_competitive
    fsl = tmp_path / "S1" / "fsl_tract"
    (fsl / "tractography_ct_left_ants_competitive_results").mkdir(parents=True)
    td_fsl = fsl / "tractography_st_left_thalamus_ants_competitive"
    td_fsl.mkdir(parents=True)
    _w(td_fsl / "seeds_to_mask_motor_L_from_mni_in_DWI_x_thr.nii.gz", motor)
    _w(td_fsl / "seeds_to_mask_occipital_L_from_mni_in_DWI_x_thr.nii.gz", occ)

    # MRtrix engine: one method left_ants_competitive with same target names
    mrt = tmp_path / "S1" / "mrtrix_tract_st"
    md = mrt / "left_ants_competitive_results"
    md.mkdir(parents=True)
    td_mrt = mrt / "left_ants_competitive"
    td_mrt.mkdir(parents=True)
    # MRtrix names strip ^density_ and _seeded$; choose stems that match the
    # FSL target names (mask_motor_L / mask_occipital_L) so labels align by name.
    if shutil.which("mrconvert") is None:
        pytest.skip("mrconvert (MRtrix3) not on PATH — cannot build .mif fixtures")
    _w_mif(td_mrt / "density_mask_motor_L_seeded.mif", motor)
    _w_mif(td_mrt / "density_mask_occipital_L_seeded.mif", occ)

    engines = [
        {
            "engine": "fsl",
            "engine_subdir": "fsl_tract",
            "target_map_dir_template": "{base}/{subj}/{engine_subdir}/tractography_st_{hemi}_thalamus_{alg}_{mode}",
            "allow_filename_inference": True,
        },
        {
            "engine": "mrtrix",
            "engine_subdir": "mrtrix_tract_st",
            "target_map_dir_template": "{base}/{subj}/{engine_subdir}/{method_id}",
            "allow_filename_inference": True,
        },
    ]
    out = tmp_path / "out.csv"
    rpo.run(
        subjects_base=str(tmp_path),
        subject_ids=["S1"],
        engines=engines,
        hemispheres=["left"],
        out_csv=str(out),
    )
    rows = list(csv.DictReader(open(out)))

    cross = [r for r in rows if r["engine_a"] != r["engine_b"]]
    assert cross, "expected at least one cross-engine pair"
    cross_dice = [r for r in cross if r["metric"] == "dice"]
    assert cross_dice and all(float(r["value"]) == 1.0 for r in cross_dice)
    # no method ever paired with itself
    assert not any(
        r["engine_a"] == r["engine_b"] and r["method_a"] == r["method_b"] for r in rows
    )


def test_canonical_artifact_discovery_includes_fsl_without_results_dir(
    tmp_path, monkeypatch
):
    labels = np.asarray([1, 2], dtype=np.int16).reshape(2, 1, 1)
    states = np.full(labels.shape, rpo.AssignmentState.ASSIGNED, dtype=np.uint8)
    image = nib.Nifti1Image(labels, np.eye(4))
    loaded = []

    for engine in ("fsl", "mrtrix"):
        artifact = (
            tmp_path
            / "S1"
            / "target_parcellation"
            / engine
            / "left_ants_competitive"
        )
        artifact.mkdir(parents=True)

    def fake_load(path, _loader, hemisphere):
        loaded.append(Path(path))
        assert hemisphere == "left"
        return labels, image, {1: "motor", 2: "visual"}, states

    monkeypatch.setattr(rpo.pio, "load_target_parcellation_artifact", fake_load)
    engines = [
        {
            "engine": engine,
            "engine_subdir": f"{engine}_tract",
            "parcellation_artifact_template": (
                "{base}/{subj}/target_parcellation/{engine}/{method_id}"
            ),
        }
        for engine in ("fsl", "mrtrix")
    ]
    rows = rpo.run(tmp_path, ["S1"], engines, ["left"])

    assert len(loaded) == 2
    assert {path.parts[-2] for path in loaded} == {"fsl", "mrtrix"}
    assert rows
    assert {
        (row["engine_a"], row["engine_b"])
        for row in rows
    } == {("fsl", "mrtrix")}
    assert all(
        row["value"] == 1.0 for row in rows if row["metric"] == "dice"
    )


def test_reversed_local_labels_are_canonicalized_and_artifacts_are_complete(
    tmp_path, monkeypatch
):
    image = nib.Nifti1Image(np.zeros((5, 1, 1), dtype=np.int16), np.eye(4))
    pool = [
        {
            "engine": "fsl",
            "method_id": "left_ants_competitive",
            "label": np.asarray([1, 2, 0, 1, 2], dtype=np.int16).reshape(5, 1, 1),
            "assignment_state": np.asarray(
                [
                    rpo.AssignmentState.ASSIGNED,
                    rpo.AssignmentState.ASSIGNED,
                    rpo.AssignmentState.NO_SIGNAL,
                    rpo.AssignmentState.ASSIGNED,
                    rpo.AssignmentState.ASSIGNED,
                ],
                dtype=np.uint8,
            ).reshape(5, 1, 1),
            "img": image,
            "name_map": {1: "motor", 2: "visual"},
        },
        {
            "engine": "mrtrix",
            "method_id": "left_ants_competitive",
            "label": np.asarray([2, 1, 0, 2, 1], dtype=np.int16).reshape(5, 1, 1),
            "assignment_state": np.asarray(
                [
                    rpo.AssignmentState.ASSIGNED,
                    rpo.AssignmentState.ASSIGNED,
                    rpo.AssignmentState.NO_SIGNAL,
                    rpo.AssignmentState.ASSIGNED,
                    rpo.AssignmentState.ASSIGNED,
                ],
                dtype=np.uint8,
            ).reshape(5, 1, 1),
            "img": image,
            "name_map": {1: "visual", 2: "motor"},
        },
    ]
    monkeypatch.setattr(rpo, "_build_pool", lambda *_args, **_kwargs: pool)
    artifact_root = tmp_path / "disagreement"
    rows = rpo.run(
        subjects_base=tmp_path,
        subject_ids=["S1"],
        engines=[],
        hemispheres=["left"],
        disagreement_dir=artifact_root,
    )

    dice = [row for row in rows if row["metric"] == "dice"]
    assert dice and all(row["value"] == 1.0 for row in dice)
    pair_dir = next((artifact_root / "S1" / "left").iterdir())
    disagreement = np.asarray(nib.load(pair_dir / "disagreement.nii.gz").dataobj)
    assert set(np.unique(disagreement)) == {0, 4}
    codebook = json.loads((pair_dir / "codebook.json").read_text())
    assert codebook["transition_counts"]["0"] == 1
    assert codebook["transition_counts"]["4"] == 4
    assert codebook["typed_transition"]["contract_version"] == (
        "neurosnake-typed-label-transition-v1"
    )
    assert (pair_dir / "typed_disagreement.nii.gz").is_file()
    assert (pair_dir / "typed_confusion.tsv").is_file()
    with (pair_dir / "confusion.tsv").open() as handle:
        confusion = list(csv.DictReader(handle, delimiter="\t"))
    assert sum(int(row["count"]) for row in confusion) == 5
    with (pair_dir / "typed_confusion.tsv").open() as handle:
        typed_confusion = list(csv.DictReader(handle, delimiter="\t"))
    assert sum(int(row["count"]) for row in typed_confusion) == 5


def test_driver_requires_declared_resampling_policy(tmp_path, monkeypatch):
    labels_a = np.zeros((5, 1, 1), dtype=np.int16)
    labels_b = np.zeros_like(labels_a)
    labels_a[1] = 1
    labels_b[2] = 1
    affine_a = np.eye(4)
    affine_a[0, 3] = 1.0
    pool = [
        {
            "engine": "fsl",
            "method_id": "a",
            "label": labels_a,
            "img": nib.Nifti1Image(labels_a, affine_a),
            "name_map": {1: "motor"},
        },
        {
            "engine": "mrtrix",
            "method_id": "b",
            "label": labels_b,
            "img": nib.Nifti1Image(labels_b, np.eye(4)),
            "name_map": {1: "motor"},
        },
    ]
    monkeypatch.setattr(rpo, "_build_pool", lambda *_args, **_kwargs: pool)

    with pytest.raises(ValueError, match="auto_resample is disabled"):
        rpo.run(tmp_path, ["S1"], [], ["left"])
    with pytest.raises(ValueError, match="resample_reference='a'"):
        rpo.run(
            tmp_path,
            ["S1"],
            [],
            ["left"],
            auto_resample=True,
        )

    rows = rpo.run(
        tmp_path,
        ["S1"],
        [],
        ["left"],
        auto_resample=True,
        resample_reference="a",
        resample_reason="known-coordinate test",
    )
    dice = [row for row in rows if row["metric"] == "dice"]
    assert dice and dice[0]["value"] == 1.0
    assert all(row["resampled"] for row in rows)
    assert {row["resample_reason"] for row in rows} == {"known-coordinate test"}
