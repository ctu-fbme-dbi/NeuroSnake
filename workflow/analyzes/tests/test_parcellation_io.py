import csv
import json
import sys
import textwrap
from pathlib import Path

import pytest

WORKFLOW_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKFLOW_ROOT / "scripts"))
sys.path.insert(0, str(WORKFLOW_ROOT / "analyzes"))
import parcellation_io as pio  # noqa: E402
from neurosnake.labels import AssignmentState  # noqa: E402
from neurosnake.fsl_provenance import (  # noqa: E402
    build_fsl_probtrackx_argv,
    build_fsl_identity,
    capture_fsl_probtrackx_input_state,
    write_fsl_probtrackx_receipt,
)
from build_target_parcellation import build_target_parcellation  # noqa: E402


def _write_nifti(path, values):
    import nibabel as nib
    import numpy as np

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values, dtype=np.float32).reshape(3, 1, 1)
    nib.save(nib.Nifti1Image(array, np.eye(4)), path)


def _nifti_loader(path):
    import nibabel as nib
    import numpy as np

    image = nib.load(path)
    return np.asarray(image.dataobj), image


def _load_weighted_target(artifact):
    return pio.load_target_parcellation_artifact(
        artifact,
        _nifti_loader,
        "left",
        expected_random_seed=42,
    )


def _build_weighted_fsl_target_artifact(tmp_path):
    subject_root = tmp_path / "S1"
    result_dir = (
        subject_root
        / "fsl_tract"
        / "tractography_st_left_ants_competitive_weight-unit_results"
    )
    run_dir = (
        subject_root
        / "fsl_tract"
        / "tractography_st_left_ants_competitive_weight-unit"
    )
    target_dir = subject_root / "masks_dwi" / "target_left" / "thalamus"
    result_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    seed = subject_root / "masks_dwi" / "seed_masks" / "seed_left.nii.gz"
    avoid = subject_root / "masks_dwi" / "exclusion_masks" / "avoid.nii.gz"
    brain = subject_root / "masks" / "brain.nii.gz"
    _write_nifti(seed, [1.0, 1.0, 1.0])
    _write_nifti(avoid, [0.0, 0.0, 0.0])
    _write_nifti(brain, [1.0, 1.0, 1.0])
    target_paths = []
    raw_maps = []
    for target_id, values in (
        ("motor", [0.0, 8.0, 1.0]),
        ("visual", [0.0, 2.0, 9.0]),
    ):
        target = target_dir / f"mask_{target_id}_L.nii.gz"
        raw_map = run_dir / f"seeds_to_{target.name}"
        _write_nifti(target, [1.0, 1.0, 1.0])
        _write_nifti(raw_map, values)
        target_paths.append(target)
        raw_maps.append(raw_map)
    target_list = subject_root / "fsl_tract" / "targets" / "left_ants_targets.txt"
    target_list.parent.mkdir(parents=True)
    target_list.write_text("".join(f"{path}\n" for path in target_paths))
    target_map = target_list.with_name("left_ants_target_map.tsv")
    target_map.write_text(
        "seed_basename\tcompartment\ttarget_path\n"
        + "".join(
            f"seeds_to_{path.name}\tthalamus\t{path}\n"
            for path in target_paths
        )
    )
    output_seeds = run_dir / "output_seeds.txt"
    output_seeds.write_text("".join(f"{path}\n" for path in raw_maps))
    bedpostx = subject_root / "bedpostx_gpu"
    bedpostx.mkdir()
    (bedpostx / "merged_f1samples.nii.gz").write_bytes(b"bedpostx")
    producer_receipt = result_dir / "fsl_probtrackx_receipt.json"
    identity = build_fsl_identity(
        subject="S1",
        hemisphere="left",
        registration_backend="ants",
        tractography_type="st",
        mode="competitive",
        mode_suffix="_competitive_weight-unit",
        connectivity_weighting="unit",
        raw_unit="probtrackx_unit_sample_contribution",
        compartment_scope="all",
    )
    source_state_pre = capture_fsl_probtrackx_input_state(
        artifact_root=subject_root,
        target_list_path=target_list,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bedpostx,
        target_map_path=target_map,
    )
    probtrackx_argv = build_fsl_probtrackx_argv(
        artifact_root=subject_root,
        random_seed=42,
        weighting="unit",
        run_dir=run_dir,
        target_list_path=target_list,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bedpostx,
    )
    write_fsl_probtrackx_receipt(
        producer_receipt,
        artifact_root=subject_root,
        identity=identity,
        configured_compartments=["thalamus"],
        random_seed=42,
        run_dir=run_dir,
        output_seeds_path=output_seeds,
        target_list_path=target_list,
        map_paths=raw_maps,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bedpostx,
        source_state_pre=source_state_pre,
        probtrackx_argv=probtrackx_argv,
        target_map_path=target_map,
    )
    artifact = (
        subject_root
        / "target_parcellation"
        / "fsl"
        / "left_ants_competitive_weight-unit"
    )
    build_target_parcellation(
        raw_map_paths=raw_maps,
        target_rows=[
            {
                "compartment": "thalamus",
                "source_target_id": "motor",
                "comparison_target_id": "motor",
                "source_mask_path": "/source/motor.nii.gz",
            },
            {
                "compartment": "thalamus",
                "source_target_id": "visual",
                "comparison_target_id": "visual",
                "source_mask_path": "/source/visual.nii.gz",
            },
        ],
        seed_mask_path=seed,
        out_dir=artifact,
        hemisphere="left",
        engine="fsl",
        registration_backend="ants",
        mode="competitive",
        subject="S1",
        connectivity_weighting="unit",
        raw_unit="probtrackx_unit_sample_contribution",
        upstream_evidence=[
            ("upstream:fsl_producer_receipt", producer_receipt)
        ],
        random_seed=42,
    )
    return artifact


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _build_legacy_v2_target_artifact(artifact):
    import nibabel as nib
    import numpy as np

    artifact.mkdir(parents=True)
    (artifact / ".complete").write_text("ok\n")
    (artifact / "target_manifest.tsv").write_text(
        "manifest_schema_version\tcomparison_target_id\tindex\tlabel_level\t"
        "assignment_contract_version\n"
        "neurosnake-target-manifest-v2\tmotor\t1\ttarget\t"
        "neurosnake-categorical-assignment-v1\n"
        "neurosnake-target-manifest-v2\tvisual\t2\ttarget\t"
        "neurosnake-categorical-assignment-v1\n"
    )
    labels = np.asarray([0, 1, 2], dtype=np.int16).reshape(3, 1, 1)
    states = np.asarray(
        [
            AssignmentState.NO_SIGNAL,
            AssignmentState.ASSIGNED,
            AssignmentState.ASSIGNED,
        ],
        dtype=np.uint8,
    ).reshape(3, 1, 1)
    nib.save(
        nib.Nifti1Image(labels, np.eye(4)),
        artifact / "left_targets_indexed_voxels.nii.gz",
    )
    nib.save(
        nib.Nifti1Image(states, np.eye(4)),
        artifact / "left_target_assignment_state.nii.gz",
    )
    return artifact


def _reseal_target_artifact(artifact):
    """Recompute nested hashes after an intentional semantic test mutation."""
    provenance_path = artifact / pio.TARGET_PROVENANCE_FILENAME
    provenance = json.loads(provenance_path.read_text())
    for record in provenance["result_files"]["files"]:
        result = artifact / record["path"]
        record["size_bytes"] = result.stat().st_size
        record["sha256"] = pio.sha256_file(result)
    provenance["result_files"]["ledger_sha256"] = pio._canonical_sha256(
        provenance["result_files"]["files"]
    )
    _write_json(provenance_path, provenance)
    receipt_path = artifact / pio.TARGET_COMPLETE_FILENAME
    receipt = json.loads(receipt_path.read_text())
    receipt["provenance_size_bytes"] = provenance_path.stat().st_size
    receipt["provenance_sha256"] = pio.sha256_file(provenance_path)
    receipt["result_ledger_sha256"] = provenance["result_files"][
        "ledger_sha256"
    ]
    _write_json(receipt_path, receipt)


def test_load_target_name_map(tmp_path):
    tsv = tmp_path / "st_target_compartment_map.tsv"
    tsv.write_text(
        textwrap.dedent("""\
        compartment\ttarget_name\ttarget_mif
        thalamus\tmask_motor_L\t/x/motor.mif
        thalamus\tmask_occipital_L\t/x/occ.mif
    """)
    )
    name_map = pio.load_target_name_map(tsv)
    assert name_map == {1: "mask_motor_L", 2: "mask_occipital_L"}


def test_discover_methods(tmp_path):
    for d in ["left_ants_competitive_results", "left_fsl_competitive_results"]:
        (tmp_path / d).mkdir()
    methods = pio.discover_methods(
        tmp_path, hemisphere="left", results_suffix="_results"
    )
    ids = sorted(m["method_id"] for m in methods)
    assert ids == ["left_ants_competitive", "left_fsl_competitive"]


def test_discover_artifact_methods_does_not_require_legacy_results_dirs(tmp_path):
    for directory in [
        "left_ants_competitive",
        "left_fsl_competitive",
        "left_ants_competitive_weight-unit",
        "left_fsl_competitive_weight-path_length",
        "right_ants_competitive",
        "left_invalid",
    ]:
        (tmp_path / directory).mkdir()
    methods = pio.discover_artifact_methods(tmp_path, hemisphere="left")
    ids = [method["method_id"] for method in methods]
    assert ids == [
        "left_ants_competitive",
        "left_ants_competitive_weight-unit",
        "left_fsl_competitive",
        "left_fsl_competitive_weight-path_length",
    ]
    by_id = {method["method_id"]: method for method in methods}
    assert by_id["left_ants_competitive"]["connectivity_weighting"] is None
    assert (
        by_id["left_ants_competitive_weight-unit"]["connectivity_weighting"]
        == "unit"
    )
    assert (
        by_id["left_fsl_competitive_weight-path_length"][
            "connectivity_weighting"
        ]
        == "path_length"
    )


def test_target_name_canonical_across_engines():
    fsl = pio._target_name_from_file(
        "seeds_to_mask_motor_L_from_mni_in_DWI_ants_thr.nii.gz", "fsl"
    )
    mrtrix = pio._target_name_from_file(
        "density_thalamus_mask_motor_L_seeded.mif", "mrtrix"
    )
    assert fsl == "mask_motor_L"
    assert mrtrix == "mask_motor_L"  # must match FSL for cross-engine alignment


def test_discover_target_maps_requires_manifest_or_explicit_legacy_mode(tmp_path):
    (tmp_path / "seeds_to_motor_from_mni_in_DWI_ants_thr.nii.gz").touch()
    with pytest.raises(ValueError, match="authoritative manifest"):
        pio.discover_target_maps(tmp_path, "fsl")
    discovered = pio.discover_target_maps(
        tmp_path, "fsl", allow_filename_inference=True
    )
    assert set(discovered) == {"motor"}


def test_discover_target_maps_uses_manifest_and_rejects_inferred_collisions(tmp_path):
    first = tmp_path / "seeds_to_a_from_b_from_mni_in_DWI_ants_thr.nii.gz"
    second = tmp_path / "seeds_to_a_from_c_from_mni_in_DWI_ants_thr.nii.gz"
    first.touch()
    second.touch()
    with pytest.raises(ValueError, match="collision"):
        pio.discover_target_maps(
            tmp_path, "fsl", allow_filename_inference=True
        )

    second.unlink()
    manifest = tmp_path / "target_map.tsv"
    manifest.write_text(
        "seed_basename\tcompartment\ttarget_path\n"
        f"{first.name}\tthalamus\t/source/a.nii.gz\n"
    )
    discovered = pio.discover_target_maps(
        tmp_path,
        "fsl",
        manifest_path=manifest,
    )
    assert list(discovered) == ["a"]


def test_load_completed_target_parcellation_artifact(tmp_path):
    artifact = _build_legacy_v2_target_artifact(tmp_path / "artifact")

    loaded_labels, _image, names, loaded_states = (
        pio.load_target_parcellation_artifact(
            artifact, _nifti_loader, "left"
        )
    )
    assert loaded_labels.ravel().tolist() == [0, 1, 2]
    assert loaded_states.ravel().tolist() == [1, 6, 6]
    assert names == {1: "motor", 2: "visual"}


@pytest.mark.parametrize(
    ("engine", "weighting"),
    [("fsl", "unit"), ("mrtrix", "path_length")],
)
def test_weighting_bearing_path_rejects_legacy_v2_artifact(
    tmp_path,
    engine,
    weighting,
):
    artifact = _build_legacy_v2_target_artifact(
        tmp_path
        / "S1"
        / "target_parcellation"
        / engine
        / f"left_ants_competitive_weight-{weighting}"
    )

    with pytest.raises(ValueError, match="requires target-manifest v3"):
        pio.load_target_parcellation_artifact(
            artifact,
            _nifti_loader,
            "left",
            expected_random_seed=42,
        )


def test_load_completed_weighted_v3_target_parcellation_artifact(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    loaded_labels, _image, names, loaded_states = (
        _load_weighted_target(artifact)
    )
    assert loaded_labels.ravel().tolist() == [0, 1, 2]
    assert loaded_states.ravel().tolist() == [1, 6, 6]
    assert names == {1: "motor", 2: "visual"}


@pytest.mark.parametrize("expected_seed", [None, 41])
def test_weighted_fsl_target_reader_requires_expected_random_seed(
    tmp_path,
    expected_seed,
):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)

    with pytest.raises(ValueError, match="random seed differs"):
        pio.load_target_parcellation_artifact(
            artifact,
            _nifti_loader,
            "left",
            expected_random_seed=expected_seed,
        )


def test_weighted_target_artifact_remains_readable_after_subject_relocation(
    tmp_path,
):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    relocated_parent = tmp_path / "relocated"
    relocated_parent.mkdir()
    artifact.parents[2].rename(relocated_parent / "S1")
    relocated_artifact = (
        relocated_parent
        / "S1"
        / "target_parcellation"
        / "fsl"
        / artifact.name
    )

    labels, _image, names, states = _load_weighted_target(relocated_artifact)

    assert labels.ravel().tolist() == [0, 1, 2]
    assert states.ravel().tolist() == [1, 6, 6]
    assert names == {1: "motor", 2: "visual"}


def test_weighted_target_reader_rejects_result_byte_tampering(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    (artifact / "raw" / "motor.nii.gz").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="result hash/size mismatch"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_provenance_tampering(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    provenance = artifact / pio.TARGET_PROVENANCE_FILENAME
    provenance.write_bytes(provenance.read_bytes() + b" ")

    with pytest.raises(ValueError, match="provenance hash/size mismatch"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_receipt_identity_tampering(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    receipt_path = artifact / pio.TARGET_COMPLETE_FILENAME
    receipt = json.loads(receipt_path.read_text())
    receipt["artifact_identity"]["subject"] = "another-subject"
    _write_json(receipt_path, receipt)

    with pytest.raises(ValueError, match="receipt identity is incompatible"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_missing_result(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    (artifact / "probability" / "visual.nii.gz").unlink()

    with pytest.raises(ValueError, match="result is not a regular file"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_extra_unreceipted_file(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    (artifact / "unreceipted.txt").write_text("not covered\n")

    with pytest.raises(ValueError, match="missing or extra files"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_symlinked_result(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    result = artifact / "raw" / "motor.nii.gz"
    source = (
        tmp_path
        / "S1"
        / "fsl_tract"
        / "tractography_st_left_ants_competitive_weight-unit"
        / "seeds_to_mask_motor_L.nii.gz"
    )
    result.unlink()
    result.symlink_to(source)

    with pytest.raises(ValueError, match="result is not a regular file"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_resealed_manifest_semantic_tampering(
    tmp_path,
):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    manifest = artifact / "target_manifest.tsv"
    manifest.write_text(
        manifest.read_text().replace(
            "probtrackx_unit_sample_contribution",
            "probtrackx_path_distance_weighted_contribution",
        )
    )
    _reseal_target_artifact(artifact)

    with pytest.raises(ValueError, match="semantic identity is incompatible"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_resealed_source_ledger_change(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    provenance_path = artifact / pio.TARGET_PROVENANCE_FILENAME
    provenance = json.loads(provenance_path.read_text())
    post = provenance["source_inputs_post"]
    post["files"][0]["size_bytes"] += 1
    post["ledger_sha256"] = pio._canonical_sha256(post["files"])
    _write_json(provenance_path, provenance)
    _reseal_target_artifact(artifact)

    with pytest.raises(ValueError, match="source inputs changed"):
        _load_weighted_target(artifact)


def test_weighted_target_reader_rejects_resealed_nonzero_raw_threshold(tmp_path):
    artifact = _build_weighted_fsl_target_artifact(tmp_path)
    manifest_path = artifact / "target_manifest.tsv"
    with manifest_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = list(reader.fieldnames or ())
        rows = list(reader)
    for row in rows:
        row["minimum_total_connectivity"] = "1.0"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    provenance_path = artifact / pio.TARGET_PROVENANCE_FILENAME
    provenance = json.loads(provenance_path.read_text())
    provenance["minimum_total_connectivity"] = 1.0
    _write_json(provenance_path, provenance)
    _reseal_target_artifact(artifact)

    with pytest.raises(ValueError, match="raw FSL and MRtrix engine units"):
        _load_weighted_target(artifact)


def test_build_parcellation_from_targets():
    import numpy as np
    import nibabel as nib

    motor = np.array([5.0, 1.0, 0.0])
    occ = np.array([1.0, 9.0, 0.0])
    maps = {"motor": "M", "occipital": "O"}

    def loader(p):
        data = {"M": motor, "O": occ}[p].reshape(3, 1, 1)
        return data, nib.Nifti1Image(data, np.eye(4))

    label, _img, name_map = pio.build_parcellation_from_targets(maps, loader)
    assert name_map == {1: "motor", 2: "occipital"}
    assert label.reshape(3).tolist() == [1, 2, 0]


def test_build_parcellation_leaves_positive_ties_unassigned():
    import nibabel as nib
    import numpy as np

    maps = {"motor": "M", "occipital": "O"}

    def loader(_path):
        data = np.ones((1, 1, 1), dtype=np.float32)
        return data, nib.Nifti1Image(data, np.eye(4))

    label, _img, _name_map = pio.build_parcellation_from_targets(maps, loader)
    assert label.item() == 0


def test_typed_assignment_requires_and_preserves_explicit_support():
    import nibabel as nib
    import numpy as np

    maps = {"motor": "M", "occipital": "O"}
    affine = np.eye(4)

    def loader(path):
        values = {
            "M": np.asarray([5.0, 1.0, 0.0]),
            "O": np.asarray([1.0, 9.0, 0.0]),
        }[path].reshape(3, 1, 1)
        return values, nib.Nifti1Image(values, affine)

    with pytest.raises(ValueError, match="explicit support mask"):
        pio.build_parcellation_from_targets(
            maps, loader, return_assignment_state=True
        )

    support = np.asarray([0, 1, 1], dtype=np.uint8).reshape(3, 1, 1)
    support_image = nib.Nifti1Image(support, affine)
    labels, _image, _names, states = pio.build_parcellation_from_targets(
        maps,
        loader,
        return_assignment_state=True,
        support_mask=support,
        support_image=support_image,
    )
    assert labels.ravel().tolist() == [0, 2, 0]
    assert states.ravel().tolist() == [
        AssignmentState.OUTSIDE_SUPPORT,
        AssignmentState.ASSIGNED,
        AssignmentState.NO_SIGNAL,
    ]


def test_build_parcellation_rejects_equal_shape_affine_mismatch():
    import nibabel as nib
    import numpy as np

    maps = {"motor": "M", "occipital": "O"}

    def loader(path):
        data = np.ones((2, 2, 2), dtype=np.float32)
        affine = np.eye(4)
        if path == "O":
            affine[0, 3] = 2.0
        return data, nib.Nifti1Image(data, affine)

    with pytest.raises(ValueError, match="Grid mismatch"):
        pio.build_parcellation_from_targets(maps, loader)
