"""Synthetic host-fake contracts only: these are NOT measured FSL parity."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow/lib"))
sys.path.insert(0, str(ROOT / "demo"))
from neurosnake import fsl_provenance as fp  # noqa: E402
from neurosnake.weighting import raw_unit_id  # noqa: E402


def image(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(values, dtype=np.float32).reshape(5, 1, 1), np.eye(4)), path)
    return path


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "demo"
    seed = image(root / "masks_dwi/seed.nii.gz", [1, 1, 1, 1, 0])
    brain = image(root / "masks_dwi/brain.nii.gz", [1, 1, 1, 1, 1])
    avoid = image(root / "masks_dwi/avoid.nii.gz", [0, 0, 0, 0, 1])
    bed = root / "bedpostx_cpu"
    for component in ("th", "ph", "f"):
        image(bed / f"merged_{component}1samples.nii.gz", [1, 1, 1, 1, 1])
    # Deliberately non-alphabetical order and distinguishable channels.
    targets = [image(root / f"masks_dwi/{name}.nii.gz", vals) for name, vals in
               [("target_b", [0, 1, 0, 0, 0]), ("target_a", [1, 0, 0, 0, 0])]]
    target_list = root / "targets.txt"
    target_list.write_text("".join(f"{p}\n" for p in targets))
    target_map = root / "target_map.tsv"
    target_map.write_text("seed_basename\tcompartment\ttarget_path\n" + "".join(
        f"seeds_to_{p.name}\t{name}\t{p}\n" for p, name in zip(targets, ("target_b", "target_a"))))
    run = root / "fsl_tract/traversal"
    maps = [image(run / f"seeds_to_{p.name}", values) for p, values in
            zip(targets, ([4, 1, 2, 0, 8], [1, 5, 2, 0, 0]))]
    inventory = run / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(inventory, run_dir=run, target_list_path=target_list)
    inputs = dict(artifact_root=root, target_list_path=target_list, seed_path=seed,
                  avoid_path=avoid, brain_mask_path=brain, bedpostx_path=bed)
    argv = fp.build_fsl_probtrackx_argv(**inputs, random_seed=42, weighting="unit",
                                    executable="probtrackx2", run_dir=run)
    identity = fp.build_fsl_identity(subject="demo", hemisphere="left", registration_backend="ants",
                                   tractography_type="st", mode="competitive", mode_suffix="_competitive_weight-unit",
                                   connectivity_weighting="unit", raw_unit=raw_unit_id("fsl", "unit"), compartment_scope="all")
    receipt = root / "fsl_tract/traversal_results/fsl_probtrackx_receipt.json"
    fp.write_fsl_probtrackx_receipt(receipt, **inputs, identity=identity,
        configured_compartments=("target_b", "target_a"), random_seed=42, run_dir=run,
        output_seeds_path=inventory, map_paths=maps, target_map_path=target_map,
        source_state_pre=fp.capture_fsl_probtrackx_input_state(**inputs, target_map_path=target_map),
        probtrackx_argv=argv)
    container = tmp_path / "fsl.sif"
    container.write_bytes(b"TEST ONLY: not a container")
    return dict(root=root, receipt=receipt, container=container, maps=maps, seed=seed,
                targets=targets, argv=argv, target_list=target_list, bed=bed)


def test_first_entry_reuses_sealed_cpu_inputs_and_only_adds_stop(source, monkeypatch):
    module = importlib.import_module("run_fsl_first_entry")
    calls = []
    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        command = argv[argv.index("probtrackx2"):]
        out = source["root"] / next(x.split("=", 1)[1] for x in command if x.startswith("--dir="))
        for original in source["maps"]:
            (out / original.name).write_bytes(original.read_bytes())
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = module.run_first_entry(artifact_root=source["root"], source_receipt=source["receipt"],
                                    container=source["container"])
    receipt = json.loads(Path(result["receipt"]).read_text())
    assert receipt["route"] == "fsl_first_entry"
    assert receipt["target_order"] == ["target_b", "target_a"]
    argv = receipt["command"]["tool_argv"]
    assert [a for a in argv if not a.startswith(("--dir=", "--stop="))] == [
        a for a in source["argv"] if not a.startswith("--dir=")]
    assert argv[-1].startswith("--stop=fsl_first_entry/")
    assert "--rseed=42" in argv and "--os2t" in argv and "--pd" not in argv
    assert calls[0][0][:2] == ["apptainer", "exec"]
    assert "--cleanenv" in calls[0][0] and "--nv" not in calls[0][0]
    assert calls[0][1]["cwd"] == source["root"]
    assert receipt["source_receipt"]["sha256"] == module.sha256_file(source["receipt"])
    assert nib.load(result["labels"]).get_fdata().ravel().tolist() == [1, 2, 0, 0, 0]
    assert nib.load(result["stop_mask"]).get_fdata().ravel().tolist() == [1, 1, 0, 0, 0]
    verified = module.load_source(source["root"], Path(result["receipt"]))
    assert verified["route"] == "fsl_first_entry"
    assert verified["target_order"] == ["target_b", "target_a"]


def _fsl_find_the_biggest_reference(raw_stack: np.ndarray) -> np.ndarray:
    """Exact C++ FSL find_the_biggest rule for synthetic host-fake tests only.

    FSL initializes maxval=0, maxind=0 and updates strictly (`if val > maxval`),
    so all-zero voxels stay 0 and exact positive ties pick the first-listed map.
    """
    max_vals = raw_stack.max(axis=0)
    first_argmax = np.argmax(raw_stack, axis=0) + 1
    return np.where(max_vals > 0, first_argmax, 0).astype(np.int16)


def _make_traversal_cell(
    root: Path,
    *,
    hemisphere: str,
    backend: str,
    compartments: tuple[str, ...] = ("target_b", "target_a"),
) -> Path:
    seed = image(
        root / f"masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{backend}_corrected.nii.gz",
        [1, 1, 1, 1, 0],
    )
    brain = image(root / "masks_dwi/brain.nii.gz", [1, 1, 1, 1, 1])
    avoid = image(
        root / f"masks_dwi/exclusion_masks/exclusion_in_DWI_{backend}.nii.gz",
        [0, 0, 0, 0, 1],
    )
    bed = root / "bedpostx_cpu"
    for component in ("th", "ph", "f"):
        image(bed / f"merged_{component}1samples.nii.gz", [1, 1, 1, 1, 1])
    target_patterns = {
        "target_b": [0, 1, 0, 0, 0],
        "target_a": [1, 0, 0, 0, 0],
    }
    targets = [
        image(
            root / f"masks_dwi/target_{hemisphere}/{name}/{name}_from_mni_in_DWI_{backend}.nii.gz",
            target_patterns[name],
        )
        for name in compartments
    ]
    targets_dir = root / "fsl_tract/targets"
    targets_dir.mkdir(parents=True, exist_ok=True)
    target_list = targets_dir / f"{hemisphere}_{backend}_st_competitive_targets.txt"
    target_list.write_text("".join(f"{p}\n" for p in targets), encoding="utf-8")
    target_map = targets_dir / f"{hemisphere}_{backend}_st_competitive_target_map.tsv"
    target_map.write_text(
        "seed_basename\tcompartment\ttarget_path\n"
        + "".join(f"seeds_to_{p.name}\t{name}\t{p}\n" for p, name in zip(targets, compartments)),
        encoding="utf-8",
    )
    run = root / f"fsl_tract/tractography_st_{hemisphere}_{backend}_competitive_weight-unit"
    map_values = {
        "target_b": [4, 1, 2, 0, 8],
        "target_a": [1, 5, 2, 0, 0],
    }
    maps = [
        image(run / f"seeds_to_{p.name}", map_values[name])
        for p, name in zip(targets, compartments)
    ]
    inventory = run / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(inventory, run_dir=run, target_list_path=target_list)
    inputs = dict(
        artifact_root=root,
        target_list_path=target_list,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bed,
    )
    argv = fp.build_fsl_probtrackx_argv(
        **inputs,
        random_seed=42,
        weighting="unit",
        executable="probtrackx2",
        run_dir=run,
    )
    identity = fp.build_fsl_identity(
        subject=root.name,
        hemisphere=hemisphere,
        registration_backend=backend,
        tractography_type="st",
        mode="competitive",
        mode_suffix="_competitive_weight-unit",
        connectivity_weighting="unit",
        raw_unit=raw_unit_id("fsl", "unit"),
        compartment_scope="all",
    )
    receipt = (
        root
        / f"fsl_tract/tractography_st_{hemisphere}_{backend}_competitive_weight-unit_results"
        / "fsl_probtrackx_receipt.json"
    )
    fp.write_fsl_probtrackx_receipt(
        receipt,
        **inputs,
        identity=identity,
        configured_compartments=compartments,
        random_seed=42,
        run_dir=run,
        output_seeds_path=inventory,
        map_paths=maps,
        target_map_path=target_map,
        source_state_pre=fp.capture_fsl_probtrackx_input_state(**inputs, target_map_path=target_map),
        probtrackx_argv=argv,
    )
    return receipt


def test_first_entry_typed_states_and_tamper_detection(source, monkeypatch):
    from neurosnake.labels import AssignmentState

    module = importlib.import_module("run_fsl_first_entry")

    def fake_run(argv, **kwargs):
        command = argv[argv.index("probtrackx2") :]
        out = source["root"] / next(x.split("=", 1)[1] for x in command if x.startswith("--dir="))
        for original in source["maps"]:
            (out / original.name).write_bytes(original.read_bytes())
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = module.run_first_entry(
        artifact_root=source["root"],
        source_receipt=source["receipt"],
        container=source["container"],
    )
    states = nib.load(result["assignment_state"]).get_fdata().astype(int).ravel().tolist()
    assert states == [
        int(AssignmentState.ASSIGNED),
        int(AssignmentState.ASSIGNED),
        int(AssignmentState.TIE),
        int(AssignmentState.NO_SIGNAL),
        int(AssignmentState.OUTSIDE_SUPPORT),
    ]
    assert nib.load(result["hits"]["target_b"]).get_fdata().ravel().tolist() == [4.0, 1.0, 2.0, 0.0, 0.0]
    assert nib.load(result["hits"]["target_a"]).get_fdata().ravel().tolist() == [1.0, 5.0, 2.0, 0.0, 0.0]

    # Tampering with a produced seeds_to_* map must fail load_source.
    produced_map = Path(result["maps"][0])
    original_bytes = produced_map.read_bytes()
    image(produced_map, [9, 1, 2, 0, 8])
    with pytest.raises(ValueError, match="hash|size|mismatch"):
        module.load_source(source["root"], Path(result["receipt"]))
    produced_map.write_bytes(original_bytes)
    assert module.load_source(source["root"], Path(result["receipt"]))["route"] == "fsl_first_entry"

    # Tampering with the derived WTA labels must fail load_source.
    labels_path = Path(result["labels"])
    original_labels = labels_path.read_bytes()
    image(labels_path, [2, 2, 0, 0, 0])
    with pytest.raises(ValueError, match="hash|size|mismatch"):
        module.load_source(source["root"], Path(result["receipt"]))
    labels_path.write_bytes(original_labels)

    # Tampering with the upstream traversal receipt must also fail load_source.
    upstream_bytes = source["receipt"].read_bytes()
    tampered = json.loads(upstream_bytes.decode("utf-8"))
    tampered["command_contract"]["random_seed"] = 99
    source["receipt"].write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError):
        module.load_source(source["root"], Path(result["receipt"]))
    source["receipt"].write_bytes(upstream_bytes)


def test_first_entry_multi_hemisphere_multi_backend_non_collision(tmp_path, monkeypatch):
    module = importlib.import_module("run_fsl_first_entry")
    subject_root = tmp_path / "demo"
    container = tmp_path / "fsl.sif"
    container.write_bytes(b"TEST ONLY: not a container")

    cells = [("left", "ants"), ("right", "ants"), ("left", "fsl"), ("left", "fs")]
    for hemisphere, backend in cells:
        _make_traversal_cell(subject_root, hemisphere=hemisphere, backend=backend)

    def fake_run(argv, **kwargs):
        command = argv[argv.index("probtrackx2") :]
        out = subject_root / next(x.split("=", 1)[1] for x in command if x.startswith("--dir="))
        target_list_rel = next(x.split("=", 1)[1] for x in command if x.startswith("--targetmasks="))
        target_lines = (subject_root / target_list_rel).read_text(encoding="utf-8").splitlines()
        for idx, raw_target in enumerate(target_lines):
            target_path = Path(raw_target.strip())
            vals = [4, 1, 2, 0, 0] if idx == 0 else [1, 5, 2, 0, 0]
            image(out / f"seeds_to_{target_path.name}", vals)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    summary_json = tmp_path / "first_entry_summary.json"
    rc = module.main(
        [
            "--subject-root",
            str(subject_root),
            "--container",
            str(container),
            "--runtime",
            "apptainer",
            "--summary-json",
            str(summary_json),
        ]
    )
    assert rc == 0
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert len(summary["cells"]) == 4
    seen_dirs = set()
    for hemisphere, backend in cells:
        cell_dir = module.first_entry_cell_dir(subject_root, hemisphere, backend)
        assert cell_dir == subject_root / "fsl_first_entry" / f"{hemisphere}_{backend}"
        assert cell_dir not in seen_dirs
        seen_dirs.add(cell_dir)
        verified = module.load_source(subject_root, cell_dir / "fsl_first_entry_receipt.json")
        assert verified["identity"]["hemisphere"] == hemisphere
        assert verified["identity"]["registration_backend"] == backend
        assert verified["target_order"] == ["target_b", "target_a"]


def test_first_entry_rejects_mismatched_target_grid(source):
    module = importlib.import_module("run_fsl_first_entry")
    bad_target = source["root"] / "masks_dwi/bad_grid.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((5, 1, 1), dtype=np.float32), np.diag([2.0, 1.0, 1.0, 1.0])), bad_target)
    with pytest.raises(Exception):
        module.build_union_stop_mask(
            [source["targets"][0], bad_target],
            source["root"] / "fsl_first_entry/bad_stop.nii.gz",
            reference_path=source["seed"],
        )


def test_find_the_biggest_parity_passes_and_partitions_voxels(source, monkeypatch, tmp_path):
    ftb_mod = importlib.import_module("check_find_the_biggest")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [source["root"] / rel for rel in cmd[1:-1]]
        out_path = source["root"] / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        labels = _fsl_find_the_biggest_reference(stack)
        nib.save(nib.Nifti1Image(labels, np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_run)
    report_json = tmp_path / "find_the_biggest_parity.json"
    report = ftb_mod.check_find_the_biggest(
        artifact_root=source["root"],
        receipt_path=source["receipt"],
        container=source["container"],
        output_json=report_json,
    )
    assert calls[0][0][:2] == ["apptainer", "exec"]
    assert "--cleanenv" in calls[0][0] and "--nv" not in calls[0][0]
    assert calls[0][1]["cwd"] == source["root"]
    cmd = calls[0][0][calls[0][0].index("find_the_biggest") :]
    assert cmd[1:-1] == [
        "fsl_tract/traversal/seeds_to_target_b.nii.gz",
        "fsl_tract/traversal/seeds_to_target_a.nii.gz",
    ]
    assert report["status"] == "PASS"
    assert report["measured_in_container"] is False
    assert report["evidence_grade"] == "synthetic_host_fake"
    assert report["target_order"] == ["target_b", "target_a"]
    parts = report["partitions"]
    assert parts["seed_voxels"] == 4
    assert parts["outside_seed_voxels"] == 1
    assert parts["unique_positive_max_voxels"] == 2
    assert parts["unique_positive_max_matching_voxels"] == 2
    assert parts["unique_positive_max_mismatch_voxels"] == 0
    assert parts["unique_positive_max_parity"] == 1.0
    assert parts["zero_signal_voxels"] == 1
    assert parts["zero_signal_mismatch_voxels"] == 0
    assert parts["positive_tie_voxels"] == 1
    assert parts["ftb_first_listed_tie_voxels"] == 1
    assert parts["threshold_abstained_voxels"] == 0
    saved = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved["status"] == "PASS"
    assert saved["measured_in_container"] is False


def test_find_the_biggest_parity_fails_on_unique_max_mismatch(source, monkeypatch, tmp_path):
    ftb_mod = importlib.import_module("check_find_the_biggest")

    def fake_run_wrong(argv, **kwargs):
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [source["root"] / rel for rel in cmd[1:-1]]
        out_path = source["root"] / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        labels = _fsl_find_the_biggest_reference(stack)
        # Flip unique-max voxel 0 from label 1 (target_b) to label 2 (target_a).
        labels[0, 0, 0] = 2
        nib.save(nib.Nifti1Image(labels, np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_run_wrong)
    report_json = tmp_path / "bad_parity.json"
    with pytest.raises(ftb_mod.FindTheBiggestParityError, match="unique_positive_max"):
        ftb_mod.check_find_the_biggest(
            artifact_root=source["root"],
            receipt_path=source["receipt"],
            container=source["container"],
            output_json=report_json,
        )
    saved = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved["status"] == "FAIL"
    assert saved["partitions"]["unique_positive_max_mismatch_voxels"] == 1
    assert saved["partitions"]["unique_positive_max_parity"] == 0.5


def test_find_the_biggest_parity_fails_on_zero_signal_nonzero_output(source, monkeypatch):
    ftb_mod = importlib.import_module("check_find_the_biggest")

    def fake_run_bad_zero(argv, **kwargs):
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [source["root"] / rel for rel in cmd[1:-1]]
        out_path = source["root"] / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        labels = _fsl_find_the_biggest_reference(stack)
        # Voxel 3 is inside seed with [0, 0] signal; emitting 1 must fail.
        labels[3, 0, 0] = 1
        nib.save(nib.Nifti1Image(labels, np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_run_bad_zero)
    with pytest.raises(ftb_mod.FindTheBiggestParityError, match="zero_signal"):
        ftb_mod.check_find_the_biggest(
            artifact_root=source["root"],
            receipt_path=source["receipt"],
            container=source["container"],
        )


def test_find_the_biggest_reports_threshold_abstained_and_refuses_fake_container_claim(
    source, monkeypatch, tmp_path
):
    ftb_mod = importlib.import_module("check_find_the_biggest")

    def fake_run(argv, **kwargs):
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [source["root"] / rel for rel in cmd[1:-1]]
        out_path = source["root"] / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        labels = _fsl_find_the_biggest_reference(stack)
        nib.save(nib.Nifti1Image(labels, np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_run)
    # Voxel 0 has dominant prob 4/(4+1)=0.80 < 0.82 -> threshold-abstained;
    # Voxel 1 has dominant prob 5/(1+5)=0.833 >= 0.82 -> assigned.
    report = ftb_mod.check_find_the_biggest(
        artifact_root=source["root"],
        receipt_path=source["receipt"],
        container=source["container"],
        minimum_dominant_probability=0.82,
    )
    assert report["status"] == "PASS"
    assert report["partitions"]["unique_positive_max_parity"] == 1.0
    assert report["partitions"]["threshold_abstained_voxels"] == 1

    # Refuses to claim real container execution when run via synthetic fake / dummy .sif.
    with pytest.raises(ftb_mod.FindTheBiggestParityError, match="measured_in_container"):
        ftb_mod.check_find_the_biggest(
            artifact_root=source["root"],
            receipt_path=source["receipt"],
            container=source["container"],
            measured_in_container=True,
        )


def test_find_the_biggest_subject_cli_discovers_traversal_and_first_entry(source, monkeypatch, tmp_path):
    fe_mod = importlib.import_module("run_fsl_first_entry")
    ftb_mod = importlib.import_module("check_find_the_biggest")

    def fake_fe_run(argv, **kwargs):
        command = argv[argv.index("probtrackx2") :]
        out = source["root"] / next(x.split("=", 1)[1] for x in command if x.startswith("--dir="))
        for original in source["maps"]:
            (out / original.name).write_bytes(original.read_bytes())
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(fe_mod.subprocess, "run", fake_fe_run)
    fe_mod.run_first_entry(
        artifact_root=source["root"],
        source_receipt=source["receipt"],
        container=source["container"],
    )

    def fake_ftb_run(argv, **kwargs):
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [source["root"] / rel for rel in cmd[1:-1]]
        out_path = source["root"] / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        labels = _fsl_find_the_biggest_reference(stack)
        nib.save(nib.Nifti1Image(labels, np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_ftb_run)
    out_json = tmp_path / "subject_parity.json"
    out_md = tmp_path / "subject_parity.md"
    rc = ftb_mod.main(
        [
            "--subject-root",
            str(source["root"]),
            "--container",
            str(source["container"]),
            "--runtime",
            "apptainer",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["overall_status"] == "PASS"
    assert payload["measured_in_container"] is False
    assert {c["route"] for c in payload["cells"]} == {"fsl_traversal", "fsl_first_entry"}
    assert payload["totals"]["unique_positive_max_voxels"] == 4
    assert payload["totals"]["unique_positive_max_mismatch_voxels"] == 0
    assert out_md.is_file()
    # --require-measured-container must fail with non-zero exit on synthetic stub.
    rc_strict = ftb_mod.main(
        [
            "--subject-root",
            str(source["root"]),
            "--container",
            str(source["container"]),
            "--runtime",
            "apptainer",
            "--require-measured-container",
        ]
    )
    assert rc_strict != 0


def test_find_the_biggest_vacuous_zero_unique_positive_max_fails(tmp_path, monkeypatch):
    ftb_mod = importlib.import_module("check_find_the_biggest")
    root = tmp_path / "vacuous_demo"
    seed = image(root / "masks_dwi/seed.nii.gz", [1, 1, 0, 0, 0])
    brain = image(root / "masks_dwi/brain.nii.gz", [1, 1, 1, 1, 1])
    avoid = image(root / "masks_dwi/avoid.nii.gz", [0, 0, 0, 0, 1])
    bed = root / "bedpostx_cpu"
    for component in ("th", "ph", "f"):
        image(bed / f"merged_{component}1samples.nii.gz", [1, 1, 1, 1, 1])
    targets = [
        image(root / "masks_dwi/target_b.nii.gz", [0, 0, 1, 0, 0]),
        image(root / "masks_dwi/target_a.nii.gz", [0, 0, 0, 1, 0]),
    ]
    target_list = root / "targets.txt"
    target_list.write_text("".join(f"{p}\n" for p in targets), encoding="utf-8")
    target_map = root / "target_map.tsv"
    target_map.write_text(
        "seed_basename\tcompartment\ttarget_path\n"
        f"seeds_to_target_b.nii.gz\ttarget_b\t{targets[0]}\n"
        f"seeds_to_target_a.nii.gz\ttarget_a\t{targets[1]}\n",
        encoding="utf-8",
    )
    run = root / "fsl_tract/traversal"
    # Voxel 0 is a tie (3 == 3), Voxel 1 is zero-signal (0, 0) -> 0 unique_positive_max voxels!
    maps = [
        image(run / "seeds_to_target_b.nii.gz", [3, 0, 0, 0, 0]),
        image(run / "seeds_to_target_a.nii.gz", [3, 0, 0, 0, 0]),
    ]
    inventory = run / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(inventory, run_dir=run, target_list_path=target_list)
    inputs = dict(
        artifact_root=root,
        target_list_path=target_list,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bed,
    )
    argv = fp.build_fsl_probtrackx_argv(
        **inputs, random_seed=42, weighting="unit", executable="probtrackx2", run_dir=run
    )
    identity = fp.build_fsl_identity(
        subject="vacuous_demo",
        hemisphere="left",
        registration_backend="ants",
        tractography_type="st",
        mode="competitive",
        mode_suffix="_competitive_weight-unit",
        connectivity_weighting="unit",
        raw_unit=raw_unit_id("fsl", "unit"),
        compartment_scope="all",
    )
    receipt = root / "fsl_tract/traversal_results/fsl_probtrackx_receipt.json"
    fp.write_fsl_probtrackx_receipt(
        receipt,
        **inputs,
        identity=identity,
        configured_compartments=("target_b", "target_a"),
        random_seed=42,
        run_dir=run,
        output_seeds_path=inventory,
        map_paths=maps,
        target_map_path=target_map,
        source_state_pre=fp.capture_fsl_probtrackx_input_state(**inputs, target_map_path=target_map),
        probtrackx_argv=argv,
    )
    container = tmp_path / "fsl.sif"
    container.write_bytes(b"TEST ONLY: not a container")

    def fake_ftb(argv, **kwargs):
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [root / rel for rel in cmd[1:-1]]
        out_path = root / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        nib.save(nib.Nifti1Image(_fsl_find_the_biggest_reference(stack), np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_ftb)
    out_json = tmp_path / "vacuous.json"
    with pytest.raises(ftb_mod.FindTheBiggestParityError, match="vacuous"):
        ftb_mod.check_find_the_biggest(
            artifact_root=root,
            receipt_path=receipt,
            container=container,
            output_json=out_json,
        )
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["status"] == "FAIL"
    assert saved["partitions"]["unique_positive_max_voxels"] == 0
    assert saved["partitions"]["unique_positive_max_parity"] is None


def test_container_bind_flags_preserve_symlinked_lexical_paths_and_src_dest(tmp_path, monkeypatch):
    fe_mod = importlib.import_module("run_fsl_first_entry")
    ftb_mod = importlib.import_module("check_find_the_biggest")

    real_base = tmp_path / "real_storage"
    real_base.mkdir()
    lexical_base = tmp_path / "symlink_mount"
    lexical_base.symlink_to(real_base, target_is_directory=True)
    alt_target_link = tmp_path / "alt_targets_link"

    # Build the subject tree via the symlinked lexical prefix so targets.txt stores lexical paths!
    lexical_root = lexical_base / "demo"
    receipt = _make_traversal_cell(lexical_root, hemisphere="left", backend="ants")
    real_root = (real_base / "demo").resolve(strict=True)
    alt_target_link.symlink_to(real_root / "masks_dwi" / "target_left", target_is_directory=True)

    extra_real = tmp_path / "extra_src"
    extra_real.mkdir()
    extra_link = tmp_path / "extra_link"
    extra_link.symlink_to(extra_real, target_is_directory=True)

    flags = fe_mod.build_container_bind_flags(
        real_root,
        artifact_root=lexical_root,
        target_list_path=real_root / "fsl_tract/targets/left_ants_st_competitive_targets.txt",
        bind_paths=[f"{extra_real}:/mnt/in_container", extra_link],
    )
    # First bind is always str(real_root); lexical root, src:dest, and symlinked extra are preserved.
    assert flags[:2] == ["-B", str(real_root)]
    assert f"{real_root}:{lexical_root}" in flags
    assert f"{extra_real}:/mnt/in_container" in flags
    assert str(extra_real.resolve()) in flags
    assert f"{extra_real.resolve()}:{extra_link}" in flags

    # Also verify standalone target_list symlink outside lexical_root is mounted.
    custom_list = tmp_path / "custom_targets.txt"
    custom_list.write_text(
        f"{alt_target_link}/target_b/target_b_from_mni_in_DWI_ants.nii.gz\n",
        encoding="utf-8",
    )
    flags_alt = fe_mod.build_container_bind_flags(
        real_root,
        artifact_root=real_root,
        target_list_path=custom_list,
    )
    expected_real_parent = (real_root / "masks_dwi/target_left/target_b").resolve()
    expected_lex_parent = f"{alt_target_link}/target_b"
    assert f"{expected_real_parent}:{expected_lex_parent}" in flags_alt

    container = tmp_path / "fsl.sif"
    container.write_bytes(b"TEST ONLY: not a container")
    fe_calls = []

    def fake_fe(argv, **kwargs):
        fe_calls.append(argv)
        cmd = argv[argv.index("probtrackx2") :]
        out = real_root / next(x.split("=", 1)[1] for x in cmd if x.startswith("--dir="))
        tlist = real_root / next(x.split("=", 1)[1] for x in cmd if x.startswith("--targetmasks="))
        for idx, line in enumerate(tlist.read_text(encoding="utf-8").splitlines()):
            p = Path(line.strip())
            image(out / f"seeds_to_{p.name}", [4, 1, 2, 0, 0] if idx == 0 else [1, 5, 2, 0, 0])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(fe_mod.subprocess, "run", fake_fe)
    res = fe_mod.run_first_entry(
        artifact_root=lexical_root,
        source_receipt=receipt,
        container=container,
        bind_paths=[f"{extra_real}:/mnt/in_container"],
    )
    assert f"{real_root}:{lexical_root}" in fe_calls[0]
    assert f"{extra_real}:/mnt/in_container" in fe_calls[0]
    assert res["artifact_root"] == real_root

    ftb_calls = []

    def fake_ftb(argv, **kwargs):
        ftb_calls.append(argv)
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [real_root / rel for rel in cmd[1:-1]]
        out_path = real_root / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        nib.save(nib.Nifti1Image(_fsl_find_the_biggest_reference(stack), np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_ftb)
    ftb_report = ftb_mod.check_find_the_biggest(
        artifact_root=lexical_root,
        receipt_path=receipt,
        container=container,
        bind_paths=[f"{extra_real}:/mnt/in_container"],
    )
    assert ftb_report["status"] == "PASS"
    assert f"{real_root}:{lexical_root}" in ftb_calls[0]
    assert f"{extra_real}:/mnt/in_container" in ftb_calls[0]


def test_multi_variant_discovery_filters_independent_and_gpu_and_handles_ct_and_on_disk_thresholds(
    tmp_path, monkeypatch
):
    fe_mod = importlib.import_module("run_fsl_first_entry")
    ftb_mod = importlib.import_module("check_find_the_biggest")

    root = tmp_path / "demo"
    st_cpu_receipt = _make_traversal_cell(root, hemisphere="left", backend="ants")
    seed_path = root / "masks_dwi/seed_masks/seed_left_from_mni_in_DWI_ants_corrected.nii.gz"
    brain_path = root / "masks_dwi/brain.nii.gz"
    avoid_path = root / "masks_dwi/exclusion_masks/exclusion_in_DWI_ants.nii.gz"
    bed_path = root / "bedpostx_cpu"

    # Add a thresholded on-disk ST target_parcellation (dominant >= 0.82 -> voxel 0 abstains, voxel 1 assigned).
    parc_dir = root / "target_parcellation/fsl/left_ants_competitive_weight-unit"
    parc_dir.mkdir(parents=True, exist_ok=True)
    (parc_dir / ".complete").write_text("{}\n", encoding="utf-8")
    (parc_dir / "target_parcellation_provenance.json").write_text(
        json.dumps(
            {
                "minimum_total_connectivity": 0.0,
                "minimum_dominant_probability": 0.82,
                "minimum_margin": None,
            }
        ),
        encoding="utf-8",
    )
    st_verified = fe_mod.load_source(root, st_cpu_receipt)
    (parc_dir / "target_manifest.tsv").write_text(
        "index\tsource_target_id\tsource_raw_map_path\n"
        f"1\ttarget_b\t{st_verified['map_paths'][0]}\n"
        f"2\ttarget_a\t{st_verified['map_paths'][1]}\n",
        encoding="utf-8",
    )
    # Voxel 0 abstains (label 0, state BELOW_DOMINANT=4); voxel 1 keeps label 2 (state ASSIGNED=6).
    image(parc_dir / "left_targets_indexed_voxels.nii.gz", [0, 2, 0, 0, 0])
    image(parc_dir / "left_target_assignment_state.nii.gz", [4, 6, 3, 1, 0])

    # Add a competitive CPU CT receipt in the same subject/hemisphere/backend!
    compartments = ("target_b", "target_a")
    ct_targets = [
        image(root / f"masks_dwi/target_left/left_{c}_ants_composite_target.nii.gz", vals)
        for c, vals in [("target_b", [0, 1, 0, 0, 0]), ("target_a", [1, 0, 0, 0, 0])]
    ]
    ct_list = root / "fsl_tract/targets/left_ants_ct_competitive_targets.txt"
    ct_list.write_text("".join(f"{p}\n" for p in ct_targets), encoding="utf-8")
    ct_run = root / "fsl_tract/tractography_ct_left_ants_competitive_weight-unit"
    ct_maps = [
        image(ct_run / f"seeds_to_{ct_targets[0].name}", [6, 1, 2, 0, 0]),
        image(ct_run / f"seeds_to_{ct_targets[1].name}", [1, 7, 2, 0, 0]),
    ]
    ct_inv = ct_run / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(ct_inv, run_dir=ct_run, target_list_path=ct_list)
    ct_inputs = dict(
        artifact_root=root,
        target_list_path=ct_list,
        seed_path=seed_path,
        avoid_path=avoid_path,
        brain_mask_path=brain_path,
        bedpostx_path=bed_path,
    )
    ct_argv = fp.build_fsl_probtrackx_argv(
        **ct_inputs, random_seed=42, weighting="unit", executable="probtrackx2", run_dir=ct_run
    )
    ct_ident = fp.build_fsl_identity(
        subject="demo",
        hemisphere="left",
        registration_backend="ants",
        tractography_type="ct",
        mode="competitive",
        mode_suffix="_competitive_weight-unit",
        connectivity_weighting="unit",
        raw_unit=raw_unit_id("fsl", "unit"),
        compartment_scope="all",
    )
    ct_receipt = (
        root
        / "fsl_tract/tractography_ct_left_ants_competitive_weight-unit_results/fsl_probtrackx_receipt.json"
    )
    fp.write_fsl_probtrackx_receipt(
        ct_receipt,
        **ct_inputs,
        identity=ct_ident,
        configured_compartments=compartments,
        random_seed=42,
        run_dir=ct_run,
        output_seeds_path=ct_inv,
        map_paths=ct_maps,
        source_state_pre=fp.capture_fsl_probtrackx_input_state(**ct_inputs),
        probtrackx_argv=ct_argv,
    )

    # Add a GPU competitive receipt (should be skipped when cpu_only=True).
    gpu_run = root / "fsl_tract/tractography_ct_left_ants_competitive_weight-path_length"
    gpu_maps = [
        image(gpu_run / f"seeds_to_{ct_targets[0].name}", [6, 1, 2, 0, 0]),
        image(gpu_run / f"seeds_to_{ct_targets[1].name}", [1, 7, 2, 0, 0]),
    ]
    gpu_inv = gpu_run / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(gpu_inv, run_dir=gpu_run, target_list_path=ct_list)
    gpu_argv = fp.build_fsl_probtrackx_argv(
        **ct_inputs,
        random_seed=42,
        weighting="path_length",
        executable="probtrackx2_gpu",
        run_dir=gpu_run,
    )
    gpu_ident = fp.build_fsl_identity(
        subject="demo",
        hemisphere="left",
        registration_backend="ants",
        tractography_type="ct",
        mode="competitive",
        mode_suffix="_competitive_weight-path_length",
        connectivity_weighting="path_length",
        raw_unit=raw_unit_id("fsl", "path_length"),
        compartment_scope="all",
    )
    gpu_receipt = (
        root
        / "fsl_tract/tractography_ct_left_ants_competitive_weight-path_length_results/fsl_probtrackx_receipt.json"
    )
    fp.write_fsl_probtrackx_receipt(
        gpu_receipt,
        **ct_inputs,
        identity=gpu_ident,
        configured_compartments=compartments,
        random_seed=42,
        run_dir=gpu_run,
        output_seeds_path=gpu_inv,
        map_paths=gpu_maps,
        source_state_pre=fp.capture_fsl_probtrackx_input_state(**ct_inputs),
        probtrackx_argv=gpu_argv,
    )

    # Add an independent single-compartment receipt (must ALWAYS be skipped by discovery).
    ind_list = root / "fsl_tract/targets/left_target_b_ants_targets.txt"
    ind_list.write_text(f"{ct_targets[0]}\n", encoding="utf-8")
    ind_run = root / "fsl_tract/tractography_ct_left_target_b_ants_independent_weight-unit"
    ind_maps = [image(ind_run / f"seeds_to_{ct_targets[0].name}", [4, 1, 2, 0, 0])]
    ind_inv = ind_run / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(ind_inv, run_dir=ind_run, target_list_path=ind_list)
    ind_inputs = dict(
        artifact_root=root,
        target_list_path=ind_list,
        seed_path=seed_path,
        avoid_path=avoid_path,
        brain_mask_path=brain_path,
        bedpostx_path=bed_path,
    )
    ind_argv = fp.build_fsl_probtrackx_argv(
        **ind_inputs, random_seed=42, weighting="unit", executable="probtrackx2", run_dir=ind_run
    )
    ind_ident = fp.build_fsl_identity(
        subject="demo",
        hemisphere="left",
        registration_backend="ants",
        tractography_type="ct",
        mode="independent",
        mode_suffix="_independent_weight-unit",
        connectivity_weighting="unit",
        raw_unit=raw_unit_id("fsl", "unit"),
        compartment_scope="target_b",
    )
    ind_receipt = (
        root
        / "fsl_tract/tractography_ct_left_ants_independent_weight-unit_results/fsl_probtrackx_receipt_target_b.json"
    )
    fp.write_fsl_probtrackx_receipt(
        ind_receipt,
        **ind_inputs,
        identity=ind_ident,
        configured_compartments=compartments,
        random_seed=42,
        run_dir=ind_run,
        output_seeds_path=ind_inv,
        map_paths=ind_maps,
        source_state_pre=fp.capture_fsl_probtrackx_input_state(**ind_inputs),
        probtrackx_argv=ind_argv,
    )

    all_comp = fe_mod.discover_fsl_traversal_receipts(root, cpu_only=False)
    cpu_comp = fe_mod.discover_fsl_traversal_receipts(root, cpu_only=True)
    assert set(all_comp) == {st_cpu_receipt.resolve(), ct_receipt.resolve(), gpu_receipt.resolve()}
    assert set(cpu_comp) == {st_cpu_receipt.resolve(), ct_receipt.resolve()}

    container = tmp_path / "fsl.sif"
    container.write_bytes(b"TEST ONLY: not a container")

    def fake_fe(argv, **kwargs):
        cmd = argv[argv.index("probtrackx2") :]
        out = root / next(x.split("=", 1)[1] for x in cmd if x.startswith("--dir="))
        tlist = root / next(x.split("=", 1)[1] for x in cmd if x.startswith("--targetmasks="))
        for idx, line in enumerate(tlist.read_text(encoding="utf-8").splitlines()):
            p = Path(line.strip())
            image(out / f"seeds_to_{p.name}", [4, 1, 2, 0, 0] if idx == 0 else [1, 5, 2, 0, 0])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(fe_mod.subprocess, "run", fake_fe)
    fe_summary = fe_mod.run_subject_first_entry(subject_root=root, container=container, runtime="apptainer")
    assert fe_summary["cell_count"] == 2
    assert {c["cell_dir"] for c in fe_summary["cells"]} == {
        "fsl_first_entry/left_ants",
        "fsl_first_entry/ct_left_ants_competitive_weight-unit",
    }

    def fake_ftb(argv, **kwargs):
        cmd = argv[argv.index("find_the_biggest") :]
        in_paths = [root / rel for rel in cmd[1:-1]]
        out_path = root / cmd[-1]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stack = np.stack([nib.load(p).get_fdata() for p in in_paths], axis=0)
        nib.save(nib.Nifti1Image(_fsl_find_the_biggest_reference(stack), np.eye(4)), out_path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ftb_mod.subprocess, "run", fake_ftb)
    parity_summary = ftb_mod.check_subject_find_the_biggest(
        subject_root=root, container=container, runtime="apptainer"
    )
    assert parity_summary["overall_status"] == "PASS"
    # 3 competitive traversal receipts (ST CPU, CT CPU, CT GPU) + 2 first-entry receipts = 5 distinct slugs!
    slugs = [c["cell_slug"] for c in parity_summary["cells"]]
    assert len(slugs) == 5 and len(set(slugs)) == 5
    by_slug = {c["cell_slug"]: c for c in parity_summary["cells"]}
    assert by_slug["fsl_traversal_left_ants"]["on_disk_wta"]["checked"] is True
    assert by_slug["fsl_traversal_left_ants"]["on_disk_wta"]["thresholded"] is True
    assert by_slug["fsl_traversal_left_ants"]["partitions"]["threshold_abstained_voxels"] == 1
    assert by_slug["fsl_traversal_ct_left_ants_competitive_weight-unit"]["on_disk_wta"]["checked"] is False


def test_single_receipt_summary_json_nested_subdir_and_stale_hits_cleanup(source, monkeypatch, tmp_path):
    fe_mod = importlib.import_module("run_fsl_first_entry")

    def fake_fe(argv, **kwargs):
        cmd = argv[argv.index("probtrackx2") :]
        out = source["root"] / next(x.split("=", 1)[1] for x in cmd if x.startswith("--dir="))
        for original in source["maps"]:
            (out / original.name).write_bytes(original.read_bytes())
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(fe_mod.subprocess, "run", fake_fe)
    nested_sub = "fsl_first_entry/nested/custom/left_ants"
    stale_hit = source["root"] / nested_sub / "hits/obsolete_target.nii.gz"
    image(stale_hit, [1, 1, 1, 1, 1])
    stale_prob = source["root"] / nested_sub / "probabilities/obsolete_target.nii.gz"
    image(stale_prob, [1, 1, 1, 1, 1])

    summary_json = tmp_path / "single_summary.json"
    rc = fe_mod.main(
        [
            "--artifact-root",
            str(source["root"]),
            "--source-receipt",
            str(source["receipt"]),
            "--container",
            str(source["container"]),
            "--runtime",
            "apptainer",
            "--output-subdir",
            nested_sub,
            "--summary-json",
            str(summary_json),
        ]
    )
    assert rc == 0
    assert not stale_hit.exists()
    assert not stale_prob.exists()
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["subject_root"] == str(source["root"].resolve())
    assert summary["cell_count"] == 1
    cell = summary["cells"][0]
    assert set(cell.keys()) == {
        "hemisphere",
        "registration_backend",
        "tractography_type",
        "mode",
        "connectivity_weighting",
        "random_seed",
        "target_order",
        "cell_dir",
        "receipt",
        "source_receipt",
        "labels",
        "assignment_state",
        "stop_mask",
    }
    assert cell["cell_dir"] == nested_sub
    assert cell["receipt"] == f"{nested_sub}/fsl_first_entry_receipt.json"


