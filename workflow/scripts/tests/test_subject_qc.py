"""Tests for the mandatory provider-neutral subject QC contract."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake.subject_qc import (  # noqa: E402
    SUBJECT_QC_SCHEMA,
    SubjectQcError,
    build_subject_qc_report,
    collect_subject_qc,
    gate_subject_qc,
    run_record_for_subject,
    _registration_inventory,
)


def _image(path: Path, data: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data), np.eye(4)), path)
    return path


def _fixture(tmp_path: Path) -> tuple[Path, dict, dict, dict[str, list[str]]]:
    subject_root = tmp_path / "out/sub-01"
    shape = (8, 8, 8)
    background = np.indices(shape).sum(axis=0).astype(np.float32) + 1
    mask = np.zeros(shape, dtype=np.uint8)
    mask[2:6, 2:6, 2:6] = 1
    corrected = mask.copy()
    corrected[2, 2, 2] = 0

    _image(subject_root / "masks/mean_b0.nii.gz", background)
    dwi = _image(
        subject_root / "eddy/dwi_unbiased.nii.gz",
        np.stack([background, background], axis=3),
    )
    provenance = subject_root / "provenance/hcp_preprocessed_input.json"
    provenance.parent.mkdir(parents=True)
    provenance.write_text("{}\n", encoding="utf-8")
    _image(subject_root / "masks/T1_BE_BrainExtractionMask.nii.gz", mask)
    _image(subject_root / "masks/mean_b0_brain_mask_fsl.nii.gz", mask)
    _image(subject_root / "masks/T1_debiased.nii.gz", background)

    for path in (
        subject_root / "masks/MNI2T1_ants_1Warp.nii.gz",
        subject_root / "masks_dwi/T12DWI_ants_Warped.nii.gz",
        subject_root / "masks_dwi/T12DWI_ants_InverseWarped.nii.gz",
    ):
        _image(path, background)
    for path in (
        subject_root / "masks/MNI2T1_ants_0GenericAffine.mat",
        subject_root / "masks_dwi/T12DWI_ants_0GenericAffine.mat",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("transform\n", encoding="utf-8")

    seed = _image(
        subject_root
        / "masks_dwi/seed_masks/seed_left_from_mni_in_DWI_ants_corrected.nii.gz",
        corrected,
    )
    _image(
        subject_root / "masks_dwi/seed_masks/seed_left_from_mni_in_DWI_ants_thr.nii.gz",
        mask,
    )
    target = _image(
        subject_root
        / "masks_dwi/target_left/thalamus/target_a_from_mni_in_DWI_ants_thr.nii.gz",
        mask,
    )
    atropos = subject_root / "masks/Atropos_CSF_selection.json"
    atropos.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "pass",
                "selected_class_index": 2,
                "selection_method": "lowest_robust_t1_intensity",
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    source = _image(
        tmp_path / "source/data.nii.gz", np.stack([background, background], axis=3)
    )
    manifest = {
        "subject": "sub-01",
        "provider": "hcp_preprocessed",
        "shell_classification": "single_shell",
        "metadata": {
            "nonzero_shells": [1000],
            "dwi_acquisitions": {"hcp.data": {"volume_count": 2, "gradient_count": 2}},
        },
        "artifacts": {"hcp.data": {"role": "hcp.data", "path": str(source)}},
        "warnings": [],
    }
    config = {
        "output_path": str(tmp_path / "out"),
        "enabled_stages": [
            "preprocess",
            {"seed_mni2dwi": ["ants"]},
            {"target_left_to_DWI": ["ants"]},
        ],
        "input_data": {"processing_level": "hcp_preprocessed"},
        "pipeline_settings": {"dwi_brain_mask": "fsl"},
        "mask_registration_fs": {"t1_to_dwi_backend": "fsl"},
        "quality_control": {
            "policy": "general_research_v1",
            "affine_tolerance_mm": 0.001,
            "probability_tolerance": 1e-6,
            "probability_sum_tolerance": 1e-4,
            "thresholds": {},
        },
    }
    roles = {
        "preprocessed_dwi": [str(dwi), str(provenance)],
        "registered_seed_masks": [str(seed)],
        "registered_target_masks": [str(target)],
        "registered_exclusion_masks": [],
        "registered_anatomy_masks": [],
        "fsl_tractography_model": [],
        "mrtrix_tractography_model": [],
        "tractography_runs": [],
        "target_parcellation_evaluation": [],
    }
    return subject_root, config, manifest, roles


def test_subject_report_keeps_hcp_optional_qc_as_warning(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    report_dir = subject_root / "qc/subject-report"
    report = build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
    )

    assert report["schema_version"] == SUBJECT_QC_SCHEMA
    assert report["overall_status"] == "WARNING"
    assert (report_dir / "index.html").is_file()
    assert list((report_dir / "assets").glob("registered-mask-*.png"))
    assert "Atropos selected class 2" in (report_dir / "index.html").read_text()

    gate_subject_qc(report_dir / "report.json", report_dir / "qc.accepted.json")
    collected = collect_subject_qc(tmp_path / "out")
    assert collected["counts"] == {"PASS": 0, "WARNING": 1, "FAIL": 0}


def test_corrected_seed_outside_thresholded_seed_fails_gate(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    corrected = Path(roles["registered_seed_masks"][0])
    data = np.asanyarray(nib.load(corrected).dataobj).copy()
    data[0, 0, 0] = 1
    _image(corrected, data)
    report_dir = subject_root / "qc/subject-report"
    report = build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
    )

    assert report["overall_status"] == "FAIL"
    assert report_dir.joinpath("report.json").is_file()
    with pytest.raises(SubjectQcError, match="failed mandatory QC"):
        gate_subject_qc(report_dir / "report.json", report_dir / "qc.accepted.json")


def test_partial_scope_is_warning_and_marks_later_stages_not_run(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    report_dir = subject_root / "qc/subject-report"
    report = build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=roles["preprocessed_dwi"],
        execution_scope={"mode": "boundary", "boundary": "preprocessed_dwi"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
    )

    assert report["overall_status"] == "WARNING"
    sections = {section["id"]: section for section in report["sections"]}
    assert sections["registration"]["status"] == "NOT_RUN"
    assert sections["registered_masks"]["status"] == "NOT_RUN"


def test_probability_uncertainty_products_are_cross_checked(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    directory = subject_root / "target_parcellation/mrtrix/left_ants_competitive"
    probability = directory / "probability"
    shape = (8, 8, 8)
    support = np.zeros(shape, dtype=bool)
    support[2:6, 2:6, 2:6] = True
    first = np.zeros(shape, dtype=np.float32)
    second = np.zeros(shape, dtype=np.float32)
    first[support] = 0.75
    second[support] = 0.25
    _image(probability / "target-a.nii.gz", first)
    _image(probability / "target-b.nii.gz", second)
    directory.joinpath("target_manifest.tsv").write_text(
        "target_id\tprobability_map_path\n"
        "a\tprobability/target-a.nii.gz\n"
        "b\tprobability/target-b.nii.gz\n",
        encoding="utf-8",
    )
    _image(directory / "left_target_total_connectivity.nii.gz", support * 10.0)
    _image(directory / "left_target_dominant_probability.nii.gz", first)
    _image(directory / "left_target_second_probability.nii.gz", second)
    margin = np.zeros(shape, dtype=np.float32)
    margin[support] = 0.5
    _image(directory / "left_target_margin.nii.gz", margin)
    entropy = np.zeros(shape, dtype=np.float32)
    entropy[support] = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(2)
    _image(directory / "left_target_entropy.nii.gz", entropy)
    _image(directory / "left_target_assigned_mask.nii.gz", support.astype(np.uint8))
    roles["target_parcellation_evaluation"] = [str(directory)]
    config["connectivity_parcellation"] = {"enabled": True}
    report_dir = subject_root / "qc/subject-report"

    report = build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
    )
    sections = {section["id"]: section for section in report["sections"]}
    assert sections["probability_uncertainty"]["status"] == "PASS"

    bad_margin = margin.copy()
    bad_margin[support] = 0.4
    _image(directory / "left_target_margin.nii.gz", bad_margin)
    report = build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
    )
    assert report["overall_status"] == "FAIL"


def test_single_and_multishell_routes_share_eddyqc_contract():
    multishell = (
        ROOT / "workflow/rules_singularity/preprocess/preprocess_ms.smk"
    ).read_text()
    singleshell = (
        ROOT / "workflow/rules_singularity/preprocess/preprocess_ss.smk"
    ).read_text()
    wrapper = (ROOT / "workflow/scripts/eddy_preproc.sh").read_text()
    for source in (multishell, singleshell):
        assert 'eddy_qc=directory("{output_path}/{subject}/qc/eddy")' in source
        assert "{output.eddy_corrected} \\\n            {output.eddy_qc} {threads} --" in source
    assert '-eddyqc_all "$qc_dir"' in wrapper
    assert '"$qc_dir/quad/qc.json"' in wrapper


def test_ants_registration_qc_uses_forward_warped_t1_in_dwi_space(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    t1_shape = (7, 7, 7)
    t1 = np.indices(t1_shape).sum(axis=0).astype(np.float32) + 1
    _image(subject_root / "masks/T1_debiased.nii.gz", t1)
    _image(subject_root / "masks/T1_BE_BrainExtractionMask.nii.gz", np.ones(t1_shape))
    _image(subject_root / "masks_dwi/T12DWI_ants_InverseWarped.nii.gz", t1)

    report_dir = subject_root / "qc/subject-report"
    report = build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
    )

    registration = next(
        section for section in report["sections"] if section["id"] == "registration"
    )
    nmi = next(
        check
        for check in registration["checks"]
        if check["id"] == "registration.nmi.ants_t1_to_dwi"
    )
    assert nmi["status"] == "PASS"
    assert nmi["artifacts"][0].endswith("T12DWI_ants_Warped.nii.gz")


def test_hcp_bedpostx_receipt_is_checked_as_provenance(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    model = subject_root / "bedpostx_gpu"
    required_names = ["nodif_brain_mask"] + [
        f"merged_{prefix}{fibre}samples"
        for fibre in range(1, 4)
        for prefix in ("th", "ph", "f")
    ]
    for name in required_names:
        _image(model / f"{name}.nii.gz", np.ones((2, 2, 2), dtype=np.float32))
    receipt = subject_root / "provenance/hcp_bedpostx_reuse.json"
    receipt.write_text(
        json.dumps(
            {
                "kind": "hcp_bedpostx",
                "subject": "sub-01",
                "files": {
                    name: {"sha256": "a" * 64, "size_bytes": 1}
                    for name in required_names
                },
            }
        ),
        encoding="utf-8",
    )
    roles["fsl_tractography_model"] = [str(model), str(receipt)]

    report_dir = subject_root / "qc/subject-report"
    report = build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
    )

    bedpostx = next(
        section for section in report["sections"] if section["id"] == "bedpostx"
    )
    assert bedpostx["status"] == "PASS"
    assert [check["status"] for check in bedpostx["checks"]] == ["PASS", "PASS"]
    assert bedpostx["checks"][1]["metrics"]["kind"] == "hcp_bedpostx"


def test_5tt_transform_preserves_tissue_fraction_bounds():
    source = (ROOT / "workflow/rules_singularity/fod_5tt.smk").read_text()

    assert "-n Linear" in source
    assert "-n Bspline[3]" not in source


def test_run_identity_tables_show_digests_and_base_names_only(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    image = tmp_path / "images/fsl_6.0.sif"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fsl image")
    image_digest = hashlib.sha256(b"fsl image").hexdigest()
    input_digest = hashlib.sha256(Path(manifest["artifacts"]["hcp.data"]["path"]).read_bytes()).hexdigest()
    attempt = tmp_path / "out/.neurosnake/attempts/run-1"
    attempt.mkdir(parents=True)
    (attempt / "attempt.json").write_text(
        json.dumps({"attempt_id": "run-1", "status": "succeeded", "exit_code": 0}),
        encoding="utf-8",
    )
    (attempt / "run-identity.json").write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.run-identity.v1",
                "git_commit": None,
                "git_dirty": None,
                "config_layers": [],
                "containers": [
                    {"names": ["fsl"], "path": str(image), "size_bytes": 9, "sha256": image_digest}
                ],
                "inputs": [
                    {
                        "subject": "sub-01",
                        "role": "hcp.data",
                        "path": manifest["artifacts"]["hcp.data"]["path"],
                        "size_bytes": 1,
                        "sha256": input_digest,
                    },
                    {
                        "subject": "sub-02",
                        "role": "hcp.data",
                        "path": "/elsewhere/sub-02.nii.gz",
                        "size_bytes": None,
                        "sha256": None,
                        "error": "missing",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    report_dir = subject_root / "qc/subject-report"
    build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
        run_record=run_record_for_subject(attempt, "sub-01"),
    )

    html = (report_dir / "index.html").read_text()
    assert "Container images" in html and "Input files" in html
    assert f"<code>{image_digest}</code>" in html
    assert f"<code>{input_digest}</code>" in html
    assert "fsl_6.0.sif" in html
    assert "sub-02" not in html
    assert str(tmp_path) not in html


def test_report_shows_the_release_version_beside_the_git_commit(tmp_path: Path) -> None:
    subject_root, config, manifest, roles = _fixture(tmp_path)
    attempt = tmp_path / "out/.neurosnake/attempts/run-1"
    attempt.mkdir(parents=True)
    commit = "0" * 40
    (attempt / "attempt.json").write_text(
        json.dumps(
            {
                "attempt_id": "run-1",
                "status": "succeeded",
                "exit_code": 0,
                "release_version": "1.0.0",
                "git_commit": commit,
            }
        ),
        encoding="utf-8",
    )
    report_dir = subject_root / "qc/subject-report"
    build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
        run_record=run_record_for_subject(attempt, "sub-01"),
    )

    html = (report_dir / "index.html").read_text()
    release_row = "<tr><td>Release version</td><td>1.0.0</td></tr>"
    commit_row = f"<tr><td>Git commit</td><td>{commit}</td></tr>"
    assert release_row + commit_row in html


def test_report_says_when_the_run_recorded_no_commit(tmp_path: Path) -> None:
    subject_root, config, manifest, roles = _fixture(tmp_path)
    attempt = tmp_path / "out/.neurosnake/attempts/run-1"
    attempt.mkdir(parents=True)
    (attempt / "attempt.json").write_text(
        json.dumps(
            {
                "attempt_id": "run-1",
                "status": "succeeded",
                "exit_code": 0,
                "release_version": "1.0.0",
                "git_commit": None,
            }
        ),
        encoding="utf-8",
    )
    report_dir = subject_root / "qc/subject-report"
    build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
        run_record=run_record_for_subject(attempt, "sub-01"),
    )

    html = (report_dir / "index.html").read_text()
    assert "<tr><td>Git commit</td><td>not recorded (not a git clone)</td></tr>" in html


def _identity_report(tmp_path: Path, identity: str | None) -> str:
    subject_root, config, manifest, roles = _fixture(tmp_path)
    attempt = tmp_path / "out/.neurosnake/attempts/run-1"
    attempt.mkdir(parents=True)
    (attempt / "attempt.json").write_text(
        json.dumps({"attempt_id": "run-1", "status": "succeeded", "exit_code": 0}),
        encoding="utf-8",
    )
    if identity is not None:
        (attempt / "run-identity.json").write_text(identity, encoding="utf-8")
    report_dir = subject_root / "qc/subject-report"
    build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
        run_record=run_record_for_subject(attempt, "sub-01"),
    )
    return (report_dir / "index.html").read_text()


def test_run_identity_tables_escape_hostile_file_names(tmp_path: Path):
    tree_digest = "ab" * 32
    identity = json.dumps(
        {
            "containers": [],
            "inputs": [
                {
                    "subject": "sub-01",
                    "role": "hcp.data",
                    "path": str(tmp_path / "<script>x.nii.gz"),
                    "kind": "directory",
                    "sha256": None,
                    "tree_sha256": tree_digest,
                    "file_count": 1,
                    "size_bytes": 1,
                }
            ],
        }
    )

    html = _identity_report(tmp_path, identity)

    assert "<script>x.nii.gz" not in html
    assert "&lt;script&gt;x.nii.gz" in html
    assert tree_digest in html


def test_run_identity_summary_shows_mask_count_digest_and_host_versions(tmp_path: Path):
    digest = "cd" * 32
    identity = json.dumps(
        {
            "containers": [],
            "inputs": [],
            "masks": [
                {
                    "role": "seed",
                    "hemisphere": "left",
                    "compartment": None,
                    "path": str(tmp_path / "seed.nii.gz"),
                    "sha256": "ab" * 32,
                },
                {
                    "role": "target",
                    "hemisphere": "left",
                    "compartment": "thalamus",
                    "path": "/elsewhere/t.nii.gz",
                    "sha256": None,
                    "error": "missing",
                },
            ],
            "masks_sha256": digest,
            "host_environment": {"python": "3.13.7", "snakemake": "9.11.6", "packages": {"numpy": "2.3.3"}},
        }
    )

    html = _identity_report(tmp_path, identity)

    assert f"<tr><td>Masks</td><td>2 entries; combined SHA-256 <code>{digest}</code></td></tr>" in html
    assert "<tr><td>Python</td><td>3.13.7</td></tr>" in html
    assert "<tr><td>Snakemake</td><td>9.11.6</td></tr>" in html
    assert str(tmp_path) not in html
    assert "/elsewhere" not in html


def test_run_identity_tables_are_omitted_without_run_identity_file(tmp_path: Path):
    html = _identity_report(tmp_path, None)

    assert "Container images" not in html
    assert "Input files" not in html


def test_malformed_run_identity_entries_are_ignored(tmp_path: Path):
    identity = json.dumps(
        {
            "containers": {"fsl": "not-a-list"},
            "inputs": [
                "junk",
                3,
                {"subject": "sub-01"},
                {"subject": "sub-01", "role": "hcp.data", "path": None},
                {"subject": "sub-01", "role": None, "path": "/data/x.nii.gz", "sha256": "f" * 64},
            ],
        }
    )

    html = _identity_report(tmp_path, identity)

    assert "Input files" not in html
    assert "Container images" not in html


def _section_checks(report: dict, section_id: str) -> dict[str, dict]:
    section = next(item for item in report["sections"] if item["id"] == section_id)
    return {check["id"]: check for check in section["checks"]}


def _report(subject_root: Path, config, manifest, roles, run_record=None) -> dict:
    report_dir = subject_root / "qc/subject-report"
    return build_subject_qc_report(
        subject="sub-01",
        subject_root=subject_root,
        config=config,
        input_manifest=manifest,
        expected_by_role=roles,
        selected_targets=sum(roles.values(), []),
        execution_scope={"mode": "boundary", "boundary": "configured_outputs"},
        report_json=report_dir / "report.json",
        report_html=report_dir / "index.html",
        run_record=run_record,
    )


def _mif_stub(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"mrtrix image\ndim: 2,2,2\nvox: 1,1,1\nlayout: +0,+1,+2\ndatatype: Float32LE\nfile: . 0\nEND\n"
    path.write_bytes(header + bytes(32))


def test_denoise_phases_come_from_files_without_configuration(tmp_path: Path):
    subject_root, _config, manifest, roles = _fixture(tmp_path)
    for phase in ("LR", "RL"):
        for relative in (
            f"denoising/{phase}_denoised.mif",
            f"denoising/{phase}_noise.mif",
            f"degibbs/{phase}_degibbs.mif",
        ):
            _mif_stub(subject_root / relative)
    raw = {"input_data": {"processing_level": "raw"}}

    report = _report(subject_root, {"output_path": str(tmp_path / "out")}, manifest, roles)
    checks = _section_checks(report, "denoise_gibbs")
    assert "denoise_gibbs.LR.LR_denoised" in checks and "denoise_gibbs.RL.RL_degibbs" in checks
    assert "denoise_gibbs.AP.AP_denoised" not in checks
    assert all(check["status"] != "FAIL" for check in checks.values())
    assert checks["denoise_gibbs.phases"]["status"] == "NOT_APPLICABLE"

    configured = {"output_path": str(tmp_path / "out"), **raw, "dwi_preprocessing": {"phase_pair": ["LR", "RL"]}}
    report = _report(subject_root, configured, manifest, roles)
    assert all(check["status"] == "PASS" for check in _section_checks(report, "denoise_gibbs").values())

    configured_default = {"output_path": str(tmp_path / "out"), **raw, "pipeline_settings": {}}
    report = _report(subject_root, configured_default, manifest, roles)
    assert _section_checks(report, "denoise_gibbs")["denoise_gibbs.AP.AP_denoised"]["status"] == "FAIL"


def test_missing_eddyqc_and_atropos_are_not_applicable_without_configuration(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    (subject_root / "masks/Atropos_CSF_selection.json").unlink()
    report = _report(subject_root, {"output_path": str(tmp_path / "out")}, manifest, roles)

    assert _section_checks(report, "topup_eddy")["eddy.quad"]["status"] == "NOT_APPLICABLE"
    assert _section_checks(report, "ventricle_correction")["ventricle.atropos_csf"]["status"] == "NOT_APPLICABLE"
    assert report["overall_status"] != "FAIL"


def test_missing_eddyqc_and_atropos_stay_failures_with_configuration(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    (subject_root / "masks/Atropos_CSF_selection.json").unlink()
    config["input_data"] = {"processing_level": "raw"}
    report = _report(subject_root, config, manifest, roles)

    assert _section_checks(report, "topup_eddy")["eddy.quad"]["status"] == "FAIL"
    assert _section_checks(report, "ventricle_correction")["ventricle.atropos_csf"]["status"] == "FAIL"


def test_input_manifest_of_a_tree_without_run_record_is_a_warning(tmp_path: Path):
    subject_root, config, manifest, roles = _fixture(tmp_path)
    legacy = {"provider": "unknown", "shell_classification": "unknown", "artifacts": {}, "metadata": {}}
    report = _report(subject_root, {"output_path": str(tmp_path / "out")}, legacy, roles)
    assert _section_checks(report, "input_gradients")["input.resolved_manifest"]["status"] == "WARNING"

    recorded = {"attempt": {"attempt_id": "run-1"}, "log": None}
    report = _report(subject_root, config, legacy, roles, run_record=recorded)
    assert _section_checks(report, "input_gradients")["input.resolved_manifest"]["status"] == "FAIL"


def test_missing_input_manifest_with_configuration_fails_even_without_run_record(tmp_path: Path):
    subject_root, config, _manifest, roles = _fixture(tmp_path)
    legacy = {"provider": "unknown", "shell_classification": "unknown", "artifacts": {}, "metadata": {}}
    report = _report(subject_root, config, legacy, roles)
    assert _section_checks(report, "input_gradients")["input.resolved_manifest"]["status"] == "FAIL"


def test_missing_input_manifest_without_configuration_is_a_warning_with_run_record(tmp_path: Path):
    subject_root, _config, _manifest, roles = _fixture(tmp_path)
    legacy = {"provider": "unknown", "shell_classification": "unknown", "artifacts": {}, "metadata": {}}
    recorded = {"attempt": {"attempt_id": "run-1"}, "log": None}
    report = _report(subject_root, {"output_path": str(tmp_path / "out")}, legacy, roles, run_record=recorded)
    assert _section_checks(report, "input_gradients")["input.resolved_manifest"]["status"] == "WARNING"


def _five_tissue_check(tmp_path: Path, data: np.ndarray) -> dict:
    subject_root, config, manifest, roles = _fixture(tmp_path)
    tissue = subject_root / "fod/5TT_dwi.nii.gz"
    _image(tissue, data)
    roles["mrtrix_tractography_model"] = [str(tissue)]
    report = _report(subject_root, config, manifest, roles)
    return _section_checks(report, "fod_5tt_act")["mrtrix_model.5tt"]


def _tissues(shape=(8, 8, 8)) -> np.ndarray:
    data = np.zeros(shape + (5,), dtype=np.float32)
    data[..., 0] = 0.3
    data[..., 2] = 0.7
    return data


def test_5tt_accepts_tiny_negative_rounding(tmp_path: Path):
    data = _tissues()
    data[0, 0, 0, 1] = -1e-6
    assert _five_tissue_check(tmp_path, data)["status"] == "PASS"


def test_5tt_reports_the_real_negative_value(tmp_path: Path):
    data = _tissues()
    data[1, 2, 3, 4] = -0.01
    check = _five_tissue_check(tmp_path, data)
    assert check["status"] == "FAIL"
    assert "negative" in check["summary"] and "-0.01" in check["summary"]


def test_5tt_reports_a_wrong_volume_count(tmp_path: Path):
    check = _five_tissue_check(tmp_path, _tissues()[..., :4])
    assert check["status"] == "FAIL"
    assert "five tissue volumes" in check["summary"] and "(8, 8, 8, 4)" in check["summary"]


def test_5tt_reports_non_finite_values(tmp_path: Path):
    data = _tissues()
    data[0, 0, 0, 0] = np.nan
    check = _five_tissue_check(tmp_path, data)
    assert check["status"] == "FAIL" and "non-finite" in check["summary"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8])
def test_brain_mask_binary_check_accepts_zero_one_masks(tmp_path: Path, dtype):
    from neurosnake.subject_qc import _mask_metrics

    mask = np.zeros((4, 4, 4), dtype=dtype)
    mask[1:3, 1:3, 1:3] = 1
    metrics, _, _ = _mask_metrics(_image(tmp_path / "mask.nii.gz", mask))
    assert metrics["voxel_count"] == 8


def test_brain_mask_binary_check_accepts_values_within_tolerance_of_zero_and_one(tmp_path: Path):
    from neurosnake.subject_qc import _mask_metrics

    mask = np.zeros((4, 4, 4), dtype=np.float32)
    mask[1:3, 1:3, 1:3] = 1
    mask[0, 0, 0] = 1e-7
    mask[1, 1, 1] = 1 - 1e-7
    metrics, _, _ = _mask_metrics(_image(tmp_path / "mask.nii.gz", mask))
    assert metrics["voxel_count"] == 9  # every value above zero counts as inside


def test_brain_mask_binary_failure_names_the_offending_voxels(tmp_path: Path):
    from neurosnake.subject_qc import _mask_metrics

    mask = np.zeros((4, 4, 4), dtype=np.float32)
    mask[1:3, 1:3, 1:3] = 1
    mask[0, 0, 0] = 0.5
    with pytest.raises(SubjectQcError, match=r"not binary.*1 voxel"):
        _mask_metrics(_image(tmp_path / "mask.nii.gz", mask))


def test_report_css_keeps_cards_at_their_natural_height():
    import re

    from neurosnake.subject_qc import _REPORT_CSS

    assert re.search(r"\.gallery\{[^}]*align-items:start", _REPORT_CSS)


@pytest.mark.parametrize(
    ("model", "backend", "expected"),
    [
        (
            "affine",
            "fsl",
            {
                "MNI2T1_fs.lta",
                "MNI_in_T1_fs.nii.gz",
                "T12DWI_fsl.mat",
                "DWI2T1_fsl.nii.gz",
            },
        ),
        (
            "joint",
            "ants",
            {
                "MNI2T1_fs_warp.nii.gz",
                "MNI_in_T1_fs.nii.gz",
                "T12DWI_ants_0GenericAffine.mat",
                "T12DWI_ants_Warped.nii.gz",
                "T12DWI_ants_InverseWarped.nii.gz",
            },
        ),
        (
            "rigid",
            "fs",
            {
                "MNI2T1_fs.lta",
                "MNI_in_T1_fs.nii.gz",
                "T12DWI_fs.lta",
                "T1_in_DWI_fs.nii.gz",
            },
        ),
    ],
)
def test_fs_registration_qc_inventory_matches_selected_route(
    tmp_path: Path, model: str, backend: str, expected: set[str]
):
    inventory = _registration_inventory(
        {"fs"},
        tmp_path,
        {"mask_registration_fs": {"model": model, "t1_to_dwi_backend": backend}},
    )

    assert {path.name for path in inventory["fs"]} == expected
