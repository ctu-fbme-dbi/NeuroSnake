"""Tests for demo/export_paper_figures.py (publication figure export & provenance honesty)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
WORKFLOW_LIB = ROOT / "workflow" / "lib"
for _p in (WORKFLOW_LIB, DEMO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neurosnake import stage_qc, subject_qc  # noqa: E402

EXPORTER_PATH = DEMO / "export_paper_figures.py"
SUBJECT = "demo"
HEMISPHERES = ("left", "right")
TARGETS = ("target_a", "target_b", "target_c")
ZONES = ("S1", "S2", "S3", "pocket")
FAST_BACKENDS = ("ants",)
FULL_BACKENDS = ("ants", "fsl", "fs")
FAST_ROUTES = ("fsl_visit_count", "fsl_first_entry", "mrtrix_traversal", "mrtrix_first_entry")
FULL_ROUTES = (*FAST_ROUTES, "mrtrix_p3")


def _load_exporter():
    if not EXPORTER_PATH.is_file():
        pytest.fail(f"Missing exporter script: {EXPORTER_PATH}")
    spec = importlib.util.spec_from_file_location("demo_export_paper_figures", EXPORTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def phantom_dir(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("demo_make_phantom_fig", DEMO / "make_phantom.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dest = tmp_path_factory.mktemp("phantom-figures")
    module.write_outputs(dest, seed=20260804)
    return dest


def _save_nifti(path: Path, data: np.ndarray, affine: np.ndarray, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, str(path))


def _wta_labels(counts: np.ndarray) -> np.ndarray:
    total = counts.sum(axis=-1)
    maximum = counts.max(axis=-1)
    tied = (counts == maximum[..., None]) & (total[..., None] > 0)
    tie_count = tied.sum(axis=-1)
    return np.where((total > 0) & (tie_count == 1), counts.argmax(axis=-1) + 1, 0).astype(np.int16)


def _route_design_counts(
    route: str,
    zones: dict[str, np.ndarray],
    seed_mask: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    scale = 1000.0 if route in {"mrtrix_traversal", "mrtrix_first_entry"} else 5000.0
    arr = np.zeros((*shape, 3), dtype=np.float32)
    s1 = zones["S1"] & seed_mask
    s2 = zones["S2"] & seed_mask
    s3 = zones["S3"] & seed_mask
    if route == "fsl_visit_count":
        arr[s1] = (0.80 * scale, 0.50 * scale, 0.0)
        arr[s2] = (0.0, 0.75 * scale, 0.25 * scale)
        arr[s3] = (0.0, 0.0, 0.90 * scale)
    elif route == "mrtrix_traversal":
        arr[s1] = (0.40 * scale, 0.85 * scale, 0.0)
        arr[s2] = (0.0, 0.75 * scale, 0.25 * scale)
        arr[s3] = (0.0, 0.0, 0.90 * scale)
    else:
        arr[s1] = (0.80 * scale, 0.02 * scale, 0.0)
        arr[s2] = (0.0, 0.75 * scale, 0.25 * scale)
        arr[s3] = (0.0, 0.0, 0.90 * scale)
    return arr


def _drop_edge_voxels(mask: np.ndarray, count: int) -> np.ndarray:
    out = mask.copy()
    coords = np.argwhere(out)
    if count > 0 and len(coords) > count:
        for idx in coords[:count]:
            out[tuple(idx)] = False
    return out


def _build_demo_figure_fixture(
    root: Path,
    phantom: Path,
    *,
    profile: str = "fast",
    with_qc_report: bool = True,
    verification_overall: str | None = "PASS",
    measured_evidence: bool = False,
) -> tuple[Path, Path]:
    manifest = json.loads((phantom / "phantom_manifest.json").read_text(encoding="utf-8"))
    shape = tuple(manifest["shape"])
    ref_img = nib.load(str(phantom / "masks" / "seeds" / "seed_left.nii.gz"))
    affine = ref_img.affine.copy()

    output_root = root / "output"
    subject_dir = output_root / SUBJECT
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    backends = FULL_BACKENDS if profile == "full" else FAST_BACKENDS
    routes = FULL_ROUTES if profile == "full" else FAST_ROUTES

    dwi_4d = np.asarray(nib.load(str(phantom / "dwi.nii.gz")).dataobj, dtype=np.float32)
    mean_b0 = dwi_4d[..., :4].mean(axis=-1)
    brain_mask = np.asarray(nib.load(str(phantom / "nodif_brain_mask.nii.gz")).dataobj) > 0
    t1_vol = np.asarray(nib.load(str(phantom / "T1.nii.gz")).dataobj, dtype=np.float32)

    _save_nifti(subject_dir / "eddy" / "dwi_unbiased.nii.gz", dwi_4d, affine, np.float32)
    _save_nifti(subject_dir / "masks" / "mean_b0.nii.gz", mean_b0, affine, np.float32)
    _save_nifti(subject_dir / "masks" / "mean_b0_brain_mask_fsl.nii.gz", brain_mask, affine, np.uint8)
    _save_nifti(subject_dir / "masks" / "T1_BE_BrainExtractionMask.nii.gz", brain_mask, affine, np.uint8)
    _save_nifti(subject_dir / "masks" / "T1_debiased.nii.gz", t1_vol, affine, np.float32)
    _save_nifti(subject_dir / "masks" / "MNI_in_T1_fs.nii.gz", t1_vol, affine, np.float32)
    _save_nifti(subject_dir / "masks_dwi" / "T12DWI_ants_Warped.nii.gz", t1_vol, affine, np.float32)
    _save_nifti(subject_dir / "masks_dwi" / "DWI2T1_fsl.nii.gz", mean_b0, affine, np.float32)
    (subject_dir / "masks" / "Atropos_CSF_selection.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "selected_class_index": 1,
                "selection_method": "lowest_intensity_ventricular_overlap",
                "warnings": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Ventricle mask from manifest boxes
    vent_mask = np.zeros(shape, dtype=bool)
    for h in HEMISPHERES:
        (x0, x1), (y0, y1), (z0, z1) = manifest["geometry"]["boxes"][h]["ventricle"]
        vent_mask[x0:x1, y0:y1, z0:z1] = True

    base_excl = np.asarray(nib.load(str(phantom / "masks" / "avoid" / "exclusion_midline.nii.gz")).dataobj) > 0
    zones = {h: {z: np.zeros(shape, dtype=bool) for z in ZONES} for h in HEMISPHERES}
    for h in HEMISPHERES:
        for z in ZONES:
            vox = manifest["zones"][h][z]
            if vox:
                zones[h][z][tuple(np.asarray(vox).T)] = True

    drop_by_backend = {"ants": 0, "fsl": 2, "fs": 4}
    registered_seeds: list[Path] = []
    registered_targets: list[Path] = []
    registered_exclusions: list[Path] = []
    wta_parcellations: list[Path] = []
    tractography_receipts: list[Path] = []

    for backend in backends:
        drop = drop_by_backend[backend]
        excl_mask = _drop_edge_voxels(base_excl, drop)
        excl_path = subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz"
        _save_nifti(excl_path, excl_mask, affine, np.uint8)
        registered_exclusions.append(excl_path)
        _save_nifti(
            subject_dir / "masks_dwi" / f"ventriculars_in_DWI_{backend}_thr.nii.gz",
            vent_mask,
            affine,
            np.uint8,
        )

        for h in HEMISPHERES:
            base_seed = np.asarray(nib.load(str(phantom / "masks" / "seeds" / f"seed_{h}.nii.gz")).dataobj) > 0
            seed_mask = _drop_edge_voxels(base_seed, drop)
            seed_thr = subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_{backend}_thr.nii.gz"
            seed_corr = (
                subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz"
            )
            _save_nifti(seed_thr, seed_mask, affine, np.uint8)
            _save_nifti(seed_corr, seed_mask, affine, np.uint8)
            registered_seeds.append(seed_corr)

            for target in TARGETS:
                base_target = (
                    np.asarray(
                        nib.load(str(phantom / "masks" / "targets" / h / target / f"{target}.nii.gz")).dataobj
                    )
                    > 0
                )
                target_mask = _drop_edge_voxels(base_target, drop)
                t_path = (
                    subject_dir / "masks_dwi" / f"target_{h}" / target / f"{target}_from_mni_in_DWI_{backend}_thr.nii.gz"
                )
                _save_nifti(t_path, target_mask, affine, np.uint8)
                registered_targets.append(t_path)

            # 1) fsl_visit_count
            vc_counts = _route_design_counts("fsl_visit_count", zones[h], seed_mask, shape)
            vc_labels = _wta_labels(vc_counts)
            fsl_res = subject_dir / "fsl_tract" / f"tractography_st_{h}_{backend}_competitive_weight-unit_results"
            fsl_parc = subject_dir / "target_parcellation" / "fsl" / f"{h}_{backend}_competitive_weight-unit"
            fsl_res.mkdir(parents=True, exist_ok=True)
            fsl_parc.mkdir(parents=True, exist_ok=True)

            parc_rows = []
            comp_rows = []
            for idx, target in enumerate(TARGETS, start=1):
                raw_path = fsl_res / f"{h}_{target}_raw.nii.gz"
                _save_nifti(raw_path, vc_counts[..., idx - 1], affine, np.float32)
                parc_rows.append(
                    {
                        "index": idx,
                        "hemisphere": h,
                        "engine": "fsl",
                        "registration_backend": backend,
                        "mode": "competitive",
                        "connectivity_weighting": "unit",
                        "source_target_id": target,
                        "comparison_target_id": target,
                        "source_raw_map_path": str(raw_path),
                    }
                )
                comp_rows.append(
                    {
                        "index": idx,
                        "compartment": target,
                        "voxel_count": int(np.count_nonzero(vc_labels == idx)),
                    }
                )
            _save_nifti(fsl_res / f"{h}_compartments_indexed_voxels.nii.gz", vc_labels, affine, np.int16)
            comp_manifest = fsl_res / "compartment_voxels_manifest.tsv"
            with comp_manifest.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(comp_rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(comp_rows)
            wta_parcellations.append(comp_manifest)

            art_val = fsl_res / "artifact_validation.json"
            art_val.write_text(
                json.dumps(
                    {
                        "schema_version": "neurosnake.artifact-validation.v1",
                        "engine": "fsl",
                        "status": "passed",
                        "metrics": {
                            "waytotal": int(vc_counts.sum()),
                            "target_hit_voxels": int(np.count_nonzero(vc_counts.sum(axis=-1) > 0)),
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            tractography_receipts.append(art_val)

            _save_nifti(fsl_parc / f"{h}_targets_indexed_voxels.nii.gz", vc_labels, affine, np.int16)
            with (fsl_parc / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(parc_rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(parc_rows)

            # 2) fsl_first_entry
            fe_counts = _route_design_counts("fsl_first_entry", zones[h], seed_mask, shape)
            fe_labels = _wta_labels(fe_counts)
            fe_dir = subject_dir / "fsl_first_entry" / f"{h}_{backend}"
            fe_rows = []
            for idx, target in enumerate(TARGETS, start=1):
                _save_nifti(fe_dir / "hits" / f"{target}.nii.gz", fe_counts[..., idx - 1], affine, np.float32)
                fe_rows.append(
                    {
                        "index": idx,
                        "target_id": target,
                        "compartment": target,
                        "hemisphere": h,
                        "registration_backend": backend,
                    }
                )
            _save_nifti(fe_dir / "wta_labels.nii.gz", fe_labels, affine, np.int16)
            with (fe_dir / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(fe_rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(fe_rows)

            # 3 & 4) mrtrix_traversal & mrtrix_first_entry
            mt_counts = _route_design_counts("mrtrix_traversal", zones[h], seed_mask, shape)
            mfe_counts = _route_design_counts("mrtrix_first_entry", zones[h], seed_mask, shape)
            mt_labels = _wta_labels(mt_counts)
            mfe_labels = _wta_labels(mfe_counts)
            bundle = subject_dir / "mrtrix_traversal_st" / f"{h}_{backend}" / "postanalysis"
            bundle_rows = []
            for estimator, c_arr, l_arr in (
                ("traversal", mt_counts, mt_labels),
                ("first_entry", mfe_counts, mfe_labels),
            ):
                _save_nifti(bundle / "state" / f"{estimator}_wta_labels.nii.gz", l_arr, affine, np.int16)
                for idx, target in enumerate(TARGETS, start=1):
                    _save_nifti(
                        bundle / estimator / "hits" / f"{target}.nii.gz",
                        c_arr[..., idx - 1],
                        affine,
                        np.float32,
                    )
                    bundle_rows.append(
                        {
                            "estimator": estimator,
                            "target_id": target,
                            "index": idx,
                            "hit_map": f"{estimator}/hits/{target}.nii.gz",
                        }
                    )
            with (bundle / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(bundle_rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(bundle_rows)
            (bundle / "assignment_state_codebook.json").write_text(
                json.dumps(
                    {
                        "wta_labels": {
                            "0": "unassigned_no_hit_or_tie",
                            "1": "target_a",
                            "2": "target_b",
                            "3": "target_c",
                        }
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            # 5) mrtrix_p3 in full profile
            if "mrtrix_p3" in routes:
                p3_counts = _route_design_counts("mrtrix_p3", zones[h], seed_mask, shape)
                p3_labels = _wta_labels(p3_counts)
                p3_res = subject_dir / "mrtrix_tract_ct" / f"{h}_{backend}_competitive_weight-unit_results"
                p3_nifti = p3_res / "nifti"
                p3_rows = []
                for idx, target in enumerate(TARGETS, start=1):
                    _save_nifti(p3_nifti / f"{h}_{target}_raw.nii.gz", p3_counts[..., idx - 1], affine, np.float32)
                    p3_rows.append(
                        {
                            "index": idx,
                            "compartment": target,
                            "voxel_count": int(np.count_nonzero(p3_labels == idx)),
                        }
                    )
                _save_nifti(p3_nifti / f"{h}_compartments_indexed_voxels.nii.gz", p3_labels, affine, np.int16)
                with (p3_res / "compartment_voxels_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(p3_rows[0]), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(p3_rows)

    if with_qc_report:
        bedpostx_dir = subject_dir / "bedpostx_cpu"
        bedpostx_dir.mkdir(parents=True, exist_ok=True)
        (bedpostx_dir / "mean_f1samples.nii.gz").write_bytes(b"")
        _save_nifti(bedpostx_dir / "mean_f1samples.nii.gz", (brain_mask * 0.6).astype(np.float32), affine, np.float32)
        _save_nifti(bedpostx_dir / "mean_f2samples.nii.gz", (brain_mask * 0.2).astype(np.float32), affine, np.float32)

        cfg = {
            "output_path": str(output_root),
            "connectivity_weighting": "unit",
            "enabled_stages": [
                "preprocess",
                {"seed_mni2dwi": list(backends)},
                {"target_left_to_DWI": list(backends)},
                {"target_right_to_DWI": list(backends)},
                *[f"exclusion_masks_{b}" for b in backends],
                "bedpostx_cpu",
            ],
            "pipeline_settings": {
                "subjects": [SUBJECT],
                "compartments": list(TARGETS),
                "hemispheres": list(HEMISPHERES),
            },
            "dwi_preprocessing": {"phase_pair": ["AP", "PA"]},
            "WTA_tractography": {
                "mrtrix_traversal": {"enabled": True, "mask_algs": list(backends)},
                "engines": {
                    "fsl": {"enabled": True, "mask_algs": list(backends), "modes": ["competitive"]},
                    "mrtrix": {"enabled": profile == "full", "mask_algs": list(backends), "modes": ["competitive"]},
                },
            },
            "connectivity_parcellation": {"enabled": False},
            "quality_control": {"policy": "general_research_v1"},
            "singularity": {"fsl": "/containers/fsl.sif", "ants": "/containers/ants.sif"},
        }
        roles = {
            "preprocessed_dwi": [subject_dir / "eddy" / "dwi_unbiased.nii.gz"],
            "registered_seed_masks": registered_seeds,
            "registered_target_masks": registered_targets,
            "registered_exclusion_masks": registered_exclusions,
            "fsl_tractography_model": [bedpostx_dir],
            "mrtrix_tractography_model": [],
            "tractography_runs": tractography_receipts,
            "wta_parcellations": wta_parcellations,
            "target_parcellation_evaluation": [],
        }
        stage_inputs = {
            "registered_masks": [*registered_seeds, *registered_targets],
            "ventricle_correction": registered_seeds,
            "bedpostx": [bedpostx_dir],
            "wta_segmentation": wta_parcellations,
        }
        plan = subject_qc.build_qc_plan(
            subject=SUBJECT,
            subject_root=subject_dir,
            config=cfg,
            input_manifest={"provider": "custom", "processing_level": "raw", "artifacts": {}},
            expected_by_role=roles,
            selected_targets=wta_parcellations,
            execution_scope={"boundary": "configured_outputs"},
            stage_inputs=stage_inputs,
        )
        subject_qc.write_qc_plan(plan)
        for stg in ("registered_masks", "ventricle_correction", "bedpostx", "wta_segmentation"):
            stage_qc.build_stage_evidence(stg, subject_root=subject_dir, plan=plan)

        report_dir = subject_dir / "qc" / "subject-report"
        subject_qc.build_subject_qc_report(
            subject=SUBJECT,
            subject_root=subject_dir,
            config=cfg,
            input_manifest={"provider": "custom", "processing_level": "raw", "artifacts": {}},
            expected_by_role=roles,
            selected_targets=wta_parcellations,
            execution_scope={"boundary": "configured_outputs"},
            report_json=report_dir / "report.json",
            report_html=report_dir / "index.html",
            plan=plan,
            run_record={
                "attempt": {
                    "attempt_id": "20261205T200000Z-demo",
                    "status": "succeeded",
                    "exit_code": 0,
                    "release_version": "1.0.0",
                    "duration_seconds": 1840,
                },
                "log": {
                    "planned_total": 66 if profile == "fast" else 256,
                    "stages": {
                        "registered_masks": {"finished": 8, "failed": 0, "seconds": 42.0},
                        "ventricle_correction": {"finished": 2, "failed": 0, "seconds": 6.0},
                        "bedpostx": {"finished": 1, "failed": 0, "seconds": 980.0},
                        "wta_segmentation": {"finished": 4, "failed": 0, "seconds": 14.0},
                    },
                    "rules": [],
                },
            },
        )

    if verification_overall is not None:
        (run_dir / "verification.json").write_text(
            json.dumps(
                {
                    "schema_version": "neurosnake.demo-verification.v2",
                    "profile": profile,
                    "active_backends": list(backends),
                    "synthetic": True,
                    "subject": SUBJECT,
                    "overall": verification_overall,
                    "checks": [{"name": "integrity", "status": verification_overall, "message": "ok", "details": {}}],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if measured_evidence:
        (run_dir / "containers.json").write_text(
            json.dumps(
                [
                    {
                        "name": name,
                        "path": f"/containers/{name}.sif",
                        "sha256": hashlib.sha256(name.encode("utf-8")).hexdigest(),
                        "size_bytes": 512_000_000,
                    }
                    for name in ("fsl", "ants", "bash_python", "mrtrix_with_fsl", "mrtrix_with_ants")
                ],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "find_the_biggest_parity.json").write_text(
            json.dumps(
                {
                    "schema_version": "neurosnake.find-the-biggest-parity.v1",
                    "overall_status": "PASS",
                    "measured_in_container": True,
                    "evidence_grade": "measured_container_fsl",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        (run_dir / "containers.json").write_text(
            json.dumps(
                [
                    {
                        "name": "fsl",
                        "path": "/tmp/fake_fsl.sif",
                        "sha256": "0" * 64,
                        "size_bytes": 16,
                    }
                ],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "find_the_biggest_parity.json").write_text(
            json.dumps(
                {
                    "schema_version": "neurosnake.find-the-biggest-parity.v1",
                    "overall_status": "PASS",
                    "measured_in_container": False,
                    "evidence_grade": "synthetic_host_fake",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return run_dir, output_root


def _assert_300_dpi(img: Image.Image) -> None:
    dpi = img.info.get("dpi")
    assert dpi is not None, "PNG lacks DPI metadata"
    assert abs(float(dpi[0]) - 300.0) <= 1.0 and abs(float(dpi[1]) - 300.0) <= 1.0, f"Expected 300 DPI, got {dpi}"


def test_refuses_unverified_or_synthetic_fixture_without_explicit_flag(tmp_path, phantom_dir):
    exporter = _load_exporter()

    # Case 1: Missing verification.json
    run_missing, out_missing = _build_demo_figure_fixture(
        tmp_path / "missing_ver",
        phantom_dir,
        with_qc_report=False,
        verification_overall=None,
        measured_evidence=False,
    )
    with pytest.raises(exporter.FigureExportError, match="allow-synthetic-fixture|verification"):
        exporter.export_paper_figures(
            run_dir=run_missing,
            demo_dir=phantom_dir,
            output_root=out_missing,
            output_dir=tmp_path / "out1",
            skip_html_crops=True,
        )

    # Case 2: Failed verification.json
    run_fail, out_fail = _build_demo_figure_fixture(
        tmp_path / "fail_ver",
        phantom_dir,
        with_qc_report=False,
        verification_overall="FAIL",
        measured_evidence=True,
    )
    with pytest.raises(exporter.FigureExportError, match="FAIL|allow-synthetic-fixture"):
        exporter.export_paper_figures(
            run_dir=run_fail,
            demo_dir=phantom_dir,
            output_root=out_fail,
            output_dir=tmp_path / "out2",
            skip_html_crops=True,
        )

    # Case 3: Passing verification.json, but synthetic host fake container evidence
    run_synth, out_synth = _build_demo_figure_fixture(
        tmp_path / "synth_ver",
        phantom_dir,
        with_qc_report=False,
        verification_overall="PASS",
        measured_evidence=False,
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(EXPORTER_PATH),
            "--run-dir",
            str(run_synth),
            "--demo-dir",
            str(phantom_dir),
            "--output-root",
            str(out_synth),
            "--output-dir",
            str(tmp_path / "out3"),
            "--skip-html-crops",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "allow-synthetic-fixture" in completed.stderr


def test_measured_demo_run_records_measured_evidence_grade(tmp_path, phantom_dir):
    exporter = _load_exporter()
    run_dir, output_root = _build_demo_figure_fixture(
        tmp_path / "measured",
        phantom_dir,
        profile="fast",
        with_qc_report=False,
        verification_overall="PASS",
        measured_evidence=True,
    )
    out_dir = tmp_path / "figures_measured"
    manifest = exporter.export_paper_figures(
        run_dir=run_dir,
        demo_dir=phantom_dir,
        output_root=output_root,
        output_dir=out_dir,
        skip_html_crops=True,
        allow_synthetic_fixture=False,
    )
    assert manifest["evidence_grade"] == "measured_demo_run"
    assert manifest["synthetic_fixture"] is False


def test_full_multibackend_and_html_qc_export_with_synthetic_fixture_tag(tmp_path, phantom_dir):
    exporter = _load_exporter()
    chrome = exporter.discover_chrome_binary()
    assert chrome is not None, "Expected headless Chromium binary to be auto-discovered on this host"

    run_dir, output_root = _build_demo_figure_fixture(
        tmp_path / "full_fixture",
        phantom_dir,
        profile="full",
        with_qc_report=True,
        verification_overall="PASS",
        measured_evidence=False,
    )
    qc_report_dir = output_root / SUBJECT / "qc" / "subject-report"
    before_qc_files = sorted(p.relative_to(qc_report_dir).as_posix() for p in qc_report_dir.rglob("*"))

    out_dir = tmp_path / "figures_full"
    completed = subprocess.run(
        [
            sys.executable,
            str(EXPORTER_PATH),
            "--run-dir",
            str(run_dir),
            "--demo-dir",
            str(phantom_dir),
            "--output-root",
            str(output_root),
            "--output-dir",
            str(out_dir),
            "--allow-synthetic-fixture",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    # Source QC report directory must stay untouched (no leaked temporary HTML/files)
    after_qc_files = sorted(p.relative_to(qc_report_dir).as_posix() for p in qc_report_dir.rglob("*"))
    assert after_qc_files == before_qc_files

    manifest_path = out_dir / "figures_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["evidence_grade"] == "synthetic_test_fixture_non_evidence"
    assert manifest["synthetic_fixture"] is True
    assert manifest["active_backends"] == ["ants", "fsl", "fs"]
    assert manifest["active_routes"] == list(FULL_ROUTES)

    expected_files = (
        "fig_qc_overview.png",
        "fig_qc_stage.png",
        "fig_phantom_wta_panels.png",
        "fig_phantom_wta_panels.pdf",
        "fig_phantom_backends_panels.png",
        "fig_phantom_backends_panels.pdf",
    )
    by_name = {entry["filename"]: entry for entry in manifest["figures"]}
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 2_000, f"Missing or tiny output {fname}"
        assert fname in by_name
        assert by_name[fname]["sha256"] == hashlib.sha256(fpath.read_bytes()).hexdigest()

    # Check PDF vector headers
    for pdf_name in ("fig_phantom_wta_panels.pdf", "fig_phantom_backends_panels.pdf"):
        assert (out_dir / pdf_name).read_bytes().startswith(b"%PDF-")

    # Check PNG DPI, white-background dominance, non-trivial content, and synthetic metadata stamp
    for png_name in (
        "fig_qc_overview.png",
        "fig_qc_stage.png",
        "fig_phantom_wta_panels.png",
        "fig_phantom_backends_panels.png",
    ):
        with Image.open(out_dir / png_name) as img:
            _assert_300_dpi(img)
            assert img.info.get("NeuroSnakeEvidenceGrade") == "synthetic_test_fixture_non_evidence"
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            assert rgb.shape[1] >= 1600, f"{png_name} too narrow for 300-DPI print: {rgb.shape}"
            assert rgb.shape[0] >= 500, f"{png_name} unexpectedly short: {rgb.shape}"
            white_frac = float(np.mean(np.all(rgb >= 245, axis=-1)))
            ink_frac = float(np.mean(np.any(rgb < 220, axis=-1)))
            min_white = 0.30 if png_name == "fig_qc_stage.png" else 0.60
            assert white_frac > min_white, (
                f"{png_name} is not white-background dominant ({white_frac:.3f} <= {min_white})"
            )
            assert ink_frac > 0.015, f"{png_name} appears nearly blank ({ink_frac:.4f})"

    # Verify WTA panels contain distinct route bands (traversal vs first-entry differ in S1)
    with Image.open(out_dir / "fig_phantom_wta_panels.png") as wta_img:
        wta_rgb = np.asarray(wta_img.convert("RGB"), dtype=np.int16)
        h = wta_rgb.shape[0]
        top_band = wta_rgb[int(0.10 * h) : int(0.35 * h), :, :]
        mid_band = wta_rgb[int(0.35 * h) : int(0.60 * h), :, :]
        assert not np.array_equal(top_band, mid_band)


def test_single_backend_fast_export_and_custom_qc_stage_card(tmp_path, phantom_dir):
    exporter = _load_exporter()
    run_dir, output_root = _build_demo_figure_fixture(
        tmp_path / "fast_fixture",
        phantom_dir,
        profile="fast",
        with_qc_report=True,
        verification_overall="PASS",
        measured_evidence=False,
    )
    out_dir = tmp_path / "figures_fast"
    manifest = exporter.export_paper_figures(
        run_dir=run_dir,
        demo_dir=phantom_dir,
        output_root=output_root,
        output_dir=out_dir,
        qc_stage_id="registered_masks",
        allow_synthetic_fixture=True,
    )
    assert manifest["active_backends"] == ["ants"]
    assert manifest["qc_stage_id"] == "registered_masks"
    assert (out_dir / "fig_qc_overview.png").is_file()
    assert (out_dir / "fig_qc_stage.png").is_file()
    assert (out_dir / "fig_phantom_wta_panels.png").is_file()
    assert (out_dir / "fig_phantom_wta_panels.pdf").is_file()
    assert not (out_dir / "fig_phantom_backends_panels.png").exists()

    with pytest.raises(exporter.FigureExportError, match="nonexistent_stage"):
        exporter.export_paper_figures(
            run_dir=run_dir,
            demo_dir=phantom_dir,
            output_root=output_root,
            output_dir=tmp_path / "figures_bad_stage",
            qc_stage_id="nonexistent_stage",
            allow_synthetic_fixture=True,
        )


def test_backend_consensus_marks_unassigned_pocket_seed_boundary_disagreement():
    exporter = _load_exporter()
    shape = (6, 6, 6)
    seed_ants = np.zeros(shape, dtype=bool)
    seed_fs = np.zeros(shape, dtype=bool)
    # Assigned voxel shared by both backends
    seed_ants[1, 1, 1] = True
    seed_fs[1, 1, 1] = True
    # Pocket / unassigned voxel shared by both backends (unanimous 0)
    seed_ants[2, 2, 2] = True
    seed_fs[2, 2, 2] = True
    # Pocket / unassigned voxel present ONLY in ants seed (seed=True, wta=0 vs seed=False, wta=0)
    seed_ants[3, 3, 3] = True

    wta_ants = np.zeros(shape, dtype=np.int32)
    wta_fs = np.zeros(shape, dtype=np.int32)
    wta_ants[1, 1, 1] = 2
    wta_fs[1, 1, 1] = 2

    union_seed, unanimous, _ = exporter._compute_backend_consensus(
        {"ants": seed_ants, "fs": seed_fs},
        {"ants": wta_ants, "fs": wta_fs},
        ("ants", "fs"),
    )
    assert bool(union_seed[1, 1, 1]) and bool(unanimous[1, 1, 1])
    assert bool(union_seed[2, 2, 2]) and bool(unanimous[2, 2, 2])
    assert bool(union_seed[3, 3, 3]) and not bool(unanimous[3, 3, 3]), (
        "Pocket voxel inside only one backend's seed mask must be marked as boundary disagreement, not unanimous 0"
    )


def test_stage_html_keeps_nested_td_details_collapsed_and_retries_clipped_viewport(tmp_path):
    exporter = _load_exporter()
    sample_html = (
        '<!doctype html><html><head></head><body><main>'
        '<section id="wta_segmentation">'
        '<h2>Winner-takes-all segmentation</h2>'
        '<div style="height:520px;border:1px solid #334155;background:#f8fafc">Tall stage block</div>'
        '<details><summary>Checks (1)</summary>'
        '<table><tbody><tr><td>PASS</td><td>'
        '<details><summary>Measurements</summary><pre>{"a": 1}</pre></details>'
        '</td></tr></tbody></table>'
        '</details>'
        '</section></main></body></html>'
    )
    isolated_default = exporter._prepare_isolated_qc_html(
        sample_html,
        "wta_segmentation",
        expand_details=True,
    )
    assert 'sec.querySelectorAll(":scope > details")' in isolated_default
    assert 'sec.querySelectorAll("td details")' not in isolated_default

    chrome = exporter.discover_chrome_binary()
    assert chrome is not None
    report_dir = tmp_path / "qc" / "subject-report"
    report_dir.mkdir(parents=True)

    # Initial viewport_height=260 clips the 520px card; auto-retry doubles height and succeeds
    ok_png = tmp_path / "retried.png"
    rec = exporter._render_html_crop(
        chrome_bin=chrome,
        report_dir=report_dir,
        source_html=sample_html,
        section_id="wta_segmentation",
        expand_details=True,
        destination=ok_png,
        evidence_grade="synthetic_test_fixture_non_evidence",
        title="Retry test",
        viewport_width=800,
        viewport_height=260,
        max_viewport_height=2048,
        scale_factor=2,
    )
    assert ok_png.is_file()
    assert rec["height_px"] > 520 * 2

    # Capping max_viewport_height below the card height must raise FigureExportError rather than silently clipping
    with pytest.raises(exporter.FigureExportError, match="clipped"):
        exporter._render_html_crop(
            chrome_bin=chrome,
            report_dir=report_dir,
            source_html=sample_html,
            section_id="wta_segmentation",
            expand_details=True,
            destination=tmp_path / "clipped.png",
            evidence_grade="synthetic_test_fixture_non_evidence",
            title="Clip failure test",
            viewport_width=800,
            viewport_height=200,
            max_viewport_height=250,
            scale_factor=2,
        )


def test_cli_catches_agreement_error_without_traceback(tmp_path, phantom_dir):
    run_dir, output_root = _build_demo_figure_fixture(
        tmp_path / "bad_grid",
        phantom_dir,
        profile="fast",
        with_qc_report=False,
        verification_overall="PASS",
        measured_evidence=False,
    )
    # Corrupt one registered target mask shape so _load_checked_3d raises AgreementError
    bad_target = (
        output_root
        / SUBJECT
        / "masks_dwi"
        / "target_left"
        / "target_a"
        / "target_a_from_mni_in_DWI_ants_thr.nii.gz"
    )
    _save_nifti(bad_target, np.ones((4, 4, 4), dtype=np.uint8), np.eye(4), np.uint8)

    completed = subprocess.run(
        [
            sys.executable,
            str(EXPORTER_PATH),
            "--run-dir",
            str(run_dir),
            "--demo-dir",
            str(phantom_dir),
            "--output-root",
            str(output_root),
            "--output-dir",
            str(tmp_path / "out_err"),
            "--skip-html-crops",
            "--allow-synthetic-fixture",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert completed.stderr.startswith("ERROR:")
    assert "Traceback" not in completed.stderr

