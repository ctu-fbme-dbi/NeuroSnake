"""Unit and integration tests for demo/run_repeatability.py ."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Mapping

import nibabel as nib
import numpy as np
import pytest
import yaml
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
WORKFLOW_LIB = ROOT / "workflow" / "lib"
for _p in (WORKFLOW_LIB, DEMO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import compute_demo_agreement as agreement  # noqa: E402
import run_repeatability as rep  # noqa: E402

SUBJECT = "demo"
HEMISPHERES = ("left", "right")
TARGETS = ("target_a", "target_b", "target_c")
ZONES = ("S1", "S2", "S3", "pocket")


@pytest.fixture(scope="module")
def phantom_dir(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("demo_make_phantom_rep", DEMO / "make_phantom.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dest = tmp_path_factory.mktemp("phantom-repeatability")
    module.write_outputs(dest, seed=20260804)
    return dest


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _save_nifti(
    path: Path,
    data: np.ndarray,
    affine: np.ndarray,
    dtype,
    *,
    descrip: str = "",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    if descrip:
        img.header["descrip"] = descrip.encode("ascii")[:79]
    nib.save(img, str(path))


def _write_tck_with_timestamp(
    path: Path,
    streamlines: list[np.ndarray],
    *,
    timestamp: str | None = None,
) -> None:
    """Write a valid MRtrix .tck file, optionally injecting a header timestamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"timestamp": timestamp} if timestamp is not None else {}
    tractogram = nib.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4))
    tck = nib.streamlines.TckFile(tractogram, header=header)
    tck.save(str(path))


def _wta_labels(counts: np.ndarray) -> np.ndarray:
    total = counts.sum(axis=-1)
    maximum = counts.max(axis=-1)
    tied = (counts == maximum[..., None]) & (total[..., None] > 0)
    tie_count = tied.sum(axis=-1)
    return np.where((total > 0) & (tie_count == 1), counts.argmax(axis=-1) + 1, 0).astype(np.int16)


def _base_route_counts(
    route: str,
    zones: Mapping[str, np.ndarray],
    seed_mask: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    scale = 1000.0 if route in {"mrtrix_traversal", "mrtrix_first_entry"} else 5000.0
    arr = np.zeros((*shape, 3), dtype=np.float64)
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


def _populate_pre_tractography_tree(
    subject_dir: Path,
    phantom: Path,
    *,
    backends: tuple[str, ...] = ("ants",),
) -> None:
    manifest = json.loads((phantom / "phantom_manifest.json").read_text(encoding="utf-8"))
    shape = tuple(manifest["shape"])
    ref_img = nib.load(str(phantom / "masks" / "seeds" / "seed_left.nii.gz"))
    affine = ref_img.affine.copy()

    ones = np.ones(shape, dtype=np.uint8)
    _save_nifti(subject_dir / "eddy" / "dwi_unbiased.nii.gz", ones, affine, np.float32)
    _save_nifti(subject_dir / "masks" / "mean_b0.nii.gz", ones, affine, np.float32)
    _save_nifti(subject_dir / "masks" / "mean_b0_brain_mask_fsl.nii.gz", ones, affine, np.uint8)
    _save_nifti(subject_dir / "bedpostx_cpu" / "nodif_brain_mask.nii.gz", ones, affine, np.uint8)
    _save_nifti(subject_dir / "bedpostx_cpu" / "merged_f1samples.nii.gz", ones, affine, np.float32)
    (subject_dir / "fod").mkdir(parents=True, exist_ok=True)
    (subject_dir / "fod" / "wm_fod_norm.mif").write_bytes(b"mrtrix image\ndim: 40,32,24,45\nEND\n")
    _save_nifti(subject_dir / "5tt" / "5TT.nii.gz", ones, affine, np.float32)
    (subject_dir / "qc" / "eddy").mkdir(parents=True, exist_ok=True)
    (subject_dir / "qc" / "eddy" / "qc.json").write_text(
        json.dumps({"qc_mot_abs": 0.12, "qc_mot_rel": 0.08}) + "\n",
        encoding="utf-8",
    )

    base_excl = np.asarray(nib.load(str(phantom / "masks" / "avoid" / "exclusion_midline.nii.gz")).dataobj) > 0
    for backend in backends:
        _save_nifti(
            subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz",
            base_excl,
            affine,
            np.uint8,
        )
        for h in HEMISPHERES:
            base_seed = np.asarray(nib.load(str(phantom / "masks" / "seeds" / f"seed_{h}.nii.gz")).dataobj) > 0
            _save_nifti(
                subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz",
                base_seed,
                affine,
                np.uint8,
            )
            for target in TARGETS:
                t_mask = (
                    np.asarray(
                        nib.load(str(phantom / "masks" / "targets" / h / target / f"{target}.nii.gz")).dataobj
                    )
                    > 0
                )
                _save_nifti(
                    subject_dir / "masks_dwi" / f"target_{h}" / target / f"{target}_from_mni_in_DWI_{backend}_thr.nii.gz",
                    t_mask,
                    affine,
                    np.uint8,
                )


def _populate_tractography_outputs(
    subject_dir: Path,
    phantom: Path,
    *,
    backends: tuple[str, ...] = ("ants",),
    include_p3: bool = False,
    flip_s2_voxels: int = 0,
    noise_seed: int | None = None,
    nifti_descrip: str = "",
    tck_timestamp: str | None = "1700000000.0",
    tck_vertex_jitter: float = 0.0,
) -> None:
    manifest = json.loads((phantom / "phantom_manifest.json").read_text(encoding="utf-8"))
    shape = tuple(manifest["shape"])
    ref_img = nib.load(str(phantom / "masks" / "seeds" / "seed_left.nii.gz"))
    affine = ref_img.affine.copy()

    zones = {
        h: {z: np.zeros(shape, dtype=bool) for z in ZONES}
        for h in HEMISPHERES
    }
    for h in HEMISPHERES:
        for z in ZONES:
            vox = manifest["zones"][h][z]
            if vox:
                zones[h][z][tuple(np.asarray(vox).T)] = True

    rng = np.random.default_rng(noise_seed) if noise_seed is not None else None

    for backend in backends:
        for h in HEMISPHERES:
            seed_path = (
                subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz"
            )
            seed_mask = np.asarray(nib.load(str(seed_path)).dataobj) > 0
            s2_coords = np.argwhere(zones[h]["S2"] & seed_mask)

            def _make_counts(route_key: str) -> np.ndarray:
                counts = _base_route_counts(route_key, zones[h], seed_mask, shape)
                if rng is not None:
                    active = (zones[h]["S1"] | zones[h]["S2"] | zones[h]["S3"]) & seed_mask
                    jitter = rng.uniform(0.0, 5.0, size=(int(active.sum()), 3))
                    counts[active] = np.maximum(0.0, counts[active] + jitter)
                if flip_s2_voxels > 0:
                    for coord in s2_coords[:flip_s2_voxels]:
                        # Flip winner in S2 from target_b (idx 1) to target_c (idx 2)
                        counts[tuple(coord)] = (0.0, 200.0, 800.0)
                return counts.astype(np.float32)

            # 1) fsl_visit_count
            vc_counts = _make_counts("fsl_visit_count")
            vc_labels = _wta_labels(vc_counts)
            fsl_res = subject_dir / "fsl_tract" / f"tractography_st_{h}_{backend}_competitive_weight-unit_results"
            fsl_parc = subject_dir / "target_parcellation" / "fsl" / f"{h}_{backend}_competitive_weight-unit"
            fsl_parc.mkdir(parents=True, exist_ok=True)
            parc_rows = []
            for idx, target in enumerate(TARGETS, start=1):
                _save_nifti(
                    fsl_res / f"{h}_{target}_raw.nii.gz",
                    vc_counts[..., idx - 1],
                    affine,
                    np.float32,
                    descrip=nifti_descrip,
                )
                parc_rows.append(
                    {
                        "index": idx,
                        "hemisphere": h,
                        "engine": "fsl",
                        "registration_backend": backend,
                        "mode": "competitive",
                        "connectivity_weighting": "unit",
                        "source_target_id": target,
                    }
                )
            _save_nifti(
                fsl_parc / f"{h}_targets_indexed_voxels.nii.gz",
                vc_labels,
                affine,
                np.int16,
                descrip=nifti_descrip,
            )
            with (fsl_parc / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(parc_rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(parc_rows)

            # 2) fsl_first_entry
            fe_counts = _make_counts("fsl_first_entry")
            fe_labels = _wta_labels(fe_counts)
            fe_dir = subject_dir / "fsl_first_entry" / f"{h}_{backend}"
            fe_rows = []
            for idx, target in enumerate(TARGETS, start=1):
                _save_nifti(
                    fe_dir / "hits" / f"{target}.nii.gz",
                    fe_counts[..., idx - 1],
                    affine,
                    np.float32,
                    descrip=nifti_descrip,
                )
                fe_rows.append(
                    {
                        "index": idx,
                        "target_id": target,
                        "compartment": target,
                        "hemisphere": h,
                        "registration_backend": backend,
                    }
                )
            _save_nifti(
                fe_dir / "wta_labels.nii.gz",
                fe_labels,
                affine,
                np.int16,
                descrip=nifti_descrip,
            )
            with (fe_dir / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(fe_rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(fe_rows)

            # 3 & 4) mrtrix_traversal + mrtrix_first_entry + cell .tck
            stem = f"{SUBJECT}_{h}_{backend}"
            tck_path = subject_dir / "mrtrix_traversal_st" / f"{h}_{backend}" / "cell" / stem / f"{stem}.tck"
            base_tracks = [
                np.array([[1.0, 2.0, 3.0], [1.0, 6.0 + tck_vertex_jitter, 3.0]], dtype=np.float32),
                np.array([[2.0, 2.0, 4.0], [2.0 - tck_vertex_jitter, 2.0, 4.0]], dtype=np.float32),
            ]
            _write_tck_with_timestamp(tck_path, base_tracks, timestamp=tck_timestamp)

            mt_counts = _make_counts("mrtrix_traversal")
            mfe_counts = _make_counts("mrtrix_first_entry")
            mt_labels = _wta_labels(mt_counts)
            mfe_labels = _wta_labels(mfe_counts)
            bundle = subject_dir / "mrtrix_traversal_st" / f"{h}_{backend}" / "postanalysis"
            bundle_rows = []
            for estimator, c_arr, l_arr in (
                ("traversal", mt_counts, mt_labels),
                ("first_entry", mfe_counts, mfe_labels),
            ):
                _save_nifti(
                    bundle / "state" / f"{estimator}_wta_labels.nii.gz",
                    l_arr,
                    affine,
                    np.int16,
                    descrip=nifti_descrip,
                )
                for idx, target in enumerate(TARGETS, start=1):
                    _save_nifti(
                        bundle / estimator / "hits" / f"{target}.nii.gz",
                        c_arr[..., idx - 1],
                        affine,
                        np.float32,
                        descrip=nifti_descrip,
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
                        },
                        "assignment_state": {"0": "no_hit", "1": "unique", "2": "tie"},
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            # 5) Optional mrtrix_p3
            if include_p3:
                p3_counts = _make_counts("mrtrix_p3") / 5000.0
                p3_labels = _wta_labels(p3_counts)
                p3_res = subject_dir / "mrtrix_tract_ct" / f"{h}_{backend}_competitive_weight-unit_results"
                p3_tck_dir = subject_dir / "mrtrix_tract_ct" / f"{h}_{backend}_competitive_weight-unit"
                _write_tck_with_timestamp(
                    p3_tck_dir / f"{h}_all.tck",
                    base_tracks,
                    timestamp=tck_timestamp,
                )
                p3_rows = []
                for idx, target in enumerate(TARGETS, start=1):
                    _save_nifti(
                        p3_res / "nifti" / f"{h}_{target}_raw.nii.gz",
                        p3_counts[..., idx - 1],
                        affine,
                        np.float32,
                        descrip=nifti_descrip,
                    )
                    p3_rows.append({"index": idx, "compartment": target})
                _save_nifti(
                    p3_res / "nifti" / f"{h}_compartments_indexed_voxels.nii.gz",
                    p3_labels,
                    affine,
                    np.int16,
                    descrip=nifti_descrip,
                )
                with (p3_res / "compartment_voxels_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(p3_rows[0]), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(p3_rows)


def _make_baseline_run(
    root: Path,
    phantom: Path,
    *,
    profile: str = "fast",
) -> Path:
    backends = ("ants", "fsl", "fs") if profile == "full" else ("ants",)
    run_dir = root / f"baseline_{profile}"
    subject_dir = run_dir / "output" / SUBJECT
    _populate_pre_tractography_tree(subject_dir, phantom, backends=backends)
    _populate_tractography_outputs(
        subject_dir,
        phantom,
        backends=backends,
        include_p3=(profile == "full"),
    )
    # Also add a real sealed FSL receipt to prove pre-tractography staging NEVER copies sealed tractography dirs.
    sealed_receipt = (
        subject_dir
        / "fsl_tract"
        / "tractography_st_left_ants_competitive_weight-unit_results"
        / "fsl_probtrackx_receipt.json"
    )
    sealed_receipt.write_text(
        json.dumps({"schema_version": "neurosnake.fsl-probtrackx-receipt.v1"}) + "\n",
        encoding="utf-8",
    )
    # Plant post-tractography QC artifacts to verify qc/eddy is staged while qc/{stages,subject-report,qc.accepted.json} are excluded.
    (subject_dir / "qc" / "stages" / "tractography").mkdir(parents=True, exist_ok=True)
    (subject_dir / "qc" / "stages" / "tractography" / "stage.json").write_text("{}\n", encoding="utf-8")
    (subject_dir / "qc" / "subject-report").mkdir(parents=True, exist_ok=True)
    (subject_dir / "qc" / "subject-report" / "index.html").write_text("<html></html>\n", encoding="utf-8")
    (subject_dir / "qc" / "qc.accepted.json").write_text('{"accepted": true}\n', encoding="utf-8")
    (run_dir / "containers.json").write_text(
        json.dumps([{"name": "fsl", "path": "/tmp/fake.sif", "sha256": "0" * 64, "size_bytes": 10}]) + "\n",
        encoding="utf-8",
    )
    return run_dir


def test_pre_tractography_staging_copies_shared_inputs_and_excludes_sealed_tractography(
    tmp_path: Path, phantom_dir: Path
) -> None:
    baseline_run = _make_baseline_run(tmp_path, phantom_dir, profile="fast")
    baseline_subj = baseline_run / "output" / SUBJECT
    dest_subj = tmp_path / "rep_01" / "output" / SUBJECT

    staged_info = rep.stage_pre_tractography_subject(baseline_subj, dest_subj)
    assert dest_subj.is_dir()
    assert set(staged_info["seeded_entries"]) >= {"eddy", "masks", "masks_dwi", "bedpostx_cpu", "fod", "5tt", "qc"}
    assert (dest_subj / "qc" / "eddy" / "qc.json").is_file()
    assert not (dest_subj / "qc" / "stages").exists()
    assert not (dest_subj / "qc" / "subject-report").exists()
    assert not (dest_subj / "qc" / "qc.accepted.json").exists()
    for forbidden in (
        "fsl_tract",
        "fsl_first_entry",
        "fsl_find_the_biggest",
        "mrtrix_tract_st",
        "mrtrix_tract_ct",
        "mrtrix_traversal_st",
        "target_parcellation",
    ):
        assert not (dest_subj / forbidden).exists()

    # Refuses staging into a non-empty destination or if sealed weighted evidence is planted.
    with pytest.raises(rep.RepeatabilityError, match="empty"):
        rep.stage_pre_tractography_subject(baseline_subj, dest_subj)


def test_byte_sha256_vs_numeric_array_and_tck_vertex_identity_distinction(
    tmp_path: Path, phantom_dir: Path
) -> None:
    """Header/timestamp differences break whole-file SHA-256 while preserving numeric & payload identity."""
    workspace = tmp_path / "ws_header_diff"
    cond_dir = workspace / "conditions" / "single_thread_fixed_seed" / "replicates"

    for idx, ts in enumerate(("1700000001.0", "1700000002.0", "1700000003.0"), start=1):
        rep_dir = cond_dir / f"rep_{idx:02d}"
        subj_dir = rep_dir / "output" / SUBJECT
        _populate_pre_tractography_tree(subj_dir, phantom_dir, backends=("ants",))
        _populate_tractography_outputs(
            subj_dir,
            phantom_dir,
            backends=("ants",),
            nifti_descrip=f"run-stamp-{idx}",
            tck_timestamp=ts,
            tck_vertex_jitter=0.0,
        )

    summary = rep.analyze_repeatability_workspace(
        workspace_dir=workspace,
        demo_dir=phantom_dir,
        profile="fast",
        evidence_grade="synthetic_fixture",
    )
    cond_a = summary["conditions"]["single_thread_fixed_seed"]
    assert cond_a["status"] == "EVALUATED"
    assert cond_a["replicate_count"] == 3

    cell = cond_a["cells"]["mrtrix_traversal@ants"]["pooled"]
    # Whole-file SHA-256 differs because NIfTI descrip and .tck timestamp headers differ:
    assert cell["identity"]["wta_file_sha256_identical_all_replicates"] is False
    assert cell["identity"]["raw_hits_file_sha256_identical_all_replicates"] is False
    assert cell["identity"]["tck_file_sha256_identical_all_replicates"] is False
    # Binary .tck streamline payload and numeric arrays/vertices ARE 100% identical:
    assert cell["identity"]["tck_payload_sha256_identical_all_replicates"] is True
    assert cell["identity"]["tck_vertices_exact_equal_all_replicates"] is True
    assert cell["identity"]["tck_vertices_allclose_all_replicates"] is True
    assert cell["identity"]["raw_hits_exact_equal_all_replicates"] is True
    assert cell["identity"]["raw_hits_numeric_allclose_all_replicates"] is True
    assert cell["identity"]["wta_exact_voxel_match_all_replicates"] is True
    assert cell["pairwise_summary"]["exact_wta_agreement_pct"]["mean"] == pytest.approx(100.0)
    assert cell["zone_swing"]["S2"]["max_voxel_count_swing"] == 0


def test_execute_mode_orchestrates_conditions_abc_and_honors_missing_condition_d(
    tmp_path: Path, phantom_dir: Path
) -> None:
    baseline_run = _make_baseline_run(tmp_path, phantom_dir, profile="fast")
    workspace = tmp_path / "exec_ws"
    observed_calls: list[dict[str, object]] = []

    def fake_executor(spec: rep.ReplicateRunSpec) -> None:
        observed_calls.append(
            {
                "condition": spec.condition_name,
                "replicate_id": spec.replicate_id,
                "threads": spec.threads,
                "master_seed": spec.master_seed,
                "random_seed": spec.random_seed,
                "mrtrix_rng_seeds": dict(spec.mrtrix_stage_seeds),
            }
        )
        # Verify pre-tractography products were already staged before executor runs!
        assert (spec.subject_root / "eddy" / "dwi_unbiased.nii.gz").is_file()
        assert not (spec.subject_root / "fsl_tract").exists()

        if spec.condition_name == "single_thread_fixed_seed":
            # Exact bitwise identity across all replicates (fixed timestamp, no header diff)
            _populate_tractography_outputs(
                spec.subject_root,
                phantom_dir,
                backends=("ants",),
                flip_s2_voxels=0,
                noise_seed=None,
                nifti_descrip="fixed",
                tck_timestamp="1700000000.0",
                tck_vertex_jitter=0.0,
            )
        elif spec.condition_name == "multithread_fixed_seed":
            # Multithreaded scheduling: 0 voxels flipped on odd reps, 2 S2 voxels flipped on even reps
            flip = 2 if (spec.replicate_index % 2 == 1) else 0
            _populate_tractography_outputs(
                spec.subject_root,
                phantom_dir,
                backends=("ants",),
                flip_s2_voxels=flip,
                noise_seed=100 + spec.replicate_index,
                nifti_descrip=f"mt-{spec.replicate_id}",
                tck_timestamp=f"170000010{spec.replicate_index}.0",
                tck_vertex_jitter=1e-4 * spec.replicate_index,
            )
        elif spec.condition_name == "multithread_varied_seed":
            # Varied Monte Carlo seeds: flip replicate_index voxels in S2 (0, 1, 2, 3 -> swing = 3!)
            _populate_tractography_outputs(
                spec.subject_root,
                phantom_dir,
                backends=("ants",),
                flip_s2_voxels=spec.replicate_index,
                noise_seed=1000 + spec.random_seed,
                nifti_descrip=f"vs-{spec.replicate_id}",
                tck_timestamp=f"170000020{spec.replicate_index}.0",
                tck_vertex_jitter=1e-2 * (spec.replicate_index + 1),
            )
        else:
            raise AssertionError(f"Unexpected condition {spec.condition_name}")

    summary = rep.run_repeatability(
        workspace_dir=workspace,
        demo_dir=phantom_dir,
        baseline_run_dir=baseline_run,
        profile="fast",
        n_single_thread=3,
        n_multithread=4,
        n_varied_seed=4,
        master_seed=20260804,
        random_seed=42,
        execute=True,
        replicate_executor=fake_executor,
        evidence_grade="synthetic_fixture",
    )

    assert (workspace / "repeatability_summary.json").is_file()
    assert (workspace / "repeatability_summary.md").is_file()
    assert summary["evidence_grade"] == "synthetic_fixture"

    # Check orchestration call counts and seed/thread schedules
    assert len(observed_calls) == 3 + 4 + 4
    cond_a_calls = [c for c in observed_calls if c["condition"] == "single_thread_fixed_seed"]
    cond_b_calls = [c for c in observed_calls if c["condition"] == "multithread_fixed_seed"]
    cond_c_calls = [c for c in observed_calls if c["condition"] == "multithread_varied_seed"]

    assert all(c["threads"] == 1 and c["master_seed"] == 20260804 and c["random_seed"] == 42 for c in cond_a_calls)
    assert len({json.dumps(c["mrtrix_rng_seeds"], sort_keys=True) for c in cond_a_calls}) == 1

    assert all(c["threads"] == 4 and c["master_seed"] == 20260804 and c["random_seed"] == 42 for c in cond_b_calls)
    assert len({json.dumps(c["mrtrix_rng_seeds"], sort_keys=True) for c in cond_b_calls}) == 1

    assert [c["master_seed"] for c in cond_c_calls] == [20260804 + k for k in range(4)]
    assert [c["random_seed"] for c in cond_c_calls] == [42 + k for k in range(4)]
    # Every replicate in Condition C must derive a distinct MRtrix stage_seed!
    assert len({json.dumps(c["mrtrix_rng_seeds"], sort_keys=True) for c in cond_c_calls}) == 4

    # Condition A: 100% bitwise SHA-256 AND numeric identity
    ca_fsl = summary["conditions"]["single_thread_fixed_seed"]["cells"]["fsl_visit_count@ants"]["pooled"]
    ca_mrt = summary["conditions"]["single_thread_fixed_seed"]["cells"]["mrtrix_traversal@ants"]["pooled"]
    assert ca_fsl["identity"]["wta_file_sha256_identical_all_replicates"] is True
    assert ca_fsl["identity"]["raw_hits_file_sha256_identical_all_replicates"] is True
    assert ca_mrt["identity"]["tck_file_sha256_identical_all_replicates"] is True
    assert ca_mrt["identity"]["tck_payload_sha256_identical_all_replicates"] is True
    assert ca_mrt["zone_swing"]["S1"]["max_voxel_count_swing"] == 0
    assert ca_mrt["zone_swing"]["S2"]["max_voxel_count_swing"] == 0
    assert ca_mrt["zone_swing"]["S3"]["max_voxel_count_swing"] == 0
    assert ca_mrt["zone_swing"]["pocket"]["max_voxel_count_swing"] == 0

    # Condition B: 2 voxels flipped per hemisphere -> 2 per hemisphere, 4 pooled in S2!
    cb_fsl_left = summary["conditions"]["multithread_fixed_seed"]["cells"]["fsl_visit_count@ants"]["left"]
    cb_fsl_pooled = summary["conditions"]["multithread_fixed_seed"]["cells"]["fsl_visit_count@ants"]["pooled"]
    assert cb_fsl_left["zone_swing"]["S2"]["max_voxel_count_swing"] == 2
    assert cb_fsl_pooled["zone_swing"]["S2"]["max_voxel_count_swing"] == 4
    assert cb_fsl_pooled["zone_swing"]["S1"]["max_voxel_count_swing"] == 0
    assert cb_fsl_pooled["zone_swing"]["pocket"]["max_voxel_count_swing"] == 0
    assert cb_fsl_pooled["pairwise_summary"]["exact_wta_agreement_pct"]["min"] < 100.0

    # Condition C: 0, 1, 2, 3 voxels flipped per hemisphere -> swing = 3 per hemisphere, 6 pooled in S2!
    cc_fsl_left = summary["conditions"]["multithread_varied_seed"]["cells"]["fsl_visit_count@ants"]["left"]
    cc_fsl_pooled = summary["conditions"]["multithread_varied_seed"]["cells"]["fsl_visit_count@ants"]["pooled"]
    assert cc_fsl_left["zone_swing"]["S2"]["max_voxel_count_swing"] == 3
    assert cc_fsl_pooled["zone_swing"]["S2"]["max_voxel_count_swing"] == 6

    # Condition D: MUST be NOT_PROVIDED (never PASS or fabricated!) when --platform-b-run-dir is absent
    cond_d = summary["conditions"]["cross_platform_fixed_seed"]
    assert cond_d["status"] == "NOT_PROVIDED"
    assert cond_d["status"] != "PASS"
    assert cond_d["cells"] is None


def test_cross_platform_condition_d_and_cli_analyze_only_with_independent_metric_oracles(
    tmp_path: Path, phantom_dir: Path
) -> None:
    """CLI --analyze-only + --platform-a-run-dir / --platform-b-run-dir matches scipy/sklearn oracles."""
    plat_a = tmp_path / "wsl2_run"
    plat_b = tmp_path / "pbs_run"
    for rdir, flip, noise in ((plat_a, 0, None), (plat_b, 3, 777)):
        sdir = rdir / "output" / SUBJECT
        _populate_pre_tractography_tree(sdir, phantom_dir, backends=("ants", "fsl", "fs"))
        _populate_tractography_outputs(
            sdir,
            phantom_dir,
            backends=("ants", "fsl", "fs"),
            include_p3=True,
            flip_s2_voxels=flip,
            noise_seed=noise,
        )

    out_ws = tmp_path / "compare_ws"
    completed = subprocess.run(
        [
            sys.executable,
            str(DEMO / "run_repeatability.py"),
            "--analyze-only",
            "--workspace-dir",
            str(out_ws),
            "--demo-dir",
            str(phantom_dir),
            "--profile",
            "full",
            "--platform-a-run-dir",
            str(plat_a),
            "--platform-b-run-dir",
            str(plat_b),
            "--platform-a-label",
            "wsl2_workstation",
            "--platform-b-label",
            "pbs_cluster",
            "--synthetic-fixture",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    summary = json.loads((out_ws / "repeatability_summary.json").read_text(encoding="utf-8"))
    cond_d = summary["conditions"]["cross_platform_fixed_seed"]
    assert cond_d["status"] == "EVALUATED"
    assert cond_d["platform_a_label"] == "wsl2_workstation"
    assert cond_d["platform_b_label"] == "pbs_cluster"
    assert "mrtrix_p3@fs" in cond_d["cells"]
    p3_fs_ident = cond_d["cells"]["mrtrix_p3@fs"]["pooled"]["identity"]
    assert isinstance(p3_fs_ident["tck_file_sha256_identical_all_replicates"], bool)
    assert isinstance(p3_fs_ident["tck_payload_sha256_identical_all_replicates"], bool)
    assert isinstance(p3_fs_ident["tck_vertices_exact_equal_all_replicates"], bool)
    assert p3_fs_ident["tck_payload_sha256_identical_all_replicates"] is True
    assert p3_fs_ident["tck_vertices_exact_equal_all_replicates"] is True

    # Independently verify left hemisphere fsl_visit_count@ants metrics against sklearn & scipy!
    sdir_a = plat_a / "output" / SUBJECT
    sdir_b = plat_b / "output" / SUBJECT
    seed_mask = (
        np.asarray(
            nib.load(
                str(sdir_a / "masks_dwi" / "seed_masks" / "seed_left_from_mni_in_DWI_ants_corrected.nii.gz")
            ).dataobj
        )
        > 0
    )
    wta_a = np.rint(
        nib.load(
            str(sdir_a / "target_parcellation" / "fsl" / "left_ants_competitive_weight-unit" / "left_targets_indexed_voxels.nii.gz")
        ).get_fdata()
    ).astype(int)[seed_mask]
    wta_b = np.rint(
        nib.load(
            str(sdir_b / "target_parcellation" / "fsl" / "left_ants_competitive_weight-unit" / "left_targets_indexed_voxels.nii.gz")
        ).get_fdata()
    ).astype(int)[seed_mask]
    hits_a = np.stack(
        [
            np.asarray(
                nib.load(
                    str(sdir_a / "fsl_tract" / "tractography_st_left_ants_competitive_weight-unit_results" / f"left_{t}_raw.nii.gz")
                ).dataobj,
                dtype=np.float64,
            )[seed_mask]
            for t in TARGETS
        ],
        axis=0,
    )
    hits_b = np.stack(
        [
            np.asarray(
                nib.load(
                    str(sdir_b / "fsl_tract" / "tractography_st_left_ants_competitive_weight-unit_results" / f"left_{t}_raw.nii.gz")
                ).dataobj,
                dtype=np.float64,
            )[seed_mask]
            for t in TARGETS
        ],
        axis=0,
    )

    observed_left = cond_d["cells"]["fsl_visit_count@ants"]["left"]
    expected_ari = float(adjusted_rand_score(wta_a, wta_b))
    expected_exact_pct = float(100.0 * np.mean(wta_a == wta_b))
    expected_raw_r = float(pearsonr(hits_a.ravel(), hits_b.ravel()).statistic)
    expected_raw_rho = float(spearmanr(hits_a.ravel(), hits_b.ravel()).statistic)
    expected_raw_ccc = agreement.lins_ccc(hits_a.ravel(), hits_b.ravel())

    assert observed_left["pairwise_summary"]["ari"]["mean"] == pytest.approx(expected_ari, abs=1e-10)
    assert observed_left["pairwise_summary"]["exact_wta_agreement_pct"]["mean"] == pytest.approx(
        expected_exact_pct, abs=1e-10
    )
    assert observed_left["pairwise_summary"]["raw_pearson_r"]["mean"] == pytest.approx(expected_raw_r, abs=1e-10)
    assert observed_left["pairwise_summary"]["raw_spearman_rho"]["mean"] == pytest.approx(expected_raw_rho, abs=1e-10)
    assert observed_left["pairwise_summary"]["raw_lins_ccc"]["mean"] == pytest.approx(expected_raw_ccc, abs=1e-10)
    assert observed_left["zone_swing"]["S2"]["max_voxel_count_swing"] == 3


def test_cli_execute_with_runner_hook_stages_and_analyzes_workspace(
    tmp_path: Path, phantom_dir: Path
) -> None:
    baseline_run = _make_baseline_run(tmp_path, phantom_dir, profile="fast")
    ws = tmp_path / "cli_hook_ws"
    hook = tmp_path / "populate_hook.py"
    hook.write_text(
        f"#!{sys.executable}\n"
        f"import json, sys\n"
        f"from pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        f"import test_demo_repeatability as tdr\n"
        f"spec_path = Path(sys.argv[1])\n"
        f"spec = json.loads(spec_path.read_text(encoding='utf-8'))\n"
        f"subj_root = spec_path.parent / 'output' / 'demo'\n"
        f"tdr._populate_tractography_outputs(\n"
        f"    subj_root,\n"
        f"    Path({str(phantom_dir)!r}),\n"
        f"    backends=('ants',),\n"
        f"    flip_s2_voxels=0,\n"
        f"    nifti_descrip='hook',\n"
        f"    tck_timestamp='1700000000.0',\n"
        f")\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)

    completed = subprocess.run(
        [
            sys.executable,
            str(DEMO / "run_repeatability.py"),
            "--execute",
            "--workspace-dir",
            str(ws),
            "--demo-dir",
            str(phantom_dir),
            "--baseline-run-dir",
            str(baseline_run),
            "--profile",
            "fast",
            "--n-single-thread",
            "2",
            "--n-multithread",
            "0",
            "--n-varied-seed",
            "2",
            "--runner-hook",
            str(hook),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    summary = json.loads((ws / "repeatability_summary.json").read_text(encoding="utf-8"))
    assert summary["evidence_grade"] == "synthetic_fixture"
    assert summary["conditions"]["single_thread_fixed_seed"]["status"] == "EVALUATED"
    assert summary["conditions"]["multithread_fixed_seed"]["status"] == "NOT_PROVIDED"
    assert summary["conditions"]["multithread_varied_seed"]["status"] == "EVALUATED"
    assert summary["conditions"]["cross_platform_fixed_seed"]["status"] == "NOT_PROVIDED"


def test_p3_tck_path_uses_hemisphere_all_tck_not_subject_prefixed(tmp_path: Path) -> None:
    subj_dir = tmp_path / "output" / SUBJECT
    tck_dir = subj_dir / "mrtrix_tract_ct" / "left_fs_competitive_weight-unit"
    tck_dir.mkdir(parents=True, exist_ok=True)
    wrong_tck = tck_dir / f"{SUBJECT}_left_all_tracks.tck"
    wrong_tck.write_bytes(b"wrong")
    _, _, resolved_none = rep._route_artifact_paths(subj_dir, SUBJECT, "left", "fs", "mrtrix_p3", TARGETS)
    assert resolved_none is None

    right_tck = tck_dir / "left_all.tck"
    right_tck.write_bytes(b"right")
    _, _, resolved_tck = rep._route_artifact_paths(subj_dir, SUBJECT, "left", "fs", "mrtrix_p3", TARGETS)
    assert resolved_tck == right_tck


def test_container_binds_omp_threads_checkout_policy_and_scoped_gate_env(
    tmp_path: Path, phantom_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Symlinked bind paths include both resolved physical path and resolved:lexical mapping.
    real_dir = tmp_path / "real_mount" / "data"
    real_dir.mkdir(parents=True, exist_ok=True)
    sym_parent = tmp_path / "home_link"
    sym_parent.symlink_to(tmp_path / "real_mount", target_is_directory=True)
    lexical_dir = sym_parent / "data"

    bind_entries = rep._build_bind_entries([lexical_dir, real_dir])
    assert str(real_dir.resolve()) in bind_entries
    assert f"{real_dir.resolve()}:{lexical_dir}" in bind_entries

    # 2) Pre-tckgen checkout_policy_error aborts BEFORE launching any container subprocess.
    baseline_run = _make_baseline_run(tmp_path, phantom_dir, profile="fast")
    rep_dir = tmp_path / "dirty_check_rep"
    rep_out = rep_dir / "output"
    rep_subj = rep_out / SUBJECT
    rep.stage_pre_tractography_subject(baseline_run / "output" / SUBJECT, rep_subj)

    spec = rep.ReplicateRunSpec(
        condition_name="multithread_fixed_seed",
        condition_code="B",
        replicate_index=0,
        replicate_id="rep_01",
        run_dir=rep_dir,
        output_root=rep_out,
        subject_root=rep_subj,
        subject=SUBJECT,
        profile="fast",
        backends=("ants",),
        include_p3=False,
        threads=4,
        p3_threads=18,
        starts_per_voxel=1000,
        master_seed=20260804,
        random_seed=42,
        stochastic_mode="regression",
        stochastic_replicate_tag="fixed",
        mrtrix_stage_seeds={"left_ants": 12345, "right_ants": 67890},
    )
    fake_mrtrix_sif = tmp_path / "mrtrix_with_fsl.sif"
    fake_mrtrix_sif.write_bytes(b"sif")

    subprocess_invocations: list[list[str]] = []
    monkeypatch.setattr(
        rep,
        "project_source",
        lambda _repo: {"commit": "a" * 40, "branch": "main", "clean": False},
    )
    monkeypatch.setattr(
        rep.subprocess,
        "run",
        lambda argv, *a, **kw: subprocess_invocations.append([str(x) for x in argv]),
    )
    with pytest.raises(rep.RepeatabilityError, match="tracked changes"):
        rep._execute_mrtrix_traversal_cell_and_postanalysis(
            spec=spec,
            hemisphere="left",
            backend="ants",
            mrtrix_container=fake_mrtrix_sif,
            container_runtime="apptainer",
            bind_entries=bind_entries,
        )
    assert subprocess_invocations == []

    # 3) Scoped APPTAINER_BIND / SINGULARITY_BIND around run_native_exclusion_gate restores os.environ.
    import os

    monkeypatch.setenv("APPTAINER_BIND", "/orig/bind")
    monkeypatch.delenv("SINGULARITY_BIND", raising=False)
    captured_gate_env: dict[str, str | None] = {}

    def _fake_subproc_ok(argv, *a, **kw):
        cmd_strs = [str(x) for x in argv]
        subprocess_invocations.append(cmd_strs)
        if "tckgen" in cmd_strs:
            out_tck = Path(cmd_strs[cmd_strs.index("tckgen") + 2])
            out_seeds = Path(cmd_strs[cmd_strs.index("-output_seeds") + 1])
            _write_tck_with_timestamp(
                out_tck,
                [np.array([[1.0, 2.0, 3.0], [1.0, 6.0, 3.0]], dtype=np.float32)],
                timestamp="1700000000.0",
            )
            out_seeds.write_text("0,0,1.0,2.0,3.0\n", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if "tckinfo" in cmd_strs:
            return subprocess.CompletedProcess(argv, 0, stdout="  count: 1\n  total_count: 1\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    def _fake_gate(**_kwargs):
        captured_gate_env["APPTAINER_BIND"] = os.environ.get("APPTAINER_BIND")
        captured_gate_env["SINGULARITY_BIND"] = os.environ.get("SINGULARITY_BIND")
        raise RuntimeError("stop_after_gate_env_check")

    monkeypatch.setattr(rep, "project_source", lambda _repo: {"commit": "", "branch": "", "clean": True, "release_version": "1.0.0"})
    monkeypatch.setattr(rep.subprocess, "run", _fake_subproc_ok)
    monkeypatch.setattr(
        rep,
        "validate_mrtrix_group",
        lambda **kw: (
            Path(kw["receipt_path"]).write_text('{"status":"passed"}\n', encoding="utf-8"),
            {"schema_version": "v1", "status": "passed", "metrics": {"streamlines": 1}},
        )[1],
    )
    monkeypatch.setattr(rep, "resolve_mrtrix_commit", lambda _c, _v: {"commit": "deadbeef"})
    monkeypatch.setattr(rep, "run_native_exclusion_gate", _fake_gate)

    expected_csv = ",".join(bind_entries)
    with pytest.raises(RuntimeError, match="stop_after_gate_env_check"):
        rep._execute_mrtrix_traversal_cell_and_postanalysis(
            spec=spec,
            hemisphere="left",
            backend="ants",
            mrtrix_container=fake_mrtrix_sif,
            container_runtime="apptainer",
            bind_entries=bind_entries,
        )
    assert captured_gate_env["APPTAINER_BIND"] == expected_csv
    assert captured_gate_env["SINGULARITY_BIND"] == expected_csv
    # Restored even on exception:
    assert os.environ.get("APPTAINER_BIND") == "/orig/bind"
    assert "SINGULARITY_BIND" not in os.environ

    # 4) _make_container_replicate_executor sets OMP_NUM_THREADS for Snakemake and run_fsl_first_entry.py.
    fake_cdir = tmp_path / "containers"
    fake_cdir.mkdir(parents=True, exist_ok=True)
    (fake_cdir / "fsl.sif").write_bytes(b"fsl")
    (fake_cdir / "mrtrix_with_fsl.sif").write_bytes(b"mrtrix")

    exec_envs: list[tuple[str, dict[str, str]]] = []

    def _capture_exec_subproc(argv, *a, **kw):
        cmd_strs = [str(x) for x in argv]
        env_arg = dict(kw.get("env") or {})
        if "neurosnake" in cmd_strs:
            exec_envs.append(("snakemake", env_arg))
        elif any(s.endswith("run_fsl_first_entry.py") for s in cmd_strs):
            exec_envs.append(("fsl_first_entry", env_arg))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(rep.subprocess, "run", _capture_exec_subproc)
    monkeypatch.setattr(rep, "_execute_mrtrix_traversal_cell_and_postanalysis", lambda **_kw: None)

    executor_fn = rep._make_container_replicate_executor(
        demo_dir=phantom_dir,
        container_dir=fake_cdir,
        container_set="split",
        container_runtime="apptainer",
        synthmorph_sif=None,
        fs_license_path=None,
    )
    executor_fn(spec)
    assert [label for label, _ in exec_envs] == ["snakemake", "fsl_first_entry"]
    for _, e in exec_envs:
        assert e["OMP_NUM_THREADS"] == "4"
        assert e["APPTAINERENV_OMP_NUM_THREADS"] == "4"
        assert e["SINGULARITYENV_OMP_NUM_THREADS"] == "4"


def test_include_p3_enforces_frozen_18_threads_and_act_baseline_prerequisites(
    tmp_path: Path, phantom_dir: Path
) -> None:
    baseline_fast = _make_baseline_run(tmp_path, phantom_dir, profile="fast")

    # Non-18 p3_threads rejected whenever want_p3 is True:
    with pytest.raises(rep.RepeatabilityError, match="18"):
        rep.run_repeatability(
            workspace_dir=tmp_path / "ws_bad_p3_threads",
            demo_dir=phantom_dir,
            baseline_run_dir=baseline_fast,
            profile="fast",
            include_p3=True,
            p3_threads=8,
            execute=False,
        )

    # Real container execution (--execute without replicate_executor) requires gmwmSeed.mif and 5TT_dwi.nii.gz:
    with pytest.raises(rep.RepeatabilityError, match="--profile full"):
        rep.run_repeatability(
            workspace_dir=tmp_path / "ws_missing_act",
            demo_dir=phantom_dir,
            baseline_run_dir=baseline_fast,
            profile="fast",
            include_p3=True,
            p3_threads=18,
            n_single_thread=2,
            n_multithread=0,
            n_varied_seed=0,
            execute=True,
            replicate_executor=None,
        )


def test_standalone_analyze_only_provenance_threads_and_fail_closed_core_routes(
    tmp_path: Path, phantom_dir: Path
) -> None:
    # External baseline run with real-sized container provenance (> 1 MB)
    real_base = _make_baseline_run(tmp_path, phantom_dir, profile="fast")
    (real_base / "containers.json").write_text(
        json.dumps([{"name": "fsl", "path": "/tmp/fsl.sif", "sha256": "a" * 64, "size_bytes": 500_000_000}]) + "\n",
        encoding="utf-8",
    )

    ws = tmp_path / "standalone_ws"

    def _exec_with_p3_in_mt(spec: rep.ReplicateRunSpec) -> None:
        _populate_tractography_outputs(
            spec.subject_root,
            phantom_dir,
            backends=("ants",),
            include_p3=bool(spec.include_p3 and spec.threads > 1),
        )
        # Also write cell_provenance.json with real container size_bytes > 1_000_000
        for h in HEMISPHERES:
            stem = f"{SUBJECT}_{h}_ants"
            cprov = spec.subject_root / "mrtrix_traversal_st" / f"{h}_ants" / "cell" / stem / "cell_provenance.json"
            cprov.parent.mkdir(parents=True, exist_ok=True)
            cprov.write_text(
                json.dumps({"container": {"path": "/tmp/mrtrix.sif", "size_bytes": 800_000_000}}) + "\n",
                encoding="utf-8",
            )

    exec_summary = rep.run_repeatability(
        workspace_dir=ws,
        demo_dir=phantom_dir,
        baseline_run_dir=real_base,
        profile="fast",
        include_p3=True,
        p3_threads=18,
        multithread_threads=8,
        n_single_thread=2,
        n_multithread=2,
        n_varied_seed=0,
        execute=True,
        replicate_executor=_exec_with_p3_in_mt,
    )
    assert exec_summary["evidence_grade"] == "measured_container_execution"
    assert (ws / "workspace_provenance.json").is_file()

    # Standalone analyze_repeatability_workspace WITHOUT baseline_run_dir preserves measured_container_execution
    # AND reads threads=8 from replicate_spec.json AND allows optional mrtrix_p3 skip on Condition A (threads=1)!
    standalone = rep.analyze_repeatability_workspace(
        workspace_dir=ws,
        demo_dir=phantom_dir,
        profile="fast",
        include_p3=True,
    )
    assert standalone["evidence_grade"] == "measured_container_execution"
    assert standalone["conditions"]["single_thread_fixed_seed"]["threads"] == 1
    assert standalone["conditions"]["single_thread_fixed_seed"]["skipped_cells"] == ["mrtrix_p3@ants"]
    assert standalone["conditions"]["multithread_fixed_seed"]["threads"] == 8
    assert "mrtrix_p3@ants" in standalone["conditions"]["multithread_fixed_seed"]["cells"]

    # Even if workspace_provenance.json is deleted, _detect_evidence_grade detects measured_container_execution from cell_provenance.json!
    (ws / "workspace_provenance.json").unlink()
    standalone_from_cell_prov = rep.analyze_repeatability_workspace(
        workspace_dir=ws,
        demo_dir=phantom_dir,
        profile="fast",
        include_p3=True,
    )
    assert standalone_from_cell_prov["evidence_grade"] == "measured_container_execution"

    # Deleting a core route (e.g., fsl_first_entry) MUST fail closed with RepeatabilityError instead of silently skipping!
    missing_core_wta = (
        ws
        / "conditions"
        / "single_thread_fixed_seed"
        / "replicates"
        / "rep_01"
        / "output"
        / SUBJECT
        / "fsl_first_entry"
        / "left_ants"
        / "wta_labels.nii.gz"
    )
    missing_core_wta.unlink()
    with pytest.raises(rep.RepeatabilityError, match="fsl_first_entry"):
        rep.analyze_repeatability_workspace(
            workspace_dir=ws,
            demo_dir=phantom_dir,
            profile="fast",
            include_p3=True,
        )


def test_repeatability_runner_is_executable() -> None:
    assert bool((ROOT / "demo" / "run_repeatability.py").stat().st_mode & 0o100)


def _render_spec(tmp_path: Path, profile: str) -> "rep.ReplicateRunSpec":
    run_dir = tmp_path / f"render_{profile}"
    return rep.ReplicateRunSpec(
        condition_name="single_thread_fixed_seed",
        condition_code="A",
        replicate_index=0,
        replicate_id="rep_01",
        run_dir=run_dir,
        output_root=run_dir / "output",
        subject_root=run_dir / "output" / SUBJECT,
        subject=SUBJECT,
        profile=profile,
        backends=("ants",),
        include_p3=False,
        threads=1,
        p3_threads=18,
        starts_per_voxel=1000,
        master_seed=20260804,
        random_seed=42,
        stochastic_mode="regression",
        stochastic_replicate_tag="fixed",
        mrtrix_stage_seeds={"left_ants": 1, "right_ants": 2},
    )


@pytest.mark.parametrize(
    ("container_set", "fsl_image", "mrtrix_image"),
    [
        ("core", "neurosnake-core.sif", "neurosnake-core.sif"),
        ("split", "fsl.sif", "mrtrix_with_fsl.sif"),
    ],
)
def test_replicate_configs_use_the_images_of_the_chosen_set(tmp_path, container_set, fsl_image, mrtrix_image):
    spec = _render_spec(tmp_path, "full")
    spec.run_dir.mkdir(parents=True)
    cdir = tmp_path / "containers"

    base_cfg, overlays = rep._render_replicate_configs(
        spec=spec,
        demo_dir=tmp_path / "phantom",
        container_dir=cdir,
        container_set=container_set,
        container_runtime="apptainer",
        synthmorph_sif=None,
        fs_license_path=None,
    )

    singularity = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))["singularity"]
    assert singularity["fsl"] == str(cdir / fsl_image)
    assert singularity["mrtrix"] == str(cdir / mrtrix_image)
    full = yaml.safe_load(overlays[0].read_text(encoding="utf-8"))["singularity"]
    assert full["freesurfer_fsl_ants"] == str(cdir / "freesurfer_fsl_ants.sif")


def test_cli_accepts_core_and_split_image_sets():
    parser = rep.build_parser()
    base = ["--analyze-only", "--workspace-dir", "/tmp/ws"]

    assert parser.parse_args(base).container_set == "core"
    assert parser.parse_args([*base, "--container-set", "split"]).container_set == "split"
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--container-set", "bogus"])
