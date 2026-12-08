"""Tests for demo/compute_demo_agreement.py (cross-factor sensitivity and agreement)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
WORKFLOW_LIB = ROOT / "workflow" / "lib"
for _p in (WORKFLOW_LIB, DEMO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import compute_demo_agreement as agreement  # noqa: E402

SUBJECT = "demo"
HEMISPHERES = ("left", "right")
TARGETS = ("target_a", "target_b", "target_c")
ZONES = ("S1", "S2", "S3", "pocket")
FAST_BACKENDS = ("ants",)
FULL_BACKENDS = ("ants", "fsl", "fs")
FAST_ROUTES = ("fsl_visit_count", "fsl_first_entry", "mrtrix_traversal", "mrtrix_first_entry")
FULL_ROUTES = (*FAST_ROUTES, "mrtrix_p3")


@pytest.fixture(scope="module")
def phantom_dir(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("demo_make_phantom_agr", DEMO / "make_phantom.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dest = tmp_path_factory.mktemp("phantom-agreement")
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
    """Synthetic per-voxel (A, B, C) hit counts reflecting route physics and SPV scale."""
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
        # Traversal in S1 accumulates higher B than A so S1 switches to B under traversal WTA.
        arr[s1] = (0.40 * scale, 0.85 * scale, 0.0)
        arr[s2] = (0.0, 0.75 * scale, 0.25 * scale)
        arr[s3] = (0.0, 0.0, 0.90 * scale)
    else:
        # First-entry routes (fsl_first_entry, mrtrix_first_entry, mrtrix_p3) stop at A in S1.
        arr[s1] = (0.80 * scale, 0.02 * scale, 0.0)
        arr[s2] = (0.0, 0.75 * scale, 0.25 * scale)
        arr[s3] = (0.0, 0.0, 0.90 * scale)
    return arr


def _shift_mask_one_voxel(mask: np.ndarray, drop_count: int) -> np.ndarray:
    out = mask.copy()
    coords = np.argwhere(out)
    if drop_count > 0 and len(coords) > drop_count:
        for idx in coords[:drop_count]:
            out[tuple(idx)] = False
    return out


def _build_agreement_fixture(
    root: Path,
    phantom: Path,
    *,
    profile: str = "fast",
    vary_registration: bool = True,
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

    base_excl = np.asarray(nib.load(str(phantom / "masks" / "avoid" / "exclusion_midline.nii.gz")).dataobj) > 0
    zones = {
        h: {
            z: np.zeros(shape, dtype=bool)
            for z in ZONES
        }
        for h in HEMISPHERES
    }
    for h in HEMISPHERES:
        for z in ZONES:
            vox = manifest["zones"][h][z]
            if vox:
                zones[h][z][tuple(np.asarray(vox).T)] = True

    drop_by_backend = {"ants": 0, "fsl": 3 if vary_registration else 0, "fs": 5 if vary_registration else 0}

    for backend in backends:
        drop = drop_by_backend[backend]
        excl_mask = _shift_mask_one_voxel(base_excl, drop)
        _save_nifti(
            subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz",
            excl_mask,
            affine,
            np.uint8,
        )
        for h in HEMISPHERES:
            base_seed = np.asarray(nib.load(str(phantom / "masks" / "seeds" / f"seed_{h}.nii.gz")).dataobj) > 0
            seed_mask = _shift_mask_one_voxel(base_seed, drop)
            _save_nifti(
                subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz",
                seed_mask,
                affine,
                np.uint8,
            )
            for target in TARGETS:
                base_target = (
                    np.asarray(
                        nib.load(
                            str(phantom / "masks" / "targets" / h / target / f"{target}.nii.gz")
                        ).dataobj
                    )
                    > 0
                )
                target_mask = _shift_mask_one_voxel(base_target, drop)
                _save_nifti(
                    subject_dir
                    / "masks_dwi"
                    / f"target_{h}"
                    / target
                    / f"{target}_from_mni_in_DWI_{backend}_thr.nii.gz",
                    target_mask,
                    affine,
                    np.uint8,
                )

            # Write route outputs for (h, backend)
            # 1) fsl_visit_count
            vc_counts = _route_design_counts("fsl_visit_count", zones[h], seed_mask, shape)
            vc_labels = _wta_labels(vc_counts)
            fsl_res = subject_dir / "fsl_tract" / f"tractography_st_{h}_{backend}_competitive_weight-unit_results"
            fsl_parc = subject_dir / "target_parcellation" / "fsl" / f"{h}_{backend}_competitive_weight-unit"
            fsl_parc.mkdir(parents=True, exist_ok=True)
            parc_rows = []
            for idx, target in enumerate(TARGETS, start=1):
                _save_nifti(fsl_res / f"{h}_{target}_raw.nii.gz", vc_counts[..., idx - 1], affine, np.float32)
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
                        },
                        "assignment_state": {"0": "no_hit", "1": "unique", "2": "tie"},
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            # 5) mrtrix_p3 in full mode
            if "mrtrix_p3" in routes:
                p3_counts = _route_design_counts("mrtrix_p3", zones[h], seed_mask, shape)
                p3_labels = _wta_labels(p3_counts)
                p3_res = subject_dir / "mrtrix_tract_ct" / f"{h}_{backend}_competitive_weight-unit_results"
                p3_nifti = p3_res / "nifti"
                _save_nifti(p3_nifti / f"{h}_compartments_indexed_voxels.nii.gz", p3_labels, affine, np.int16)
                p3_rows = []
                for idx, target in enumerate(TARGETS, start=1):
                    _save_nifti(p3_nifti / f"{h}_{target}_raw.nii.gz", p3_counts[..., idx - 1], affine, np.float32)
                    p3_rows.append(
                        {
                            "compartment": target,
                            "index": idx,
                            "hemisphere": h,
                            "registration_backend": backend,
                            "connectivity_weighting": "unit",
                        }
                    )
                with (p3_res / "compartment_voxels_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(p3_rows[0]), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(p3_rows)

    return output_root, run_dir


# ---------------------------------------------------------------------------
# Pure metric unit tests
# ---------------------------------------------------------------------------


def test_adjusted_rand_index_matches_sklearn_across_partitions():
    rng = np.random.default_rng(12345)
    for _ in range(10):
        u = rng.integers(0, 4, size=120)
        v = rng.integers(0, 4, size=120)
        assert agreement.adjusted_rand_index(u, v) == pytest.approx(adjusted_rand_score(u, v), abs=1e-12)

    same_single = np.zeros(50, dtype=int)
    assert agreement.adjusted_rand_index(same_single, same_single) == pytest.approx(1.0)
    permuted = np.array([1, 1, 2, 2, 3, 3, 0, 0])
    relabeled = np.array([3, 3, 1, 1, 2, 2, 0, 0])
    assert agreement.adjusted_rand_index(permuted, relabeled) == pytest.approx(1.0)


def test_spearman_rho_and_lins_ccc_scale_vs_probability_behavior():
    x = np.array([10.0, 20.0, 30.0, 5.0, 0.0, 40.0])
    # Monotonic cube preserves rank order (Spearman == 1.0) but changes linear concordance.
    assert agreement.spearman_rho(x, x**3) == pytest.approx(1.0)
    # Tied values match scipy.stats.spearmanr
    t1 = np.array([0.0, 0.0, 5.0, 5.0, 10.0, 20.0])
    t2 = np.array([0.0, 1.0, 5.0, 4.0, 12.0, 18.0])
    assert agreement.spearman_rho(t1, t2) == pytest.approx(spearmanr(t1, t2).statistic, abs=1e-12)

    # Scale difference (5000 vs 1000 SPV): raw CCC < 1.0, while identical within-voxel probabilities have CCC == 1.0
    assert agreement.lins_ccc(x * 5.0, x) < 0.6
    assert agreement.lins_ccc(x, x) == pytest.approx(1.0)


def test_classify_pair_factor_covers_all_five_methodological_factors():
    assert agreement.classify_pair_factor("fsl_visit_count", "ants", "fsl_visit_count", "fsl") == "registration_sensitivity"
    assert agreement.classify_pair_factor("mrtrix_p3", "ants", "mrtrix_p3", "fs") == "registration_sensitivity"
    assert agreement.classify_pair_factor("mrtrix_traversal", "ants", "mrtrix_first_entry", "ants") == "attribution_sensitivity"
    assert agreement.classify_pair_factor("fsl_visit_count", "fsl", "fsl_first_entry", "fsl") == "attribution_sensitivity"
    assert agreement.classify_pair_factor("fsl_visit_count", "ants", "mrtrix_traversal", "ants") == "matched_attribution_cross_engine"
    assert agreement.classify_pair_factor("fsl_first_entry", "ants", "mrtrix_first_entry", "ants") == "matched_attribution_cross_engine"
    assert agreement.classify_pair_factor("fsl_first_entry", "fs", "mrtrix_p3", "fs") == "matched_attribution_cross_engine"
    assert agreement.classify_pair_factor("fsl_visit_count", "ants", "mrtrix_p3", "ants") == "confounded_preset_cross_engine"
    assert agreement.classify_pair_factor("fsl_visit_count", "ants", "mrtrix_first_entry", "ants") == "confounded_preset_cross_engine"
    assert agreement.classify_pair_factor("fsl_visit_count", "ants", "mrtrix_p3", "fsl") == "multi_factor"


# ---------------------------------------------------------------------------
# Fast & Full fixture tests
# ---------------------------------------------------------------------------


def test_fast_profile_agreement_reports_single_backend_and_decomposes_attribution_vs_engine(
    tmp_path, phantom_dir
):
    output_root, run_dir = _build_agreement_fixture(tmp_path, phantom_dir, profile="fast")
    rc = agreement.main(
        [
            "--run-dir",
            str(run_dir),
            "--demo-dir",
            str(phantom_dir),
            "--output-root",
            str(output_root),
            "--profile",
            "fast",
        ]
    )
    assert rc == 0

    report = json.loads((run_dir / "demo_agreement.json").read_text(encoding="utf-8"))
    md = (run_dir / "demo_agreement.md").read_text(encoding="utf-8")
    assert report["profile"] == "fast"
    assert report["active_backends"] == ["ants"]
    assert report["active_routes"] == list(FAST_ROUTES)

    reg = report["registration_agreement"]
    assert reg["pairwise_status"] == "single_backend_only"
    assert reg["pairs"] == []
    assert reg["per_backend"]["ants"]["left"]["registered_seed_voxels"] == 150
    assert reg["per_backend"]["ants"]["left"]["zone_retention"]["S1"]["retention_fraction"] == pytest.approx(1.0)
    assert "requires >= 2" in md or "single registration backend" in md.lower()

    rb = report["route_backend_agreement"]
    # 4 cells -> C(4, 2) = 6 pairs per scope
    for scope in ("left", "right", "pooled"):
        pairs = rb["scopes"][scope]["pairs"]
        assert len(pairs) == 6
        by_pair = {(p["cell_a"], p["cell_b"]): p for p in pairs}
        fe_pair = by_pair.get(("fsl_first_entry@ants", "mrtrix_first_entry@ants")) or by_pair[
            ("mrtrix_first_entry@ants", "fsl_first_entry@ants")
        ]
        assert fe_pair["factor"] == "matched_attribution_cross_engine"
        common = fe_pair["domains"]["common_seed_intersection"]
        # fsl_first_entry (5000 spv) vs mrtrix_first_entry (1000 spv): exact WTA match & probability CCC == 1.0,
        # while raw hit CCC is < 1.0 due to 5x sample count scale!
        assert common["exact_wta_agreement_pct"] == pytest.approx(100.0)
        assert common["macro_dice"] == pytest.approx(1.0)
        assert common["ari"] == pytest.approx(1.0)
        assert common["continuous"]["prob_lins_ccc"] == pytest.approx(1.0)
        assert common["continuous"]["prob_spearman_rho"] == pytest.approx(1.0)
        assert common["continuous"]["raw_lins_ccc"] < 0.6


def test_full_profile_agreement_emits_3x3_registration_matrix_and_105_route_backend_pairs(
    tmp_path, phantom_dir
):
    output_root, run_dir = _build_agreement_fixture(tmp_path, phantom_dir, profile="full", vary_registration=True)
    rc = agreement.main(
        [
            "--run-dir",
            str(run_dir),
            "--demo-dir",
            str(phantom_dir),
            "--output-root",
            str(output_root),
            "--profile",
            "full",
        ]
    )
    assert rc == 0

    raw_json = (run_dir / "demo_agreement.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    report = json.loads(raw_json)
    md = (run_dir / "demo_agreement.md").read_text(encoding="utf-8")

    reg = report["registration_agreement"]
    assert reg["pairwise_status"] == "computed"
    assert len(reg["pairs"]) == 3  # ants-fsl, ants-fs, fsl-fs
    for scope in ("left", "right", "pooled"):
        seed_mat = reg["dice_matrices"][scope]["seed"]
        for b1 in FULL_BACKENDS:
            assert seed_mat[b1][b1] == pytest.approx(1.0)
            for b2 in FULL_BACKENDS:
                assert seed_mat[b1][b2] == pytest.approx(seed_mat[b2][b1])
                if b1 != b2:
                    assert 0.9 < seed_mat[b1][b2] < 1.0

    rb = report["route_backend_agreement"]
    # 5 routes * 3 backends = 15 cells -> C(15, 2) = 105 pairs
    pooled_pairs = rb["scopes"]["pooled"]["pairs"]
    assert len(pooled_pairs) == 105

    factors_seen = {p["factor"] for p in pooled_pairs}
    assert factors_seen == {
        "registration_sensitivity",
        "attribution_sensitivity",
        "matched_attribution_cross_engine",
        "confounded_preset_cross_engine",
        "multi_factor",
    }

    # On cross-registration pairs with identical route design, common_seed_intersection has 100% WTA agreement,
    # whereas union_or_full_seed_mask reflects boundary seed differences (< 100%).
    reg_pairs = [
        p for p in pooled_pairs if p["factor"] == "registration_sensitivity" and p["route_a"] == "fsl_first_entry"
    ]
    assert len(reg_pairs) == 3
    for rp in reg_pairs:
        assert rp["domains"]["common_seed_intersection"]["exact_wta_agreement_pct"] == pytest.approx(100.0)
        assert rp["domains"]["union_or_full_seed_mask"]["exact_wta_agreement_pct"] < 100.0

    for heading in (
        "Pre-tracking registration agreement",
        "Route × backend parcellation and continuous connectivity agreement",
        "Factorized sensitivity summary",
    ):
        assert heading in md


# ---------------------------------------------------------------------------
# Fail-closed validation tests
# ---------------------------------------------------------------------------


def test_agreement_fails_closed_on_swapped_target_manifest_order(tmp_path, phantom_dir):
    output_root, run_dir = _build_agreement_fixture(tmp_path, phantom_dir, profile="fast")
    manifest_tsv = (
        output_root / SUBJECT / "fsl_first_entry" / "left_ants" / "target_manifest.tsv"
    )
    with manifest_tsv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    rows[0]["target_id"], rows[1]["target_id"] = rows[1]["target_id"], rows[0]["target_id"]
    with manifest_tsv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(agreement.AgreementError, match="target order"):
        agreement.compute_demo_agreement(
            demo_dir=phantom_dir,
            output_root=output_root,
            run_dir=run_dir,
            profile="fast",
        )


def test_agreement_fails_closed_on_nifti_grid_affine_mismatch(tmp_path, phantom_dir):
    output_root, run_dir = _build_agreement_fixture(tmp_path, phantom_dir, profile="fast")
    bad_path = output_root / SUBJECT / "fsl_first_entry" / "right_ants" / "hits" / "target_b.nii.gz"
    img = nib.load(str(bad_path))
    shifted_affine = img.affine.copy()
    shifted_affine[0, 3] += 4.0
    _save_nifti(bad_path, np.asarray(img.dataobj), shifted_affine, np.float32)

    with pytest.raises(agreement.AgreementError, match="grid|affine|mismatch"):
        agreement.compute_demo_agreement(
            demo_dir=phantom_dir,
            output_root=output_root,
            run_dir=run_dir,
            profile="fast",
        )


def test_agreement_fails_closed_when_an_active_route_is_missing(tmp_path, phantom_dir):
    output_root, run_dir = _build_agreement_fixture(tmp_path, phantom_dir, profile="full")
    missing = (
        output_root
        / SUBJECT
        / "mrtrix_tract_ct"
        / "left_fs_competitive_weight-unit_results"
        / "nifti"
        / "left_compartments_indexed_voxels.nii.gz"
    )
    missing.unlink()

    rc = agreement.main(
        [
            "--run-dir",
            str(run_dir),
            "--demo-dir",
            str(phantom_dir),
            "--output-root",
            str(output_root),
            "--profile",
            "full",
        ]
    )
    assert rc != 0
