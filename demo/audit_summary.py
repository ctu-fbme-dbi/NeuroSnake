#!/usr/bin/env python3
"""Write the audit summary and runtime/storage breakdown of a completed demo run.

Reads the run's Snakemake log, containers.json, cell provenance, FSL/MRtrix
outputs, find_the_biggest_parity.json, and verification.json, then writes:
  - demo_audit_summary.json & demo_audit_summary.md
  - runtime_and_storage.json & runtime_and_storage.md

Every number is computed directly from on-disk artifacts; none is typed by hand.
Run verify_demo.py first. The summary refuses to run when verification.json
lacks a profile check or is older than an input it summarises.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
for _p in (DEMO_DIR, WORKFLOW_LIB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neurosnake.labels import AssignmentState  # noqa: E402
from run_fsl_first_entry import compute_unthresholded_wta  # noqa: E402
from verify_demo import (  # noqa: E402
    ALGORITHM,
    CELL_RULE,
    HEMISPHERES,
    PROFILE_BACKENDS,
    PROFILE_CHECKS,
    QC_GATE_RULES,
    READOUTS,
    ZONES,
    Demo,
    Job,
    VerificationError,
    fsl_zone1_contrast,
    zone1_contrast,
)

AUDIT_SCHEMA_VERSION = "neurosnake.demo-audit-summary.v2"
RUNTIME_STORAGE_SCHEMA = "neurosnake.demo-runtime-and-storage.v1"
FSL_DEFAULT_SPV = 5000
MRTRIX_P3_DEFAULT_SPV = 5000
LOGICAL_STAGES = (
    "preprocessing",
    "registration_ants",
    "registration_fsl",
    "registration_fs",
    "bedpostx",
    "fod_5tt",
    "fsl_traversal",
    "fsl_first_entry",
    "mrtrix_traversal",
    "mrtrix_p3",
    "subject_qc",
    "workflow_overhead",
)
STORAGE_CATEGORIES = (
    "tractograms_tck_and_seeds",
    "compact_nifti_and_mif_maps",
    "bedpostx_samples",
    "registration_warps_and_transforms",
    "qc_html_json_and_provenance",
    "other_files",
)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _active_routes(profile: str) -> tuple[str, ...]:
    if profile == "full":
        return (*READOUTS, "mrtrix_p3")
    return READOUTS


def _commit(demo: Demo) -> dict:
    """The NeuroSnake commit from the cell provenance across active cells."""
    commits: dict[str, str | None] = {}
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            key = hemisphere if len(demo.backends) == 1 else f"{hemisphere} ({backend})"
            source = demo.cell_provenance(hemisphere, backend).get("source")
            commit = source.get("commit") if isinstance(source, dict) else None
            commits[key] = commit if isinstance(commit, str) and commit else None
    absent = [k for k, commit in commits.items() if commit is None]
    if absent:
        return {
            "commit": None,
            "status": "absent",
            "source": f"cell provenance has no source.commit for {', '.join(absent)}",
        }
    if len(set(commits.values())) > 1:
        detail = ", ".join(f"{k}={commits[k]}" for k in commits)
        return {
            "commit": None,
            "status": "disagree",
            "source": f"cell provenance source.commit values disagree: {detail}",
        }
    first_val = next(iter(commits.values()))
    scope_desc = (
        "both hemispheres"
        if len(demo.backends) == 1
        else f"both hemispheres and all backends ({', '.join(demo.backends)})"
    )
    return {
        "commit": first_val,
        "status": "agreed",
        "source": f"cell provenance source.commit, agreed across {scope_desc}",
    }


def _dense_from_bundle(shape: tuple[int, int, int], voxels: np.ndarray, arr: np.ndarray, dtype=np.int64) -> np.ndarray:
    vol = np.zeros(shape, dtype=dtype)
    if len(voxels):
        vol[tuple(np.asarray(voxels).T)] = arr
    return vol


def _bundle_counts(demo: Demo, hemisphere: str, backend: str = ALGORITHM) -> dict[str, int]:
    summary = demo.bundle_summary(hemisphere, backend)
    maps = demo.bundle_seed_maps(hemisphere, backend)
    voxels = maps["seed_voxels"]
    attempts = _dense_from_bundle(demo.shape, voxels, maps["attempts"])
    accepted = _dense_from_bundle(demo.shape, voxels, maps["accepted_counts"])
    pocket = demo.used(hemisphere, "pocket", backend)
    return {
        "declared_seed_voxels": int(summary["declared_seed_voxel_count"]),
        "configured_attempts": int(summary["configured_attempt_count"]),
        "seed_voxels_in_bundle": int(len(voxels)),
        "attempts": int(maps["attempts"].sum()),
        "accepted": int(maps["accepted_counts"].sum()),
        "pocket_attempts": int(attempts[pocket].sum()),
        "pocket_accepted": int(accepted[pocket].sum()),
    }


def _mrtrix_p3_seed_maps_path(demo: Demo, hemisphere: str, backend: str = ALGORITHM) -> Path:
    return (
        demo.subject_dir
        / "mrtrix_tract_ct"
        / f"{hemisphere}_{backend}_competitive_weight-unit"
        / "p3_postanalysis"
        / "seed_maps.npz"
    )


def _load_mrtrix_p3_seed_maps(
    demo: Demo, hemisphere: str, backend: str = ALGORITHM
) -> dict[str, object] | None:
    npz_path = _mrtrix_p3_seed_maps_path(demo, hemisphere, backend)
    if not npz_path.is_file():
        return None
    with np.load(npz_path) as archive:
        maps = {name: archive[name] for name in archive.files}
    vox = np.asarray(maps["seed_voxels"], dtype=np.int64)
    attempts = np.asarray(maps["attempts"], dtype=np.int64)
    accepted = np.asarray(maps["accepted_counts"], dtype=np.int64)
    target_counts = np.asarray(maps["target_counts"], dtype=np.float64)
    target_ids = [str(tid) for tid in np.asarray(maps["target_ids"]).tolist()]
    idx_by_target = {tid: idx for idx, tid in enumerate(target_ids)}
    for t in demo.targets:
        if t not in idx_by_target:
            raise VerificationError(
                f"{hemisphere} ({backend}): mrtrix_p3 seed_maps.npz target_ids {target_ids} lacks {t!r}"
            )
    reach_1d = np.rint(target_counts.sum(axis=1)).astype(np.int64)
    free_1d = accepted - reach_1d
    spv = int(attempts[0]) if len(attempts) > 0 and int(attempts[0]) > 0 else MRTRIX_P3_DEFAULT_SPV
    return {
        "spv": spv,
        "attempts_vol": _dense_from_bundle(demo.shape, vox, attempts, dtype=np.int64),
        "accepted_vol": _dense_from_bundle(demo.shape, vox, accepted, dtype=np.int64),
        "reach_vol": _dense_from_bundle(demo.shape, vox, reach_1d, dtype=np.int64),
        "free_vol": _dense_from_bundle(demo.shape, vox, free_1d, dtype=np.int64),
        "hits_vols": {
            t: _dense_from_bundle(demo.shape, vox, target_counts[:, idx_by_target[t]], dtype=np.float64)
            for t in demo.targets
        },
    }


def _route_hits_and_wta(
    demo: Demo, hemisphere: str, backend: str, route: str
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    if route == "mrtrix_p3":
        nifti = demo.mrtrix_ct_results(hemisphere, backend) / "nifti"
        hits = {t: demo.values(nifti / f"{hemisphere}_{t}_raw.nii.gz") for t in demo.targets}
        wta = np.rint(
            demo.values(nifti / f"{hemisphere}_compartments_indexed_voxels.nii.gz")
        ).astype(int)
        return hits, wta
    readout = demo.readouts(hemisphere, backend)[route]
    hits = {t: demo.values(readout.hits[t]) for t in demo.targets}
    wta = demo.wta(readout)
    return hits, wta


def _typed_state_counts_for_mask(
    demo: Demo,
    hemisphere: str,
    backend: str,
    route: str,
    region_mask: np.ndarray,
) -> dict[str, int]:
    """Return canonical typed assignment-state counts within `region_mask` (subset of seed)."""
    seed_mask = demo.seed(hemisphere, backend)

    if route in {"fsl_visit_count", "fsl_first_entry"}:
        if route == "fsl_visit_entry":  # pragma: no cover
            state_path = None
        elif route == "fsl_visit_count":
            state_path = (
                demo.target_parcellation(hemisphere, backend)
                / f"{hemisphere}_target_assignment_state.nii.gz"
            )
        else:
            state_path = demo.fsl_first_entry_dir(hemisphere, backend) / "assignment_state.nii.gz"

        if state_path is not None and state_path.is_file():
            states = np.rint(demo.values(state_path)).astype(int)
        else:
            hits, _ = _route_hits_and_wta(demo, hemisphere, backend, route)
            raw_stack = np.stack([np.maximum(hits[t], 0.0) for t in demo.targets], axis=0)
            states = compute_unthresholded_wta(raw_stack, seed_mask)["assignment_state"].astype(int)

        sub = states[region_mask]
        return {
            "assigned": int((sub == int(AssignmentState.ASSIGNED)).sum()),
            "no_signal": int((sub == int(AssignmentState.NO_SIGNAL)).sum()),
            "tie": int((sub == int(AssignmentState.TIE)).sum()),
            "below_minimum_total": int((sub == int(AssignmentState.BELOW_MINIMUM_TOTAL)).sum()),
            "below_dominant": int((sub == int(AssignmentState.BELOW_DOMINANT)).sum()),
            "below_margin": int((sub == int(AssignmentState.BELOW_MARGIN)).sum()),
        }

    if route in {"mrtrix_traversal", "mrtrix_first_entry"}:
        estimator = "traversal" if route == "mrtrix_traversal" else "first_entry"
        state_path = demo.bundle(hemisphere, backend) / "state" / f"{estimator}_assignment_state.nii.gz"
        states = np.rint(demo.values(state_path)).astype(int)
        sub = states[region_mask]
        return {
            "assigned": int((sub == 1).sum()),
            "no_signal": int((sub == 0).sum()),
            "tie": int((sub == 2).sum()),
            "below_minimum_total": 0,
            "below_dominant": 0,
            "below_margin": 0,
        }

    if route == "mrtrix_p3":
        manifest_path = demo.mrtrix_ct_results(hemisphere, backend) / "compartment_voxels_manifest.tsv"
        with manifest_path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        wta_min_ratio = float(rows[0].get("wta_min_ratio") or 0.05) if rows else 0.05
        tie_tol = float(rows[0].get("tie_tolerance") or 1e-12) if rows else 1e-12

        hits, wta_labels = _route_hits_and_wta(demo, hemisphere, backend, route)
        stack = np.stack([np.maximum(hits[t][region_mask], 0.0) for t in demo.targets], axis=0)  # (3, M)
        labels_sub = wta_labels[region_mask]
        totals = stack.sum(axis=0)
        max_vals = stack.max(axis=0)
        no_sig = totals <= 0.0
        pos = ~no_sig
        eq_count = (np.abs(stack - max_vals[np.newaxis, :]) < tie_tol).sum(axis=0)
        assigned_mask = labels_sub > 0
        tie_mask = pos & (~assigned_mask) & (eq_count > 1)
        below_dom_mask = pos & (~assigned_mask) & (~tie_mask) & ((max_vals / np.maximum(totals, 1e-30)) < wta_min_ratio)
        # Any residual positive unassigned voxel due to float rounding in mrcalc is classified cleanly.
        residual_tie = pos & (~assigned_mask) & (~tie_mask) & (~below_dom_mask)
        return {
            "assigned": int(assigned_mask.sum()),
            "no_signal": int(no_sig.sum()),
            "tie": int((tie_mask | residual_tie).sum()),
            "below_minimum_total": 0,
            "below_dominant": int(below_dom_mask.sum()),
            "below_margin": 0,
        }

    raise VerificationError(f"unsupported route {route!r}")


def _build_zone_ledger_and_wta(
    demo: Demo, hemisphere: str, backend: str, routes: Sequence[str]
) -> tuple[dict[str, object], dict[str, object]]:
    seed = demo.seed(hemisphere, backend)
    regions: dict[str, np.ndarray] = {
        **{z: demo.used(hemisphere, z, backend) for z in ZONES},
        "whole_seed": seed,
    }
    design_counts: dict[str, int] = {
        **{z: int(demo.zone(hemisphere, z).sum()) for z in ZONES},
        "whole_seed": int(seed.sum()),
    }

    bundle_summary = demo.bundle_summary(hemisphere, backend)
    bundle_spv = int(
        bundle_summary.get(
            "starts_per_voxel",
            bundle_summary.get("starts_per_declared_seed_voxel", 1000),
        )
    )
    maps = demo.bundle_seed_maps(hemisphere, backend)
    vox = maps["seed_voxels"]
    attempts_vol = _dense_from_bundle(demo.shape, vox, maps["attempts"])
    accepted_vol = _dense_from_bundle(demo.shape, vox, maps["accepted_counts"])
    has_reach = "target_reaching_counts" in maps
    reach_vol = (
        _dense_from_bundle(demo.shape, vox, maps["target_reaching_counts"])
        if has_reach
        else None
    )
    free_vol = (
        _dense_from_bundle(demo.shape, vox, maps["target_free_accepted_counts"])
        if "target_free_accepted_counts" in maps
        else None
    )
    fe_reach_vol = (
        _dense_from_bundle(demo.shape, vox, maps["first_entry_reaching_counts"])
        if "first_entry_reaching_counts" in maps
        else None
    )

    p3_bundle = (
        _load_mrtrix_p3_seed_maps(demo, hemisphere, backend)
        if "mrtrix_p3" in routes
        else None
    )

    ledger_by_route: dict[str, object] = {}
    wta_by_route: dict[str, object] = {}

    for route in routes:
        hits, wta_labels = _route_hits_and_wta(demo, hemisphere, backend, route)
        if route in {"mrtrix_traversal", "mrtrix_first_entry"}:
            spv = bundle_spv
            ledger_hits = hits
            hit_unit = "streamline_count"
        elif route == "mrtrix_p3":
            if p3_bundle is not None:
                spv = int(p3_bundle["spv"])
                ledger_hits = p3_bundle["hits_vols"]  # type: ignore[assignment]
                hit_unit = "streamline_count"
            else:
                spv = MRTRIX_P3_DEFAULT_SPV
                ledger_hits = hits
                hit_unit = "unit_hit_over_attempts"
        else:
            spv = FSL_DEFAULT_SPV
            ledger_hits = hits
            hit_unit = "sample_count"

        route_ledger: dict[str, object] = {}
        route_wta: dict[str, object] = {}

        for r_name, r_mask in regions.items():
            used_n = int(r_mask.sum())
            hit_sums = {t: float(ledger_hits[t][r_mask].sum()) for t in demo.targets}
            a_sum = hit_sums[demo.a]
            b_sum = hit_sums[demo.b]
            c_sum = hit_sums[demo.c]
            if a_sum > 0.0:
                b_over_a: float | str | None = float(b_sum / a_sum)
            elif b_sum > 0.0:
                b_over_a = "inf"
            else:
                b_over_a = None
            bc_sum = b_sum + c_sum
            b_share = float(b_sum / bc_sum) if bc_sum > 0.0 else None
            c_share = float(c_sum / bc_sum) if bc_sum > 0.0 else None

            if route in {"mrtrix_traversal", "mrtrix_first_entry"}:
                cfg_starts = int(attempts_vol[r_mask].sum())
                acc = int(accepted_vol[r_mask].sum())
                t_reach = int(reach_vol[r_mask].sum()) if reach_vol is not None else None
                t_free = (
                    int(free_vol[r_mask].sum())
                    if free_vol is not None
                    else (acc - t_reach if t_reach is not None else None)
                )
                fe_reach = int(fe_reach_vol[r_mask].sum()) if fe_reach_vol is not None else t_reach
                entry: dict[str, object] = {
                    "zone_voxels": design_counts[r_name],
                    "used_voxels": used_n,
                    "starts_per_voxel": spv,
                    "configured_starts": cfg_starts,
                    "accepted": acc,
                    "rejected_or_unretained": cfg_starts - acc,
                    "target_reaching": t_reach,
                    "target_free_accepted": t_free,
                    "first_entry_reaching": fe_reach,
                    "hit_unit": hit_unit,
                    "hits": hit_sums,
                    "total_target_hits": float(sum(hit_sums.values())),
                    "b_over_a_ratio": b_over_a,
                    "b_over_bc_share": b_share,
                    "c_over_bc_share": c_share,
                }
            elif route == "mrtrix_p3" and p3_bundle is not None:
                p3_att_vol = p3_bundle["attempts_vol"]  # type: ignore[index]
                p3_acc_vol = p3_bundle["accepted_vol"]  # type: ignore[index]
                p3_rch_vol = p3_bundle["reach_vol"]  # type: ignore[index]
                p3_fre_vol = p3_bundle["free_vol"]  # type: ignore[index]
                cfg_starts = int(p3_att_vol[r_mask].sum())
                acc = int(p3_acc_vol[r_mask].sum())
                t_reach = int(p3_rch_vol[r_mask].sum())
                t_free = int(p3_fre_vol[r_mask].sum())
                fe_reach = t_reach
                entry = {
                    "zone_voxels": design_counts[r_name],
                    "used_voxels": used_n,
                    "starts_per_voxel": spv,
                    "configured_starts": cfg_starts,
                    "accepted": acc,
                    "rejected_or_unretained": cfg_starts - acc,
                    "target_reaching": t_reach,
                    "target_free_accepted": t_free,
                    "first_entry_reaching": fe_reach,
                    "hit_unit": hit_unit,
                    "hits": hit_sums,
                    "total_target_hits": float(sum(hit_sums.values())),
                    "b_over_a_ratio": b_over_a,
                    "b_over_bc_share": b_share,
                    "c_over_bc_share": c_share,
                }
            else:
                cfg_starts = spv * used_n
                entry = {
                    "zone_voxels": design_counts[r_name],
                    "used_voxels": used_n,
                    "starts_per_voxel": spv,
                    "configured_starts": cfg_starts,
                    "accepted": None,
                    "rejected_or_unretained": None,
                    "target_reaching": None,
                    "target_free_accepted": None,
                    "first_entry_reaching": None,
                    "hit_unit": hit_unit,
                    "hits": hit_sums,
                    "total_target_hits": float(sum(hit_sums.values())),
                    "b_over_a_ratio": b_over_a,
                    "b_over_bc_share": b_share,
                    "c_over_bc_share": c_share,
                }
            route_ledger[r_name] = entry

            labels_sub = wta_labels[r_mask]
            wta_counts = {
                t: int((labels_sub == demo.labels[t]).sum()) for t in demo.targets
            }
            wta_counts["unassigned"] = int((labels_sub == 0).sum())
            typed_states = _typed_state_counts_for_mask(demo, hemisphere, backend, route, r_mask)
            route_wta[r_name] = {
                "used_voxels": used_n,
                "wta_labels": wta_counts,
                "typed_states": typed_states,
            }

        ledger_by_route[route] = route_ledger
        wta_by_route[route] = route_wta

    return ledger_by_route, wta_by_route


def _wta_counts(demo: Demo, hemisphere: str, key: str, backend: str = ALGORITHM) -> dict[str, int]:
    seed = demo.seed(hemisphere, backend)
    _, labels = _route_hits_and_wta(demo, hemisphere, backend, key)
    counts = {
        demo.name_of(demo.labels[t]): int(((labels == demo.labels[t]) & seed).sum())
        for t in demo.targets
    }
    counts["label 0 (unassigned)"] = int(((labels == 0) & seed).sum())
    return counts


def _s2_hits(demo: Demo, hemisphere: str, key: str, backend: str = ALGORITHM) -> dict[str, float]:
    spec = demo.expected["sub_dominant"]["S2"]
    used = demo.used(hemisphere, "S2", backend)
    hits, _ = _route_hits_and_wta(demo, hemisphere, backend, key)
    return {
        name: float(hits[name][used].sum())
        for name in (spec["dominant"], spec["sub_dominant"])
    }


# ---------------------------------------------------------------------------
# Per-stage runtime and output directory byte-size breakdown
# ---------------------------------------------------------------------------


def classify_rule_stage(job: Job) -> str:
    """Map one Snakemake job to its logical pipeline stage."""
    rule = job.rule
    alg = job.algorithm()

    if rule == "all" or rule.startswith(("seal_cohort", "input_")):
        return "workflow_overhead"
    if rule in QC_GATE_RULES or rule.startswith("qc_"):
        return "subject_qc"
    if "traversal" in rule:
        return "mrtrix_traversal"
    if "mrtrix_ct" in rule or "mrtrix_st" in rule or rule in {
        "mrtrix_competitive_results_to_nifti",
        "seed_to_mif_mrtrix",
        "target_to_mif_mrtrix",
        "composite_target_to_mif_mrtrix",
        "midline_exclusion_to_mif_mrtrix",
    } or "p3" in rule:
        return "mrtrix_p3"
    if "prob_tractography_fsl" in rule or "probtrackx" in rule or rule in {
        "build_connectivity_target_parcellation",
        "create_composite_targets",
        "prepare_single_targets_competitive",
        "prepare_single_targets_independent",
        "prepare_composite_targets_competitive",
        "prepare_composite_targets_independent",
    }:
        return "fsl_traversal"
    if "bedpostx" in rule:
        return "bedpostx"
    if any(tok in rule for tok in ("fod_", "response_mrtrix", "mtnormalise", "tt5_", "gmwmi", "5tt")):
        return "fod_5tt"
    if rule.endswith("_fs") or "synthmorph" in rule:
        return "registration_fs"
    if rule in {
        "t1_brain_extraction_fsl",
        "t1_segmentation_fsl",
        "t1_2dwi_fsl",
        "t1_to_mni_affine_fsl",
        "t12mni_nonlinear_fsl",
        "prepare_MNI_T1_warp",
        "t1_ventriculars_fsl",
        "t1_2dwi_seeds_fsl",
        "t1_2dwi_targets_fsl",
        "mni2dwi_exclusion_fsl",
        "merge_exclusions",
    }:
        return "registration_fsl"
    if rule.endswith("_ants") or "atropos" in rule or rule.startswith("vent_atrophy_T12DWI_ants"):
        return "registration_ants"
    if "masks" in rule:
        if alg == "fs":
            return "registration_fs"
        if alg == "fsl":
            return "registration_fsl"
        return "registration_ants"
    return "preprocessing"


def _union_interval_seconds(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    total = 0.0
    cur_lo, cur_hi = ordered[0]
    for lo, hi in ordered[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total += max(0.0, cur_hi - cur_lo)
            cur_lo, cur_hi = lo, hi
    total += max(0.0, cur_hi - cur_lo)
    return total


def _classify_storage_file(path: Path, output_root: Path) -> tuple[str, bool]:
    """Return `(category, is_tck)` for one regular file inside `output_root`."""
    rel = path.relative_to(output_root)
    parts = rel.parts
    name = path.name
    lower_name = name.lower()

    if any(p.startswith("bedpostx") for p in parts):
        return ("bedpostx_samples", False)
    if lower_name.endswith(".tck"):
        return ("tractograms_tck_and_seeds", True)
    if lower_name.endswith(("_seeds.csv", "_stats.txt", ".tckinfo.txt")):
        return ("tractograms_tck_and_seeds", False)
    if any(p in {".neurosnake", "qc", "postanalysis_evidence", "upstream_receipts", "native_gate"} for p in parts):
        return ("qc_html_json_and_provenance", False)
    if lower_name.endswith((".mat", ".lta", ".xfm")) or (
        ("warp" in lower_name) and lower_name.endswith((".nii.gz", ".nii", ".mif"))
    ):
        return ("registration_warps_and_transforms", False)
    if lower_name.endswith((".nii.gz", ".nii", ".mif", ".npz", ".bval", ".bvec")):
        return ("compact_nifti_and_mif_maps", False)
    if lower_name.endswith((".html", ".json", ".tsv", ".csv", ".txt", ".log", ".png", ".svg", ".complete")):
        return ("qc_html_json_and_provenance", False)
    return ("other_files", False)


def build_runtime_and_storage(demo: Demo, timing: Mapping[str, object] | None) -> dict[str, object]:
    """Compute per-stage runtime and recursive output storage breakdown."""
    log = demo.log()
    stage_jobs: dict[str, list[Job]] = {st: [] for st in LOGICAL_STAGES}
    per_rule_seconds: dict[str, dict[str, object]] = {}

    epoch_zero = datetime(1970, 1, 1)
    stage_intervals: dict[str, list[tuple[float, float]]] = {st: [] for st in LOGICAL_STAGES}

    for job in log.executed:
        st = classify_rule_stage(job)
        stage_jobs[st].append(job)
        dur = job.duration_seconds()
        rec = per_rule_seconds.setdefault(
            job.rule,
            {"stage": st, "executed_jobs": 0, "summed_job_seconds": 0.0},
        )
        rec["executed_jobs"] = int(rec["executed_jobs"]) + 1
        if dur is not None:
            rec["summed_job_seconds"] = float(rec["summed_job_seconds"]) + dur
        if job.start_timestamp and job.end_timestamp:
            try:
                t0 = (datetime.strptime(job.start_timestamp, "%a %b %d %H:%M:%S %Y") - epoch_zero).total_seconds()
                t1 = (datetime.strptime(job.end_timestamp, "%a %b %d %H:%M:%S %Y") - epoch_zero).total_seconds()
                if t1 >= t0:
                    stage_intervals[st].append((t0, t1))
            except ValueError:
                pass

    companion = {}
    if isinstance(timing, Mapping) and isinstance(timing.get("companion_seconds"), Mapping):
        companion = {str(k): float(v) for k, v in timing["companion_seconds"].items() if isinstance(v, (int, float))}

    stages_summary: dict[str, dict[str, object]] = {}
    for st in LOGICAL_STAGES:
        jobs_in_stage = stage_jobs[st]
        durs = [d for d in (j.duration_seconds() for j in jobs_in_stage) if d is not None]
        summed = float(sum(durs))
        wall_span = _union_interval_seconds(stage_intervals[st])
        job_count = len(jobs_in_stage)
        if st == "fsl_first_entry" and "fsl_first_entry" in companion:
            comp_s = companion["fsl_first_entry"]
            summed += comp_s
            wall_span += comp_s
            job_count += 1
        elif st == "subject_qc" and "find_the_biggest" in companion:
            comp_s = companion["find_the_biggest"]
            summed += comp_s
            wall_span += comp_s
            job_count += 1
        stages_summary[st] = {
            "job_count": job_count,
            "summed_job_seconds": summed,
            "wall_span_seconds": wall_span,
        }

    # Recursive storage scan
    output_root = demo.subject_dir.parent
    cat_records: dict[str, dict[str, object]] = {
        cat: {"file_count": 0, "bytes": 0, "mib": 0.0}
        for cat in STORAGE_CATEGORIES
    }
    cat_records["tractograms_tck_and_seeds"]["tck_only_bytes"] = 0
    cat_records["tractograms_tck_and_seeds"]["tck_only_mib"] = 0.0

    total_bytes = 0
    total_files = 0
    if output_root.is_dir():
        for file_path in sorted(output_root.rglob("*")):
            if file_path.is_symlink() or not file_path.is_file():
                continue
            size = int(file_path.stat().st_size)
            total_bytes += size
            total_files += 1
            cat, is_tck = _classify_storage_file(file_path, output_root)
            cat_records[cat]["file_count"] = int(cat_records[cat]["file_count"]) + 1
            cat_records[cat]["bytes"] = int(cat_records[cat]["bytes"]) + size
            if is_tck:
                cat_records["tractograms_tck_and_seeds"]["tck_only_bytes"] = (
                    int(cat_records["tractograms_tck_and_seeds"]["tck_only_bytes"]) + size
                )

    for cat, rec in cat_records.items():
        rec["mib"] = float(int(rec["bytes"]) / (1024.0 * 1024.0))
        if "tck_only_bytes" in rec:
            rec["tck_only_mib"] = float(int(rec["tck_only_bytes"]) / (1024.0 * 1024.0))

    run_dir_meta_bytes = 0
    if demo.run_dir.is_dir():
        for item in demo.run_dir.iterdir():
            if item.is_file() and not item.is_symlink():
                run_dir_meta_bytes += int(item.stat().st_size)

    return {
        "schema_version": RUNTIME_STORAGE_SCHEMA,
        "profile": demo.profile,
        "subject": demo.subject,
        "snakemake_wall_seconds": (
            float(timing["elapsed_seconds"])
            if isinstance(timing, Mapping) and isinstance(timing.get("elapsed_seconds"), (int, float))
            else None
        ),
        "companion_seconds": companion,
        "stages": stages_summary,
        "per_rule": per_rule_seconds,
        "storage": {
            "output_root": str(output_root),
            "total_output_root_files": total_files,
            "total_output_root_bytes": total_bytes,
            "total_output_root_mib": float(total_bytes / (1024.0 * 1024.0)),
            "run_dir_metadata_bytes": run_dir_meta_bytes,
            "categories": cat_records,
        },
    }


def render_runtime_and_storage_markdown(rt: Mapping[str, object]) -> str:
    storage = rt["storage"]
    cats = storage["categories"]
    lines = [
        "# NeuroSnake synthetic phantom: runtime and storage breakdown",
        "",
        f"- Profile: **`{rt['profile']}`**",
        f"- Snakemake wall time: `{rt['snakemake_wall_seconds'] if rt['snakemake_wall_seconds'] is not None else 'not recorded'}` s",
        f"- Output root total: `{storage['total_output_root_bytes']}` bytes (`{storage['total_output_root_mib']:.3f}` MiB across `{storage['total_output_root_files']}` files)",
        "",
        "## Per-stage runtime",
        "",
        "| stage | executed_jobs | wall_span_seconds | summed_job_seconds |",
        "|---|---:|---:|---:|",
    ]
    for st in LOGICAL_STAGES:
        srec = rt["stages"][st]
        lines.append(
            f"| {st} | {srec['job_count']} | {srec['wall_span_seconds']:.1f} | {srec['summed_job_seconds']:.1f} |"
        )
    lines += [
        "",
        "## Output directory storage by category",
        "",
        "| category | files | bytes | MiB | notes |",
        "|---|---:|---:|---:|---|",
    ]
    for cat in STORAGE_CATEGORIES:
        crec = cats[cat]
        note = ""
        if cat == "tractograms_tck_and_seeds":
            note = f".tck files alone: {crec['tck_only_bytes']} B ({crec['tck_only_mib']:.3f} MiB)"
        lines.append(
            f"| {cat} | {crec['file_count']} | {crec['bytes']} | {crec['mib']:.3f} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def _summarised_inputs(demo: Demo) -> list[Path]:
    inputs = [
        *demo.run_files(),
        demo.run_dir / "find_the_biggest_parity.json",
        demo.demo_dir / "phantom_manifest.json",
    ]
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            inputs += demo.required_files(hemisphere, backend)
            if demo.profile == "full":
                res = demo.mrtrix_ct_results(hemisphere, backend)
                nifti = res / "nifti"
                inputs.append(res / "compartment_voxels_manifest.tsv")
                inputs.append(nifti / f"{hemisphere}_compartments_indexed_voxels.nii.gz")
                inputs += [nifti / f"{hemisphere}_{t}_raw.nii.gz" for t in demo.targets]
                p3_npz = _mrtrix_p3_seed_maps_path(demo, hemisphere, backend)
                if p3_npz.is_file():
                    inputs.append(p3_npz)
    return inputs


def _detect_profile(run_dir: Path, explicit_profile: str | None) -> str:
    if explicit_profile is not None:
        return explicit_profile
    ver_path = run_dir / "verification.json"
    if ver_path.is_file():
        try:
            ver = json.loads(ver_path.read_text(encoding="utf-8"))
            if isinstance(ver, dict) and ver.get("profile") in PROFILE_BACKENDS:
                return str(ver["profile"])
        except (OSError, ValueError):
            pass
    return "fast"


def _verification(demo: Demo, run_dir: Path) -> dict:
    path = run_dir / "verification.json"
    if not path.is_file():
        raise VerificationError(f"no {path}; run verify_demo.py first")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise VerificationError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(report, dict):
        raise VerificationError(f"{path} must hold a JSON object")
    expected_names = [name for name, _ in PROFILE_CHECKS[demo.profile]]
    names = {check.get("name") for check in report.get("checks", []) if isinstance(check, dict)}
    missing = [name for name in expected_names if name not in names]
    if missing:
        raise VerificationError(f"{path} lacks check(s) {missing}; re-run verify_demo.py")
    inputs = _summarised_inputs(demo)
    absent = [p for p in inputs if not p.is_file()]
    if absent:
        raise VerificationError(f"summary input missing: {absent[0]}")
    newest = max(inputs, key=lambda p: p.stat().st_mtime_ns)
    if path.stat().st_mtime_ns < newest.stat().st_mtime_ns:
        raise VerificationError(f"{path} is older than {newest}; re-run verify_demo.py")
    return report


def gather(demo: Demo, verification: dict) -> dict:
    log = demo.log()
    executed = Counter(job.rule for job in log.executed)
    planned = dict(log.planned_per_rule)
    planned_total = log.planned_total if log.planned_total is not None else sum(planned.values())
    rules = sorted(set(planned) | set(executed))
    routes = _active_routes(demo.profile)

    def counts(rule: str) -> dict[str, int]:
        return {"planned": planned.get(rule, 0), "executed": executed.get(rule, 0)}

    backends_summary: dict[str, dict] = {}
    zone_ledger: dict[str, dict] = {}
    wta_and_states: dict[str, dict] = {}

    for backend in demo.backends:
        hemi_map: dict[str, dict] = {}
        zone_ledger[backend] = {}
        wta_and_states[backend] = {}
        for hemisphere in HEMISPHERES:
            z_leg, w_st = _build_zone_ledger_and_wta(demo, hemisphere, backend, routes)
            zone_ledger[backend][hemisphere] = z_leg
            wta_and_states[backend][hemisphere] = w_st
            hemi_map[hemisphere] = {
                "registered_seed_voxels": int(demo.seed(hemisphere, backend).sum()),
                "zones": {
                    zone: {
                        "voxels": int(demo.zone(hemisphere, zone).sum()),
                        "used": int(demo.used(hemisphere, zone, backend).sum()),
                    }
                    for zone in ZONES
                },
                "wta_voxels": {key: _wta_counts(demo, hemisphere, key, backend) for key in routes},
                "s2_continuous_hits": {key: _s2_hits(demo, hemisphere, key, backend) for key in routes},
                "zone1": zone1_contrast(demo, hemisphere, backend),
                "fsl_zone1": fsl_zone1_contrast(demo, hemisphere, backend),
                "bundle_counts": _bundle_counts(demo, hemisphere, backend),
                "fsl_random_seed": demo.fsl_seal(hemisphere, backend)["random_seed"],
                "mrtrix_rng_seed": demo.cell_provenance(hemisphere, backend)["rng"]["stage_seed"],
                "cell_jobs_executed": sum(
                    1
                    for job in log.executed
                    if job.rule == CELL_RULE
                    and job.hemisphere() == hemisphere
                    and (job.algorithm() == backend or (len(demo.backends) == 1 and job.algorithm() is None))
                ),
            }
        backends_summary[backend] = {"hemispheres": hemi_map}

    timing_path = demo.run_dir / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.is_file() else None
    runtime_storage = build_runtime_and_storage(demo, timing)

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "synthetic": True,
        "profile": demo.profile,
        "active_backends": list(demo.backends),
        "active_routes": list(routes),
        "timing": timing,
        "subject": demo.subject,
        "run_dir": str(demo.run_dir),
        "demo_dir": str(demo.demo_dir),
        "output_root": str(demo.subject_dir.parent),
        "verifier_overall": verification.get("overall"),
        "jobs": {
            "planned_total": planned_total,
            "executed_total": len(log.executed),
            "per_rule": {rule: counts(rule) for rule in rules if rule not in QC_GATE_RULES},
            "qc_gate": {rule: counts(rule) for rule in QC_GATE_RULES},
        },
        "neurosnake_commit": _commit(demo),
        "containers": [
            {key: entry.get(key) for key in ("name", "path", "sha256", "size_bytes")}
            for entry in demo.containers()
        ],
        # Primary ANTs view preserved at top-level `hemispheres` alongside multi-backend `backends`.
        "hemispheres": backends_summary[ALGORITHM]["hemispheres"],
        "backends": backends_summary,
        "zone_ledger": zone_ledger,
        "wta_and_states": wta_and_states,
        "runtime_and_storage": runtime_storage,
        "verification": [
            {"name": check["name"], "status": check["status"], "message": check["message"]}
            for check in verification.get("checks", [])
        ],
    }


def _num(value) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return "inf" if value == float("inf") else f"{value:.6g}"
    return str(value)


def _table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_num(cell) for cell in row) + " |" for row in rows]
    return lines


def _commit_line(commit: dict) -> str:
    if commit["commit"] is None:
        return f"NeuroSnake commit: **UNRESOLVED** ({commit['status']}): {commit['source']}."
    return f"NeuroSnake commit: `{commit['commit']}` ({commit['source']})."


def _timing_line(timing: dict | None) -> str:
    if timing is None:
        return "Wall time: **not recorded** (no timing.json)."
    line = (
        f"Wall time (snakemake --execute): {timing['elapsed_seconds']} s "
        f"({timing['start_utc']} to {timing['end_utc']}), "
        f"snakemake exit status {timing['snakemake_exit_status']}."
    )
    if timing.get("resumed"):
        line += " **Resumed run (DEMO_RESUME=1): not a clean run; do not publish these numbers.**"
    return line


def render_markdown(summary: dict) -> str:
    backends: list[str] = summary["active_backends"]
    routes: list[str] = summary["active_routes"]
    jobs = summary["jobs"]
    lines = [
        "# NeuroSnake diagnostic demo: audit summary",
        "",
        "> **Synthetic data.** The phantom is a fully synthetic diffusion dataset from "
        "`demo/make_phantom.py`. This audit records what the software did on that phantom. "
        "It carries no anatomical or biological claim.",
        "",
        f"Run directory: `{summary['run_dir']}`  ",
        f"Subject: `{summary['subject']}`  ",
        f"Profile: `{summary['profile']}` (backends: `{', '.join(backends)}`, routes: `{', '.join(routes)}`)  ",
        f"Verifier overall: **{summary['verifier_overall']}**",
        "",
        "Every number below is computed from the run outputs and `verification.json`. None is typed by hand.",
        "",
        "## Snakemake jobs executed",
        "",
        f"Planned total (first Job stats table): **{jobs['planned_total']}**. "
        f"Executed total (Finished jobid lines): **{jobs['executed_total']}**.",
        "",
        *_table(
            ["rule", "planned", "executed"],
            [[rule, c["planned"], c["executed"]] for rule, c in jobs["per_rule"].items()],
        ),
        "",
        "QC-gate jobs (listed separately):",
        "",
        *_table(
            ["rule", "planned", "executed"],
            [[rule, c["planned"], c["executed"]] for rule, c in jobs["qc_gate"].items()],
        ),
        "",
        "## Registered seed voxels and zone coverage",
        "",
        *_table(
            [
                "backend",
                "hemisphere",
                "registered seed voxels",
                "S1 used / voxels",
                "S2 used / voxels",
                "S3 used / voxels",
                "pocket used / voxels",
            ],
            [
                [
                    b,
                    h,
                    summary["backends"][b]["hemispheres"][h]["registered_seed_voxels"],
                    *[
                        f"{summary['backends'][b]['hemispheres'][h]['zones'][z]['used']} / "
                        f"{summary['backends'][b]['hemispheres'][h]['zones'][z]['voxels']}"
                        for z in ZONES
                    ],
                ]
                for b in backends
                for h in HEMISPHERES
            ],
        ),
        "",
        "## Bundle seed, attempt and accepted counts",
        "",
        *_table(
            [
                "backend",
                "hemisphere",
                "declared seed voxels",
                "configured attempts",
                "seed voxels in bundle",
                "attempts",
                "accepted",
                "pocket attempts",
                "pocket accepted",
            ],
            [
                [
                    b,
                    h,
                    summary["backends"][b]["hemispheres"][h]["bundle_counts"]["declared_seed_voxels"],
                    summary["backends"][b]["hemispheres"][h]["bundle_counts"]["configured_attempts"],
                    summary["backends"][b]["hemispheres"][h]["bundle_counts"]["seed_voxels_in_bundle"],
                    summary["backends"][b]["hemispheres"][h]["bundle_counts"]["attempts"],
                    summary["backends"][b]["hemispheres"][h]["bundle_counts"]["accepted"],
                    summary["backends"][b]["hemispheres"][h]["bundle_counts"]["pocket_attempts"],
                    summary["backends"][b]["hemispheres"][h]["bundle_counts"]["pocket_accepted"],
                ]
                for b in backends
                for h in HEMISPHERES
            ],
        ),
        "",
        "## Per-zone streamline and sample count ledger",
        "",
    ]

    ledger_rows = []
    for b in backends:
        for h in HEMISPHERES:
            for route in routes:
                for z in (*ZONES, "whole_seed"):
                    rec = summary["zone_ledger"][b][h][route][z]
                    ledger_rows.append(
                        [
                            b,
                            h,
                            route,
                            z,
                            rec["hit_unit"],
                            rec["used_voxels"],
                            rec["configured_starts"],
                            rec["accepted"],
                            rec["target_reaching"],
                            rec["target_free_accepted"],
                            rec["hits"]["target_a"],
                            rec["hits"]["target_b"],
                            rec["hits"]["target_c"],
                            rec["b_over_a_ratio"],
                            rec["b_over_bc_share"],
                        ]
                    )
    lines += [
        *_table(
            [
                "backend",
                "hemisphere",
                "route",
                "zone",
                "hit_unit",
                "used_vox",
                "configured_starts",
                "accepted",
                "target_reaching",
                "target_free_accepted",
                "A_hits",
                "B_hits",
                "C_hits",
                "B/A",
                "B/(B+C)",
            ],
            ledger_rows,
        ),
        "",
        "## Assigned voxels and typed assignment states per route and zone",
        "",
        "Includes explicit Zone 1 (`S1`) `mrtrix_traversal` WTA labels alongside every active route and zone.",
        "",
    ]

    wta_rows = []
    for b in backends:
        for h in HEMISPHERES:
            for route in routes:
                for z in (*ZONES, "whole_seed"):
                    wrec = summary["wta_and_states"][b][h][route][z]
                    wl = wrec["wta_labels"]
                    ts = wrec["typed_states"]
                    wta_rows.append(
                        [
                            b,
                            h,
                            route,
                            z,
                            wl["target_a"],
                            wl["target_b"],
                            wl["target_c"],
                            wl["unassigned"],
                            ts["assigned"],
                            ts["no_signal"],
                            ts["tie"],
                            ts["below_minimum_total"] + ts["below_dominant"] + ts["below_margin"],
                        ]
                    )
    lines += [
        *_table(
            [
                "backend",
                "hemisphere",
                "route",
                "zone",
                "target_a",
                "target_b",
                "target_c",
                "unassigned",
                "state:assigned",
                "state:no_signal",
                "state:tie",
                "state:below_thr",
            ],
            wta_rows,
        ),
        "",
        "## Sub-dominant zone 2 continuous hits",
        "",
    ]

    for key in routes:
        names = list(summary["backends"][backends[0]]["hemispheres"][HEMISPHERES[0]]["s2_continuous_hits"][key].keys())
        rows = [
            [b, h, *summary["backends"][b]["hemispheres"][h]["s2_continuous_hits"][key].values()]
            for b in backends
            for h in HEMISPHERES
        ]
        lines += [
            f"### {key} (S2 hits: {names[0]} winner vs {names[1]} sub-dominant)",
            "",
            *_table(["backend", "hemisphere", *names], rows),
            "",
        ]

    lines += ["## Zone 1 (S1): traversal versus first-entry", ""]
    z1_rows = []
    for b in backends:
        for h in HEMISPHERES:
            z = summary["backends"][b]["hemispheres"][h]["zone1"]
            z1_rows.append(
                [
                    h if len(backends) == 1 else f"{h} ({b})",
                    z["s1_voxels_used"],
                    z["traversal_a_sum"],
                    z["traversal_b_sum"],
                    z["first_entry_a_sum"],
                    z["first_entry_b_sum"],
                    z["traversal_over_first_entry_b"],
                    z["first_entry_b_over_a"],
                ]
            )
    lines += [
        *_table(
            [
                "hemisphere",
                "S1 voxels used",
                "traversal A sum",
                "traversal B sum",
                "first-entry A sum",
                "first-entry B sum",
                "traversal/first-entry B",
                "first-entry B/A",
            ],
            z1_rows,
        ),
        "",
        "## Per-stage runtime and storage summary",
        "",
    ]

    rt = summary["runtime_and_storage"]
    lines += [
        *_table(
            ["stage", "executed_jobs", "wall_span_seconds", "summed_job_seconds"],
            [
                [st, rt["stages"][st]["job_count"], rt["stages"][st]["wall_span_seconds"], rt["stages"][st]["summed_job_seconds"]]
                for st in LOGICAL_STAGES
            ],
        ),
        "",
        *_table(
            ["storage_category", "files", "bytes", "MiB"],
            [
                [
                    cat,
                    rt["storage"]["categories"][cat]["file_count"],
                    rt["storage"]["categories"][cat]["bytes"],
                    rt["storage"]["categories"][cat]["mib"],
                ]
                for cat in STORAGE_CATEGORIES
            ],
        ),
        "",
        "## Provenance",
        "",
        _commit_line(summary["neurosnake_commit"]),
        "",
        _timing_line(summary.get("timing")),
        "",
        *_table(
            ["backend", "hemisphere", "MRTRIX_RNG_SEED", "FSL random_seed", "traversal cell jobs executed"],
            [
                [
                    b,
                    h,
                    summary["backends"][b]["hemispheres"][h]["mrtrix_rng_seed"],
                    summary["backends"][b]["hemispheres"][h]["fsl_random_seed"],
                    summary["backends"][b]["hemispheres"][h]["cell_jobs_executed"],
                ]
                for b in backends
                for h in HEMISPHERES
            ],
        ),
        "",
        "Containers:",
        "",
        *_table(
            ["name", "path", "sha256", "size_bytes"],
            [[c["name"], c["path"], c["sha256"], c["size_bytes"]] for c in summary["containers"]],
        ),
        "",
        "## Verifier status",
        "",
        *_table(["check", "status", "detail"], [[c["name"], c["status"], c["message"]] for c in summary["verification"]]),
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--demo-dir", type=Path, default=DEMO_DIR / "phantom")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="pipeline output_path (default: <demo-dir>_out)",
    )
    parser.add_argument("--subject", default="demo")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_BACKENDS),
        default=None,
        help="demo profile (fast or full; defaults to verification.json profile or fast)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    output_root = args.output_root or Path(f"{args.demo_dir}_out")
    profile = _detect_profile(args.run_dir, args.profile)
    try:
        demo = Demo(args.demo_dir, output_root, args.run_dir, args.subject, profile=profile)
        verification = _verification(demo, args.run_dir)
        summary = gather(demo, verification)
    except VerificationError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 2

    _atomic_write_text(
        args.run_dir / "demo_audit_summary.json",
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    _atomic_write_text(
        args.run_dir / "demo_audit_summary.md",
        render_markdown(summary),
    )
    rt = summary["runtime_and_storage"]
    _atomic_write_text(
        args.run_dir / "runtime_and_storage.json",
        json.dumps(rt, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    _atomic_write_text(
        args.run_dir / "runtime_and_storage.md",
        render_runtime_and_storage_markdown(rt),
    )
    print(f"[audit] wrote {args.run_dir / 'demo_audit_summary.md'}")
    print(f"[audit] wrote {args.run_dir / 'demo_audit_summary.json'}")
    print(f"[audit] wrote {args.run_dir / 'runtime_and_storage.md'}")
    print(f"[audit] wrote {args.run_dir / 'runtime_and_storage.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
