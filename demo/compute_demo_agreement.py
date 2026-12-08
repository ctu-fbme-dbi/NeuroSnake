#!/usr/bin/env python3
"""Compute cross-factor registration, attribution, and cross-engine agreement on the phantom.

Reads a completed NeuroSnake synthetic demo run (`fast` or `full`), enforces strict
target-order (`target_a`, `target_b`, `target_c`) and NIfTI grid/affine compatibility
across every compared mask and connectivity map, and writes `demo_agreement.json` and
`demo_agreement.md` in `--run-dir`.

Two sections are emitted:
  1. Pre-tracking registration agreement across active backends (`ants`, `fsl`, `fs`):
     registered seed counts, per-zone (`S1`, `S2`, `S3`, `pocket`) retention, target &
     exclusion voxel counts, and 3x3 pairwise binary Dice matrices (in `full` mode).
  2. Full route x backend parcellation & continuous connectivity agreement (per
     hemisphere and pooled across hemispheres, on both `common_seed_intersection` and
     `union_or_full_seed_mask`), classified by methodological factor:
       - `registration_sensitivity`
       - `attribution_sensitivity`
       - `matched_attribution_cross_engine`
       - `confounded_preset_cross_engine`
       - `multi_factor`
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import nibabel as nib
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.spatial import GridSpec, compare_grids  # noqa: E402

SCHEMA_VERSION = "neurosnake.demo-agreement.v1"
HEMISPHERES = ("left", "right")
ZONES = ("S1", "S2", "S3", "pocket")
DOMAINS = ("common_seed_intersection", "union_or_full_seed_mask")
PROFILE_BACKENDS: dict[str, tuple[str, ...]] = {
    "fast": ("ants",),
    "full": ("ants", "fsl", "fs"),
}
PROFILE_ROUTES: dict[str, tuple[str, ...]] = {
    "fast": ("fsl_visit_count", "fsl_first_entry", "mrtrix_traversal", "mrtrix_first_entry"),
    "full": ("fsl_visit_count", "fsl_first_entry", "mrtrix_traversal", "mrtrix_first_entry", "mrtrix_p3"),
}

ROUTE_SPECS: dict[str, dict[str, object]] = {
    "fsl_visit_count": {
        "engine": "fsl",
        "attribution": "traversal",
        "mechanics": "probtrackx2_os2t_5000spv",
    },
    "fsl_first_entry": {
        "engine": "fsl",
        "attribution": "first_entry",
        "mechanics": "probtrackx2_os2t_stop_5000spv",
    },
    "mrtrix_traversal": {
        "engine": "mrtrix",
        "attribution": "traversal",
        "mechanics": "mrtrix_bidirectional_traversal",
    },
    "mrtrix_first_entry": {
        "engine": "mrtrix",
        "attribution": "first_entry",
        "mechanics": "mrtrix_bidirectional_two_arm_first_entry",
    },
    "mrtrix_p3": {
        "engine": "mrtrix",
        "attribution": "first_entry",
        "mechanics": "mrtrix_p3_native_union_stop_5000spv",
    },
}

FACTOR_ORDER = (
    "registration_sensitivity",
    "attribution_sensitivity",
    "matched_attribution_cross_engine",
    "confounded_preset_cross_engine",
    "multi_factor",
)


class AgreementError(ValueError):
    """Raised when required demo artifacts, target orders, or NIfTI grids fail validation."""


@dataclass(frozen=True)
class RouteCellData:
    route: str
    backend: str
    hemisphere: str
    seed_mask: np.ndarray
    wta_labels: np.ndarray
    hits: np.ndarray  # shape (3, X, Y, Z)

    @property
    def cell_id(self) -> str:
        return f"{self.route}@{self.backend}"


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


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


def _read_json(path: Path, context: str) -> dict[str, object]:
    if not path.is_file():
        raise AgreementError(f"Missing {context}: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise AgreementError(f"Invalid JSON in {context} ({path}): {error}") from error
    if not isinstance(data, dict):
        raise AgreementError(f"{context} must be a JSON object: {path}")
    return data


def _read_tsv(path: Path, context: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise AgreementError(f"Missing {context}: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _load_checked_3d(
    path: Path,
    ref_grid: GridSpec,
    expected_shape: tuple[int, int, int],
    *,
    context: str,
) -> np.ndarray:
    if not path.is_file():
        raise AgreementError(f"Missing expected NIfTI ({context}): {path}")
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[3] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3 or tuple(arr.shape) != expected_shape:
        raise AgreementError(
            f"Grid shape mismatch for {context} ({path}): got {arr.shape}, expected {expected_shape}"
        )
    grid = GridSpec.from_image(img)
    comp = compare_grids(ref_grid, grid)
    if not comp.equivalent:
        raise AgreementError(
            f"NIfTI grid/affine mismatch for {context} ({path}): {', '.join(comp.reasons)}"
        )
    if not np.isfinite(arr).all():
        raise AgreementError(f"Non-finite values in {context} ({path})")
    return arr


# ---------------------------------------------------------------------------
# Pure statistical & agreement metrics
# ---------------------------------------------------------------------------


def binary_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float | None:
    """Sørensen-Dice coefficient `2|A∩B| / (|A|+|B|)`, or `None` when both masks are empty."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return None
    return float(2 * int(np.logical_and(a, b).sum()) / denom)


def binary_jaccard(mask_a: np.ndarray, mask_b: np.ndarray) -> float | None:
    """Jaccard similarity `|A∩B| / |A∪B|`, or `None` when both masks are empty."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return None
    return float(int(np.logical_and(a, b).sum()) / union)


def adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float | None:
    """Exact Hubert-Arabie Adjusted Rand Index matching `sklearn.metrics.adjusted_rand_score`."""
    u = np.asarray(labels_a, dtype=np.int64).ravel()
    v = np.asarray(labels_b, dtype=np.int64).ravel()
    if u.shape != v.shape:
        raise ValueError(f"Label arrays must share shape, got {u.shape} vs {v.shape}")
    n = int(u.size)
    if n < 2:
        return None

    _, u_idx = np.unique(u, return_inverse=True)
    _, v_idx = np.unique(v, return_inverse=True)
    n_u = int(u_idx.max()) + 1
    n_v = int(v_idx.max()) + 1
    if n_u == 1 and n_v == 1:
        return 1.0

    contingency = np.zeros((n_u, n_v), dtype=np.int64)
    np.add.at(contingency, (u_idx, v_idx), 1)

    sum_comb_c = float(np.sum(contingency * (contingency - 1)) // 2)
    a_sums = contingency.sum(axis=1)
    b_sums = contingency.sum(axis=0)
    sum_comb_a = float(np.sum(a_sums * (a_sums - 1)) // 2)
    sum_comb_b = float(np.sum(b_sums * (b_sums - 1)) // 2)
    total_pairs = float(n * (n - 1) // 2)

    prod_ab = (sum_comb_a * sum_comb_b) / total_pairs
    mean_ab = 0.5 * (sum_comb_a + sum_comb_b)
    denom = mean_ab - prod_ab
    if abs(denom) <= 1e-15:
        return 1.0 if abs(sum_comb_c - mean_ab) <= 1e-15 else 0.0
    return float((sum_comb_c - prod_ab) / denom)


def _midranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks for ties (equivalent to `scipy.stats.rankdata(method='average')`)."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    n = flat.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(flat, kind="mergesort")
    sorted_vals = flat[order]
    ranks = np.empty(n, dtype=np.float64)
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:-1] = sorted_vals[1:] != sorted_vals[:-1]
    diff[-1] = True
    starts = np.flatnonzero(diff)
    for lo, hi in zip(starts[:-1], starts[1:], strict=True):
        ranks[order[lo:hi]] = 0.5 * (lo + hi - 1) + 1.0
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float | None:
    """Tie-corrected Spearman rank correlation coefficient."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    if xv.shape != yv.shape:
        raise ValueError(f"Vectors must share shape, got {xv.shape} vs {yv.shape}")
    if xv.size < 2:
        return None
    rx = _midranks(xv)
    ry = _midranks(yv)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    nx = float(np.dot(dx, dx))
    ny = float(np.dot(dy, dy))
    if nx <= 1e-15 and ny <= 1e-15:
        return 1.0 if np.allclose(xv, yv) else None
    if nx <= 1e-15 or ny <= 1e-15:
        return None
    val = float(np.dot(dx, dy) / math.sqrt(nx * ny))
    return max(-1.0, min(1.0, val))


def lins_ccc(x: np.ndarray, y: np.ndarray) -> float | None:
    """Lin's Concordance Correlation Coefficient (Lin 1989, Biometrics 45:255-268)."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    if xv.shape != yv.shape:
        raise ValueError(f"Vectors must share shape, got {xv.shape} vs {yv.shape}")
    if xv.size < 2:
        return None
    mx = float(xv.mean())
    my = float(yv.mean())
    dx = xv - mx
    dy = yv - my
    vx = float(np.mean(dx * dx))
    vy = float(np.mean(dy * dy))
    cov = float(np.mean(dx * dy))
    denom = vx + vy + (mx - my) ** 2
    if denom <= 1e-15:
        return 1.0 if abs(mx - my) <= 1e-15 else 0.0
    val = float((2.0 * cov) / denom)
    return max(-1.0, min(1.0, val))


def classify_pair_details(
    route_a: str,
    backend_a: str,
    route_b: str,
    backend_b: str,
) -> tuple[str, str]:
    """Return `(factor, subfactor)` for a pair of `(route, backend)` cells."""
    if (route_a, backend_a) == (route_b, backend_b):
        raise ValueError("Cannot classify self-pair")
    spec_a = ROUTE_SPECS[route_a]
    spec_b = ROUTE_SPECS[route_b]

    if backend_a != backend_b:
        if route_a == route_b:
            return ("registration_sensitivity", f"same_route_{route_a}")
        return ("multi_factor", "cross_registration_and_route")

    routes_pair = frozenset({route_a, route_b})
    if routes_pair in (
        frozenset({"mrtrix_traversal", "mrtrix_first_entry"}),
        frozenset({"fsl_visit_count", "fsl_first_entry"}),
    ):
        return ("attribution_sensitivity", f"{spec_a['engine']}_traversal_vs_first_entry")

    if spec_a["engine"] != spec_b["engine"]:
        if spec_a["attribution"] == spec_b["attribution"]:
            return ("matched_attribution_cross_engine", f"matched_{spec_a['attribution']}")
        if routes_pair == frozenset({"fsl_visit_count", "mrtrix_p3"}):
            return ("confounded_preset_cross_engine", "preset_fsl_os2t_vs_mrtrix_p3")
        return ("confounded_preset_cross_engine", "mismatched_cross_engine_attribution")

    # Remaining within-MRtrix pairs involving mrtrix_p3 vary directionality/SPV mechanics (and possibly attribution).
    if spec_a["attribution"] == spec_b["attribution"]:
        return ("multi_factor", "within_mrtrix_directionality_and_spv")
    return ("multi_factor", "within_mrtrix_attribution_and_mechanics")


def classify_pair_factor(route_a: str, backend_a: str, route_b: str, backend_b: str) -> str:
    """Return one of the 5 methodological factor categories for a `(route, backend)` pair."""
    return classify_pair_details(route_a, backend_a, route_b, backend_b)[0]


# ---------------------------------------------------------------------------
# Loading & target-order / grid validation
# ---------------------------------------------------------------------------


def _verify_target_order(
    observed_pairs: Sequence[tuple[int, str]],
    expected_targets: Sequence[str],
    *,
    context: str,
) -> None:
    expected_pairs = [(idx, name) for idx, name in enumerate(expected_targets, start=1)]
    if list(observed_pairs) != expected_pairs:
        raise AgreementError(
            f"Invalid target order/index mapping in {context}: "
            f"got {list(observed_pairs)}, expected {expected_pairs}"
        )


def _load_route_cell(
    subject_dir: Path,
    hemisphere: str,
    backend: str,
    route: str,
    *,
    seed_mask: np.ndarray,
    targets: Sequence[str],
    ref_grid: GridSpec,
    expected_shape: tuple[int, int, int],
) -> RouteCellData:
    legal_labels = {0, *range(1, len(targets) + 1)}

    if route == "fsl_visit_count":
        res_dir = subject_dir / "fsl_tract" / f"tractography_st_{hemisphere}_{backend}_competitive_weight-unit_results"
        parc_dir = subject_dir / "target_parcellation" / "fsl" / f"{hemisphere}_{backend}_competitive_weight-unit"
        rows = _read_tsv(parc_dir / "target_manifest.tsv", f"fsl_visit_count manifest ({hemisphere}, {backend})")
        _verify_target_order(
            [(int(r["index"]), r["source_target_id"]) for r in rows],
            targets,
            context=f"fsl_visit_count target_manifest.tsv ({hemisphere}, {backend})",
        )
        wta_raw = _load_checked_3d(
            parc_dir / f"{hemisphere}_targets_indexed_voxels.nii.gz",
            ref_grid,
            expected_shape,
            context=f"fsl_visit_count WTA ({hemisphere}, {backend})",
        )
        hit_paths = [res_dir / f"{hemisphere}_{t}_raw.nii.gz" for t in targets]

    elif route == "fsl_first_entry":
        cell_dir = subject_dir / "fsl_first_entry" / f"{hemisphere}_{backend}"
        rows = _read_tsv(cell_dir / "target_manifest.tsv", f"fsl_first_entry manifest ({hemisphere}, {backend})")
        _verify_target_order(
            [(int(r["index"]), r["target_id"]) for r in rows],
            targets,
            context=f"fsl_first_entry target_manifest.tsv ({hemisphere}, {backend})",
        )
        wta_raw = _load_checked_3d(
            cell_dir / "wta_labels.nii.gz",
            ref_grid,
            expected_shape,
            context=f"fsl_first_entry WTA ({hemisphere}, {backend})",
        )
        hit_paths = [cell_dir / "hits" / f"{t}.nii.gz" for t in targets]

    elif route in {"mrtrix_traversal", "mrtrix_first_entry"}:
        estimator = "traversal" if route == "mrtrix_traversal" else "first_entry"
        bundle = subject_dir / "mrtrix_traversal_st" / f"{hemisphere}_{backend}" / "postanalysis"
        rows = [
            r
            for r in _read_tsv(bundle / "target_manifest.tsv", f"{route} manifest ({hemisphere}, {backend})")
            if r.get("estimator") == estimator
        ]
        _verify_target_order(
            [(int(r["index"]), r["target_id"]) for r in rows],
            targets,
            context=f"{route} target_manifest.tsv ({hemisphere}, {backend})",
        )
        codebook = _read_json(
            bundle / "assignment_state_codebook.json",
            f"{route} codebook ({hemisphere}, {backend})",
        )
        wta_map = codebook.get("wta_labels")
        if not isinstance(wta_map, dict):
            raise AgreementError(f"Malformed wta_labels in {bundle / 'assignment_state_codebook.json'}")
        _verify_target_order(
            [(idx, str(wta_map.get(str(idx), ""))) for idx in range(1, len(targets) + 1)],
            targets,
            context=f"{route} codebook ({hemisphere}, {backend})",
        )
        wta_raw = _load_checked_3d(
            bundle / "state" / f"{estimator}_wta_labels.nii.gz",
            ref_grid,
            expected_shape,
            context=f"{route} WTA ({hemisphere}, {backend})",
        )
        hit_paths = [bundle / estimator / "hits" / f"{t}.nii.gz" for t in targets]

    elif route == "mrtrix_p3":
        res_dir = subject_dir / "mrtrix_tract_ct" / f"{hemisphere}_{backend}_competitive_weight-unit_results"
        nifti_dir = res_dir / "nifti"
        rows = _read_tsv(
            res_dir / "compartment_voxels_manifest.tsv",
            f"mrtrix_p3 manifest ({hemisphere}, {backend})",
        )
        _verify_target_order(
            [(int(r["index"]), r["compartment"]) for r in rows],
            targets,
            context=f"mrtrix_p3 compartment_voxels_manifest.tsv ({hemisphere}, {backend})",
        )
        wta_raw = _load_checked_3d(
            nifti_dir / f"{hemisphere}_compartments_indexed_voxels.nii.gz",
            ref_grid,
            expected_shape,
            context=f"mrtrix_p3 WTA ({hemisphere}, {backend})",
        )
        hit_paths = [nifti_dir / f"{hemisphere}_{t}_raw.nii.gz" for t in targets]

    else:
        raise AgreementError(f"Unsupported route {route!r}")

    if not np.allclose(wta_raw, np.rint(wta_raw), atol=1e-6):
        raise AgreementError(f"Non-integer WTA labels in {route} ({hemisphere}, {backend})")
    wta = np.rint(wta_raw).astype(np.int32)
    observed = set(np.unique(wta).tolist())
    if not observed.issubset(legal_labels):
        raise AgreementError(
            f"Out-of-range WTA labels in {route} ({hemisphere}, {backend}): {sorted(observed - legal_labels)}"
        )
    # Zero out labels outside this backend's registered seed support for clean union-domain evaluation.
    wta_masked = np.where(seed_mask, wta, 0)

    hit_vols: list[np.ndarray] = []
    for target, hp in zip(targets, hit_paths, strict=True):
        h_arr = _load_checked_3d(
            hp,
            ref_grid,
            expected_shape,
            context=f"{route} hit map {target} ({hemisphere}, {backend})",
        )
        if np.min(h_arr) < -1e-8:
            raise AgreementError(f"Negative values in {route} hit map {hp}")
        hit_vols.append(np.where(seed_mask, np.maximum(h_arr, 0.0), 0.0))

    return RouteCellData(
        route=route,
        backend=backend,
        hemisphere=hemisphere,
        seed_mask=seed_mask,
        wta_labels=wta_masked,
        hits=np.stack(hit_vols, axis=0),
    )


# ---------------------------------------------------------------------------
# Pairwise & summary computations
# ---------------------------------------------------------------------------


def _evaluate_domain_pair(
    labels_a: np.ndarray,
    hits_a: np.ndarray,
    labels_b: np.ndarray,
    hits_b: np.ndarray,
    domain_mask: np.ndarray,
    targets: Sequence[str],
) -> dict[str, object]:
    """Evaluate WTA parcellation and continuous connectivity agreement on a 1D or 3D boolean mask."""
    la = labels_a[domain_mask]
    lb = labels_b[domain_mask]
    ha = hits_a[:, domain_mask]  # (3, N)
    hb = hits_b[:, domain_mask]  # (3, N)
    n_vox = int(la.size)
    if n_vox == 0:
        raise AgreementError("Evaluation domain mask is empty (0 voxels)")

    exact_frac = float(np.mean(la == lb))
    mut_mask = (la > 0) & (lb > 0)
    mut_vox = int(np.count_nonzero(mut_mask))
    mut_pct = float(100.0 * np.mean(la[mut_mask] == lb[mut_mask])) if mut_vox > 0 else None

    per_target_dice: dict[str, float | None] = {}
    dice_active: list[float] = []
    dice_empty_as_one: list[float] = []
    for idx, target in enumerate(targets, start=1):
        d = binary_dice(la == idx, lb == idx)
        per_target_dice[target] = d
        if d is not None:
            dice_active.append(d)
            dice_empty_as_one.append(d)
        else:
            dice_empty_as_one.append(1.0)
    macro_dice = float(np.mean(dice_active)) if dice_active else 1.0
    macro_dice_empty_one = float(np.mean(dice_empty_as_one))

    ari_full = adjusted_rand_index(la, lb)
    ari_mut = adjusted_rand_index(la[mut_mask], lb[mut_mask]) if mut_vox >= 2 else None

    tot_a = ha.sum(axis=0)
    tot_b = hb.sum(axis=0)
    pa = np.divide(ha, tot_a, out=np.zeros_like(ha, dtype=np.float64), where=tot_a > 0)
    pb = np.divide(hb, tot_b, out=np.zeros_like(hb, dtype=np.float64), where=tot_b > 0)
    log_a = np.log1p(ha)
    log_b = np.log1p(hb)

    per_target_prob_rho = {t: spearman_rho(pa[i], pb[i]) for i, t in enumerate(targets)}
    per_target_prob_ccc = {t: lins_ccc(pa[i], pb[i]) for i, t in enumerate(targets)}
    per_target_raw_rho = {t: spearman_rho(ha[i], hb[i]) for i, t in enumerate(targets)}
    per_target_raw_ccc = {t: lins_ccc(ha[i], hb[i]) for i, t in enumerate(targets)}

    return {
        "domain_voxels": n_vox,
        "exact_wta_agreement_fraction": exact_frac,
        "exact_wta_agreement_pct": 100.0 * exact_frac,
        "mutually_assigned_voxels": mut_vox,
        "mutually_assigned_agreement_pct": mut_pct,
        "per_target_dice": per_target_dice,
        "macro_dice": macro_dice,
        "macro_dice_empty_as_one": macro_dice_empty_one,
        "ari": ari_full,
        "ari_mutually_assigned": ari_mut,
        "continuous": {
            "prob_spearman_rho": spearman_rho(pa.ravel(), pb.ravel()),
            "prob_lins_ccc": lins_ccc(pa.ravel(), pb.ravel()),
            "raw_spearman_rho": spearman_rho(ha.ravel(), hb.ravel()),
            "raw_lins_ccc": lins_ccc(ha.ravel(), hb.ravel()),
            "log1p_spearman_rho": spearman_rho(log_a.ravel(), log_b.ravel()),
            "log1p_lins_ccc": lins_ccc(log_a.ravel(), log_b.ravel()),
            "per_target_prob_spearman_rho": per_target_prob_rho,
            "per_target_prob_lins_ccc": per_target_prob_ccc,
            "per_target_raw_spearman_rho": per_target_raw_rho,
            "per_target_raw_lins_ccc": per_target_raw_ccc,
        },
    }


def _summarize_factor_group(pairs: Sequence[Mapping[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for factor in FACTOR_ORDER:
        matching = [p for p in pairs if p["factor"] == factor]
        if not matching:
            summary[factor] = {"pair_count": 0, "domains": {}}
            continue
        dom_summaries: dict[str, object] = {}
        for domain in DOMAINS:
            def _stats(values: list[float]) -> dict[str, float | None]:
                if not values:
                    return {"mean": None, "min": None, "max": None}
                return {
                    "mean": float(np.mean(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }

            wta_vals = [float(p["domains"][domain]["exact_wta_agreement_pct"]) for p in matching]
            dice_vals = [
                float(p["domains"][domain]["macro_dice"])
                for p in matching
                if p["domains"][domain]["macro_dice"] is not None
            ]
            ari_vals = [
                float(p["domains"][domain]["ari"])
                for p in matching
                if p["domains"][domain]["ari"] is not None
            ]
            prob_rho_vals = [
                float(p["domains"][domain]["continuous"]["prob_spearman_rho"])
                for p in matching
                if p["domains"][domain]["continuous"]["prob_spearman_rho"] is not None
            ]
            prob_ccc_vals = [
                float(p["domains"][domain]["continuous"]["prob_lins_ccc"])
                for p in matching
                if p["domains"][domain]["continuous"]["prob_lins_ccc"] is not None
            ]
            raw_rho_vals = [
                float(p["domains"][domain]["continuous"]["raw_spearman_rho"])
                for p in matching
                if p["domains"][domain]["continuous"]["raw_spearman_rho"] is not None
            ]
            raw_ccc_vals = [
                float(p["domains"][domain]["continuous"]["raw_lins_ccc"])
                for p in matching
                if p["domains"][domain]["continuous"]["raw_lins_ccc"] is not None
            ]
            dom_summaries[domain] = {
                "exact_wta_agreement_pct": _stats(wta_vals),
                "macro_dice": _stats(dice_vals),
                "ari": _stats(ari_vals),
                "prob_spearman_rho": _stats(prob_rho_vals),
                "prob_lins_ccc": _stats(prob_ccc_vals),
                "raw_spearman_rho": _stats(raw_rho_vals),
                "raw_lins_ccc": _stats(raw_ccc_vals),
            }
        summary[factor] = {"pair_count": len(matching), "domains": dom_summaries}
    return summary


def compute_demo_agreement(
    *,
    demo_dir: Path,
    output_root: Path,
    run_dir: Path,
    subject: str = "demo",
    profile: str = "fast",
) -> dict[str, object]:
    """Compute pre-tracking registration and full route x backend agreement dictionaries."""
    if profile not in PROFILE_BACKENDS:
        raise AgreementError(f"Unsupported profile {profile!r}; expected {sorted(PROFILE_BACKENDS)}")
    manifest = _read_json(demo_dir / "phantom_manifest.json", "phantom manifest")
    expected_shape = tuple(int(v) for v in manifest["shape"])
    labels_cfg = {k: int(v) for k, v in manifest["expected"]["labels"].items()}
    targets = [
        name
        for name, code in sorted(labels_cfg.items(), key=lambda item: item[1])
        if code != 0
    ]
    if targets != ["target_a", "target_b", "target_c"]:
        raise AgreementError(f"Unexpected phantom target list {targets!r}")

    ref_seed_img = nib.load(str(demo_dir / "masks" / "seeds" / "seed_left.nii.gz"))
    ref_grid = GridSpec.from_image(ref_seed_img)
    if tuple(ref_seed_img.shape[:3]) != expected_shape:
        raise AgreementError("Phantom seed mask shape differs from phantom_manifest.json")

    zones_mask: dict[str, dict[str, np.ndarray]] = {}
    for h in HEMISPHERES:
        zones_mask[h] = {}
        for z in ZONES:
            m = np.zeros(expected_shape, dtype=bool)
            vox = manifest["zones"][h][z]
            if vox:
                m[tuple(np.asarray(vox).T)] = True
            zones_mask[h][z] = m

    backends = PROFILE_BACKENDS[profile]
    routes = PROFILE_ROUTES[profile]
    subject_dir = output_root / subject

    reg_seeds: dict[str, dict[str, np.ndarray]] = {b: {} for b in backends}
    reg_targets: dict[str, dict[str, dict[str, np.ndarray]]] = {
        b: {h: {} for h in HEMISPHERES} for b in backends
    }
    reg_exclusions: dict[str, np.ndarray] = {}

    per_backend_reg: dict[str, object] = {}
    for backend in backends:
        excl_path = subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz"
        excl_mask = (
            _load_checked_3d(
                excl_path,
                ref_grid,
                expected_shape,
                context=f"registered exclusion mask ({backend})",
            )
            > 0
        )
        reg_exclusions[backend] = excl_mask

        backend_entry: dict[str, object] = {"exclusion_voxels": int(excl_mask.sum())}
        pooled_seed_total = 0
        pooled_zones = {z: {"design_voxels": 0, "retained_voxels": 0} for z in ZONES}
        pooled_targets = {t: 0 for t in targets}

        for h in HEMISPHERES:
            seed_path = (
                subject_dir
                / "masks_dwi"
                / "seed_masks"
                / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz"
            )
            s_mask = (
                _load_checked_3d(
                    seed_path,
                    ref_grid,
                    expected_shape,
                    context=f"registered seed mask ({h}, {backend})",
                )
                > 0
            )
            if int(s_mask.sum()) == 0:
                raise AgreementError(f"Registered seed mask is empty: {seed_path}")
            reg_seeds[backend][h] = s_mask
            pooled_seed_total += int(s_mask.sum())

            z_ret: dict[str, object] = {}
            for z in ZONES:
                design_n = int(zones_mask[h][z].sum())
                ret_n = int((zones_mask[h][z] & s_mask).sum())
                z_ret[z] = {
                    "design_voxels": design_n,
                    "retained_voxels": ret_n,
                    "retention_fraction": float(ret_n / design_n) if design_n > 0 else None,
                }
                pooled_zones[z]["design_voxels"] += design_n
                pooled_zones[z]["retained_voxels"] += ret_n

            t_counts: dict[str, int] = {}
            for t in targets:
                t_path = (
                    subject_dir
                    / "masks_dwi"
                    / f"target_{h}"
                    / t
                    / f"{t}_from_mni_in_DWI_{backend}_thr.nii.gz"
                )
                t_mask = (
                    _load_checked_3d(
                        t_path,
                        ref_grid,
                        expected_shape,
                        context=f"registered target mask {t} ({h}, {backend})",
                    )
                    > 0
                )
                reg_targets[backend][h][t] = t_mask
                t_counts[t] = int(t_mask.sum())
                pooled_targets[t] += t_counts[t]

            backend_entry[h] = {
                "registered_seed_voxels": int(s_mask.sum()),
                "zone_retention": z_ret,
                "target_voxels": t_counts,
                "total_target_voxels": sum(t_counts.values()),
            }

        backend_entry["pooled"] = {
            "registered_seed_voxels": pooled_seed_total,
            "zone_retention": {
                z: {
                    "design_voxels": pooled_zones[z]["design_voxels"],
                    "retained_voxels": pooled_zones[z]["retained_voxels"],
                    "retention_fraction": (
                        float(pooled_zones[z]["retained_voxels"] / pooled_zones[z]["design_voxels"])
                        if pooled_zones[z]["design_voxels"] > 0
                        else None
                    ),
                }
                for z in ZONES
            },
            "target_voxels": pooled_targets,
            "total_target_voxels": sum(pooled_targets.values()),
        }
        per_backend_reg[backend] = backend_entry

    # Section 1 pairwise registration Dice
    reg_pairs: list[dict[str, object]] = []
    dice_matrices: dict[str, dict[str, dict[str, dict[str, float | None]]]] = {}
    if len(backends) < 2:
        pairwise_status = "single_backend_only"
        pairwise_note = (
            "Single registration backend ('ants') is active in fast profile; "
            "pairwise registration Dice requires >= 2 backends (run DEMO_PROFILE=full "
            "for the 3x3 ANTs/FSL/SynthMorph matrix)."
        )
    else:
        pairwise_status = "computed"
        pairwise_note = "3x3 pairwise registration overlap across active backends."
        for scope in ("left", "right", "pooled"):
            dice_matrices[scope] = {
                role: {b1: {b2: (1.0 if b1 == b2 else None) for b2 in backends} for b1 in backends}
                for role in ("seed", *targets, "macro_target", "exclusion")
            }

        for b_a, b_b in itertools.combinations(backends, 2):
            excl_dice = binary_dice(reg_exclusions[b_a], reg_exclusions[b_b])
            excl_jaccard = binary_jaccard(reg_exclusions[b_a], reg_exclusions[b_b])
            pair_rec: dict[str, object] = {
                "backend_a": b_a,
                "backend_b": b_b,
                "exclusion_dice": excl_dice,
                "exclusion_jaccard": excl_jaccard,
                "scopes": {},
            }
            for scope in ("left", "right", "pooled"):
                if scope == "pooled":
                    sa = np.concatenate([reg_seeds[b_a]["left"].ravel(), reg_seeds[b_a]["right"].ravel()])
                    sb = np.concatenate([reg_seeds[b_b]["left"].ravel(), reg_seeds[b_b]["right"].ravel()])
                    ta_map = {
                        t: np.concatenate(
                            [reg_targets[b_a]["left"][t].ravel(), reg_targets[b_a]["right"][t].ravel()]
                        )
                        for t in targets
                    }
                    tb_map = {
                        t: np.concatenate(
                            [reg_targets[b_b]["left"][t].ravel(), reg_targets[b_b]["right"][t].ravel()]
                        )
                        for t in targets
                    }
                else:
                    sa = reg_seeds[b_a][scope]
                    sb = reg_seeds[b_b][scope]
                    ta_map = reg_targets[b_a][scope]
                    tb_map = reg_targets[b_b][scope]

                s_dice = binary_dice(sa, sb)
                s_jacc = binary_jaccard(sa, sb)
                t_dices = {t: binary_dice(ta_map[t], tb_map[t]) for t in targets}
                valid_td = [v for v in t_dices.values() if v is not None]
                macro_td = float(np.mean(valid_td)) if valid_td else None

                pair_rec["scopes"][scope] = {
                    "seed_dice": s_dice,
                    "seed_jaccard": s_jacc,
                    "seed_intersection_voxels": int(np.logical_and(sa, sb).sum()),
                    "seed_union_voxels": int(np.logical_or(sa, sb).sum()),
                    "target_dice": t_dices,
                    "macro_target_dice": macro_td,
                }
                for b1, b2 in ((b_a, b_b), (b_b, b_a)):
                    dice_matrices[scope]["seed"][b1][b2] = s_dice
                    dice_matrices[scope]["macro_target"][b1][b2] = macro_td
                    dice_matrices[scope]["exclusion"][b1][b2] = excl_dice
                    for t in targets:
                        dice_matrices[scope][t][b1][b2] = t_dices[t]
            reg_pairs.append(pair_rec)

    # Section 2: load all (route, backend) cells per hemisphere
    cells: dict[str, list[RouteCellData]] = {h: [] for h in HEMISPHERES}
    for h in HEMISPHERES:
        for backend in backends:
            for route in routes:
                cells[h].append(
                    _load_route_cell(
                        subject_dir,
                        h,
                        backend,
                        route,
                        seed_mask=reg_seeds[backend][h],
                        targets=targets,
                        ref_grid=ref_grid,
                        expected_shape=expected_shape,
                    )
                )

    scopes_out: dict[str, object] = {}
    for scope in ("left", "right"):
        scope_pairs: list[dict[str, object]] = []
        for c_a, c_b in itertools.combinations(cells[scope], 2):
            factor, subfactor = classify_pair_details(c_a.route, c_a.backend, c_b.route, c_b.backend)
            common_mask = c_a.seed_mask & c_b.seed_mask
            union_mask = c_a.seed_mask | c_b.seed_mask
            scope_pairs.append(
                {
                    "cell_a": c_a.cell_id,
                    "cell_b": c_b.cell_id,
                    "route_a": c_a.route,
                    "backend_a": c_a.backend,
                    "engine_a": ROUTE_SPECS[c_a.route]["engine"],
                    "attribution_a": ROUTE_SPECS[c_a.route]["attribution"],
                    "route_b": c_b.route,
                    "backend_b": c_b.backend,
                    "engine_b": ROUTE_SPECS[c_b.route]["engine"],
                    "attribution_b": ROUTE_SPECS[c_b.route]["attribution"],
                    "factor": factor,
                    "subfactor": subfactor,
                    "domains": {
                        "common_seed_intersection": _evaluate_domain_pair(
                            c_a.wta_labels, c_a.hits, c_b.wta_labels, c_b.hits, common_mask, targets
                        ),
                        "union_or_full_seed_mask": _evaluate_domain_pair(
                            c_a.wta_labels, c_a.hits, c_b.wta_labels, c_b.hits, union_mask, targets
                        ),
                    },
                }
            )
        scopes_out[scope] = {
            "cell_count": len(cells[scope]),
            "pair_count": len(scope_pairs),
            "factor_summary": _summarize_factor_group(scope_pairs),
            "pairs": scope_pairs,
        }

    # Pooled (left + right concatenated across the two disjoint hemispheres)
    pooled_pairs: list[dict[str, object]] = []
    for idx_a, idx_b in itertools.combinations(range(len(cells["left"])), 2):
        left_a, right_a = cells["left"][idx_a], cells["right"][idx_a]
        left_b, right_b = cells["left"][idx_b], cells["right"][idx_b]
        factor, subfactor = classify_pair_details(
            left_a.route, left_a.backend, left_b.route, left_b.backend
        )
        la_cat = np.concatenate([left_a.wta_labels.ravel(), right_a.wta_labels.ravel()])
        lb_cat = np.concatenate([left_b.wta_labels.ravel(), right_b.wta_labels.ravel()])
        ha_cat = np.concatenate(
            [left_a.hits.reshape(len(targets), -1), right_a.hits.reshape(len(targets), -1)],
            axis=1,
        )
        hb_cat = np.concatenate(
            [left_b.hits.reshape(len(targets), -1), right_b.hits.reshape(len(targets), -1)],
            axis=1,
        )
        sa_cat = np.concatenate([left_a.seed_mask.ravel(), right_a.seed_mask.ravel()])
        sb_cat = np.concatenate([left_b.seed_mask.ravel(), right_b.seed_mask.ravel()])
        common_cat = sa_cat & sb_cat
        union_cat = sa_cat | sb_cat
        pooled_pairs.append(
            {
                "cell_a": left_a.cell_id,
                "cell_b": left_b.cell_id,
                "route_a": left_a.route,
                "backend_a": left_a.backend,
                "engine_a": ROUTE_SPECS[left_a.route]["engine"],
                "attribution_a": ROUTE_SPECS[left_a.route]["attribution"],
                "route_b": left_b.route,
                "backend_b": left_b.backend,
                "engine_b": ROUTE_SPECS[left_b.route]["engine"],
                "attribution_b": ROUTE_SPECS[left_b.route]["attribution"],
                "factor": factor,
                "subfactor": subfactor,
                "domains": {
                    "common_seed_intersection": _evaluate_domain_pair(
                        la_cat, ha_cat, lb_cat, hb_cat, common_cat, targets
                    ),
                    "union_or_full_seed_mask": _evaluate_domain_pair(
                        la_cat, ha_cat, lb_cat, hb_cat, union_cat, targets
                    ),
                },
            }
        )
    scopes_out["pooled"] = {
        "cell_count": len(cells["left"]),
        "pair_count": len(pooled_pairs),
        "factor_summary": _summarize_factor_group(pooled_pairs),
        "pairs": pooled_pairs,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "synthetic": True,
        "subject": subject,
        "profile": profile,
        "demo_dir": str(demo_dir),
        "output_root": str(output_root),
        "run_dir": str(run_dir),
        "target_order": targets,
        "active_backends": list(backends),
        "active_routes": list(routes),
        "registration_agreement": {
            "pairwise_status": pairwise_status,
            "note": pairwise_note,
            "per_backend": per_backend_reg,
            "pairs": reg_pairs,
            "dice_matrices": dice_matrices,
        },
        "route_backend_agreement": {
            "domains": list(DOMAINS),
            "factors": list(FACTOR_ORDER),
            "scopes": scopes_out,
        },
    }


def _fmt(val: object, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return out


def render_agreement_markdown(report: Mapping[str, object]) -> str:
    """Render `demo_agreement.md` from the structured agreement report."""
    backends: list[str] = list(report["active_backends"])
    routes: list[str] = list(report["active_routes"])
    targets: list[str] = list(report["target_order"])
    reg = report["registration_agreement"]
    rb = report["route_backend_agreement"]

    lines = [
        "# NeuroSnake synthetic phantom: cross-factor sensitivity & agreement",
        "",
        "> **Synthetic data.** Computed from the synthetic diffusion phantom (`demo/make_phantom.py`). "
        "Evaluates pipeline registration, attribution, and engine mechanics without anatomical claims.",
        "",
        f"- Profile: **`{report['profile']}`**",
        f"- Active registration backends: `{', '.join(backends)}`",
        f"- Active tracking/attribution routes: `{', '.join(routes)}`",
        f"- Canonical target order: `{', '.join(targets)}`",
        "",
        "## 1. Pre-tracking registration agreement",
        "",
        "### Registered mask inventory and per-zone retention",
        "",
    ]

    inv_rows = []
    for b in backends:
        pb = reg["per_backend"][b]
        for scope in ("left", "right", "pooled"):
            sc = pb[scope]
            zr = sc["zone_retention"]
            tv = sc["target_voxels"]
            inv_rows.append(
                [
                    b,
                    scope,
                    sc["registered_seed_voxels"],
                    *[
                        f"{zr[z]['retained_voxels']}/{zr[z]['design_voxels']} ({_fmt(zr[z]['retention_fraction'], 3)})"
                        for z in ZONES
                    ],
                    tv["target_a"],
                    tv["target_b"],
                    tv["target_c"],
                    pb["exclusion_voxels"],
                ]
            )
    lines += _md_table(
        [
            "backend",
            "scope",
            "seed_vox",
            "S1_retained",
            "S2_retained",
            "S3_retained",
            "pocket_retained",
            "target_a",
            "target_b",
            "target_c",
            "exclusion_vox",
        ],
        inv_rows,
    )
    lines.append("")

    if reg["pairwise_status"] != "computed":
        lines += [f"> **Note:** {reg['note']}", ""]
    else:
        lines += ["### Pairwise registration binary Dice (ANTs / FSL / SynthMorph)", ""]
        pair_rows = []
        for p in reg["pairs"]:
            for scope in ("left", "right", "pooled"):
                sc = p["scopes"][scope]
                td = sc["target_dice"]
                pair_rows.append(
                    [
                        f"{p['backend_a']} vs {p['backend_b']}",
                        scope,
                        _fmt(sc["seed_dice"]),
                        _fmt(td["target_a"]),
                        _fmt(td["target_b"]),
                        _fmt(td["target_c"]),
                        _fmt(sc["macro_target_dice"]),
                        _fmt(p["exclusion_dice"]),
                    ]
                )
        lines += _md_table(
            [
                "backend_pair",
                "scope",
                "seed_dice",
                "target_a_dice",
                "target_b_dice",
                "target_c_dice",
                "macro_target_dice",
                "exclusion_dice",
            ],
            pair_rows,
        )
        lines.append("")

        lines += ["### 3x3 pooled seed Dice matrix", ""]
        seed_mat = reg["dice_matrices"]["pooled"]["seed"]
        lines += _md_table(
            ["backend", *backends],
            [[b1, *[_fmt(seed_mat[b1][b2]) for b2 in backends]] for b1 in backends],
        )
        lines.append("")

    lines += [
        "## 2. Route × backend parcellation and continuous connectivity agreement",
        "",
        "### Factorized sensitivity summary (pooled across hemispheres)",
        "",
    ]
    pooled_summary = rb["scopes"]["pooled"]["factor_summary"]
    sum_rows = []
    for factor in FACTOR_ORDER:
        fs = pooled_summary[factor]
        if fs["pair_count"] == 0:
            sum_rows.append([factor, 0, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"])
            continue
        for domain in DOMAINS:
            ds = fs["domains"][domain]
            sum_rows.append(
                [
                    factor,
                    fs["pair_count"],
                    domain,
                    _fmt(ds["exact_wta_agreement_pct"]["mean"], 2),
                    _fmt(ds["macro_dice"]["mean"]),
                    _fmt(ds["ari"]["mean"]),
                    _fmt(ds["prob_spearman_rho"]["mean"]),
                    _fmt(ds["prob_lins_ccc"]["mean"]),
                ]
            )
    lines += _md_table(
        [
            "factor",
            "pairs",
            "domain",
            "mean_wta_pct",
            "mean_macro_dice",
            "mean_ari",
            "mean_prob_spearman",
            "mean_prob_ccc",
        ],
        sum_rows,
    )
    lines.append("")

    lines += ["### Pairwise pooled route × backend comparisons", ""]
    pooled_pair_rows = []
    for p in rb["scopes"]["pooled"]["pairs"]:
        c_dom = p["domains"]["common_seed_intersection"]
        u_dom = p["domains"]["union_or_full_seed_mask"]
        pooled_pair_rows.append(
            [
                p["cell_a"],
                p["cell_b"],
                p["factor"],
                _fmt(c_dom["exact_wta_agreement_pct"], 2),
                _fmt(u_dom["exact_wta_agreement_pct"], 2),
                _fmt(c_dom["macro_dice"]),
                _fmt(c_dom["ari"]),
                _fmt(c_dom["continuous"]["prob_spearman_rho"]),
                _fmt(c_dom["continuous"]["prob_lins_ccc"]),
                _fmt(c_dom["continuous"]["raw_spearman_rho"]),
                _fmt(c_dom["continuous"]["raw_lins_ccc"]),
            ]
        )
    lines += _md_table(
        [
            "cell_a",
            "cell_b",
            "factor",
            "wta_pct_common",
            "wta_pct_union",
            "macro_dice_common",
            "ari_common",
            "prob_rho",
            "prob_ccc",
            "raw_rho",
            "raw_ccc",
        ],
        pooled_pair_rows,
    )
    lines.append("")
    return "\n".join(lines)


def _detect_default_profile(run_dir: Path) -> str:
    ver_path = run_dir / "verification.json"
    if ver_path.is_file():
        try:
            ver = json.loads(ver_path.read_text(encoding="utf-8"))
            if isinstance(ver, dict) and ver.get("profile") in PROFILE_BACKENDS:
                return str(ver["profile"])
        except (OSError, ValueError):
            pass
    return "fast"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="Run directory to write demo_agreement.*")
    parser.add_argument("--demo-dir", type=Path, default=DEMO_DIR / "phantom", help="Phantom directory")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Pipeline output_path (default: <run-dir>/output if present, else <demo-dir>_out)",
    )
    parser.add_argument("--subject", default="demo")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_BACKENDS),
        default=None,
        help="Demo profile (fast or full; defaults to verification.json profile or fast)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    profile = args.profile or _detect_default_profile(args.run_dir)
    if args.output_root is not None:
        output_root = args.output_root
    elif (args.run_dir / "output").is_dir():
        output_root = args.run_dir / "output"
    else:
        output_root = Path(f"{args.demo_dir}_out")

    try:
        report = compute_demo_agreement(
            demo_dir=args.demo_dir,
            output_root=output_root,
            run_dir=args.run_dir,
            subject=args.subject,
            profile=profile,
        )
        json_path = _atomic_write_json(args.run_dir / "demo_agreement.json", report)
        md_path = _atomic_write_text(
            args.run_dir / "demo_agreement.md",
            render_agreement_markdown(report),
        )
    except AgreementError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    print(f"[agreement] wrote {md_path}")
    print(f"[agreement] wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
