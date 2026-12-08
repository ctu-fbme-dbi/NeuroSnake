"""
parcellation_metrics.py — Clustering / parcellation quality metrics.

Provides:
  ARI   – Adjusted Rand Index         (compare two label maps)
  NMI   – Normalized Mutual Info      (compare two label maps)
  Kappa – Cohen's Kappa               (compare two label maps)

  Silhouette Score                    (evaluate one parcellation using
                                       connectivity vectors as features)

All functions are importable as a library, or the batch CLIs
run_overlap.py / run_silhouette.py call them automatically.

Dependencies:
    pip install scikit-learn nibabel numpy scipy
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.labels import (  # noqa: E402
    AssignmentPolicy,
    canonicalize_label_pair,
    assign_winners,
)
from neurosnake.spatial import (  # noqa: E402
    SPATIAL_CONTRACT_VERSION,
    GridSpec,
    compare_grids,
    require_same_grid,
    resample_to_grid,
)

try:
    from sklearn.metrics import (
        adjusted_rand_score,
        normalized_mutual_info_score,
        cohen_kappa_score,
        silhouette_score,
    )
    from sklearn.utils import check_random_state
except ImportError as _e:
    raise ImportError(
        "scikit-learn is required.\nInstall with: pip install scikit-learn"
    ) from _e

from overlap_metrics import load_image_data, load_mask  # noqa: E402


# ── Label-map comparison metrics ───────────────────────────────────────────────


def adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Adjusted Rand Index. Range [−1, 1]; 1 = identical, 0 = random."""
    return float(adjusted_rand_score(labels_a.ravel(), labels_b.ravel()))


def cohens_kappa(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Cohen's Kappa. Range [−1, 1]; 1 = perfect agreement."""
    try:
        return float(cohen_kappa_score(labels_a.ravel(), labels_b.ravel()))
    except Exception:
        return float("nan")


def compute_label_comparison_metrics(
    path_a: str | Path,
    path_b: str | Path,
    auto_resample: bool = False,
    background_label: int = 0,
    name_map_a: dict[int, str] | None = None,
    name_map_b: dict[int, str] | None = None,
    label_set_policy: str = "exact",
    assume_common_numeric_labels: bool = False,
    resample_reference: str | None = None,
    resample_reason: str | None = None,
) -> dict[str, Any]:
    """
    Load two label/parcellation maps and compute ARI, NMI, and Kappa.

    Voxels where *both* maps carry ``background_label`` are excluded before
    metric computation.  Pass ``background_label=None`` to keep every voxel.

    Works with both binary masks (0/1) and multi-label parcellations.
    """
    result: dict[str, Any] = {
        "ari": float("nan"),
        "nmi": float("nan"),
        "kappa": float("nan"),
        "n_labels_a": None,
        "n_labels_b": None,
        "n_voxels_compared": None,
        "resampled": False,
        "resample_record": None,
        "metric_version": "neurosnake-label-comparison-v2",
        "spatial_contract_version": SPATIAL_CONTRACT_VERSION,
        "label_identity_policy": None,
        "error": None,
    }

    try:
        arr_a, img_a = load_image_data(path_a)
        arr_b, img_b = load_image_data(path_b)

        if not np.isfinite(arr_a).all() or not np.allclose(
            arr_a, np.rint(arr_a), atol=1e-7
        ):
            raise ValueError("Operand A contains non-finite or non-integer labels.")
        if not np.isfinite(arr_b).all() or not np.allclose(
            arr_b, np.rint(arr_b), atol=1e-7
        ):
            raise ValueError("Operand B contains non-finite or non-integer labels.")
        arr_a = np.rint(arr_a).astype(np.int32)
        arr_b = np.rint(arr_b).astype(np.int32)
        grid_a = GridSpec.from_image(img_a)
        grid_b = GridSpec.from_image(img_b)

        comparison = compare_grids(grid_a, grid_b)
        if not comparison.equivalent:
            if not auto_resample:
                result["error"] = (
                    f"Grid mismatch ({', '.join(comparison.reasons)}). "
                    "Enable auto_resample or supply co-registered maps."
                )
                return result
            if resample_reference != "a" or not str(resample_reason or "").strip():
                result["error"] = (
                    "Grid mismatch requires a declared resampling policy: "
                    "resample_reference='a' and a non-empty resample_reason."
                )
                return result
            resampled = resample_to_grid(
                arr_b,
                grid_b,
                grid_a,
                kind="label",
                interpolation="nearest",
                fill_value=background_label if background_label is not None else 0,
            )
            arr_b = resampled.data.astype(np.int32, copy=False)
            result["resampled"] = True
            result["resample_record"] = {
                "contract_version": resampled.record.contract_version,
                "kind": resampled.record.kind,
                "interpolation": resampled.record.interpolation,
                "fill_value": resampled.record.fill_value,
                "reference_to_source_voxel": (
                    resampled.record.reference_to_source_voxel
                ),
                "world_overlap": resampled.record.world_overlap,
                "reference_operand": "a",
                "reason": str(resample_reason).strip(),
            }

        if (name_map_a is None) != (name_map_b is None):
            raise ValueError(
                "Both name_map_a and name_map_b are required for canonical remapping."
            )
        if name_map_a is not None:
            canonical = canonicalize_label_pair(
                arr_a,
                name_map_a,
                arr_b,
                name_map_b,
                label_set_policy=label_set_policy,
            )
            arr_a, arr_b = canonical.labels_a, canonical.labels_b
            comparison_mask = canonical.comparison_mask.ravel()
            result["label_identity_policy"] = "canonical_manifest"
        elif not assume_common_numeric_labels:
            raise ValueError(
                "Corrected label comparison requires both canonical name maps. "
                "Set assume_common_numeric_labels=True only when numeric codes "
                "are authoritatively identical."
            )
        else:
            comparison_mask = np.ones(arr_a.size, dtype=bool)
            result["label_identity_policy"] = "explicit_common_numeric_codes"

        flat_a = arr_a.ravel()
        flat_b = arr_b.ravel()
        flat_a, flat_b = flat_a[comparison_mask], flat_b[comparison_mask]

        if background_label is not None:
            fg = ~((flat_a == background_label) & (flat_b == background_label))
            flat_a, flat_b = flat_a[fg], flat_b[fg]
        if not flat_a.size:
            raise ValueError("No voxels remain after applying the comparison support.")

        result.update(
            {
                "ari": float(adjusted_rand_score(flat_a, flat_b)),
                "nmi": float(normalized_mutual_info_score(flat_a, flat_b)),
                "kappa": cohens_kappa(flat_a, flat_b),
                "n_labels_a": int(len(np.unique(flat_a))),
                "n_labels_b": int(len(np.unique(flat_b))),
                "n_voxels_compared": int(len(flat_a)),
            }
        )

    except Exception as exc:  # noqa: BLE001
        result["error"] = type(exc).__name__ + ": " + str(exc)

    return result


# ── Silhouette score for tractography parcellations ───────────────────────────


def load_connectivity_matrix(
    connectivity_dir: str | Path,
    seed_mask: np.ndarray,
    pattern: str = "seeds_to_*.nii.gz",
    normalize: bool = True,
    seed_image=None,
) -> tuple[np.ndarray, list[str]]:
    """
    Build a (n_seed_voxels × n_targets) connectivity feature matrix from
    probtrackx2 ``seeds_to_*`` output files.

    Parameters
    ----------
    connectivity_dir : directory containing seeds_to_*.nii.gz files
    seed_mask        : 3-D binary array (1 = seed voxel) in the same space
    pattern          : glob pattern for connectivity maps
    normalize        : L1-normalise each voxel's connectivity profile so that
                       profiles sum to 1 (standard in tractography parcellation)

    Returns
    -------
    X            float32 array shape (n_seed_voxels, n_targets)
    target_names list of stem names corresponding to columns
    """
    conn_dir = Path(connectivity_dir)
    conn_files = sorted(conn_dir.glob(pattern))
    if not conn_files:
        raise FileNotFoundError(f"No files matching '{pattern}' in {conn_dir}")

    seed_idx = np.flatnonzero(seed_mask.ravel() > 0)
    if seed_idx.size == 0:
        raise ValueError("seed_mask contains no foreground voxels.")

    columns = []
    target_names = []
    for f in conn_files:
        data, image = load_image_data(f)
        if seed_image is not None:
            require_same_grid(
                GridSpec.from_image(seed_image),
                GridSpec.from_image(image),
                context=f"connectivity map {f.name}",
            )
        elif data.shape != seed_mask.shape:
            raise ValueError(
                f"Connectivity map shape {data.shape} != seed shape {seed_mask.shape}: {f}"
            )
        columns.append(data.ravel()[seed_idx].astype(np.float32))
        # Strip .nii.gz / .nii / .mif suffix for readable column names
        name = f.name
        for ext in (".nii.gz", ".nii", ".mif"):
            name = name.replace(ext, "")
        target_names.append(name)

    X = np.column_stack(columns)  # (n_voxels, n_targets)

    if normalize:
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0  # avoid division by zero for empty voxels
        X = X / row_sums

    return X, target_names


def compute_wta_parcellation(X: np.ndarray) -> np.ndarray:
    """
    Winner-takes-all parcellation: assign each voxel to the target with the
    highest connectivity value.  Returns 1-based integer label array.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError(
            "Connectivity matrix must contain at least two target columns."
        )
    assignment = assign_winners(
        X.T,
        np.ones((X.shape[0],), dtype=bool),
        total_connectivity=X.sum(axis=1),
        policy=AssignmentPolicy(
            policy_id="neurosnake-silhouette-wta-v1",
            tie_tolerance=1e-7,
            tie_comparison="inclusive",
        ),
    )
    return assignment.labels.astype(np.int32)


def compute_silhouette_metrics(
    connectivity_dir: str | Path,
    seed_mask_path: str | Path,
    parcellation_path: str | Path | None = None,
    connectivity_pattern: str = "seeds_to_*.nii.gz",
    normalize: bool = True,
    metric: str = "cosine",
    subsample: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Compute Silhouette score for a tractography-based thalamic parcellation.

    The score measures how well each voxel's connectivity profile matches its
    assigned parcel compared to other parcels.  Range [−1, 1]; higher is better.

    Parameters
    ----------
    connectivity_dir     : directory with seeds_to_*.nii.gz connectivity maps
    seed_mask_path       : binary mask of seed region (e.g., thalamus in DWI space)
    parcellation_path    : integer label map in same space as seed mask.
                           Pass None to use winner-takes-all from connectivity.
    connectivity_pattern : glob pattern for connectivity files
    normalize            : L1-normalise connectivity profiles (recommended)
    metric               : distance metric for silhouette ('cosine', 'euclidean',
                           'correlation')
    subsample            : max voxels to use (random subset); None = use all.
                           Useful for speed with very large seed regions.
    random_state         : random seed for reproducible subsampling

    Returns
    -------
    dict: silhouette_mean, silhouette_std, silhouette_median,
          n_voxels, n_clusters, metric, parcellation_source,
          per_cluster_silhouette (JSON string), error
    """
    result: dict[str, Any] = {
        "silhouette_mean": float("nan"),
        "silhouette_std": float("nan"),
        "silhouette_median": float("nan"),
        "n_voxels": None,
        "n_clusters": None,
        "metric": metric,
        "parcellation_source": "wta"
        if parcellation_path is None
        else str(parcellation_path),
        "per_cluster_silhouette": None,
        "error": None,
    }

    try:
        seed_mask, seed_img = load_mask(seed_mask_path)
        X, target_names = load_connectivity_matrix(
            connectivity_dir,
            seed_mask,
            connectivity_pattern,
            normalize,
            seed_image=seed_img,
        )

        if parcellation_path is None:
            labels = compute_wta_parcellation(X)
            result["parcellation_source"] = "wta"
        else:
            parc_data, parc_img = load_image_data(parcellation_path)
            require_same_grid(
                GridSpec.from_image(seed_img),
                GridSpec.from_image(parc_img),
                context="silhouette parcellation and seed mask",
            )
            if not np.isfinite(parc_data).all() or not np.allclose(
                parc_data, np.rint(parc_data), atol=1e-7
            ):
                raise ValueError("Silhouette parcellation contains non-integer labels.")
            seed_idx = np.flatnonzero(seed_mask.ravel() > 0)
            labels = np.rint(parc_data.ravel()[seed_idx]).astype(np.int32)

        # Remove voxels in singleton clusters (silhouette undefined for n=1)
        unique, counts = np.unique(labels, return_counts=True)
        valid_clusters = unique[(unique > 0) & (counts > 1)]
        keep = np.isin(labels, valid_clusters)
        X_use, labels_use = X[keep], labels[keep]

        if len(np.unique(labels_use)) < 2:
            result["error"] = "Fewer than 2 valid clusters — silhouette undefined."
            return result

        if subsample is not None and X_use.shape[0] > subsample:
            rng = check_random_state(random_state)
            idx = rng.choice(X_use.shape[0], size=subsample, replace=False)
            X_use, labels_use = X_use[idx], labels_use[idx]

        per_voxel = (
            silhouette_score(X_use, labels_use, metric=metric)
            if False
            else _per_voxel_silhouette(X_use, labels_use, metric)
        )

        import json

        per_cluster = {
            str(cl): float(np.mean(per_voxel[labels_use == cl]))
            for cl in np.unique(labels_use)
        }

        result.update(
            {
                "silhouette_mean": float(np.mean(per_voxel)),
                "silhouette_std": float(np.std(per_voxel)),
                "silhouette_median": float(np.median(per_voxel)),
                "n_voxels": int(len(per_voxel)),
                "n_clusters": int(len(np.unique(labels_use))),
                "per_cluster_silhouette": json.dumps(per_cluster),
            }
        )

    except Exception as exc:  # noqa: BLE001
        result["error"] = type(exc).__name__ + ": " + str(exc)

    return result


def _per_voxel_silhouette(X: np.ndarray, labels: np.ndarray, metric: str) -> np.ndarray:
    """Return per-sample silhouette values (sklearn wrapper)."""
    from sklearn.metrics import silhouette_samples

    return silhouette_samples(X, labels, metric=metric)
