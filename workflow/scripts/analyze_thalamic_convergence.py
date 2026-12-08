#!/usr/bin/env python3
"""Compare target-resolved tractography with an independent thalamic atlas."""

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt

from neurosnake_bootstrap import add_workflow_lib

add_workflow_lib(__file__, globals().get("snakemake"))

from neurosnake.labels import (  # noqa: E402
    ASSIGNMENT_STATE_CODEBOOK,
    TRANSITION_CONTRACT_VERSION,
    AssignmentState,
    LabelManifest,
    build_typed_transition_artifact,
    build_transition_artifact,
)
from neurosnake.spatial import (  # noqa: E402
    SPATIAL_CONTRACT_VERSION,
    GridSpec,
    centroid_displacement_mm,
    require_same_grid,
)
from neurosnake.weighting import (  # noqa: E402
    normalize_connectivity_weighting,
    raw_unit_id,
)


METRIC_FIELDS = [
    "subject",
    "hemisphere",
    "engine",
    "registration_backend",
    "mode",
    "connectivity_weighting",
    "analysis_level",
    "nucleus",
    "group",
    "target",
    "metric",
    "value",
    "unit",
    "n_voxels",
    "qc_status",
    "mapping_id",
    "metric_version",
]


def load_mapping(path):
    mapping = yaml.safe_load(Path(path).read_text()) or {}
    required = {"mapping_id", "primary_groups", "multi_target_hypotheses"}
    missing = required.difference(mapping)
    if missing:
        raise ValueError(f"Mapping is missing required fields: {sorted(missing)}")

    assigned = {}
    targets = set()
    for group, spec in mapping["primary_groups"].items():
        target = str(spec.get("target", "")).strip()
        nuclei = [str(item).strip() for item in spec.get("nuclei", [])]
        if not target or not nuclei:
            raise ValueError(f"Primary group {group!r} requires target and nuclei.")
        if target in targets:
            raise ValueError(f"Primary target {target!r} is assigned more than once.")
        targets.add(target)
        for nucleus in nuclei:
            if nucleus in assigned:
                raise ValueError(
                    f"Nucleus {nucleus!r} occurs in primary groups "
                    f"{assigned[nucleus]!r} and {group!r}."
                )
            assigned[nucleus] = group

    for nucleus, spec in mapping["multi_target_hypotheses"].items():
        if nucleus in assigned:
            raise ValueError(f"Nucleus {nucleus!r} is both primary and multi-target.")
        if not spec.get("expected_targets"):
            raise ValueError(f"Multi-target nucleus {nucleus!r} has no targets.")
    excluded = [
        str(item).strip()
        for item in mapping.get("excluded_from_expected_target_tests", [])
    ]
    if len(excluded) != len(set(excluded)):
        raise ValueError("Excluded nucleus list contains duplicates.")
    overlap = set(excluded).intersection(
        set(assigned).union(mapping["multi_target_hypotheses"])
    )
    if overlap:
        raise ValueError(
            f"Nuclei cannot be both mapped and excluded: {sorted(overlap)}"
        )
    references = set((mapping.get("references") or {}).keys())
    citation_ids = {
        citation
        for section in (
            mapping["primary_groups"].values(),
            mapping["multi_target_hypotheses"].values(),
        )
        for spec in section
        for citation in spec.get("citations", [])
    }
    unknown_citations = citation_ids.difference(references)
    if unknown_citations:
        raise ValueError(
            f"Mapping cites undefined references: {sorted(unknown_citations)}"
        )
    return mapping


def _read_tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _load_3d(path, dtype=None):
    image = nib.load(str(path))
    data = np.asarray(image.dataobj, dtype=dtype)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D image, got {data.shape}: {path}")
    return image, data


def _same_grid(reference, candidate, name):
    require_same_grid(
        GridSpec.from_image(reference),
        GridSpec.from_image(candidate),
        context=name,
    )


def _safe_divide(numerator, denominator):
    return float(numerator / denominator) if denominator else float("nan")


def _dice(a, b):
    return _safe_divide(2 * np.logical_and(a, b).sum(), a.sum() + b.sum())


def _jaccard(a, b):
    return _safe_divide(np.logical_and(a, b).sum(), np.logical_or(a, b).sum())


def surface_metrics(reference, prediction, voxel_sizes, tolerances=(1.0, 2.0)):
    """Return symmetric surface distances in millimetres."""
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if not reference.any() or not prediction.any():
        values = {
            "mean_surface_distance_mm": float("nan"),
            "hausdorff95_mm": float("nan"),
        }
        values.update(
            {f"surface_dice_{value:g}mm": float("nan") for value in tolerances}
        )
        return values

    ref_surface = reference & ~binary_erosion(reference)
    pred_surface = prediction & ~binary_erosion(prediction)
    to_ref = distance_transform_edt(~ref_surface, sampling=voxel_sizes)
    to_pred = distance_transform_edt(~pred_surface, sampling=voxel_sizes)
    pred_distances = to_ref[pred_surface]
    ref_distances = to_pred[ref_surface]
    all_distances = np.concatenate([pred_distances, ref_distances])
    result = {
        "mean_surface_distance_mm": float(np.mean(all_distances)),
        "hausdorff95_mm": float(np.percentile(all_distances, 95)),
    }
    denominator = int(ref_surface.sum() + pred_surface.sum())
    for tolerance in tolerances:
        overlap = int(np.count_nonzero(ref_distances <= tolerance))
        overlap += int(np.count_nonzero(pred_distances <= tolerance))
        result[f"surface_dice_{tolerance:g}mm"] = _safe_divide(overlap, denominator)
    return result


def _nucleus_base(name):
    for prefix in ("Left-", "Right-"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _write_image(data, reference, path, dtype):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    nib.save(
        nib.Nifti1Image(np.asarray(data, dtype=dtype), reference.affine, header),
        str(path),
    )


def analyze_convergence(
    *,
    reference_labels_path,
    reference_manifest_path,
    target_parcellation_dir,
    mapping_path,
    out_dir,
    subject,
    hemisphere,
    engine,
    registration_backend,
    mode,
    connectivity_weighting=None,
    minimum_nucleus_voxels=10,
):
    mapping = load_mapping(mapping_path)
    parcellation_dir = Path(target_parcellation_dir)
    target_rows = _read_tsv(parcellation_dir / "target_manifest.tsv")
    if not target_rows:
        raise ValueError("Target manifest is empty.")
    requested_weighting = normalize_connectivity_weighting(connectivity_weighting)
    manifest_weightings = {
        row.get("connectivity_weighting", "").strip() for row in target_rows
    }
    if len(manifest_weightings) != 1:
        raise ValueError("Target manifest mixes connectivity weighting modes.")
    manifest_weighting = next(iter(manifest_weightings)) or None
    manifest_schemas = {
        row.get("manifest_schema_version", "").strip() for row in target_rows
    }
    manifest_raw_units = {row.get("raw_unit", "").strip() for row in target_rows}
    if len(manifest_schemas) != 1 or len(manifest_raw_units) != 1:
        raise ValueError("Target manifest mixes schema or raw-unit identities.")
    manifest_schema = next(iter(manifest_schemas))
    manifest_raw_unit = next(iter(manifest_raw_units))
    if requested_weighting != manifest_weighting:
        raise ValueError(
            "Requested convergence weighting differs from target manifest: "
            f"{requested_weighting!r} != {manifest_weighting!r}."
        )
    if manifest_weighting is not None:
        if manifest_schema != "neurosnake-target-manifest-v3":
            raise ValueError(
                "Explicit convergence weighting requires target manifest v3."
            )
        expected_raw_unit = raw_unit_id(engine, manifest_weighting)
        if manifest_raw_unit != expected_raw_unit:
            raise ValueError(
                "Target manifest raw unit does not match its engine/weighting "
                f"identity: {manifest_raw_unit!r} != {expected_raw_unit!r}."
            )
    elif manifest_schema != "neurosnake-target-manifest-v2":
        raise ValueError("Unweighted convergence input requires target manifest v2.")
    if not manifest_raw_unit:
        raise ValueError("Target manifest raw unit is empty.")

    target_provenance_path = parcellation_dir / "target_parcellation_provenance.json"
    target_provenance = json.loads(target_provenance_path.read_text())
    expected_provenance = {
        "manifest_schema_version": manifest_schema,
        "engine": engine,
        "hemisphere": hemisphere,
        "registration_backend": registration_backend,
        "mode": mode,
        "raw_unit": manifest_raw_unit,
    }
    if manifest_weighting is not None:
        expected_provenance["connectivity_weighting"] = manifest_weighting
    for field, expected in expected_provenance.items():
        if str(target_provenance.get(field, "")) != str(expected):
            raise ValueError(
                f"Target provenance {field} differs from manifest/config: "
                f"{target_provenance.get(field)!r} != {expected!r}."
            )
    if manifest_weighting is None and target_provenance.get("connectivity_weighting"):
        raise ValueError("Legacy target provenance claims an explicit weighting.")
    resolved_weighting = manifest_weighting
    target_ids = [row["comparison_target_id"] for row in target_rows]
    if len(target_ids) != len(set(target_ids)):
        raise ValueError(
            "Target manifest contains duplicate comparison_target_id values."
        )
    target_indices = [int(row["index"]) for row in target_rows]
    if len(target_indices) != len(set(target_indices)) or any(
        value <= 0 for value in target_indices
    ):
        raise ValueError("Target manifest indices must be unique positive integers.")

    expected_targets = {spec["target"] for spec in mapping["primary_groups"].values()}
    for spec in mapping["multi_target_hypotheses"].values():
        expected_targets.update(spec["expected_targets"])
    missing_targets = expected_targets.difference(target_ids)
    if missing_targets:
        raise ValueError(
            "Mapping targets are absent from target_manifest.tsv: "
            f"{sorted(missing_targets)}"
        )

    reference_image, reference_labels = _load_3d(reference_labels_path)
    if not np.allclose(reference_labels, np.rint(reference_labels), atol=1e-5):
        raise ValueError("Mapped FreeSurfer reference contains non-integer labels.")
    reference_labels = np.rint(reference_labels).astype(np.int32)

    indexed_path = parcellation_dir / f"{hemisphere}_targets_indexed_voxels.nii.gz"
    indexed_image, indexed = _load_3d(indexed_path)
    _same_grid(indexed_image, reference_image, "mapped FreeSurfer labels")
    if not np.isfinite(indexed).all() or not np.allclose(
        indexed, np.rint(indexed), atol=1e-7
    ):
        raise ValueError(
            "Target parcellation contains non-finite or non-integer labels."
        )
    indexed = np.rint(indexed).astype(np.int16)
    undeclared = set(np.unique(indexed).tolist()).difference({0, *target_indices})
    if undeclared:
        raise ValueError(
            f"Target parcellation contains labels absent from its manifest: {sorted(undeclared)}"
        )

    probability = {}
    for row in target_rows:
        path = parcellation_dir / row["probability_map_path"]
        image, data = _load_3d(path, dtype=np.float64)
        _same_grid(indexed_image, image, path.name)
        if (
            not np.isfinite(data).all()
            or np.min(data) < -1e-6
            or np.max(data) > 1 + 1e-6
        ):
            raise ValueError(f"Invalid probability values in {path}")
        probability[row["comparison_target_id"]] = np.clip(data, 0, 1)

    assigned_path = parcellation_dir / f"{hemisphere}_target_assigned_mask.nii.gz"
    assigned_image, assigned = _load_3d(assigned_path)
    _same_grid(indexed_image, assigned_image, "target assigned mask")
    if not np.isfinite(assigned).all() or not set(np.unique(assigned)).issubset({0, 1}):
        raise ValueError("Target assigned mask must contain only 0 and 1.")
    assigned = assigned > 0
    if not np.array_equal(indexed > 0, assigned):
        raise ValueError("Target indexed labels and assigned mask are inconsistent.")

    assignment_state_path = (
        parcellation_dir / f"{hemisphere}_target_assignment_state.nii.gz"
    )
    assignment_state = None
    if assignment_state_path.exists():
        state_image, assignment_state = _load_3d(assignment_state_path)
        _same_grid(indexed_image, state_image, "target assignment-state map")
        if not np.isfinite(assignment_state).all() or not np.allclose(
            assignment_state, np.rint(assignment_state), atol=1e-7
        ):
            raise ValueError("Target assignment-state map contains invalid values.")
        assignment_state = np.rint(assignment_state).astype(np.uint8)
        declared_states = set(ASSIGNMENT_STATE_CODEBOOK)
        observed_states = set(np.unique(assignment_state).tolist())
        if not observed_states.issubset(declared_states):
            raise ValueError(
                "Target assignment-state map contains undeclared codes: "
                f"{sorted(observed_states.difference(declared_states))}."
            )
        if not np.array_equal(
            assignment_state == int(AssignmentState.ASSIGNED), assigned
        ):
            raise ValueError(
                "Target assignment-state map and assigned mask are inconsistent."
            )
    probability_sum = np.sum(list(probability.values()), axis=0)
    if np.nanmax(np.abs(probability_sum[assigned] - 1.0), initial=0.0) > 1e-4:
        raise ValueError(
            "Target probabilities do not sum to one within the assigned mask."
        )

    reference_rows = [
        row
        for row in _read_tsv(reference_manifest_path)
        if row["hemisphere"] == hemisphere and row["present"].lower() == "true"
    ]
    id_by_nucleus = {
        _nucleus_base(row["name"]): int(row["observed_id"]) for row in reference_rows
    }
    primary_by_nucleus = {
        nucleus: (group, spec["target"])
        for group, spec in mapping["primary_groups"].items()
        for nucleus in spec["nuclei"]
    }
    multi = mapping["multi_target_hypotheses"]

    rows = []

    def add(
        level,
        metric,
        value,
        unit,
        n_voxels,
        *,
        nucleus="",
        group="",
        target="",
        qc="pass",
    ):
        rows.append(
            {
                "subject": subject,
                "hemisphere": hemisphere,
                "engine": engine,
                "registration_backend": registration_backend,
                "mode": mode,
                "connectivity_weighting": resolved_weighting or "",
                "analysis_level": level,
                "nucleus": nucleus,
                "group": group,
                "target": target,
                "metric": metric,
                "value": "nan"
                if not math.isfinite(float(value))
                else f"{float(value):.10g}",
                "unit": unit,
                "n_voxels": int(n_voxels),
                "qc_status": qc,
                "mapping_id": mapping["mapping_id"],
                "metric_version": "neurosnake-thalamic-convergence-v3",
            }
        )

    for nucleus, label_id in sorted(id_by_nucleus.items()):
        nucleus_mask = reference_labels == label_id
        analysis_mask = nucleus_mask & assigned
        voxel_count = int(analysis_mask.sum())
        qc = (
            "pass"
            if voxel_count >= int(minimum_nucleus_voxels)
            else "insufficient_overlap"
        )
        coverage = _safe_divide(voxel_count, int(nucleus_mask.sum()))
        add(
            "nucleus_profile",
            "assigned_coverage",
            coverage,
            "fraction",
            voxel_count,
            nucleus=nucleus,
            qc=qc,
        )
        for target_id in target_ids:
            values = probability[target_id][analysis_mask]
            mean = float(np.mean(values)) if values.size else float("nan")
            median = float(np.median(values)) if values.size else float("nan")
            add(
                "nucleus_profile",
                "mean_probability",
                mean,
                "probability",
                voxel_count,
                nucleus=nucleus,
                target=target_id,
                qc=qc,
            )
            add(
                "nucleus_profile",
                "median_probability",
                median,
                "probability",
                voxel_count,
                nucleus=nucleus,
                target=target_id,
                qc=qc,
            )

        if nucleus in primary_by_nucleus:
            group, target = primary_by_nucleus[nucleus]
            expected = [target]
        elif nucleus in multi:
            group = "multi_target"
            expected = list(multi[nucleus]["expected_targets"])
            target = "+".join(expected)
        else:
            continue
        expected_probability = sum(probability[item] for item in expected)
        values = expected_probability[analysis_mask]
        mean_expected = float(np.mean(values)) if values.size else float("nan")
        uniform_share = len(expected) / len(target_ids)
        enrichment = mean_expected / uniform_share if values.size else float("nan")
        expected_indices = {
            int(row["index"])
            for row in target_rows
            if row["comparison_target_id"] in expected
        }
        dominant_fraction = _safe_divide(
            int(np.isin(indexed[analysis_mask], list(expected_indices)).sum()),
            voxel_count,
        )
        add(
            "nucleus_expected",
            "expected_probability",
            mean_expected,
            "probability",
            voxel_count,
            nucleus=nucleus,
            group=group,
            target=target,
            qc=qc,
        )
        add(
            "nucleus_expected",
            "expected_enrichment_vs_uniform",
            enrichment,
            "ratio",
            voxel_count,
            nucleus=nucleus,
            group=group,
            target=target,
            qc=qc,
        )
        add(
            "nucleus_expected",
            "dominant_expected_fraction",
            dominant_fraction,
            "fraction",
            voxel_count,
            nucleus=nucleus,
            group=group,
            target=target,
            qc=qc,
        )

    group_names = list(mapping["primary_groups"])
    group_index = {name: index for index, name in enumerate(group_names, start=1)}
    fs_groups = np.zeros(indexed.shape, dtype=np.int16)
    connectivity_groups = np.zeros(indexed.shape, dtype=np.int16)
    indexed_grid = GridSpec.from_image(indexed_image)
    voxel_volume = float(abs(np.linalg.det(indexed_grid.affine[:3, :3])))
    voxel_sizes = indexed_grid.voxel_sizes_mm

    for group, spec in mapping["primary_groups"].items():
        nuclei = [item for item in spec["nuclei"] if item in id_by_nucleus]
        missing_nuclei = sorted(set(spec["nuclei"]).difference(nuclei))
        fs_mask = np.isin(reference_labels, [id_by_nucleus[item] for item in nuclei])
        target_row = next(
            row for row in target_rows if row["comparison_target_id"] == spec["target"]
        )
        connectivity_mask = indexed == int(target_row["index"])
        index_value = group_index[group]
        fs_groups[fs_mask] = index_value
        connectivity_groups[connectivity_mask] = index_value
        if missing_nuclei:
            qc = "missing_reference_nucleus"
        elif not fs_mask.any() or not connectivity_mask.any():
            qc = "empty_group"
        else:
            qc = "pass"
        n_voxels = int(fs_mask.sum())

        overlap_metrics = {
            "dice": (_dice(fs_mask, connectivity_mask), "fraction"),
            "jaccard": (_jaccard(fs_mask, connectivity_mask), "fraction"),
            "sensitivity": (
                _safe_divide(
                    np.logical_and(fs_mask, connectivity_mask).sum(), fs_mask.sum()
                ),
                "fraction",
            ),
            "precision": (
                _safe_divide(
                    np.logical_and(fs_mask, connectivity_mask).sum(),
                    connectivity_mask.sum(),
                ),
                "fraction",
            ),
            "volume_similarity": (
                1
                - _safe_divide(
                    abs(int(fs_mask.sum()) - int(connectivity_mask.sum())),
                    int(fs_mask.sum() + connectivity_mask.sum()),
                ),
                "fraction",
            ),
            "reference_volume": (fs_mask.sum() * voxel_volume, "mm3"),
            "connectivity_volume": (connectivity_mask.sum() * voxel_volume, "mm3"),
        }
        soft = probability[spec["target"]]
        overlap_metrics["soft_dice"] = (
            _safe_divide(2 * soft[fs_mask].sum(), soft.sum() + fs_mask.sum()),
            "fraction",
        )
        displacement = centroid_displacement_mm(
            fs_mask, indexed_grid, connectivity_mask, indexed_grid
        )
        delta = displacement.delta_ras_mm or (float("nan"),) * 3
        overlap_metrics["centroid_distance"] = (displacement.distance_mm, "mm")
        for axis, value in zip(("r", "a", "s"), delta):
            overlap_metrics[f"centroid_delta_{axis}"] = (float(value), "mm")
        for name, value in surface_metrics(
            fs_mask, connectivity_mask, voxel_sizes
        ).items():
            unit = "fraction" if name.startswith("surface_dice") else "mm"
            overlap_metrics[name] = (value, unit)
        for metric, (value, unit) in overlap_metrics.items():
            add(
                "primary_group_overlap",
                metric,
                value,
                unit,
                n_voxels,
                group=group,
                target=spec["target"],
                qc=qc,
            )

    group_manifest = LabelManifest.from_name_map(
        {value: name for name, value in group_index.items()},
        namespace=f"thalamic-primary-groups:{mapping['mapping_id']}",
    )
    transition = build_transition_artifact(
        fs_groups, connectivity_groups, group_manifest
    )
    disagreement = transition.image
    typed_transition = None
    if assignment_state is not None:
        typed_group_state = assignment_state.copy()
        unmapped_assigned = assigned & (connectivity_groups == 0)
        typed_group_state[unmapped_assigned] = int(AssignmentState.OUTSIDE_SUPPORT)
        typed_transition = build_typed_transition_artifact(
            fs_groups,
            None,
            connectivity_groups,
            typed_group_state,
            group_manifest,
            comparison_mask=~unmapped_assigned,
        )

    destination = Path(out_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        with (temporary / "metrics.tsv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        for filename, level in (
            (
                "nucleus_probability_profiles.tsv",
                {"nucleus_profile", "nucleus_expected"},
            ),
            ("primary_group_overlap.tsv", {"primary_group_overlap"}),
        ):
            with (temporary / filename).open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=METRIC_FIELDS, delimiter="\t"
                )
                writer.writeheader()
                writer.writerows(row for row in rows if row["analysis_level"] in level)

        _write_image(
            fs_groups,
            indexed_image,
            temporary / "freesurfer_groups_indexed.nii.gz",
            np.int16,
        )
        _write_image(
            connectivity_groups,
            indexed_image,
            temporary / "connectivity_groups_indexed.nii.gz",
            np.int16,
        )
        _write_image(
            disagreement,
            indexed_image,
            temporary / "group_disagreement.nii.gz",
            np.uint8,
        )
        if typed_transition is not None:
            _write_image(
                typed_transition.image,
                indexed_image,
                temporary / "group_typed_disagreement.nii.gz",
                typed_transition.image.dtype,
            )
            with (temporary / "group_typed_confusion.tsv").open(
                "w", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "semantic_code_reference",
                        "semantic_reference",
                        "semantic_code_connectivity",
                        "semantic_connectivity",
                        "count",
                    ],
                    delimiter="\t",
                )
                writer.writeheader()
                for code_a, semantic_a in typed_transition.semantic_codebook.items():
                    for (
                        code_b,
                        semantic_b,
                    ) in typed_transition.semantic_codebook.items():
                        writer.writerow(
                            {
                                "semantic_code_reference": code_a,
                                "semantic_reference": semantic_a,
                                "semantic_code_connectivity": code_b,
                                "semantic_connectivity": semantic_b,
                                "count": int(
                                    typed_transition.confusion[code_a, code_b]
                                ),
                            }
                        )
        (temporary / "group_labels.json").write_text(
            json.dumps(
                {str(value): name for name, value in group_index.items()}, indent=2
            )
            + "\n"
        )
        hemisphere_reference = np.isin(reference_labels, list(id_by_nucleus.values()))
        qc = {
            "assigned_reference_coverage": _safe_divide(
                np.logical_and(hemisphere_reference, assigned).sum(),
                hemisphere_reference.sum(),
            ),
            "reference_voxels": int(hemisphere_reference.sum()),
            "assigned_voxels": int(assigned.sum()),
            "minimum_nucleus_voxels": int(minimum_nucleus_voxels),
            "disagreement_codes": {
                str(code): meaning for code, meaning in transition.codebook.items()
            },
            "transition_contract_version": TRANSITION_CONTRACT_VERSION,
            "transition_counts": {
                str(code): count for code, count in transition.counts.items()
            },
        }
        if typed_transition is not None:
            qc["typed_transition"] = {
                "contract_version": typed_transition.contract_version,
                "artifact": "group_typed_disagreement.nii.gz",
                "confusion": "group_typed_confusion.tsv",
                "semantic_codes": {
                    str(code): meaning
                    for code, meaning in typed_transition.semantic_codebook.items()
                },
                "transition_codes": {
                    str(code): value
                    for code, value in typed_transition.transition_codebook.items()
                },
                "transition_counts": {
                    str(code): count for code, count in typed_transition.counts.items()
                },
                "comparison_voxels": typed_transition.comparison_voxels,
                "excluded_voxels": typed_transition.excluded_voxels,
            }
        (temporary / "qc.json").write_text(
            json.dumps(qc, indent=2, sort_keys=True) + "\n"
        )
        provenance = {
            "subject": subject,
            "hemisphere": hemisphere,
            "engine": engine,
            "registration_backend": registration_backend,
            "mode": mode,
            "connectivity_weighting": resolved_weighting,
            "mapping_id": mapping["mapping_id"],
            "mapping_file": str(mapping_path),
            "mapping_sha256": hashlib.sha256(
                Path(mapping_path).read_bytes()
            ).hexdigest(),
            "reference_role": "external_t1_structural_comparator_not_ground_truth",
            "comparison_space": "native_dwi",
            "label_interpolation": "nearest_neighbor",
            "continuous_map_interpolation": "none_native_grid",
            "spatial_contract_version": SPATIAL_CONTRACT_VERSION,
            "metric_version": "neurosnake-thalamic-convergence-v3",
            "transition_contract_version": TRANSITION_CONTRACT_VERSION,
        }
        (temporary / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        shutil.copy2(mapping_path, temporary / "mapping.yaml")
        (temporary / ".complete").write_text("ok\n")
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def _run_from_snakemake(snakemake):
    analyze_convergence(
        reference_labels_path=snakemake.input.reference_labels,
        reference_manifest_path=snakemake.input.reference_manifest,
        target_parcellation_dir=snakemake.input.target_parcellation,
        mapping_path=snakemake.input.mapping,
        out_dir=snakemake.output.out_dir,
        subject=snakemake.wildcards.subject,
        hemisphere=snakemake.wildcards.hemisphere,
        engine=snakemake.wildcards.engine,
        registration_backend=snakemake.wildcards.alg,
        mode=snakemake.params.mode,
        connectivity_weighting=snakemake.params.connectivity_weighting,
        minimum_nucleus_voxels=snakemake.params.minimum_nucleus_voxels,
    )


if "snakemake" in globals():
    _run_from_snakemake(globals()["snakemake"])
