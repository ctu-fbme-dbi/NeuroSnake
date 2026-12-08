"""
run_parcellation_overlap.py — Layer B cross-method parcellation overlap driver.

For each subject and hemisphere, discover every method's result directory
across ALL engines, build that method's parcellation by argmax over its
per-target ST connectivity maps, pool the parcellations from every engine into
one list (each tagged with its engine), resample to a shared grid
(label-preserving), align labels by target NAME, and emit tidy per-label
overlap rows for every method pair via overlap_metrics.compute_label_overlap.

Because methods are pooled across engines, itertools.combinations over the pool
yields both intra-engine pairs (e.g. FSL ants vs FSL fs) and cross-engine pairs
(e.g. FSL ants vs MRtrix ants), and never pairs a method with itself.

Output: one long CSV with schema
    subject, hemisphere, object_type, label, mask_name,
    engine_a, method_a, engine_b, method_b, metric, value, unit,
    metric_version

When ``disagreement_dir`` is configured, each pair also receives a complete
disagreement NIfTI, zero-inclusive confusion TSV, and versioned JSON codebook.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import overlap_metrics as om  # noqa: E402
import parcellation_io as pio  # noqa: E402

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.labels import (  # noqa: E402
    AssignmentState,
    TRANSITION_CONTRACT_VERSION,
    build_typed_transition_artifact,
    build_transition_artifact,
    canonicalize_label_pair,
)
from neurosnake.spatial import GridSpec, compare_grids, resample_to_grid  # noqa: E402

SCHEMA = [
    "subject",
    "hemisphere",
    "object_type",
    "label",
    "mask_name",
    "engine_a",
    "method_a",
    "engine_b",
    "method_b",
    "metric",
    "value",
    "unit",
    "metric_version",
    "spatial_contract_version",
    "resampled",
    "resample_reference",
    "resample_interpolation",
    "resample_reason",
]

_METHOD_ID_MARKER = "__neurosnake_method_id__"


def _safe_id(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "unknown"


def _artifact_method_root(template, format_values):
    """Resolve the directory containing canonical per-method artifacts."""
    if "{method_id}" not in template:
        raise ValueError(
            "parcellation_artifact_template must contain a {method_id} path "
            "component so methods can be discovered from canonical artifacts."
        )
    probe = Path(
        template.format(
            **format_values,
            method_id=_METHOD_ID_MARKER,
            alg="__algorithm__",
            mode="__mode__",
        )
    )
    if probe.name != _METHOD_ID_MARKER:
        raise ValueError(
            "parcellation_artifact_template must end with the {method_id} "
            "path component."
        )
    return probe.parent


def _write_pair_artifacts(
    base_dir,
    *,
    subject,
    hemisphere,
    a,
    b,
    reference_image,
    canonical_pair,
    transition,
    typed_transition,
    resample_record,
    label_set_policy,
):
    pair_id = (
        f"{_safe_id(a['engine'])}-{_safe_id(a['method_id'])}"
        f"__vs__{_safe_id(b['engine'])}-{_safe_id(b['method_id'])}"
    )
    destination = Path(base_dir) / _safe_id(subject) / _safe_id(hemisphere) / pair_id
    destination.mkdir(parents=True, exist_ok=True)

    header = reference_image.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(
        nib.Nifti1Image(transition.image, reference_image.affine, header),
        destination / "disagreement.nii.gz",
    )
    if typed_transition is not None:
        typed_header = reference_image.header.copy()
        typed_header.set_data_dtype(typed_transition.image.dtype)
        nib.save(
            nib.Nifti1Image(
                typed_transition.image,
                reference_image.affine,
                typed_header,
            ),
            destination / "typed_disagreement.nii.gz",
        )

    label_names = {0: "unassigned_or_background"}
    label_names.update(
        {
            entry.local_code: entry.canonical_id
            for entry in canonical_pair.manifest.entries
        }
    )
    with (destination / "confusion.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["code_a", "label_a", "code_b", "label_b", "count"],
            delimiter="\t",
        )
        writer.writeheader()
        for row_index, code_a in enumerate(transition.confusion_codes):
            for col_index, code_b in enumerate(transition.confusion_codes):
                writer.writerow(
                    {
                        "code_a": code_a,
                        "label_a": label_names[code_a],
                        "code_b": code_b,
                        "label_b": label_names[code_b],
                        "count": int(transition.confusion[row_index, col_index]),
                    }
                )

    if typed_transition is not None:
        with (destination / "typed_confusion.tsv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "semantic_code_a",
                    "semantic_a",
                    "semantic_code_b",
                    "semantic_b",
                    "count",
                ],
                delimiter="\t",
            )
            writer.writeheader()
            for code_a, semantic_a in typed_transition.semantic_codebook.items():
                for code_b, semantic_b in typed_transition.semantic_codebook.items():
                    writer.writerow(
                        {
                            "semantic_code_a": code_a,
                            "semantic_a": semantic_a,
                            "semantic_code_b": code_b,
                            "semantic_b": semantic_b,
                            "count": int(
                                typed_transition.confusion[code_a, code_b]
                            ),
                        }
                    )

    record = {
        "transition_contract_version": TRANSITION_CONTRACT_VERSION,
        "metric_version": "neurosnake-label-overlap-v2",
        "label_set_policy": label_set_policy,
        "transition_codes": {
            str(code): meaning for code, meaning in transition.codebook.items()
        },
        "transition_counts": {
            str(code): count for code, count in transition.counts.items()
        },
        "comparison_voxels": transition.comparison_voxels,
        "excluded_voxels": transition.excluded_voxels,
        "canonical_labels": {
            str(code): name for code, name in sorted(label_names.items())
        },
        "operand_identity_sources": {
            "a": a.get("label_identity_source", "unspecified"),
            "b": b.get("label_identity_source", "unspecified"),
        },
        "operand_support_sources": {
            "a": a.get("support_mask_source"),
            "b": b.get("support_mask_source"),
        },
        "omitted_from_a": list(canonical_pair.omitted_from_a),
        "omitted_from_b": list(canonical_pair.omitted_from_b),
        "resampling": resample_record,
    }
    if typed_transition is not None:
        record["typed_transition"] = {
            "contract_version": typed_transition.contract_version,
            "artifact": "typed_disagreement.nii.gz",
            "confusion": "typed_confusion.tsv",
            "semantic_codes": {
                str(code): meaning
                for code, meaning in typed_transition.semantic_codebook.items()
            },
            "transition_codes": {
                str(code): transition
                for code, transition in typed_transition.transition_codebook.items()
            },
            "transition_counts": {
                str(code): count
                for code, count in typed_transition.counts.items()
            },
            "comparison_voxels": typed_transition.comparison_voxels,
            "excluded_voxels": typed_transition.excluded_voxels,
        }
    (destination / "codebook.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )


def _build_pool(subjects_base, subj, hemi, engines):
    """
    Build the pooled list of parcellations for one (subject, hemisphere) across
    ALL engines. Each entry is a dict with keys:
        engine, method_id, label (ndarray), img, name_map
    Duplicate (engine, method_id) pairs are de-duplicated so a method can never
    be paired with itself.
    """
    pool = []
    seen = set()
    for eng in engines:
        engine = eng["engine"]
        engine_subdir = eng["engine_subdir"]
        template = eng.get("target_map_dir_template")
        artifact_template = eng.get("parcellation_artifact_template")
        if not template and not artifact_template:
            raise ValueError(
                f"Engine {engine!r} requires parcellation_artifact_template or "
                "target_map_dir_template."
            )
        manifest_template = eng.get("target_manifest_template")
        support_template = eng.get("support_mask_template")
        expected_random_seed = eng.get("expected_random_seed")
        allow_filename_inference = bool(eng.get("allow_filename_inference", False))
        edir = Path(subjects_base) / subj / engine_subdir
        discovery_values = {
            "base": subjects_base,
            "subj": subj,
            "engine": engine,
            "engine_subdir": engine_subdir,
            "hemi": hemi,
        }
        if artifact_template:
            artifact_root = _artifact_method_root(
                artifact_template, discovery_values
            )
            methods = pio.discover_artifact_methods(artifact_root, hemi)
            if not methods:
                raise ValueError(
                    "No canonical target-parcellation methods found for "
                    f"engine={engine!r}, subject={subj!r}, "
                    f"hemisphere={hemi!r} under {artifact_root}."
                )
        else:
            methods = pio.discover_methods(edir, hemi)
        for m in methods:
            key = (engine, m["method_id"])
            if key in seen:
                continue
            format_values = {
                "base": subjects_base,
                "subj": subj,
                "engine": engine,
                "engine_subdir": engine_subdir,
                "method_id": m["method_id"],
                "hemi": hemi,
                "alg": m["alg"],
                "mode": m["mode"],
            }
            if artifact_template:
                artifact_path = artifact_template.format(**format_values)
                loader_kwargs = {}
                if expected_random_seed is not None:
                    loader_kwargs["expected_random_seed"] = expected_random_seed
                lab, img, name_map, assignment_state = (
                    pio.load_target_parcellation_artifact(
                        artifact_path,
                        om.load_image_data,
                        hemi,
                        **loader_kwargs,
                    )
                )
                identity_source = str(Path(artifact_path) / "target_manifest.tsv")
                support_source = str(
                    Path(artifact_path)
                    / f"{hemi}_target_assignment_state.nii.gz"
                )
                seen.add(key)
                pool.append(
                    {
                        "engine": engine,
                        "method_id": m["method_id"],
                        "label": lab,
                        "img": img,
                        "name_map": name_map,
                        "assignment_state": assignment_state,
                        "label_identity_source": identity_source,
                        "support_mask_source": support_source,
                    }
                )
                continue

            tdir = template.format(**format_values)
            format_values["target_dir"] = tdir
            manifest_path = (
                manifest_template.format(**format_values)
                if manifest_template
                else None
            )
            tmaps = pio.discover_target_maps(
                tdir,
                engine,
                manifest_path=manifest_path,
                allow_filename_inference=allow_filename_inference,
            )
            if len(tmaps) < 2:
                continue
            support_data = support_image = None
            if support_template:
                support_path = support_template.format(**format_values)
                support_data, support_image = om.load_image_data(support_path)
            built = pio.build_parcellation_from_targets(
                tmaps,
                om.load_image_data,
                return_assignment_state=support_data is not None,
                support_mask=support_data,
                support_image=support_image,
            )
            if support_data is None:
                lab, img, name_map = built
                assignment_state = None
            else:
                lab, img, name_map, assignment_state = built
            seen.add(key)
            pool.append(
                {
                    "engine": engine,
                    "method_id": m["method_id"],
                    "label": lab,
                    "img": img,
                    "name_map": name_map,
                    "assignment_state": assignment_state,
                    "label_identity_source": (
                        str(manifest_path)
                        if manifest_path is not None
                        else "legacy_filename_inference"
                    ),
                    "support_mask_source": (
                        support_template.format(**format_values)
                        if support_template
                        else None
                    ),
                }
            )
    return pool


def run(
    subjects_base,
    subject_ids,
    engines,
    hemispheres,
    out_csv=None,
    disagreement_dir=None,
    label_set_policy="exact",
    auto_resample=False,
    resample_reference=None,
    resample_reason=None,
):
    """
    Compute cross-method parcellation overlap rows.

    Methods from every engine are pooled per (subject, hemisphere); every
    unordered pair (intra- AND cross-engine, never a self-pair) is compared.

    *engines* is a list of dicts shaped like the YAML's ``engines:`` block:
        {"engine", "engine_subdir", "target_map_dir_template"}.

    Returns the list of tidy row dicts. When *out_csv* is given, also writes it.
    """
    rows = []
    for subj in subject_ids:
        for hemi in hemispheres:
            pool = _build_pool(subjects_base, subj, hemi, engines)
            for a, b in itertools.combinations(pool, 2):
                la, lb = a["label"], b["label"]
                states_a = a.get("assignment_state")
                states_b = b.get("assignment_state")
                ia, ib = a["img"], b["img"]
                na, nb = a["name_map"], b["name_map"]
                grid_a = GridSpec.from_image(ia)
                grid_b = GridSpec.from_image(ib)
                resample_record = None
                if not compare_grids(grid_a, grid_b).equivalent:
                    if not auto_resample:
                        raise ValueError(
                            "Parcellation grids differ and auto_resample is disabled."
                        )
                    if resample_reference != "a" or not str(
                        resample_reason or ""
                    ).strip():
                        raise ValueError(
                            "Parcellation grid mismatch requires "
                            "resample_reference='a' and a non-empty "
                            "resample_reason."
                        )
                    resampled = resample_to_grid(
                        lb,
                        grid_b,
                        grid_a,
                        kind="label",
                        interpolation="nearest",
                        fill_value=0,
                    )
                    lb = resampled.data
                    if states_b is not None:
                        states_b = resample_to_grid(
                            states_b,
                            grid_b,
                            grid_a,
                            kind="label",
                            interpolation="nearest",
                            fill_value=int(AssignmentState.OUTSIDE_SUPPORT),
                        ).data.astype(np.uint8, copy=False)
                    resample_record = {
                        "contract_version": resampled.record.contract_version,
                        "interpolation": resampled.record.interpolation,
                        "reference_to_source_voxel": resampled.record.reference_to_source_voxel,
                        "world_overlap": resampled.record.world_overlap,
                        "reference_operand": "a",
                        "reason": str(resample_reason).strip(),
                    }
                canonical = canonicalize_label_pair(
                    la,
                    na,
                    lb,
                    nb,
                    label_set_policy=label_set_policy,
                )
                names = {
                    entry.local_code: entry.canonical_id
                    for entry in canonical.manifest.entries
                }
                transition = build_transition_artifact(
                    canonical.labels_a,
                    canonical.labels_b,
                    canonical.manifest,
                    comparison_mask=canonical.comparison_mask,
                )
                typed_transition = None
                if states_a is not None and states_b is not None:
                    typed_states_a = np.asarray(states_a, dtype=np.uint8).copy()
                    typed_states_b = np.asarray(states_b, dtype=np.uint8).copy()
                    typed_states_a[~canonical.comparison_mask] = int(
                        AssignmentState.OUTSIDE_SUPPORT
                    )
                    typed_states_b[~canonical.comparison_mask] = int(
                        AssignmentState.OUTSIDE_SUPPORT
                    )
                    typed_transition = build_typed_transition_artifact(
                        canonical.labels_a,
                        typed_states_a,
                        canonical.labels_b,
                        typed_states_b,
                        canonical.manifest,
                        comparison_mask=canonical.comparison_mask,
                    )
                if disagreement_dir is not None:
                    _write_pair_artifacts(
                        disagreement_dir,
                        subject=subj,
                        hemisphere=hemi,
                        a=a,
                        b=b,
                        reference_image=ia,
                        canonical_pair=canonical,
                        transition=transition,
                        typed_transition=typed_transition,
                        resample_record=resample_record,
                        label_set_policy=label_set_policy,
                    )
                for r in om.compute_label_overlap(
                    canonical.labels_a,
                    canonical.labels_b,
                    names,
                    grid=grid_a,
                    comparison_mask=canonical.comparison_mask,
                ):
                    rows.append(
                        {
                            "subject": subj,
                            "hemisphere": hemi,
                            "object_type": "parcellation",
                            "label": r["label"],
                            "mask_name": "",
                            "engine_a": a["engine"],
                            "method_a": a["method_id"],
                            "engine_b": b["engine"],
                            "method_b": b["method_id"],
                            "metric": r["metric"],
                            "value": r["value"],
                            "unit": r["unit"],
                            "metric_version": r["metric_version"],
                            "spatial_contract_version": grid_a.contract_version,
                            "resampled": resample_record is not None,
                            "resample_reference": (
                                "a" if resample_record is not None else ""
                            ),
                            "resample_interpolation": (
                                resample_record["interpolation"]
                                if resample_record is not None
                                else ""
                            ),
                            "resample_reason": (
                                resample_record["reason"]
                                if resample_record is not None
                                else ""
                            ),
                        }
                    )

    if out_csv is not None:
        _write_csv(out_csv, rows)
    return rows


def _write_csv(out_csv, rows):
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    subs = cfg["subjects"]
    subject_ids = subs.get("list") or []

    all_rows = run(
        subjects_base=subs["base_dir"],
        subject_ids=subject_ids,
        engines=cfg["engines"],
        hemispheres=cfg["hemispheres"],
        out_csv=None,
        disagreement_dir=cfg.get("disagreement_dir"),
        label_set_policy=cfg.get("label_set_policy", "exact"),
        auto_resample=bool(cfg.get("auto_resample", False)),
        resample_reference=cfg.get("resample_reference"),
        resample_reason=cfg.get("resample_reason"),
    )

    _write_csv(cfg["out_csv"], all_rows)
    print(f"wrote {len(all_rows)} rows to {cfg['out_csv']}")


if __name__ == "__main__":
    main()
