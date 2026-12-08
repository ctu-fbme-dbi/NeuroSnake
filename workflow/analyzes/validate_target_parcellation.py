"""Validate completed canonical target-parcellation artifacts numerically."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ANALYSIS_DIR.parent / "scripts"
for directory in (ANALYSIS_DIR, SCRIPTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import parcellation_io as pio  # noqa: E402
from build_target_parcellation import (  # noqa: E402
    OUTPUT_FILENAMES,
    compute_target_parcellation,
)
from neurosnake.weighting import raw_unit_id  # noqa: E402


def _load_3d(path):
    image = nib.load(str(path))
    data = np.asarray(image.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D image, got {data.shape}: {path}")
    return image, data


def _optional_float(value):
    return None if value in (None, "") else float(value)


def _resolve_seed_path(artifact, provenance):
    declared = Path(provenance["seed_mask_path"])
    if declared.is_file():
        return declared, "declared"
    subject_root = artifact.parents[2]
    stem = (
        f"seed_{provenance['hemisphere']}_from_mni_in_DWI_"
        f"{provenance['registration_backend']}_corrected"
    )
    for suffix in (".nii.gz", ".mif"):
        candidate = subject_root / "masks_dwi" / "seed_masks" / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate, "portable_subject_relative"
    raise FileNotFoundError(
        f"Declared seed is unavailable and no portable seed was found: {declared}"
    )


def _grid_failure(reference, candidate, label):
    if reference.shape[:3] != candidate.shape[:3]:
        return f"{label} shape {candidate.shape[:3]} != {reference.shape[:3]}"
    if not np.allclose(reference.affine, candidate.affine, atol=1e-5, rtol=0):
        return f"{label} affine differs from the declared seed grid"
    return None


def _compare_array(record, name, actual, expected, *, exact=False):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        record["failures"].append(
            f"{name}: shape {actual.shape} != expected {expected.shape}"
        )
        return
    if exact:
        equal = np.array_equal(actual, expected)
        maximum = 0.0 if equal else None
    else:
        finite = np.isfinite(actual).all()
        equal = finite and np.allclose(actual, expected, atol=1e-6, rtol=1e-5)
        maximum = (
            float(np.max(np.abs(actual.astype(float) - expected.astype(float))))
            if finite and actual.size
            else None
        )
    record["comparisons"][name] = {
        "passed": bool(equal),
        "maximum_absolute_difference": maximum,
    }
    if not equal:
        record["failures"].append(f"{name}: stored values differ from recomputation")


def validate_artifact(
    artifact_dir,
    *,
    require_source_inputs=False,
    expected_random_seed: int | None = None,
):
    artifact = Path(artifact_dir).resolve()
    record = {
        "artifact": str(artifact),
        "status": "fail",
        "failures": [],
        "warnings": [],
        "comparisons": {},
        "identity": {},
        "inputs": {},
        "metrics": {},
    }
    manifest_path = artifact / "target_manifest.tsv"
    provenance_path = artifact / "target_parcellation_provenance.json"
    try:
        with manifest_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        provenance = json.loads(provenance_path.read_text())
        hemisphere = str(provenance["hemisphere"])
        engine = str(provenance["engine"])

        def loader(path):
            image, data = _load_3d(path)
            return data, image

        # Reuse the public loader for completion, manifest, grid, label, and
        # typed assignment-state contract validation.
        pio.load_target_parcellation_artifact(
            artifact,
            loader,
            hemisphere,
            expected_random_seed=expected_random_seed,
        )

        indices = [int(row["index"]) for row in rows]
        target_ids = [row["comparison_target_id"] for row in rows]
        if indices != list(range(1, len(rows) + 1)):
            record["failures"].append("manifest indices are not consecutive from 1")
        if len(target_ids) != len(set(target_ids)):
            record["failures"].append("comparison target identities are not unique")
        if int(provenance["target_count"]) != len(rows):
            record["failures"].append("provenance target_count differs from manifest")
        if any(row["engine"] != engine for row in rows):
            record["failures"].append("manifest engine differs from provenance")
        if any(row["hemisphere"] != hemisphere for row in rows):
            record["failures"].append("manifest hemisphere differs from provenance")

        manifest_fields = set(rows[0]) if rows else set()
        schema_versions = {
            str(row.get("manifest_schema_version", "")).strip() for row in rows
        }
        raw_units = {str(row.get("raw_unit", "")).strip() for row in rows}
        weightings = {
            str(row.get("connectivity_weighting", "")).strip() for row in rows
        }
        manifest_schema = (
            next(iter(schema_versions)) if len(schema_versions) == 1 else ""
        )
        manifest_raw_unit = next(iter(raw_units)) if len(raw_units) == 1 else ""
        manifest_weighting = next(iter(weightings)) if len(weightings) == 1 else ""
        if not manifest_schema:
            record["failures"].append("manifest schema is empty or mixed")
        if not manifest_raw_unit:
            record["failures"].append("manifest raw_unit is empty or mixed")
        if str(provenance.get("manifest_schema_version", "")) != manifest_schema:
            record["failures"].append(
                "provenance manifest_schema_version differs from manifest"
            )
        if str(provenance.get("raw_unit", "")) != manifest_raw_unit:
            record["failures"].append("provenance raw_unit differs from manifest")

        if manifest_schema == "neurosnake-target-manifest-v3":
            required_weighting_fields = {"connectivity_weighting", "raw_unit"}
            if missing := required_weighting_fields.difference(manifest_fields):
                record["failures"].append(
                    "weighted manifest lacks fields: " + ", ".join(sorted(missing))
                )
            try:
                expected_raw_unit = raw_unit_id(engine, manifest_weighting)
            except ValueError as error:
                record["failures"].append(str(error))
            else:
                if manifest_raw_unit != expected_raw_unit:
                    record["failures"].append(
                        "manifest raw_unit does not match engine/weighting identity"
                    )
            if str(provenance.get("connectivity_weighting", "")) != (
                manifest_weighting
            ):
                record["failures"].append(
                    "provenance connectivity_weighting differs from manifest"
                )
        elif manifest_schema == "neurosnake-target-manifest-v2":
            if manifest_weighting or provenance.get("connectivity_weighting"):
                record["failures"].append(
                    "legacy v2 artifact must not claim explicit connectivity weighting"
                )

        for field in ("registration_backend", "mode", "normalization"):
            observed = {str(row.get(field, "")) for row in rows}
            expected = str(provenance.get(field, ""))
            if observed != {expected}:
                record["failures"].append(f"manifest {field} differs from provenance")

        path_identity = pio._parse_method_id(artifact.name, hemisphere)
        if path_identity is not None:
            expected_path_values = {
                "alg": str(provenance["registration_backend"]),
                "mode": str(provenance["mode"]),
                "connectivity_weighting": manifest_weighting or None,
            }
            for field, expected in expected_path_values.items():
                if path_identity[field] != expected:
                    record["failures"].append(
                        f"artifact path {field} differs from manifest/provenance"
                    )
        if artifact.parent.name in {"fsl", "mrtrix"} and artifact.parent.name != engine:
            record["failures"].append("artifact path engine differs from provenance")
        record["identity"] = {
            "manifest_schema_version": manifest_schema,
            "engine": engine,
            "hemisphere": hemisphere,
            "registration_backend": str(provenance["registration_backend"]),
            "mode": str(provenance["mode"]),
            "connectivity_weighting": manifest_weighting,
            "raw_unit": manifest_raw_unit,
        }

        seed_path, seed_resolution = _resolve_seed_path(artifact, provenance)
        seed_image, seed_data = _load_3d(seed_path)
        seed = np.asarray(seed_data) > 0
        if seed_resolution != "declared":
            record["warnings"].append(
                "declared seed path was unavailable; used portable subject-relative "
                f"seed: {seed_path}"
            )

        stored_raw = []
        stored_probabilities = []
        for row in rows:
            raw_image, raw = _load_3d(artifact / row["raw_map_path"])
            probability_image, probability = _load_3d(
                artifact / row["probability_map_path"]
            )
            for label, image in (
                ("raw", raw_image),
                ("probability", probability_image),
            ):
                failure = _grid_failure(
                    seed_image, image, f"{row['source_target_id']} {label}"
                )
                if failure:
                    record["failures"].append(failure)
            stored_raw.append(raw)
            stored_probabilities.append(probability)

        source_stack = []
        missing_sources = []
        for index, row in enumerate(rows):
            source_path = Path(row["source_raw_map_path"])
            if source_path.is_file():
                source_image, source = _load_3d(source_path)
                failure = _grid_failure(
                    seed_image, source_image, row["source_target_id"]
                )
                if failure:
                    record["failures"].append(failure)
                source_stack.append(np.asarray(source, dtype=np.float64))
            else:
                missing_sources.append(str(source_path))
                source_stack.append(np.asarray(stored_raw[index], dtype=np.float64))
        if missing_sources:
            message = (
                f"{len(missing_sources)} declared source raw map(s) unavailable; "
                "recomputed internal products from the artifact's stored raw maps"
            )
            if require_source_inputs:
                record["failures"].append(message)
            else:
                record["warnings"].append(message)

        record["inputs"] = {
            "declared_seed_path": str(provenance["seed_mask_path"]),
            "resolved_seed_path": str(seed_path),
            "seed_resolution": seed_resolution,
            "source_raw_map_count": len(rows),
            "source_raw_maps_verified": len(rows) - len(missing_sources),
            "source_verification": (
                "complete" if not missing_sources else "internal_artifact_only"
            ),
            "require_source_inputs": bool(require_source_inputs),
        }

        expected = compute_target_parcellation(
            np.stack(source_stack, axis=0),
            seed,
            minimum_total_connectivity=float(provenance["minimum_total_connectivity"]),
            minimum_dominant_probability=_optional_float(
                provenance.get("minimum_dominant_probability")
            ),
            minimum_margin=_optional_float(provenance.get("minimum_margin")),
            tie_tolerance=float(provenance["tie_tolerance"]),
        )

        for index, row in enumerate(rows):
            _compare_array(
                record,
                f"raw:{row['comparison_target_id']}",
                stored_raw[index],
                expected["raw"][index],
            )
            _compare_array(
                record,
                f"probability:{row['comparison_target_id']}",
                stored_probabilities[index],
                expected["probabilities"][index],
            )

        output_keys = {
            "indexed": ("indexed", True),
            "total": ("total", False),
            "dominant": ("dominant", False),
            "second": ("second", False),
            "margin": ("margin", False),
            "entropy": ("entropy", False),
            "assigned": ("assigned", True),
            "assignment_state": ("assignment_state", True),
        }
        stored = {}
        for output_key, (expected_key, exact) in output_keys.items():
            filename = OUTPUT_FILENAMES[output_key].format(hemisphere=hemisphere)
            image, data = _load_3d(artifact / filename)
            failure = _grid_failure(seed_image, image, output_key)
            if failure:
                record["failures"].append(failure)
            stored[output_key] = data
            _compare_array(
                record,
                output_key,
                data,
                expected[expected_key],
                exact=exact,
            )

        raw_stack = np.stack(stored_raw)
        probability_stack = np.stack(stored_probabilities)
        finite = np.isfinite(raw_stack).all() and np.isfinite(probability_stack).all()
        bounded = (
            finite
            and float(np.min(raw_stack)) >= -1e-8
            and float(np.min(probability_stack)) >= -1e-8
            and float(np.max(probability_stack)) <= 1.0 + 1e-6
        )
        if not finite:
            record["failures"].append("raw/probability maps contain non-finite values")
        if not bounded:
            record["failures"].append("raw/probability maps violate value bounds")

        labels = np.asarray(stored["indexed"], dtype=np.int16)
        states = np.asarray(stored["assignment_state"], dtype=np.uint8)
        total = np.asarray(stored["total"], dtype=float)
        support_voxels = int(np.count_nonzero(seed))
        assigned_voxels = int(np.count_nonzero(states == 6))
        connected_voxels = int(np.count_nonzero(seed & (total > 0)))
        connected = seed & (total > 0)
        label_counts = {
            target_id: int(np.count_nonzero(labels == index))
            for index, target_id in enumerate(target_ids, start=1)
        }
        raw_sums = {
            target_id: float(np.sum(raw_stack[index], dtype=np.float64))
            for index, target_id in enumerate(target_ids)
        }
        tie_tolerance = float(provenance["tie_tolerance"])
        probability_summaries = {}
        for index, target_id in enumerate(target_ids):
            channel = probability_stack[index]
            higher_channels = np.count_nonzero(
                probability_stack > channel[np.newaxis, ...] + tie_tolerance,
                axis=0,
            )
            probability_summaries[target_id] = {
                "maximum": float(np.max(channel[connected]))
                if connected_voxels
                else 0.0,
                "mean_on_connected_voxels": (
                    float(np.mean(channel[connected])) if connected_voxels else 0.0
                ),
                "candidate_winner_voxels": int(
                    np.count_nonzero(connected & (higher_channels == 0))
                ),
                "top_two_voxels": int(
                    np.count_nonzero(connected & (higher_channels <= 1))
                ),
            }
        state_codes, state_counts = np.unique(states, return_counts=True)
        record["metrics"] = {
            "engine": engine,
            "hemisphere": hemisphere,
            "manifest_schema_version": manifest_schema,
            "connectivity_weighting": manifest_weighting,
            "raw_unit": manifest_raw_unit,
            "shape": list(seed.shape),
            "target_count": len(rows),
            "support_voxels": support_voxels,
            "connected_voxels": connected_voxels,
            "assigned_voxels": assigned_voxels,
            "assigned_fraction_of_support": (
                assigned_voxels / support_voxels if support_voxels else None
            ),
            "label_voxel_counts": label_counts,
            "raw_connectivity_sums": raw_sums,
            "probability_summaries": probability_summaries,
            "assignment_state_counts": {
                str(int(code)): int(count)
                for code, count in zip(state_codes, state_counts)
            },
        }
        missing_labels = [name for name, count in label_counts.items() if count == 0]
        if missing_labels:
            record["warnings"].append(
                "targets with no winning voxels: " + ", ".join(missing_labels)
            )
        zero_signal = [name for name, value in raw_sums.items() if value <= 0]
        if zero_signal:
            record["warnings"].append(
                "targets with zero total raw connectivity: " + ", ".join(zero_signal)
            )
    except Exception as error:  # report a complete machine-readable failure
        record["failures"].append(f"{type(error).__name__}: {error}")

    if record["failures"]:
        record["status"] = "fail"
    elif record["warnings"]:
        record["status"] = "pass_with_warnings"
    else:
        record["status"] = "pass"
    return record


def main():
    parser = argparse.ArgumentParser(
        description="Recompute and validate canonical target-parcellation artifacts."
    )
    parser.add_argument("artifact_dirs", nargs="+")
    parser.add_argument("--output-json")
    parser.add_argument(
        "--random-seed",
        type=int,
        help="Expected ProbtrackX seed; required for current weighted FSL artifacts.",
    )
    parser.add_argument(
        "--require-source-inputs",
        action="store_true",
        help="Fail if any manifest-declared source raw map is unavailable.",
    )
    args = parser.parse_args()

    artifacts = [
        validate_artifact(
            path,
            require_source_inputs=args.require_source_inputs,
            expected_random_seed=args.random_seed,
        )
        for path in args.artifact_dirs
    ]
    result = {
        "validator": "neurosnake-target-parcellation-numerical-v1",
        "status": (
            "fail"
            if any(item["status"] == "fail" for item in artifacts)
            else "pass_with_warnings"
            if any(item["warnings"] for item in artifacts)
            else "pass"
        ),
        "artifacts": artifacts,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        destination = Path(args.output_json)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered)
    print(rendered, end="")
    raise SystemExit(1 if result["status"] == "fail" else 0)


if __name__ == "__main__":
    main()
