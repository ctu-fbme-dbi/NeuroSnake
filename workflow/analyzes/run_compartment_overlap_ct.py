#!/usr/bin/env python3
"""
run_compartment_overlap_ct.py — Layer B compartment-level parcellation overlap
for composite-target (ct) competitive WTA, comparing BOTH engines.

run_parcellation_overlap.py argmaxes over per-sub-target connectivity maps, but
MRtrix ct/competitive tracks to each sub-target individually (10 maps) while
FSL ct/competitive tracks only to the merged compartment target (2 maps) — so
the two engines never produce comparable per-sub-target label names and
cross-engine comparison silently drops to zero rows there.

Both engines DO already compute a directly comparable 2-label (matrix vs
striosome) winner map as part of the pipeline itself:
    <hemi>_compartments_indexed_voxels.{mif,nii.gz}
in each method's "*_results" directory. The adjacent
``compartment_voxels_manifest.tsv`` is authoritative for each operand's local
index-to-compartment mapping. This script pools those precomputed label maps across every engine
and registration backend and compares every pair (intra- and cross-engine),
giving a true tckgen-vs-fsl agreement number.

Usage:
    python run_compartment_overlap_ct.py --config CONFIG.yaml
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
import overlap_metrics as om  # noqa: E402

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.labels import canonicalize_label_pair  # noqa: E402
from neurosnake.compartment_manifest import (  # noqa: E402
    verify_mrtrix_ct_compartment_manifest,
)
from neurosnake.fsl_provenance import (  # noqa: E402
    FSL_COMPARTMENT_BUNDLE_SCHEMA,
    build_fsl_identity,
    sha256_file as fsl_sha256_file,
    verify_fsl_compartment_bundle,
)
from neurosnake.spatial import GridSpec, compare_grids, resample_to_grid  # noqa: E402
from neurosnake.weighting import raw_unit_id  # noqa: E402

SCHEMA = [
    "subject",
    "hemisphere",
    "label",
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
    "manifest_schema_version_a",
    "manifest_schema_version_b",
    "connectivity_weighting_a",
    "connectivity_weighting_b",
    "raw_unit_a",
    "raw_unit_b",
    "p3_seal_path_a",
    "p3_seal_path_b",
    "p3_seal_sha256_a",
    "p3_seal_sha256_b",
    "fsl_bundle_schema_version_a",
    "fsl_bundle_schema_version_b",
    "fsl_bundle_path_a",
    "fsl_bundle_path_b",
    "fsl_bundle_sha256_a",
    "fsl_bundle_sha256_b",
    "fsl_source_map_ledger_sha256_a",
    "fsl_source_map_ledger_sha256_b",
    "fsl_random_seed_a",
    "fsl_random_seed_b",
    "source_raw_sha256_a",
    "source_raw_sha256_b",
    "source_result_sha256_a",
    "source_result_sha256_b",
]


def _read_manifest(
    manifest_path: Path,
    engine: str,
    expected_weighting=None,
    expected_artifact_identity=None,
    expected_indexed_path=None,
    expected_random_seed=None,
):
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing authoritative compartment manifest: {manifest_path}"
        )
    verified = None
    if engine == "mrtrix":
        verified = verify_mrtrix_ct_compartment_manifest(
            manifest_path,
            expected_weighting=expected_weighting,
            expected_artifact_identity=expected_artifact_identity,
            allow_legacy=expected_weighting is None,
        )
    with manifest_path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"index", "compartment"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"Compartment manifest lacks fields {sorted(missing)}: {manifest_path}"
            )
        rows = list(reader)
    name_map = {int(row["index"]): str(row["compartment"]).strip() for row in rows}
    if not name_map or any(code <= 0 or not name for code, name in name_map.items()):
        raise ValueError(f"Invalid compartment manifest: {manifest_path}")
    if len(name_map) != len(rows) or len(set(name_map.values())) != len(name_map):
        raise ValueError(f"Duplicate compartment index or name: {manifest_path}")
    if verified is not None:
        identity = {
            "manifest_schema_version": verified.schema_version or "",
            "connectivity_weighting": verified.connectivity_weighting or "",
            "raw_unit": verified.raw_unit or "",
            "p3_seal_path": verified.p3_seal_path or "",
            "p3_seal_sha256": verified.p3_seal_sha256 or "",
            "fsl_bundle_schema_version": "",
            "fsl_bundle_path": "",
            "fsl_bundle_sha256": "",
            "fsl_source_map_ledger_sha256": "",
            "fsl_random_seed": "",
            "source_raw_sha256": json.dumps(
                verified.raw_sha256_by_compartment,
                sort_keys=True,
                separators=(",", ":"),
            )
            if verified.is_current
            else "",
            "source_result_sha256": json.dumps(
                verified.result_sha256_by_role,
                sort_keys=True,
                separators=(",", ":"),
            )
            if verified.is_current
            else "",
        }
    else:
        def one(field):
            values = {str(row.get(field, "")).strip() for row in rows}
            if len(values) != 1:
                raise ValueError(f"Compartment manifest mixes {field}: {manifest_path}")
            return next(iter(values))

        identity = {
            "manifest_schema_version": one("manifest_schema_version"),
            "connectivity_weighting": one("connectivity_weighting"),
            "raw_unit": one("raw_unit"),
            "p3_seal_path": "",
            "p3_seal_sha256": "",
            "fsl_bundle_schema_version": "",
            "fsl_bundle_path": "",
            "fsl_bundle_sha256": "",
            "fsl_source_map_ledger_sha256": "",
            "fsl_random_seed": "",
            "source_raw_sha256": "",
            "source_result_sha256": "",
        }
        if identity["manifest_schema_version"]:
            raise ValueError(
                f"FSL compartment manifest cannot claim MRtrix v3: {manifest_path}"
            )
        if expected_weighting is not None and identity["connectivity_weighting"] != (
            expected_weighting
        ):
            raise ValueError(
                f"FSL manifest weighting differs from expected: {manifest_path}"
            )
        if expected_weighting is not None and identity["raw_unit"] != raw_unit_id(
            "fsl", expected_weighting
        ):
            raise ValueError(f"FSL manifest raw unit differs from expected: {manifest_path}")
        if expected_weighting is not None:
            if (
                expected_artifact_identity is None
                or expected_indexed_path is None
                or expected_random_seed is None
            ):
                raise ValueError(
                    "Weighted FSL overlap requires exact artifact, indexed-map, "
                    "and random-seed identity"
                )
            hierarchy = re.fullmatch(
                r"tractography_ct_(?P<hemisphere>left|right)_"
                r"(?P<algorithm>[A-Za-z0-9._-]+?)_"
                r"(?P<mode>competitive|independent)_weight-"
                r"(?P<weighting>unit|path_length)_results",
                manifest_path.parent.name,
            )
            if (
                hierarchy is None
                or hierarchy.group("hemisphere")
                != expected_artifact_identity["hemisphere"]
                or hierarchy.group("algorithm")
                != expected_artifact_identity["registration_backend"]
                or hierarchy.group("weighting") != expected_weighting
                or manifest_path.parent.parent.name != "fsl_tract"
            ):
                raise ValueError("Weighted FSL overlap artifact hierarchy differs")
            compartments = [str(row["compartment"]).strip() for row in rows]
            result_dir = manifest_path.parent
            bundle_path = result_dir / "fsl_compartment_bundle.json"
            fsl_identity = verify_fsl_compartment_bundle(
                bundle_path,
                expected_identity=build_fsl_identity(
                    subject=expected_artifact_identity["subject"],
                    hemisphere=expected_artifact_identity["hemisphere"],
                    registration_backend=expected_artifact_identity[
                        "registration_backend"
                    ],
                    tractography_type="ct",
                    mode=hierarchy.group("mode"),
                    mode_suffix=(
                        f"_{hierarchy.group('mode')}_weight-{expected_weighting}"
                    ),
                    connectivity_weighting=expected_weighting,
                    raw_unit=identity["raw_unit"],
                ),
                expected_compartments=compartments,
                expected_random_seed=expected_random_seed,
                artifact_root=result_dir.parents[1],
                expected_raw_derivation_receipt_paths=[
                    result_dir
                    / (
                        f"{hierarchy.group('hemisphere')}_{compartment}_"
                        "raw_derivation.json"
                    )
                    for compartment in compartments
                ],
                expected_raw_paths=[result_dir / row["raw_path"] for row in rows],
                expected_ratio_paths=[
                    result_dir / row["ratio_path"] for row in rows
                ],
                expected_voxel_paths=[
                    result_dir / row["voxels_path"] for row in rows
                ],
                expected_indexed_voxels_path=expected_indexed_path,
                expected_manifest_path=manifest_path,
                rehash_sources=False,
            )
            raw_hashes = {
                compartment: fsl_sha256_file(path)
                for compartment, path in zip(
                    fsl_identity.configured_compartments,
                    fsl_identity.raw_paths,
                    strict=True,
                )
            }
            result_hashes = {
                **{
                    f"raw:{compartment}": fsl_sha256_file(path)
                    for compartment, path in zip(
                        fsl_identity.configured_compartments,
                        fsl_identity.raw_paths,
                        strict=True,
                    )
                },
                **{
                    f"ratio:{compartment}": fsl_sha256_file(path)
                    for compartment, path in zip(
                        fsl_identity.configured_compartments,
                        fsl_identity.ratio_paths,
                        strict=True,
                    )
                },
                **{
                    f"voxels:{compartment}": fsl_sha256_file(path)
                    for compartment, path in zip(
                        fsl_identity.configured_compartments,
                        fsl_identity.voxel_paths,
                        strict=True,
                    )
                },
                "indexed_voxels": fsl_sha256_file(
                    fsl_identity.indexed_voxels_path
                ),
                "manifest": fsl_sha256_file(fsl_identity.manifest_path),
                **{
                    f"raw_derivation_receipt:{compartment}": fsl_sha256_file(path)
                    for compartment, path in zip(
                        fsl_identity.configured_compartments,
                        fsl_identity.raw_derivation_receipt_paths,
                        strict=True,
                    )
                },
            }
            identity.update(
                {
                    "fsl_bundle_schema_version": FSL_COMPARTMENT_BUNDLE_SCHEMA,
                    "fsl_bundle_path": bundle_path.name,
                    "fsl_bundle_sha256": fsl_sha256_file(bundle_path),
                    "fsl_source_map_ledger_sha256": (
                        fsl_identity.source_map_ledger_sha256
                    ),
                    "fsl_random_seed": fsl_identity.random_seed,
                    "source_raw_sha256": json.dumps(
                        raw_hashes, sort_keys=True, separators=(",", ":")
                    ),
                    "source_result_sha256": json.dumps(
                        result_hashes, sort_keys=True, separators=(",", ":")
                    ),
                }
            )
    return name_map, identity


def _discover(
    engine_dir: Path,
    hemi: str,
    glob_pat: str,
    method_re: str,
    engine: str,
    subject: str,
    configured_weighting=None,
    expected_random_seed=None,
):
    out = []
    for p in sorted(engine_dir.glob(glob_pat)):
        m = re.search(method_re, p.parent.name)
        if not m:
            continue
        suffix_match = re.search(
            r"_weight-(unit|path_length)_results$", p.parent.name
        )
        path_weighting = suffix_match.group(1) if suffix_match else None
        if configured_weighting is not None and path_weighting != configured_weighting:
            raise ValueError(
                f"Discovered method weighting differs from config: {p.parent}"
            )
        name_map, identity = _read_manifest(
            p.parent / "compartment_voxels_manifest.tsv",
            engine,
            path_weighting,
            {
                "subject": str(subject),
                "hemisphere": str(hemi),
                "registration_backend": str(m.group(1)),
            },
            p,
            expected_random_seed,
        )
        if engine == "mrtrix" and bool(identity["manifest_schema_version"]) != bool(
            path_weighting
        ):
            raise ValueError(
                "MRtrix compartment manifest schema does not match its weighted "
                f"output suffix: {p.parent}"
            )
        out.append(
            {
                "method_id": m.group(0),
                "alg": m.group(1),
                "path": str(p),
                "name_map": name_map,
                "identity": identity,
            }
        )
    return out


def _build_pool(subjects_base, subj, hemi, engines, expected_random_seed=None):
    pool = []
    for eng in engines:
        engine_dir = Path(subjects_base) / subj / eng["engine_subdir"]
        found = _discover(
            engine_dir,
            hemi,
            eng["glob"].format(hemi=hemi),
            eng["method_regex"].format(hemi=hemi),
            eng["engine"],
            subj,
            eng.get("connectivity_weighting"),
            expected_random_seed,
        )
        for f in found:
            lab, img = om.load_image_data(f["path"])
            pool.append(
                {
                    "engine": eng["engine"],
                    "method_id": f["method_id"],
                    "label": lab,
                    "img": img,
                    "name_map": f["name_map"],
                    "identity": f["identity"],
                }
            )
    return pool


def _require_matching_connectivity_identity(a, b) -> None:
    weighting_a = a["identity"]["connectivity_weighting"]
    weighting_b = b["identity"]["connectivity_weighting"]
    if weighting_a != weighting_b:
        raise ValueError(
            "Cannot compare compartment maps with different current/legacy "
            f"weighting identities: {weighting_a!r} vs {weighting_b!r}"
        )


def run(
    subjects_base,
    subject_ids,
    engines,
    hemispheres,
    out_csv,
    *,
    auto_resample=False,
    resample_reference=None,
    resample_reason=None,
    expected_random_seed=None,
):
    rows = []
    for subj in subject_ids:
        for hemi in hemispheres:
            pool = _build_pool(
                subjects_base,
                subj,
                hemi,
                engines,
                expected_random_seed,
            )
            for a, b in itertools.combinations(pool, 2):
                _require_matching_connectivity_identity(a, b)
                la, lb = a["label"], b["label"]
                grid_a = GridSpec.from_image(a["img"])
                grid_b = GridSpec.from_image(b["img"])
                resample_record = None
                if not compare_grids(grid_a, grid_b).equivalent:
                    if not auto_resample:
                        raise ValueError(
                            "Compartment grids differ and auto_resample is disabled."
                        )
                    if resample_reference != "a" or not str(
                        resample_reason or ""
                    ).strip():
                        raise ValueError(
                            "Compartment grid mismatch requires "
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
                    resample_record = {
                        "reference_operand": "a",
                        "interpolation": resampled.record.interpolation,
                        "reason": str(resample_reason).strip(),
                    }
                canonical = canonicalize_label_pair(
                    la,
                    a["name_map"],
                    lb,
                    b["name_map"],
                    label_set_policy="exact",
                )
                canonical_names = {
                    entry.local_code: entry.canonical_id
                    for entry in canonical.manifest.entries
                }
                for r in om.compute_label_overlap(
                    canonical.labels_a,
                    canonical.labels_b,
                    canonical_names,
                    grid=grid_a,
                ):
                    rows.append(
                        {
                            "subject": subj,
                            "hemisphere": hemi,
                            "label": r["label"],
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
                            "manifest_schema_version_a": a["identity"][
                                "manifest_schema_version"
                            ],
                            "manifest_schema_version_b": b["identity"][
                                "manifest_schema_version"
                            ],
                            "connectivity_weighting_a": a["identity"][
                                "connectivity_weighting"
                            ],
                            "connectivity_weighting_b": b["identity"][
                                "connectivity_weighting"
                            ],
                            "raw_unit_a": a["identity"]["raw_unit"],
                            "raw_unit_b": b["identity"]["raw_unit"],
                            "p3_seal_path_a": a["identity"]["p3_seal_path"],
                            "p3_seal_path_b": b["identity"]["p3_seal_path"],
                            "p3_seal_sha256_a": a["identity"]["p3_seal_sha256"],
                            "p3_seal_sha256_b": b["identity"]["p3_seal_sha256"],
                            "fsl_bundle_schema_version_a": a["identity"][
                                "fsl_bundle_schema_version"
                            ],
                            "fsl_bundle_schema_version_b": b["identity"][
                                "fsl_bundle_schema_version"
                            ],
                            "fsl_bundle_path_a": a["identity"]["fsl_bundle_path"],
                            "fsl_bundle_path_b": b["identity"]["fsl_bundle_path"],
                            "fsl_bundle_sha256_a": a["identity"][
                                "fsl_bundle_sha256"
                            ],
                            "fsl_bundle_sha256_b": b["identity"][
                                "fsl_bundle_sha256"
                            ],
                            "fsl_source_map_ledger_sha256_a": a["identity"][
                                "fsl_source_map_ledger_sha256"
                            ],
                            "fsl_source_map_ledger_sha256_b": b["identity"][
                                "fsl_source_map_ledger_sha256"
                            ],
                            "fsl_random_seed_a": a["identity"]["fsl_random_seed"],
                            "fsl_random_seed_b": b["identity"]["fsl_random_seed"],
                            "source_raw_sha256_a": a["identity"][
                                "source_raw_sha256"
                            ],
                            "source_raw_sha256_b": b["identity"][
                                "source_raw_sha256"
                            ],
                            "source_result_sha256_a": a["identity"][
                                "source_result_sha256"
                            ],
                            "source_result_sha256_b": b["identity"][
                                "source_result_sha256"
                            ],
                        }
                    )
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    subs = cfg["subjects"]
    rows = run(
        subs["base_dir"],
        subs["list"],
        cfg["engines"],
        cfg["hemispheres"],
        cfg["out_csv"],
        auto_resample=bool(cfg.get("auto_resample", False)),
        resample_reference=cfg.get("resample_reference"),
        resample_reason=cfg.get("resample_reason"),
        expected_random_seed=cfg.get("random_seed"),
    )
    print(f"wrote {len(rows)} rows to {cfg['out_csv']}")


if __name__ == "__main__":
    main()
