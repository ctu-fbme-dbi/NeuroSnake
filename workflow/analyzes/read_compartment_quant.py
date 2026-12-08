#!/usr/bin/env python3
"""Aggregate compartment_quant (Waugh 2022 quantitative stage) outputs.

Globs the per-method TSVs written by the compartment_quant rules and combines
them into one tidy CSV for cross-method comparison:

  - compartment_ratio_qc.tsv        (ratio_qc)        -> section "ratio_qc"
  - compartment_voxels_manifest_tail.tsv (classify)   -> section "classification"
  - <hemi>_<comp>_..._equalvol_info.tsv (equal_volume)-> section "equal_volume"
  - compartment_microstructure.tsv  (microstructure)  -> section "microstructure"
  - <engine>_..._connectivity.tsv   (reverse_tract)   -> section "reverse_tract"

Usage:
  python read_compartment_quant.py --base-dir <output/SUBJECT> --out summary.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.compartment_manifest import (  # noqa: E402
    CURRENT_CT_MANIFEST_SCHEMA,
    verify_mrtrix_ct_compartment_manifest,
)
from neurosnake.fsl_provenance import (  # noqa: E402
    FSL_COMPARTMENT_BUNDLE_SCHEMA,
    build_fsl_identity,
    sha256_file as fsl_sha256_file,
    verify_fsl_compartment_bundle,
)
from neurosnake.weighting import raw_unit_id  # noqa: E402


def _source_manifest_for(path: Path) -> Path:
    if path.parent.name.endswith("_equalvol"):
        stem = path.parent.name[: -len("_equalvol")]
        return path.parent.parent / f"{stem}_results" / "compartment_voxels_manifest.tsv"
    return path.parent / "compartment_voxels_manifest.tsv"


def _artifact_identity_for(path: Path) -> dict[str, str]:
    try:
        tract_index = path.parts.index("mrtrix_tract_ct")
        subject = path.parts[tract_index - 1]
        artifact_dir = path.parts[tract_index + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError(
            f"Current MRtrix CQ path lacks subject/artifact identity: {path}"
        ) from exc
    match = re.fullmatch(
        r"(?P<hemisphere>left|right)_(?P<algorithm>[A-Za-z0-9._-]+?)_"
        r"competitive_weight-(?:unit|path_length)_(?:results|equalvol)",
        artifact_dir,
    )
    if match is None:
        raise ValueError(f"Current MRtrix CQ artifact identity is invalid: {path}")
    return {
        "subject": subject,
        "hemisphere": match.group("hemisphere"),
        "registration_backend": match.group("algorithm"),
    }


def _one_nonempty(frame: pd.DataFrame, field: str, path: Path) -> str:
    if field not in frame:
        return ""
    values = {str(value).strip() for value in frame[field].fillna("")}
    if len(values) > 1:
        raise ValueError(f"Compartment-quant sidecar mixes {field}: {path}")
    return next(iter(values), "")


def _verify_p3_sidecar(path: Path, frame: pd.DataFrame) -> None:
    """Reverify the source P3 seal and result maps behind a current MRtrix CQ row."""
    is_mrtrix_ct = "mrtrix_tract_ct" in path.parts
    if "engine" in frame:
        engines = {str(value).strip() for value in frame["engine"].fillna("")}
        is_mrtrix_ct = is_mrtrix_ct or engines == {"mrtrix"}
    if not is_mrtrix_ct:
        return

    weighting = _one_nonempty(frame, "connectivity_weighting", path)
    schema = _one_nonempty(frame, "source_manifest_schema_version", path)
    seal_path = _one_nonempty(frame, "p3_seal_path", path)
    seal_sha256 = _one_nonempty(frame, "p3_seal_sha256", path)
    raw_hash_claim = any(
        str(value).strip()
        for value in frame.get("source_raw_sha256", pd.Series(dtype=str)).fillna("")
    )
    result_hash_claim = _one_nonempty(frame, "source_result_sha256", path)
    current_claim = weighting in {"unit", "path_length"} or any(
        (schema, seal_path, seal_sha256, raw_hash_claim, result_hash_claim)
    )
    if not current_claim:
        return
    if schema != CURRENT_CT_MANIFEST_SCHEMA or not all(
        (weighting, seal_path, seal_sha256, raw_hash_claim, result_hash_claim)
    ):
        raise ValueError(
            f"Current weighted MRtrix CQ sidecar has incomplete P3 identity: {path}"
        )

    identity = verify_mrtrix_ct_compartment_manifest(
        _source_manifest_for(path),
        expected_weighting=weighting,
        expected_artifact_identity=_artifact_identity_for(path),
        allow_legacy=False,
    )
    if seal_path != identity.p3_seal_path or seal_sha256 != identity.p3_seal_sha256:
        raise ValueError(f"CQ sidecar P3 seal differs from its source manifest: {path}")
    try:
        observed_results = json.loads(result_hash_claim)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid CQ result-map hash ledger: {path}") from exc
    if observed_results != identity.result_sha256_by_role:
        raise ValueError(f"CQ result-map hash ledger differs from source: {path}")

    for _, row in frame.iterrows():
        claim = str(row.get("source_raw_sha256", "")).strip()
        if not claim:
            raise ValueError(f"CQ sidecar lacks source_raw_sha256: {path}")
        if claim.startswith("{"):
            try:
                observed = json.loads(claim)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid CQ raw-map hash ledger: {path}") from exc
            if observed != identity.raw_sha256_by_compartment:
                raise ValueError(f"CQ raw-map hash ledger differs from source: {path}")
            continue
        compartment = str(row.get("compartment", "")).strip()
        if not compartment or identity.raw_sha256_by_compartment.get(compartment) != claim:
            raise ValueError(f"CQ raw-map hash differs from source for {compartment!r}: {path}")


def _fsl_result_dir_for_sidecar(path: Path) -> Path:
    if "fsl_tract" in path.parts:
        tract_index = path.parts.index("fsl_tract")
        subject_root = Path(*path.parts[:tract_index])
        artifact_dir = path.parts[tract_index + 1]
        if artifact_dir.endswith("_results"):
            return subject_root / "fsl_tract" / artifact_dir
        if artifact_dir.endswith("_equalvol"):
            return (
                subject_root
                / "fsl_tract"
                / f"{artifact_dir[:-len('_equalvol')]}_results"
            )
    if path.parent.name == "reverse_quant":
        match = re.fullmatch(
            r"fsl_(?P<hemisphere>left|right)_"
            r"(?P<algorithm>[A-Za-z0-9._-]+?)_"
            r"(?P<mode>competitive|independent)_weight-"
            r"(?P<weighting>unit|path_length)_connectivity\.tsv",
            path.name,
        )
        if match is not None:
            return (
                path.parent.parent
                / "fsl_tract"
                / (
                    f"tractography_ct_{match.group('hemisphere')}_"
                    f"{match.group('algorithm')}_{match.group('mode')}_"
                    f"weight-{match.group('weighting')}_results"
                )
            )
    raise ValueError(f"Current FSL CQ path lacks source-result identity: {path}")


def _verify_fsl_sidecar(
    path: Path,
    frame: pd.DataFrame,
    *,
    expected_random_seed: int | None,
) -> None:
    is_fsl_ct = "fsl_tract" in path.parts
    if "engine" in frame:
        engines = {str(value).strip() for value in frame["engine"].fillna("")}
        is_fsl_ct = is_fsl_ct or engines == {"fsl"}
    bundle_claim = _one_nonempty(frame, "fsl_bundle_schema_version", path)
    if not is_fsl_ct and not bundle_claim:
        return
    weighting = _one_nonempty(frame, "connectivity_weighting", path)
    current_claim = weighting in {"unit", "path_length"} or bool(bundle_claim)
    if not current_claim:
        return
    if expected_random_seed is None:
        raise ValueError(f"Weighted FSL CQ requires expected random seed: {path}")
    bundle_path_claim = _one_nonempty(frame, "fsl_bundle_path", path)
    bundle_sha256_claim = _one_nonempty(frame, "fsl_bundle_sha256", path)
    source_map_ledger_claim = _one_nonempty(
        frame, "fsl_source_map_ledger_sha256", path
    )
    random_seed_claim = _one_nonempty(frame, "fsl_random_seed", path)
    result_hash_claim = _one_nonempty(frame, "source_result_sha256", path)
    if bundle_claim != FSL_COMPARTMENT_BUNDLE_SCHEMA or not all(
        (
            bundle_path_claim,
            bundle_sha256_claim,
            source_map_ledger_claim,
            random_seed_claim,
            result_hash_claim,
        )
    ):
        raise ValueError(f"Current FSL CQ sidecar has incomplete bundle identity: {path}")
    try:
        claimed_seed = int(random_seed_claim)
    except ValueError as exc:
        raise ValueError(f"Invalid FSL CQ random-seed identity: {path}") from exc
    if claimed_seed != expected_random_seed:
        raise ValueError(f"FSL CQ random seed differs from expected config: {path}")

    result_dir = _fsl_result_dir_for_sidecar(path)
    hierarchy = re.fullmatch(
        r"tractography_ct_(?P<hemisphere>left|right)_"
        r"(?P<algorithm>[A-Za-z0-9._-]+?)_"
        r"(?P<mode>competitive|independent)_weight-"
        r"(?P<weighting>unit|path_length)_results",
        result_dir.name,
    )
    if hierarchy is None or hierarchy.group("weighting") != weighting:
        raise ValueError(f"FSL CQ result hierarchy differs from sidecar: {path}")
    manifest_path = result_dir / "compartment_voxels_manifest.tsv"
    manifest = pd.read_csv(manifest_path, sep="\t", dtype=str).fillna("")
    compartments = [str(value).strip() for value in manifest["compartment"]]
    subject_root = result_dir.parents[1]
    bundle_path = result_dir / bundle_path_claim
    verified = verify_fsl_compartment_bundle(
        bundle_path,
        expected_identity=build_fsl_identity(
            subject=subject_root.name,
            hemisphere=hierarchy.group("hemisphere"),
            registration_backend=hierarchy.group("algorithm"),
            tractography_type="ct",
            mode=hierarchy.group("mode"),
            mode_suffix=(
                f"_{hierarchy.group('mode')}_weight-{hierarchy.group('weighting')}"
            ),
            connectivity_weighting=weighting,
            raw_unit=raw_unit_id("fsl", weighting),
        ),
        expected_compartments=compartments,
        expected_random_seed=expected_random_seed,
        artifact_root=subject_root,
        expected_raw_derivation_receipt_paths=[
            result_dir
            / (
                f"{hierarchy.group('hemisphere')}_{compartment}_"
                "raw_derivation.json"
            )
            for compartment in compartments
        ],
        expected_raw_paths=[result_dir / value for value in manifest["raw_path"]],
        expected_ratio_paths=[result_dir / value for value in manifest["ratio_path"]],
        expected_voxel_paths=[
            result_dir / value for value in manifest["voxels_path"]
        ],
        expected_indexed_voxels_path=(
            result_dir
            / f"{hierarchy.group('hemisphere')}_compartments_indexed_voxels.nii.gz"
        ),
        expected_manifest_path=manifest_path,
        rehash_sources=False,
    )
    if (
        fsl_sha256_file(bundle_path) != bundle_sha256_claim
        or verified.source_map_ledger_sha256 != source_map_ledger_claim
        or verified.random_seed != expected_random_seed
    ):
        raise ValueError(f"FSL CQ bundle digest identity differs: {path}")
    expected_raw_hashes = {
        compartment: fsl_sha256_file(raw_path)
        for compartment, raw_path in zip(
            verified.configured_compartments, verified.raw_paths, strict=True
        )
    }
    expected_result_hashes = {
        **{
            f"raw:{compartment}": fsl_sha256_file(value)
            for compartment, value in zip(
                verified.configured_compartments, verified.raw_paths, strict=True
            )
        },
        **{
            f"ratio:{compartment}": fsl_sha256_file(value)
            for compartment, value in zip(
                verified.configured_compartments, verified.ratio_paths, strict=True
            )
        },
        **{
            f"voxels:{compartment}": fsl_sha256_file(value)
            for compartment, value in zip(
                verified.configured_compartments, verified.voxel_paths, strict=True
            )
        },
        "indexed_voxels": fsl_sha256_file(verified.indexed_voxels_path),
        "manifest": fsl_sha256_file(verified.manifest_path),
        **{
            f"raw_derivation_receipt:{compartment}": fsl_sha256_file(value)
            for compartment, value in zip(
                verified.configured_compartments,
                verified.raw_derivation_receipt_paths,
                strict=True,
            )
        },
    }
    try:
        observed_results = json.loads(result_hash_claim)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid FSL CQ result hash ledger: {path}") from exc
    if observed_results != expected_result_hashes:
        raise ValueError(f"FSL CQ result hash ledger differs from bundle: {path}")
    for _, row in frame.iterrows():
        raw_claim = str(row.get("source_raw_sha256", "")).strip()
        if raw_claim.startswith("{"):
            try:
                observed_raw = json.loads(raw_claim)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid FSL CQ raw hash ledger: {path}") from exc
            if observed_raw != expected_raw_hashes:
                raise ValueError(f"FSL CQ raw hash ledger differs from bundle: {path}")
            continue
        compartment = str(row.get("compartment", "")).strip()
        if expected_raw_hashes.get(compartment) != raw_claim:
            raise ValueError(
                f"FSL CQ raw hash differs for {compartment!r}: {path}"
            )


def _read_many(paths, section, *, expected_random_seed=None):
    frames = []
    for p in paths:
        try:
            df = pd.read_csv(p, sep="\t")
        except pd.errors.EmptyDataError:
            continue
        if df.empty:
            continue
        _verify_p3_sidecar(Path(p), df)
        _verify_fsl_sidecar(
            Path(p), df, expected_random_seed=expected_random_seed
        )
        df["section"] = section
        df["source_file"] = os.path.relpath(p)
        frames.append(df)
    return frames


def collect(base_dir, *, expected_random_seed=None):
    b = base_dir.rstrip("/")
    groups = {
        "ratio_qc": glob.glob(f"{b}/**/compartment_ratio_qc.tsv", recursive=True),
        "classification": glob.glob(
            f"{b}/**/compartment_voxels_manifest_tail.tsv", recursive=True),
        "equal_volume": glob.glob(f"{b}/**/*_equalvol_info.tsv", recursive=True),
        "microstructure": glob.glob(
            f"{b}/**/compartment_microstructure.tsv", recursive=True),
        "reverse_tract": glob.glob(
            f"{b}/**/*_connectivity.tsv", recursive=True),
    }
    frames = []
    for section, paths in groups.items():
        frames.extend(
            _read_many(
                sorted(paths),
                section,
                expected_random_seed=expected_random_seed,
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", required=True,
                    help="Directory to scan recursively (e.g. output/<subject>).")
    ap.add_argument("--out", required=True, help="Output CSV path.")
    ap.add_argument(
        "--random-seed",
        type=int,
        help="Expected ProbtrackX seed; required when weighted FSL rows exist.",
    )
    args = ap.parse_args()

    df = collect(args.base_dir, expected_random_seed=args.random_seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    if df.empty:
        print(f"[compartment_quant] no TSVs found under {args.base_dir}")
    else:
        counts = df.groupby("section").size().to_dict()
        print(f"[compartment_quant] wrote {len(df)} rows to {args.out}: {counts}")


if __name__ == "__main__":
    main()
