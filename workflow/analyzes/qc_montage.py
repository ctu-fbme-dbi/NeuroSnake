#!/usr/bin/env python3
"""
Build a headless QC parcellation montage from per-target connectivity maps.

The script uses the same argmax parcellation builder as the overlap driver,
saves the derived label map as NIfTI, renders an ortho PNG over an anatomical
underlay, and appends simple automated per-label QC flags.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from nilearn import plotting  # noqa: E402

import overlap_metrics as om  # noqa: E402
import parcellation_io as pio  # noqa: E402

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.spatial import GridSpec, compare_grids  # noqa: E402
from neurosnake.compartment_manifest import (  # noqa: E402
    verify_mrtrix_ct_compartment_manifest,
)
from neurosnake.fsl_provenance import (  # noqa: E402
    FSL_COMPARTMENT_BUNDLE_SCHEMA,
    build_fsl_identity,
    sha256_file as fsl_sha256_file,
    verify_fsl_compartment_bundle,
)
from neurosnake.weighting import raw_unit_id  # noqa: E402


QC_FIELDS = [
    "subject",
    "method_id",
    "engine",
    "label_index",
    "label",
    "voxel_count",
    "empty_label",
    "tiny_label",
    "grid_mismatch",
    "parcellation",
    "underlay",
    "target_dir",
    "source_manifest_schema_version",
    "connectivity_weighting",
    "raw_unit",
    "p3_seal_path",
    "p3_seal_sha256",
    "fsl_bundle_schema_version",
    "fsl_bundle_path",
    "fsl_bundle_sha256",
    "fsl_source_map_ledger_sha256",
    "fsl_random_seed",
    "source_raw_sha256",
    "source_result_sha256",
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--target-dir",
        help="Directory containing per-target ST maps for one method. "
        "Mutually exclusive with --label-map.",
    )
    p.add_argument(
        "--engine",
        choices=("mrtrix", "fsl"),
        help="Tractography engine naming convention used in --target-dir. "
        "Required with --target-dir.",
    )
    p.add_argument(
        "--label-map",
        help="Precomputed integer label image (e.g. a "
        "*_compartments_indexed_voxels.{mif,nii.gz} file) to render "
        "directly instead of argmax-ing per-target maps. Mutually "
        "exclusive with --target-dir. Requires --manifest.",
    )
    p.add_argument(
        "--manifest",
        help="compartment_voxels_manifest.tsv giving the index->compartment "
        "name mapping for --label-map.",
    )
    p.add_argument(
        "--underlay",
        help="Anatomical underlay. Defaults to the subject's masks/mean_b0.nii.gz.",
    )
    p.add_argument(
        "--out-dir",
        default="results/qc",
        help="Directory for parcellation NIfTI, ortho PNG, and qc_flags.csv.",
    )
    p.add_argument(
        "--subject-id",
        help="Subject identifier for output filenames. Inferred when omitted.",
    )
    p.add_argument(
        "--method-id",
        help="Method identifier for output filenames. Inferred when omitted.",
    )
    p.add_argument(
        "--random-seed",
        type=int,
        help="Expected ProbtrackX random seed; required for weighted FSL artifacts.",
    )
    return p.parse_args()


def _find_subject_root(path: Path) -> Path | None:
    for parent in [path, *path.parents]:
        if (parent / "masks" / "mean_b0.nii.gz").is_file():
            return parent
    return None


def _default_underlay(target_dir: Path) -> Path:
    subject_root = _find_subject_root(target_dir)
    if subject_root is None:
        raise FileNotFoundError(
            "Could not infer default underlay: no parent contains masks/mean_b0.nii.gz"
        )
    return subject_root / "masks" / "mean_b0.nii.gz"


def _infer_subject_id(target_dir: Path) -> str:
    subject_root = _find_subject_root(target_dir)
    return subject_root.name if subject_root is not None else "subject"


def _infer_method_id(target_dir: Path) -> str:
    name = target_dir.name
    name = re.sub(r"_results$", "", name)
    name = re.sub(r"^tractography_(?:ct|st)_", "", name)
    name = re.sub(r"^(left|right)_thalamus_", r"\1_", name)
    return name


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def _grid_mismatch(parc_img: nib.Nifti1Image, underlay_img: nib.Nifti1Image) -> bool:
    return not compare_grids(
        GridSpec.from_image(parc_img), GridSpec.from_image(underlay_img)
    ).equivalent


def _write_flags(
    flags_path: Path,
    subject_id: str,
    method_id: str,
    engine: str,
    label_array: np.ndarray,
    name_map: dict[int, str],
    grid_mismatch: bool,
    parc_path: Path,
    underlay: Path,
    target_dir: Path,
    source_identity: dict[str, str] | None = None,
) -> None:
    flags_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not flags_path.exists() or flags_path.stat().st_size == 0

    with flags_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=QC_FIELDS)
        if write_header:
            writer.writeheader()
        for label_index, label_name in sorted(name_map.items()):
            identity = source_identity or {}
            voxel_count = int((label_array == label_index).sum())
            writer.writerow(
                {
                    "subject": subject_id,
                    "method_id": method_id,
                    "engine": engine,
                    "label_index": label_index,
                    "label": label_name,
                    "voxel_count": voxel_count,
                    "empty_label": voxel_count == 0,
                    "tiny_label": voxel_count < 20,
                    "grid_mismatch": grid_mismatch,
                    "parcellation": str(parc_path),
                    "underlay": str(underlay),
                    "target_dir": str(target_dir),
                    "source_manifest_schema_version": identity.get(
                        "source_manifest_schema_version", ""
                    ),
                    "connectivity_weighting": identity.get(
                        "connectivity_weighting", ""
                    ),
                    "raw_unit": identity.get("raw_unit", ""),
                    "p3_seal_path": identity.get("p3_seal_path", ""),
                    "p3_seal_sha256": identity.get("p3_seal_sha256", ""),
                    "fsl_bundle_schema_version": identity.get(
                        "fsl_bundle_schema_version", ""
                    ),
                    "fsl_bundle_path": identity.get("fsl_bundle_path", ""),
                    "fsl_bundle_sha256": identity.get("fsl_bundle_sha256", ""),
                    "fsl_source_map_ledger_sha256": identity.get(
                        "fsl_source_map_ledger_sha256", ""
                    ),
                    "fsl_random_seed": identity.get("fsl_random_seed", ""),
                    "source_raw_sha256": identity.get("source_raw_sha256", ""),
                    "source_result_sha256": identity.get(
                        "source_result_sha256", ""
                    ),
                }
            )


def _infer_engine_from_path(path: Path) -> str:
    parts = path.parts
    if any(p.startswith("mrtrix_tract") for p in parts):
        return "mrtrix"
    if any(p.startswith("fsl_tract") for p in parts):
        return "fsl"
    return "unknown"


def _load_manifest_name_map(manifest_path: Path) -> dict[int, str]:
    """Read a compartment or target manifest into ``{index: label_name}``."""
    name_map: dict[int, str] = {}
    with manifest_path.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fields = set(reader.fieldnames or ())
        if "comparison_target_id" in fields:
            name_field = "comparison_target_id"
        elif "compartment" in fields:
            name_field = "compartment"
        else:
            raise ValueError(
                "Manifest requires comparison_target_id or compartment: "
                f"{manifest_path}"
            )
        for row in reader:
            index = int(row["index"])
            name = row[name_field].strip()
            if index <= 0 or index in name_map or not name:
                raise ValueError(
                    f"Manifest contains an invalid index/name row: {manifest_path}"
                )
            name_map[index] = name
    if not name_map or len(set(name_map.values())) != len(name_map):
        raise ValueError(
            f"Manifest label names must be non-empty and unique: {manifest_path}"
        )
    return name_map


def _verify_compartment_manifest_identity(
    manifest_path: Path,
    label_map_path: Path,
    engine: str,
    expected_random_seed: int | None = None,
) -> dict[str, str]:
    """Authenticate a weighted MRtrix CT manifest before rendering its map."""
    if manifest_path.name != "compartment_voxels_manifest.tsv":
        return {}
    if manifest_path.parent.resolve() != label_map_path.parent.resolve():
        raise ValueError(
            "MRtrix label map and compartment manifest must share one artifact root"
        )
    match = re.search(
        r"_weight-(unit|path_length)_results$", label_map_path.parent.name
    )
    expected_weighting = match.group(1) if match else None
    with manifest_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"Compartment manifest is empty: {manifest_path}")

    if engine not in {"fsl", "mrtrix"}:
        current_fields = {
            "manifest_schema_version",
            "connectivity_weighting",
            "p3_seal_path",
            "p3_seal_sha256",
            "raw_sha256",
        }
        current_claim = expected_weighting is not None or any(
            str(row.get(field, "")).strip()
            for row in rows
            for field in current_fields
        )
        if current_claim:
            raise ValueError(
                "Current weighted compartment artifacts require an explicit or "
                "path-inferable fsl/mrtrix engine identity"
            )
        return {}

    if engine == "fsl":

        def one(field: str) -> str:
            values = {str(row.get(field, "")).strip() for row in rows}
            if len(values) != 1:
                raise ValueError(f"FSL compartment manifest mixes {field}")
            return next(iter(values))

        weighting = one("connectivity_weighting")
        raw_unit = one("raw_unit")
        forbidden_claims = {
            field
            for field in (
                "manifest_schema_version",
                "p3_seal_path",
                "p3_seal_sha256",
                "raw_sha256",
            )
            if one(field)
        }
        if forbidden_claims:
            raise ValueError(
                "FSL compartment manifest cannot claim MRtrix P3 fields: "
                + ", ".join(sorted(forbidden_claims))
            )
        if weighting != (expected_weighting or ""):
            raise ValueError("FSL manifest weighting differs from its output suffix")
        if not expected_weighting:
            return {
                "connectivity_weighting": weighting,
                "raw_unit": raw_unit,
            }
        if raw_unit != raw_unit_id("fsl", expected_weighting):
            raise ValueError("FSL manifest raw unit differs from its weighting")
        if expected_random_seed is None:
            raise ValueError("Weighted FSL QC requires the expected random seed")
        hierarchy_match = re.fullmatch(
            r"tractography_ct_(?P<hemisphere>left|right)_"
            r"(?P<algorithm>[A-Za-z0-9._-]+?)_"
            r"(?P<mode>competitive|independent)_weight-"
            r"(?P<weighting>unit|path_length)_results",
            label_map_path.parent.name,
        )
        if (
            hierarchy_match is None
            or label_map_path.parent.parent.name != "fsl_tract"
            or hierarchy_match.group("weighting") != expected_weighting
        ):
            raise ValueError(
                "Current FSL CT artifact path does not expose exact subject identity"
            )
        compartments = [str(row["compartment"]).strip() for row in rows]
        result_dir = label_map_path.parent
        bundle_path = result_dir / "fsl_compartment_bundle.json"
        verified = verify_fsl_compartment_bundle(
            bundle_path,
            expected_identity=build_fsl_identity(
                subject=label_map_path.parents[2].name,
                hemisphere=hierarchy_match.group("hemisphere"),
                registration_backend=hierarchy_match.group("algorithm"),
                tractography_type="ct",
                mode=hierarchy_match.group("mode"),
                mode_suffix=(
                    f"_{hierarchy_match.group('mode')}_weight-{expected_weighting}"
                ),
                connectivity_weighting=expected_weighting,
                raw_unit=raw_unit,
            ),
            expected_compartments=compartments,
            expected_random_seed=expected_random_seed,
            artifact_root=label_map_path.parents[2],
            expected_raw_derivation_receipt_paths=[
                result_dir / f"{hierarchy_match.group('hemisphere')}_{compartment}_raw_derivation.json"
                for compartment in compartments
            ],
            expected_raw_paths=[result_dir / row["raw_path"] for row in rows],
            expected_ratio_paths=[
                result_dir / row["ratio_path"] for row in rows
            ],
            expected_voxel_paths=[
                result_dir / row["voxels_path"] for row in rows
            ],
            expected_indexed_voxels_path=label_map_path,
            expected_manifest_path=manifest_path,
            rehash_sources=False,
        )
        raw_hashes = {
            compartment: fsl_sha256_file(path)
            for compartment, path in zip(
                verified.configured_compartments,
                verified.raw_paths,
                strict=True,
            )
        }
        result_hashes = {
            **{
                f"raw:{compartment}": fsl_sha256_file(path)
                for compartment, path in zip(
                    verified.configured_compartments,
                    verified.raw_paths,
                    strict=True,
                )
            },
            **{
                f"ratio:{compartment}": fsl_sha256_file(path)
                for compartment, path in zip(
                    verified.configured_compartments,
                    verified.ratio_paths,
                    strict=True,
                )
            },
            **{
                f"voxels:{compartment}": fsl_sha256_file(path)
                for compartment, path in zip(
                    verified.configured_compartments,
                    verified.voxel_paths,
                    strict=True,
                )
            },
            "indexed_voxels": fsl_sha256_file(verified.indexed_voxels_path),
            "manifest": fsl_sha256_file(verified.manifest_path),
            **{
                f"raw_derivation_receipt:{compartment}": fsl_sha256_file(path)
                for compartment, path in zip(
                    verified.configured_compartments,
                    verified.raw_derivation_receipt_paths,
                    strict=True,
                )
            },
        }
        return {
            "connectivity_weighting": weighting,
            "raw_unit": raw_unit,
            "source_manifest_schema_version": FSL_COMPARTMENT_BUNDLE_SCHEMA,
            "fsl_bundle_schema_version": FSL_COMPARTMENT_BUNDLE_SCHEMA,
            "fsl_bundle_path": bundle_path.name,
            "fsl_bundle_sha256": fsl_sha256_file(bundle_path),
            "fsl_source_map_ledger_sha256": (
                verified.source_map_ledger_sha256
            ),
            "fsl_random_seed": verified.random_seed,
            "source_raw_sha256": json.dumps(
                raw_hashes, sort_keys=True, separators=(",", ":")
            ),
            "source_result_sha256": json.dumps(
                result_hashes, sort_keys=True, separators=(",", ":")
            ),
        }
    if engine != "mrtrix":
        return {}
    hierarchy_match = re.fullmatch(
        r"(?P<hemisphere>left|right)_(?P<algorithm>[A-Za-z0-9._-]+?)_"
        r"competitive_weight-(?:unit|path_length)_results",
        label_map_path.parent.name,
    )
    if (
        expected_weighting
        and (
            hierarchy_match is None
            or label_map_path.parent.parent.name != "mrtrix_tract_ct"
        )
    ):
        raise ValueError(
            "Current MRtrix CT artifact path does not expose subject/hemi/algorithm identity"
        )
    artifact_identity = None
    if hierarchy_match is not None:
        artifact_identity = {
            "subject": label_map_path.parent.parent.parent.name,
            "hemisphere": hierarchy_match.group("hemisphere"),
            "registration_backend": hierarchy_match.group("algorithm"),
        }
    identity = verify_mrtrix_ct_compartment_manifest(
        manifest_path,
        expected_weighting=expected_weighting,
        expected_artifact_identity=artifact_identity,
        allow_legacy=expected_weighting is None,
    )
    if identity.is_current != bool(expected_weighting):
        raise ValueError(
            "MRtrix compartment manifest schema does not match the label-map "
            f"weighted output suffix: {label_map_path}"
        )
    return {
        "source_manifest_schema_version": identity.schema_version or "",
        "connectivity_weighting": identity.connectivity_weighting or "",
        "raw_unit": identity.raw_unit or "",
        "p3_seal_path": identity.p3_seal_path or "",
        "p3_seal_sha256": identity.p3_seal_sha256 or "",
        "source_raw_sha256": ";".join(
            f"{name}={digest}"
            for name, digest in sorted(identity.raw_sha256_by_compartment.items())
        ),
        "source_result_sha256": json.dumps(
            identity.result_sha256_by_role,
            sort_keys=True,
            separators=(",", ":"),
        )
        if identity.is_current
        else "",
    }


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if bool(args.target_dir) == bool(args.label_map):
        sys.exit("[ERROR] pass exactly one of --target-dir or --label-map")

    if args.label_map:
        if not args.manifest:
            sys.exit("[ERROR] --label-map requires --manifest")
        label_map_path = Path(args.label_map).expanduser().resolve()
        manifest_path = Path(args.manifest).expanduser().resolve()
        if not label_map_path.is_file():
            sys.exit(f"[ERROR] --label-map not found: {label_map_path}")
        if not manifest_path.is_file():
            sys.exit(f"[ERROR] --manifest not found: {manifest_path}")

        target_dir = label_map_path.parent
        subject_id = _safe_id(args.subject_id or _infer_subject_id(target_dir))
        method_id = _safe_id(args.method_id or _infer_method_id(target_dir))

        try:
            underlay = (
                Path(args.underlay).expanduser().resolve()
                if args.underlay
                else _default_underlay(target_dir).resolve()
            )
        except FileNotFoundError as exc:
            sys.exit(f"[ERROR] {exc}")
        if not underlay.is_file():
            sys.exit(f"[ERROR] underlay not found: {underlay}")

        engine = args.engine or _infer_engine_from_path(label_map_path)
        try:
            name_map = _load_manifest_name_map(manifest_path)
            source_identity = _verify_compartment_manifest_identity(
                manifest_path,
                label_map_path,
                engine,
                args.random_seed,
            )
        except (KeyError, TypeError, ValueError) as exc:
            sys.exit(f"[ERROR] invalid manifest: {exc}")
        data, ref_img = om.load_image_data(label_map_path)
        if not np.isfinite(data).all() or not np.allclose(
            data, np.rint(data), atol=1e-7
        ):
            sys.exit("[ERROR] label map contains non-finite or non-integer values")
        label_array = np.rint(data).astype("int16")
        declared = {0, *name_map}
        undeclared = set(np.unique(label_array).tolist()).difference(declared)
        if undeclared:
            sys.exit(
                "[ERROR] label map contains values absent from the manifest: "
                f"{sorted(undeclared)}"
            )
        target_maps = name_map  # for the "Target maps" count printed below
    else:
        target_dir = Path(args.target_dir).expanduser().resolve()
        if not args.engine:
            sys.exit("[ERROR] --engine is required with --target-dir")
        subject_id = _safe_id(args.subject_id or _infer_subject_id(target_dir))
        method_id = _safe_id(args.method_id or _infer_method_id(target_dir))

        if not target_dir.is_dir():
            sys.exit(f"[ERROR] --target-dir is not a directory: {target_dir}")

        try:
            underlay = (
                Path(args.underlay).expanduser().resolve()
                if args.underlay
                else _default_underlay(target_dir).resolve()
            )
        except FileNotFoundError as exc:
            sys.exit(f"[ERROR] {exc}")
        if not underlay.is_file():
            sys.exit(f"[ERROR] underlay not found: {underlay}")

        target_maps = pio.discover_target_maps(target_dir, args.engine)
        if len(target_maps) < 2:
            sys.exit(
                f"[ERROR] found {len(target_maps)} target map(s) in {target_dir}; "
                "need at least 2 to build a parcellation."
            )

        label_array, ref_img, name_map = pio.build_parcellation_from_targets(
            target_maps, om.load_image_data
        )
        engine = args.engine
        source_identity = {}

    out_dir.mkdir(parents=True, exist_ok=True)
    parc_path = out_dir / f"{subject_id}_{method_id}_parcellation.nii.gz"
    png_path = out_dir / f"{subject_id}_{method_id}_ortho.png"
    flags_path = out_dir / "qc_flags.csv"

    parc_img = nib.Nifti1Image(label_array.astype(np.int16), ref_img.affine)
    parc_img.header.set_data_dtype(np.int16)
    nib.save(parc_img, parc_path)

    underlay_img = nib.load(underlay)
    mismatch = _grid_mismatch(parc_img, underlay_img)

    display = plotting.plot_roi(
        str(parc_path),
        bg_img=str(underlay),
        display_mode="ortho",
        title=f"{subject_id} {method_id}",
        draw_cross=False,
    )
    display.savefig(str(png_path))
    display.close()
    plt.close("all")

    _write_flags(
        flags_path,
        subject_id,
        method_id,
        engine,
        label_array,
        name_map,
        mismatch,
        parc_path,
        underlay,
        target_dir,
        source_identity,
    )

    print(f"Target maps  : {len(target_maps)}")
    print(f"Parcellation : {parc_path}")
    print(f"Ortho PNG    : {png_path}")
    print(f"QC flags     : {flags_path}")
    if mismatch:
        print("[WARN] parcellation grid differs from underlay; see qc_flags.csv")


if __name__ == "__main__":
    main()
