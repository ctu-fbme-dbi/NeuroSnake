"""Provider-neutral, per-subject quality-control reports.

The workflow supplies an exact artifact-role inventory.  This module validates
that inventory, adds route-specific evidence, renders a portable HTML report,
and exposes the same machine record to ``neurosnake report``.
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .stage_qc import has_run_configuration, phase_pair_for


SUBJECT_QC_SCHEMA = "neurosnake.subject-qc.v1"
SUBJECT_QC_STATES = {"PASS", "WARNING", "FAIL", "NOT_APPLICABLE", "NOT_RUN"}
_STATUS_RANK = {
    "NOT_APPLICABLE": 0,
    "NOT_RUN": 1,
    "PASS": 2,
    "WARNING": 3,
    "FAIL": 4,
}
_BOUNDARY_LEVEL = {
    "preprocessed_dwi": 0,
    "registered_masks": 1,
    "tractography_inputs": 2,
    "tractography_outputs": 3,
    "parcellation_outputs": 4,
    "evaluation_outputs": 5,
}
_SECTION_LABELS = {
    "input_gradients": "Input and gradients",
    "denoise_gibbs": "Denoising and Gibbs removal",
    "topup_eddy": "Topup and Eddy",
    "brain_extraction": "Brain extraction",
    "registration": "T1→DWI and MNI→T1 registration",
    "registered_masks": "Registered seeds and targets",
    "ventricle_correction": "Ventricle correction",
    "fod_5tt_act": "FOD, 5TT and ACT",
    "bedpostx": "BedpostX",
    "tractography": "Tractography acceptance and target hits",
    "probability_uncertainty": "Probability and uncertainty maps",
    "bias_correction": "Bias-field correction",
    "tensor_fit": "Diffusion tensor fit (FSL / MRtrix)",
    "wta_segmentation": "Winner-takes-all segmentation",
}
_SECTION_ORDER = [
    "input_gradients",
    "denoise_gibbs",
    "topup_eddy",
    "bias_correction",
    "brain_extraction",
    "registration",
    "registered_masks",
    "ventricle_correction",
    "tensor_fit",
    "fod_5tt_act",
    "bedpostx",
    "tractography",
    "wta_segmentation",
    "probability_uncertainty",
]
# report section -> run-log stage key (see qc_runlog.STAGE_RULE_PATTERNS)
_SECTION_RUN_STAGE = {
    "fod_5tt_act": "fod_5tt",
    "probability_uncertainty": "other",
}
QC_PLAN_SCHEMA = "neurosnake.qc-plan.v1"
# Float rounding in 5TT tissue fractions; anything lower is a real negative value.
FIVE_TISSUE_NEGATIVE_TOLERANCE = 1e-5


class SubjectQcError(ValueError):
    """A subject report or gate violates its stable machine contract."""


def _file_mode() -> int:
    """Regular-file mode honouring the process umask (mkstemp forces 0600)."""

    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("Umask:"):
                return 0o666 & ~int(line.split()[1], 8)
    except (OSError, ValueError):
        pass
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def _atomic_text(path: str | Path, text: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fchmod(handle.fileno(), _file_mode())
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def _atomic_json(path: str | Path, value: Mapping[str, Any]) -> Path:
    return _atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _flatten_stages(raw: Sequence[Any]) -> set[str]:
    result: set[str] = set()
    for entry in raw:
        if isinstance(entry, str):
            result.add(entry)
            continue
        if not isinstance(entry, Mapping):
            continue
        for base, values in entry.items():
            if isinstance(values, bool):
                if values:
                    result.add(str(base))
                continue
            if isinstance(values, Mapping):
                values = values.get("algorithms", values.get("backends", []))
            if isinstance(values, str):
                values = [values]
            if values:
                result.update(f"{base}_{value}" for value in values)
            else:
                result.add(str(base))
    return result


def _paths_for_subject(values: Sequence[str | Path], subject_root: Path) -> list[Path]:
    root = subject_root.resolve()
    result: list[Path] = []
    for value in values:
        candidate = Path(value).expanduser()
        try:
            resolved = candidate.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            continue
        if resolved not in result:
            result.append(resolved)
    return result


def _relative(path: str | Path, subject_root: Path) -> str:
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(subject_root.resolve()).as_posix()
    except (OSError, ValueError):
        return str(candidate)


def _check(
    check_id: str,
    status: str,
    summary: str,
    *,
    metrics: Mapping[str, Any] | None = None,
    thresholds: Mapping[str, Any] | None = None,
    artifacts: Sequence[str] = (),
    remediation: str = "",
) -> dict[str, Any]:
    if status not in SUBJECT_QC_STATES:
        raise SubjectQcError(f"Unsupported QC state {status!r}")
    return {
        "id": check_id,
        "status": status,
        "summary": summary,
        "metrics": dict(metrics or {}),
        "thresholds": dict(thresholds or {}),
        "artifacts": list(artifacts),
        "remediation": remediation,
    }


def _reduce_status(checks: Sequence[Mapping[str, Any]]) -> str:
    if not checks:
        return "NOT_APPLICABLE"
    statuses = [str(item.get("status")) for item in checks]
    if "FAIL" in statuses:
        return "FAIL"
    if "WARNING" in statuses:
        return "WARNING"
    if "PASS" in statuses:
        return "PASS"
    if "NOT_RUN" in statuses:
        return "NOT_RUN"
    return "NOT_APPLICABLE"


def _section(section_id: str, checks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "id": section_id,
        "label": _SECTION_LABELS[section_id],
        "status": _reduce_status(checks),
        "checks": list(checks),
    }


def _stage_placeholder(section_id: str, state: str) -> dict[str, Any]:
    if state == "NOT_RUN":
        summary = "This stage is intentionally beyond the selected execution scope."
    else:
        summary = "This stage is not configured for the subject."
    return _section(
        section_id,
        [_check(f"{section_id}.state", state, summary)],
    )


def _stage_state(*, applicable: bool, level: int, boundary: str) -> str:
    if not applicable:
        return "NOT_APPLICABLE"
    if boundary in _BOUNDARY_LEVEL and level > _BOUNDARY_LEVEL[boundary]:
        return "NOT_RUN"
    return "ACTIVE"


def _pair_dict(config: Mapping[str, Any], name: str) -> dict[str, float | None]:
    thresholds = (config.get("quality_control") or {}).get("thresholds") or {}
    pair = thresholds.get(name) or {}
    return {"warning": pair.get("warning"), "fail": pair.get("fail")}


def _threshold_status(
    value: float,
    pair: Mapping[str, Any],
    *,
    direction: str,
) -> str:
    warning = pair.get("warning")
    fail = pair.get("fail")
    violates = (
        (lambda observed, limit: observed > limit)
        if direction == "max"
        else (lambda observed, limit: observed < limit)
    )
    if fail is not None and violates(value, float(fail)):
        return "FAIL"
    if warning is not None and violates(value, float(warning)):
        return "WARNING"
    return "PASS"


def _mif_header(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            header = handle.read(65536)
    except OSError as exc:
        raise SubjectQcError(f"Cannot read MRtrix image {path}: {exc}") from exc
    text = header.decode("latin-1", errors="replace")
    if not text.startswith("mrtrix image") or "\nEND\n" not in text:
        raise SubjectQcError(f"Invalid MRtrix image header: {path}")
    fields: dict[str, str] = {}
    for line in text.split("\n"):
        if line == "END":
            break
        key, separator, value = line.partition(":")
        if separator:
            fields[key.strip()] = value.strip()
    dimensions = [int(item) for item in fields.get("dim", "").split(",") if item]
    if not dimensions or any(value < 1 for value in dimensions):
        raise SubjectQcError(f"MRtrix image has invalid dimensions: {path}")
    return {"shape": dimensions, "datatype": fields.get("datatype", "")}


def _nifti_header(path: Path) -> tuple[Any, dict[str, Any]]:
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise SubjectQcError("Subject QC requires nibabel and NumPy") from exc
    try:
        image = nib.load(str(path))
    except Exception as exc:
        raise SubjectQcError(f"Cannot read NIfTI image {path}: {exc}") from exc
    shape = tuple(int(value) for value in image.shape)
    if len(shape) < 3 or any(value < 1 for value in shape[:3]):
        raise SubjectQcError(f"NIfTI image has invalid dimensions: {path}")
    affine = np.asarray(image.affine, dtype=float)
    if not np.isfinite(affine).all():
        raise SubjectQcError(f"NIfTI image has a non-finite affine: {path}")
    return image, {
        "shape": list(shape),
        "voxel_sizes_mm": [float(value) for value in image.header.get_zooms()[:3]],
    }


def _mask_metrics(
    path: Path,
    *,
    reference: Path | None = None,
    brain_mask: Path | None = None,
    affine_tolerance: float = 1e-3,
) -> tuple[dict[str, Any], Any, Any]:
    import numpy as np

    image, header = _nifti_header(path)
    data = np.asanyarray(image.dataobj)
    if data.ndim > 3:
        data = np.squeeze(data)
    if data.ndim != 3 or not np.isfinite(data).all():
        raise SubjectQcError(f"Mask must be a finite 3D image: {path}")
    positive = data > 0
    voxel_count = int(np.count_nonzero(positive))
    if voxel_count < 1:
        raise SubjectQcError(f"Required mask is empty: {path}")
    binary = np.logical_or(
        np.isclose(data, 0, rtol=0, atol=1e-6), np.isclose(data, 1, rtol=0, atol=1e-6)
    )
    if not bool(np.all(binary)):
        offending = data[~binary]
        raise SubjectQcError(
            f"Thresholded mask is not binary: {path} ({offending.size} voxel(s) "
            f"are neither 0 nor 1, for example {float(offending.flat[0]):g})"
        )
    metrics = {
        **header,
        "voxel_count": voxel_count,
        "volume_mm3": float(voxel_count * abs(np.linalg.det(image.affine[:3, :3]))),
    }
    if reference is not None:
        reference_image, _ = _nifti_header(reference)
        if tuple(reference_image.shape[:3]) != tuple(
            image.shape[:3]
        ) or not np.allclose(
            reference_image.affine,
            image.affine,
            rtol=0,
            atol=affine_tolerance,
        ):
            raise SubjectQcError(f"Mask and DWI reference grids differ: {path}")
    if brain_mask is not None and brain_mask.is_file():
        brain_image, _ = _nifti_header(brain_mask)
        if tuple(brain_image.shape[:3]) != tuple(image.shape[:3]) or not np.allclose(
            brain_image.affine,
            image.affine,
            rtol=0,
            atol=affine_tolerance,
        ):
            raise SubjectQcError(f"Mask and brain-mask grids differ: {path}")
        brain = np.asanyarray(brain_image.dataobj) > 0
        overlap = int(np.count_nonzero(positive & brain))
        metrics["brain_overlap_voxels"] = overlap
        metrics["brain_overlap_fraction"] = overlap / voxel_count
        if overlap < 1:
            raise SubjectQcError(
                f"Mask has zero overlap with the DWI brain mask: {path}"
            )
    return metrics, image, positive


def _generic_artifact(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SubjectQcError(f"Expected artifact is missing: {path}")
    if path.is_dir():
        entries = [
            item for item in path.iterdir() if item.name != ".snakemake_timestamp"
        ]
        if not entries:
            raise SubjectQcError(f"Expected artifact directory is empty: {path}")
        return {"entry_count": len(entries), "kind": "directory"}
    if not path.is_file() or path.stat().st_size < 1:
        raise SubjectQcError(f"Expected artifact is empty or not regular: {path}")
    metrics: dict[str, Any] = {"size_bytes": path.stat().st_size, "kind": "file"}
    if path.name.endswith((".nii", ".nii.gz")):
        _, header = _nifti_header(path)
        metrics.update(header)
    elif path.suffix == ".mif":
        metrics.update(_mif_header(path))
    return metrics


def _artifact_check(
    check_id: str,
    path: Path,
    subject_root: Path,
    *,
    label: str,
) -> dict[str, Any]:
    relative = _relative(path, subject_root)
    try:
        metrics = _generic_artifact(path)
    except SubjectQcError as exc:
        return _check(
            check_id,
            "FAIL",
            str(exc),
            artifacts=[relative],
            remediation="Re-run the producing stage and inspect its command log.",
        )
    return _check(
        check_id,
        "PASS",
        f"{label} is readable and nonempty.",
        metrics=metrics,
        artifacts=[relative],
    )


def _make_overlay(background_path: Path, mask_path: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    background_image, _ = _nifti_header(background_path)
    mask_image, _ = _nifti_header(mask_path)
    background = np.asanyarray(background_image.dataobj)
    mask = np.asanyarray(mask_image.dataobj) > 0
    if background.ndim > 3:
        background = background[..., 0]
    if background.shape != mask.shape:
        raise SubjectQcError("Overlay images do not share one voxel grid")
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        raise SubjectQcError("Cannot render an empty mask")
    index = int(np.median(coordinates[:, 2]))
    plane = np.rot90(np.asarray(background[:, :, index], dtype=float))
    overlay = np.rot90(mask[:, :, index])
    finite = plane[np.isfinite(plane)]
    if finite.size:
        low, high = np.percentile(finite, [2, 98])
        if (
            not math.isfinite(float(low))
            or not math.isfinite(float(high))
            or high <= low
        ):
            low, high = float(finite.min()), float(finite.max() or 1)
    else:
        low, high = 0.0, 1.0
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(4.2, 4.2), dpi=110)
    axis.imshow(plane, cmap="gray", vmin=low, vmax=high)
    axis.contour(
        overlay.astype(float), levels=[0.5], colors=["#ff3b30"], linewidths=1.2
    )
    axis.axis("off")
    figure.tight_layout(pad=0)
    figure.savefig(output, bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def _normalized_mutual_information(
    first: Path,
    second: Path,
    *,
    affine_tolerance: float = 1e-3,
) -> float:
    import numpy as np

    first_image, _ = _nifti_header(first)
    second_image, _ = _nifti_header(second)
    if tuple(first_image.shape[:3]) != tuple(second_image.shape[:3]) or not np.allclose(
        first_image.affine,
        second_image.affine,
        rtol=0,
        atol=affine_tolerance,
    ):
        raise SubjectQcError("Registration images do not share one voxel grid")
    a = np.asarray(first_image.dataobj, dtype=float)
    b = np.asarray(second_image.dataobj, dtype=float)
    if a.ndim > 3:
        a = a[..., 0]
    if b.ndim > 3:
        b = b[..., 0]
    keep = np.isfinite(a) & np.isfinite(b) & ((a != 0) | (b != 0))
    if np.count_nonzero(keep) < 64:
        raise SubjectQcError("Registration images have insufficient common support")
    a = a[keep]
    b = b[keep]
    hist, _, _ = np.histogram2d(a, b, bins=64)
    probability = hist / hist.sum()
    pa = probability.sum(axis=1)
    pb = probability.sum(axis=0)
    ha = -float(np.sum(pa[pa > 0] * np.log(pa[pa > 0])))
    hb = -float(np.sum(pb[pb > 0] * np.log(pb[pb > 0])))
    joint = -float(
        np.sum(probability[probability > 0] * np.log(probability[probability > 0]))
    )
    if joint <= 0:
        raise SubjectQcError("Registration mutual information is undefined")
    return (ha + hb) / joint


def _find_exact_qc_json(root: Path) -> tuple[Path | None, list[str]]:
    direct = root / "qc.json"
    if direct.is_file():
        return direct, []
    candidates = (
        sorted(path for path in root.glob("*/qc.json") if path.is_file())
        if root.is_dir()
        else []
    )
    if len(candidates) == 1:
        return candidates[0], []
    if len(candidates) > 1:
        return None, [f"Ambiguous EddyQC inventory: {len(candidates)} qc.json files"]
    return None, []


def _numeric_summary(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    if isinstance(value, list):
        numbers = [
            item
            for item in (_numeric_summary(item) for item in value)
            if item is not None
        ]
        return sum(numbers) / len(numbers) if numbers else None
    return None


def _eddy_metrics(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SubjectQcError(f"EddyQC JSON is unreadable: {path}") from exc
    if not isinstance(value, Mapping):
        raise SubjectQcError("EddyQC JSON root must be an object")
    metrics: dict[str, Any] = {}
    aliases = {
        "qc_mot_abs": "absolute_motion_mm",
        "qc_mot_rel": "relative_motion_mm",
        "qc_outliers_tot": "outlier_slice_fraction",
    }
    for source, destination in aliases.items():
        observed = _numeric_summary(value.get(source))
        if observed is None:
            continue
        if destination == "outlier_slice_fraction" and observed > 1:
            observed /= 100.0
        metrics[destination] = observed
    metrics["available_metric_keys"] = sorted(str(key) for key in value)
    return metrics


def _fs_registration_from_files(root: Path) -> dict[str, str]:
    """FreeSurfer registration settings as the products on disk show them (no configuration)."""

    model = "joint" if (root / "masks/MNI2T1_fs_warp.nii.gz").is_file() else "affine"
    for backend, marker in (
        ("fs", "masks_dwi/T12DWI_fs.lta"),
        ("ants", "masks_dwi/T12DWI_ants_0GenericAffine.mat"),
        ("fsl", "masks_dwi/T12DWI_fsl.mat"),
    ):
        if (root / marker).is_file():
            return {"model": model, "t1_to_dwi_backend": backend}
    return {}


def _registration_inventory(
    backends: set[str], root: Path, config: Mapping[str, Any]
) -> dict[str, list[Path]]:
    inventory: dict[str, list[Path]] = {}
    if "ants" in backends:
        inventory["ants"] = [
            root / "masks/MNI2T1_ants_1Warp.nii.gz",
            root / "masks/MNI2T1_ants_0GenericAffine.mat",
            root / "masks_dwi/T12DWI_ants_0GenericAffine.mat",
            root / "masks_dwi/T12DWI_ants_Warped.nii.gz",
            root / "masks_dwi/T12DWI_ants_InverseWarped.nii.gz",
        ]
    if "fsl" in backends:
        inventory["fsl"] = [
            root / "masks/MNI2T1_warp_fsl.nii.gz",
            root / "masks_dwi/T12DWI_fsl.mat",
            root / "masks_dwi/DWI2T1_fsl.nii.gz",
        ]
    if "fs" in backends:
        fs_config = config.get("mask_registration_fs") or {}
        fs_model = str(fs_config.get("model", "affine"))
        fs_backend = str(fs_config.get("t1_to_dwi_backend", "fsl"))
        mni_transform = (
            root / "masks/MNI2T1_fs.lta"
            if fs_model in {"rigid", "affine"}
            else root / "masks/MNI2T1_fs_warp.nii.gz"
        )
        t1_to_dwi = {
            "fsl": [
                root / "masks_dwi/T12DWI_fsl.mat",
                root / "masks_dwi/DWI2T1_fsl.nii.gz",
            ],
            "ants": [
                root / "masks_dwi/T12DWI_ants_0GenericAffine.mat",
                root / "masks_dwi/T12DWI_ants_Warped.nii.gz",
                root / "masks_dwi/T12DWI_ants_InverseWarped.nii.gz",
            ],
            "fs": [
                root / "masks_dwi/T12DWI_fs.lta",
                root / "masks_dwi/T1_in_DWI_fs.nii.gz",
            ],
        }[fs_backend]
        inventory["fs"] = [
            mni_transform,
            root / "masks/MNI_in_T1_fs.nii.gz",
            *t1_to_dwi,
        ]
    return inventory


def _probability_directory_check(
    directory: Path,
    subject_root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    import numpy as np

    manifest = directory / "target_manifest.tsv"
    relative = _relative(directory, subject_root)
    try:
        if not manifest.is_file():
            raise SubjectQcError(f"Target probability manifest is missing: {manifest}")
        with manifest.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        if not rows:
            raise SubjectQcError("Target probability manifest has no target rows")
        probability_paths = [
            directory / str(row["probability_map_path"]) for row in rows
        ]
        expected = {path.resolve() for path in probability_paths}
        actual = {
            path.resolve()
            for path in (directory / "probability").glob("*.nii.gz")
            if path.is_file()
        }
        if expected != actual:
            raise SubjectQcError(
                "Probability-map inventory differs from target_manifest.tsv"
            )
        tolerance = float(
            (config.get("quality_control") or {}).get("probability_tolerance", 1e-6)
        )
        sum_tolerance = float(
            (config.get("quality_control") or {}).get("probability_sum_tolerance", 1e-4)
        )
        arrays = []
        reference_image = None
        for path in probability_paths:
            image, _ = _nifti_header(path)
            data = np.asarray(image.dataobj, dtype=float)
            if (
                not np.isfinite(data).all()
                or np.any(data < -tolerance)
                or np.any(data > 1 + tolerance)
            ):
                raise SubjectQcError(f"Probability map is outside [0, 1]: {path}")
            if reference_image is not None and (
                image.shape != reference_image.shape
                or not np.allclose(
                    image.affine, reference_image.affine, rtol=0, atol=1e-3
                )
            ):
                raise SubjectQcError("Probability maps do not share one voxel grid")
            reference_image = image
            arrays.append(data)
        probability_sum = np.sum(np.stack(arrays, axis=0), axis=0)
        support = probability_sum > tolerance
        if not np.any(support):
            raise SubjectQcError("Target probability maps have no nonzero support")
        max_error = float(np.max(np.abs(probability_sum[support] - 1)))
        if max_error > sum_tolerance:
            raise SubjectQcError(
                f"Within-support probability sum error {max_error:.6g} exceeds {sum_tolerance:.6g}"
            )
        derived_patterns = {
            "total": "*_target_total_connectivity.nii.gz",
            "dominant": "*_target_dominant_probability.nii.gz",
            "second": "*_target_second_probability.nii.gz",
            "margin": "*_target_margin.nii.gz",
            "entropy": "*_target_entropy.nii.gz",
            "assigned": "*_target_assigned_mask.nii.gz",
        }
        derived: dict[str, Any] = {}
        derived_paths: list[Path] = []
        for name, pattern in derived_patterns.items():
            matches = sorted(directory.glob(pattern))
            if len(matches) != 1:
                raise SubjectQcError(
                    f"Expected exactly one {name} map, found {len(matches)}"
                )
            image, _ = _nifti_header(matches[0])
            if image.shape != reference_image.shape or not np.allclose(
                image.affine,
                reference_image.affine,
                rtol=0,
                atol=1e-3,
            ):
                raise SubjectQcError(
                    f"Derived {name} map does not share the probability-map grid"
                )
            data = np.asarray(image.dataobj, dtype=float)
            if not np.isfinite(data).all():
                raise SubjectQcError(f"Derived {name} map contains non-finite values")
            if name == "total":
                if np.any(data < -tolerance):
                    raise SubjectQcError(
                        "Total-connectivity map contains negative values"
                    )
            elif name == "assigned":
                if not np.all(
                    np.isclose(data, 0, atol=tolerance)
                    | np.isclose(data, 1, atol=tolerance)
                ):
                    raise SubjectQcError("Assigned mask is not binary")
            elif np.any(data < -tolerance) or np.any(data > 1 + tolerance):
                raise SubjectQcError(f"Derived {name} map is outside [0, 1]")
            derived[name] = data
            derived_paths.append(matches[0])
        stack = np.stack(arrays, axis=0)
        sorted_probability = np.sort(stack, axis=0)
        expected_dominant = sorted_probability[-1]
        expected_second = (
            sorted_probability[-2]
            if len(arrays) > 1
            else np.zeros_like(expected_dominant)
        )
        expected_margin = expected_dominant - expected_second
        if not np.allclose(
            derived["dominant"][support],
            expected_dominant[support],
            rtol=0,
            atol=sum_tolerance,
        ):
            raise SubjectQcError("Dominant-probability map disagrees with target maps")
        if not np.allclose(
            derived["second"][support],
            expected_second[support],
            rtol=0,
            atol=sum_tolerance,
        ):
            raise SubjectQcError("Second-probability map disagrees with target maps")
        if not np.allclose(
            derived["margin"][support],
            expected_margin[support],
            rtol=0,
            atol=sum_tolerance,
        ):
            raise SubjectQcError("Probability-margin map disagrees with target maps")
        if not np.array_equal(derived["total"] > tolerance, support):
            raise SubjectQcError(
                "Total-connectivity support disagrees with target probabilities"
            )
        entropy = derived["entropy"]
        if len(arrays) > 1:
            entropy_terms = np.zeros_like(stack)
            positive_probability = stack > 0
            entropy_terms[positive_probability] = stack[positive_probability] * np.log(
                stack[positive_probability]
            )
            expected_entropy = -entropy_terms.sum(axis=0) / math.log(len(arrays))
        else:
            expected_entropy = np.zeros_like(probability_sum)
        if not np.allclose(
            entropy[support],
            expected_entropy[support],
            rtol=0,
            atol=sum_tolerance,
        ):
            raise SubjectQcError("Entropy map disagrees with target probabilities")
        assigned = derived["assigned"] > 0
        if (
            not np.isfinite(entropy).all()
            or np.any(entropy < -tolerance)
            or np.any(entropy > 1 + tolerance)
        ):
            raise SubjectQcError("Normalized entropy map is outside [0, 1]")
        if np.any(assigned & ~support):
            raise SubjectQcError("Assigned mask extends outside probability support")
        assigned_fraction = float(
            np.count_nonzero(assigned & support) / np.count_nonzero(support)
        )
        mean_entropy = float(np.mean(entropy[support]))
        metrics = {
            "target_count": len(rows),
            "support_voxels": int(np.count_nonzero(support)),
            "assigned_fraction": assigned_fraction,
            "mean_entropy": mean_entropy,
            "maximum_probability_sum_error": max_error,
        }
        states = [
            _threshold_status(
                mean_entropy,
                _pair_dict(config, "probability_max_mean_entropy"),
                direction="max",
            ),
            _threshold_status(
                assigned_fraction,
                _pair_dict(config, "probability_min_assigned_fraction"),
                direction="min",
            ),
        ]
        status = max(states, key=lambda item: _STATUS_RANK[item])
        return _check(
            f"probability.{directory.parent.name}.{directory.name}",
            status,
            "Probability, assignment, margin and uncertainty products satisfy their contract.",
            metrics=metrics,
            thresholds={
                "mean_entropy": _pair_dict(config, "probability_max_mean_entropy"),
                "assigned_fraction": _pair_dict(
                    config, "probability_min_assigned_fraction"
                ),
                "probability_tolerance": tolerance,
                "probability_sum_tolerance": sum_tolerance,
            },
            artifacts=[
                relative,
                *(_relative(path, subject_root) for path in derived_paths),
            ],
        )
    except (KeyError, OSError, SubjectQcError, ValueError) as exc:
        return _check(
            f"probability.{directory.parent.name}.{directory.name}",
            "FAIL",
            str(exc),
            artifacts=[relative],
            remediation="Rebuild target parcellation from its exact target manifest.",
        )


def build_subject_qc_report(
    *,
    subject: str,
    subject_root: str | Path,
    config: Mapping[str, Any],
    input_manifest: Mapping[str, Any],
    expected_by_role: Mapping[str, Sequence[str | Path]],
    selected_targets: Sequence[str | Path],
    execution_scope: Mapping[str, Any],
    report_json: str | Path,
    report_html: str | Path,
    workflow_failure: str = "",
    plan: Mapping[str, Any] | None = None,
    run_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one complete report from an exact planned artifact inventory.

    ``plan`` (see :func:`build_qc_plan`) lists the applicable visual QC
    stages; their evidence under ``qc/stages/`` is merged into the matching
    sections.  ``run_record`` adds the planned-versus-executed summary of the
    attempt that produced the report.
    """

    root = Path(subject_root)
    json_path = Path(report_json)
    html_path = Path(report_html)
    assets = html_path.parent / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for stale in assets.glob("*.png"):
        stale.unlink()
    roles = {
        role: _paths_for_subject(list(values), root)
        for role, values in expected_by_role.items()
    }
    selected = _paths_for_subject(list(selected_targets), root)
    boundary = str(execution_scope.get("boundary", "configured_outputs"))
    stages = _flatten_stages(config.get("enabled_stages") or [])
    processing_level = str(
        (config.get("input_data") or {}).get("processing_level", "raw")
    )
    hcp_input = (config.get("input_data") or {}).get("hcp_preprocessed") or {}
    reuse_hcp_bedpostx = processing_level == "hcp_preprocessed" and bool(
        hcp_input.get("reuse_bedpostx", False)
    )
    provider = str(input_manifest.get("provider", "unknown"))
    affine_tolerance = float(
        (config.get("quality_control") or {}).get("affine_tolerance_mm", 1e-3)
    )
    mean_b0 = root / "masks/mean_b0.nii.gz"
    configured = has_run_configuration(config)

    sections: list[dict[str, Any]] = []

    input_checks: list[dict[str, Any]] = []
    artifacts = input_manifest.get("artifacts") or {}
    acquisitions = (input_manifest.get("metadata") or {}).get("dwi_acquisitions") or {}
    unrecorded_tree = not configured and (not artifacts or run_record is None)
    input_status = (
        "PASS"
        if artifacts
        and input_manifest.get("shell_classification") not in {None, "", "unknown"}
        else ("WARNING" if unrecorded_tree else "FAIL")
    )
    input_summary = {
        "PASS": "Input provider resolved every image, gradient and metadata role exactly once.",
        "WARNING": "No run configuration and no resolved input manifest or run record: the input of this older tree cannot be verified.",
        "FAIL": "The resolved input manifest is incomplete.",
    }[input_status]
    input_checks.append(
        _check(
            "input.resolved_manifest",
            input_status,
            input_summary,
            metrics={
                "provider": provider,
                "processing_level": processing_level,
                "shell_classification": input_manifest.get(
                    "shell_classification", "unknown"
                ),
                "nonzero_shells": (input_manifest.get("metadata") or {}).get(
                    "nonzero_shells", []
                ),
                "acquisitions": acquisitions,
                "artifact_count": len(artifacts),
            },
            artifacts=[
                Path(str(item.get("path", ""))).name
                for item in artifacts.values()
                if isinstance(item, Mapping)
            ],
            remediation="Run 'neurosnake validate' and refine the provider query or gradient files."
            if input_status == "FAIL"
            else "",
        )
    )
    for warning in input_manifest.get("warnings") or []:
        input_checks.append(_check("input.provider_warning", "WARNING", str(warning)))
    if workflow_failure:
        input_checks.append(
            _check(
                "execution.workflow_failure",
                "FAIL",
                workflow_failure,
                remediation="Inspect the immutable attempt log and the first failed producer.",
            )
        )
    sections.append(_section("input_gradients", input_checks))

    preprocessed_applicable = (
        bool(roles.get("preprocessed_dwi")) or "preprocess" in stages
    )
    denoise_state = _stage_state(
        applicable=preprocessed_applicable and processing_level == "raw",
        level=0,
        boundary=boundary,
    )
    if denoise_state != "ACTIVE":
        sections.append(_stage_placeholder("denoise_gibbs", denoise_state))
    else:
        checks = []
        phase_pair = phase_pair_for(config, root)
        if not phase_pair:
            checks.append(
                _check(
                    "denoise_gibbs.phases",
                    "NOT_APPLICABLE",
                    "No run configuration and no phase-encoded DWI: the phase-encoding names cannot be determined.",
                )
            )
        elif not configured:
            checks.append(
                _check(
                    "denoise_gibbs.phases",
                    "NOT_APPLICABLE",
                    "No run configuration: the phase-encoding names were taken from the files found ("
                    + ", ".join(phase_pair)
                    + ").",
                )
            )
        for phase in phase_pair:
            for suffix, label in (
                (f"denoising/{phase}_denoised.mif", "denoised DWI"),
                (f"denoising/{phase}_noise.mif", "noise estimate"),
                (f"degibbs/{phase}_degibbs.mif", "Gibbs-corrected DWI"),
            ):
                checks.append(
                    _artifact_check(
                        f"denoise_gibbs.{phase}.{Path(suffix).stem}",
                        root / suffix,
                        root,
                        label=label,
                    )
                )
        sections.append(_section("denoise_gibbs", checks))

    topup_state = _stage_state(
        applicable=preprocessed_applicable, level=0, boundary=boundary
    )
    if topup_state != "ACTIVE":
        sections.append(_stage_placeholder("topup_eddy", topup_state))
    else:
        checks = []
        for path in roles.get("preprocessed_dwi", []):
            checks.append(
                _artifact_check(
                    f"preprocess.{path.name}",
                    path,
                    root,
                    label="preprocessed diffusion artifact",
                )
            )
        qc_root = root / (
            "hcp_source_metadata/QUAD"
            if processing_level == "hcp_preprocessed"
            else "qc/eddy"
        )
        qc_json, qc_inventory_warnings = _find_exact_qc_json(qc_root)
        if qc_json is None:
            status = "WARNING" if processing_level == "hcp_preprocessed" else "FAIL"
            message = (
                "Imported HCP products do not include an unambiguous QUAD qc.json."
                if processing_level == "hcp_preprocessed"
                else "Raw preprocessing did not produce the mandatory EddyQC qc.json."
            )
            if not configured:
                status = "NOT_APPLICABLE"
                message = (
                    "No EddyQC qc.json and no run configuration, so the producing step "
                    "cannot be confirmed."
                )
            if qc_inventory_warnings:
                message += " " + "; ".join(qc_inventory_warnings)
            checks.append(
                _check(
                    "eddy.quad",
                    status,
                    message,
                    artifacts=[_relative(qc_root, root)],
                    remediation="Supply the inherited HCP QUAD bundle."
                    if processing_level == "hcp_preprocessed"
                    else "Re-run dwifslpreproc with -eddyqc_all and verify eddy_quad is installed.",
                )
            )
        else:
            try:
                metrics = _eddy_metrics(qc_json)
                status_candidates = ["PASS"]
                threshold_map = {
                    "absolute_motion_mm": ("eddy_max_absolute_motion_mm", "max"),
                    "relative_motion_mm": ("eddy_max_relative_motion_mm", "max"),
                    "outlier_slice_fraction": (
                        "eddy_max_outlier_slice_fraction",
                        "max",
                    ),
                }
                applied: dict[str, Any] = {}
                for metric, (threshold_name, direction) in threshold_map.items():
                    pair = _pair_dict(config, threshold_name)
                    applied[metric] = pair
                    if metric in metrics:
                        status_candidates.append(
                            _threshold_status(
                                float(metrics[metric]), pair, direction=direction
                            )
                        )
                recognized_metrics = any(metric in metrics for metric in threshold_map)
                if not recognized_metrics:
                    status_candidates.append("WARNING")
                status = max(status_candidates, key=lambda item: _STATUS_RANK[item])
                checks.append(
                    _check(
                        "eddy.quad",
                        status,
                        "EddyQC evidence is readable and its configured thresholds were evaluated."
                        if recognized_metrics
                        else "EddyQC evidence is readable but contains none of the recognized motion or outlier metrics.",
                        metrics=metrics,
                        thresholds=applied,
                        artifacts=[_relative(qc_json, root)],
                    )
                )
            except SubjectQcError as exc:
                checks.append(
                    _check(
                        "eddy.quad",
                        "FAIL",
                        str(exc),
                        artifacts=[_relative(qc_json, root)],
                    )
                )
        sections.append(_section("topup_eddy", checks))

    registration_roles = roles.get("registered_seed_masks", []) + roles.get(
        "registered_target_masks", []
    )
    registration_applicable = bool(registration_roles) or any(
        stage.startswith(
            ("seed_mni2dwi_", "target_left_to_DWI_", "target_right_to_DWI_")
        )
        for stage in stages
    )
    fsl_model_applicable = bool(roles.get("fsl_tractography_model")) or bool(
        stages.intersection({"bedpostx_cpu", "bedpostx_gpu"})
    )
    mrtrix_model_applicable = bool(roles.get("mrtrix_tractography_model")) or bool(
        stages.intersection(
            {"5tt_mrtrix", "multishell_fod_mrtrix", "singleshell_fod_mrtrix"}
        )
    )
    downstream_models_within_scope = (
        boundary == "configured_outputs" or _BOUNDARY_LEVEL.get(boundary, 5) >= 2
    )
    t1_brain_applicable = (
        "t1_brain_ants" in stages
        or registration_applicable
        or (mrtrix_model_applicable and downstream_models_within_scope)
    )
    synthstrip_validation_applicable = "synthstrip_validation" in stages
    dwi_brain_consumers = downstream_models_within_scope and (
        (fsl_model_applicable and not reuse_hcp_bedpostx)
        or bool(roles.get("fsl_tractography_aux_inputs"))
    )
    hcp_brain_applicable = processing_level == "hcp_preprocessed" and bool(
        roles.get("preprocessed_dwi")
    )
    brain_state = _stage_state(
        applicable=(
            t1_brain_applicable
            or dwi_brain_consumers
            or synthstrip_validation_applicable
            or hcp_brain_applicable
        ),
        level=1,
        boundary=boundary,
    )
    brain_masks: list[Path] = []
    if brain_state != "ACTIVE":
        sections.append(_stage_placeholder("brain_extraction", brain_state))
    else:
        checks = []
        if t1_brain_applicable:
            brain_masks.append(root / "masks/T1_BE_BrainExtractionMask.nii.gz")
        provider_cfg = (config.get("pipeline_settings") or {}).get(
            "dwi_brain_mask", "fsl"
        )
        providers: set[str] = set()
        if isinstance(provider_cfg, str):
            if dwi_brain_consumers:
                providers.add(provider_cfg)
        elif isinstance(provider_cfg, Mapping):
            if (
                downstream_models_within_scope
                and fsl_model_applicable
                and not reuse_hcp_bedpostx
            ):
                providers.add(
                    str(
                        provider_cfg.get("bedpostx")
                        or provider_cfg.get("default")
                        or "ants"
                    )
                )
            if downstream_models_within_scope and roles.get(
                "fsl_tractography_aux_inputs"
            ):
                providers.add(
                    str(
                        provider_cfg.get("fsl_tractography")
                        or provider_cfg.get("default")
                        or "fsl"
                    )
                )
        if processing_level == "hcp_preprocessed" and preprocessed_applicable:
            providers.add("fsl")
        if not configured and providers:
            providers = {
                path.name[len("mean_b0_brain_mask_") : -len(".nii.gz")]
                for path in root.glob("masks/mean_b0_brain_mask_*.nii.gz")
            }
        brain_masks.extend(
            root / f"masks/mean_b0_brain_mask_{name}.nii.gz"
            for name in sorted(providers)
        )
        if synthstrip_validation_applicable:
            synthstrip_relpaths = (config.get("pipeline_settings") or {}).get(
                "synthstrip_validation_relpaths", []
            )
            brain_masks.extend(
                root / f"synthstrip/{relpath}_mask.nii.gz"
                for relpath in synthstrip_relpaths
            )
        for index, mask in enumerate(brain_masks):
            relative = _relative(mask, root)
            try:
                reference = mean_b0 if "mean_b0" in mask.name else None
                metrics, _, positive = _mask_metrics(
                    mask, reference=reference, affine_tolerance=affine_tolerance
                )
                if reference is not None:
                    reference_image, _ = _nifti_header(reference)
                    spatial_voxels = math.prod(reference_image.shape[:3])
                    metrics["brain_fraction"] = metrics["voxel_count"] / spatial_voxels
                    minimum_pair = _pair_dict(config, "brain_mask_min_fraction")
                    maximum_pair = _pair_dict(config, "brain_mask_max_fraction")
                    status = max(
                        _threshold_status(
                            metrics["brain_fraction"], minimum_pair, direction="min"
                        ),
                        _threshold_status(
                            metrics["brain_fraction"], maximum_pair, direction="max"
                        ),
                        key=lambda item: _STATUS_RANK[item],
                    )
                else:
                    status = "PASS"
                checks.append(
                    _check(
                        f"brain_mask.{index}",
                        status,
                        "Brain mask is binary, nonempty and on the expected grid.",
                        metrics=metrics,
                        artifacts=[relative],
                    )
                )
                del positive
            except (OSError, SubjectQcError) as exc:
                checks.append(
                    _check(
                        f"brain_mask.{index}",
                        "FAIL",
                        str(exc),
                        artifacts=[relative],
                        remediation="Re-run the configured brain-extraction provider.",
                    )
                )
        sections.append(_section("brain_extraction", checks))

    registration_state = _stage_state(
        applicable=registration_applicable, level=1, boundary=boundary
    )
    backends = {
        match.group(1)
        for path in registration_roles
        if (match := re.search(r"_DWI_(ants|fsl|fs)(?:_|\.)", path.name))
    }
    if registration_state != "ACTIVE":
        sections.append(_stage_placeholder("registration", registration_state))
    else:
        checks = []
        if not configured and "fs" in backends:
            config = {**config, "mask_registration_fs": _fs_registration_from_files(root)}
            checks.append(
                _check(
                    "registration.configuration",
                    "NOT_APPLICABLE",
                    "No run configuration: FreeSurfer registration settings were taken from the products found.",
                )
            )
        inventory = _registration_inventory(backends, root, config)
        for backend, paths in inventory.items():
            for index, path in enumerate(paths):
                checks.append(
                    _artifact_check(
                        f"registration.{backend}.{index}",
                        path,
                        root,
                        label=f"{backend} registration artifact",
                    )
                )
        nmi_pairs = []
        if "ants" in backends:
            nmi_pairs.append(
                (
                    "ants_t1_to_dwi",
                    root / "masks_dwi/T12DWI_ants_Warped.nii.gz",
                    mean_b0,
                )
            )
        if "fsl" in backends:
            nmi_pairs.append(
                (
                    "fsl_dwi_to_t1",
                    root / "masks_dwi/DWI2T1_fsl.nii.gz",
                    root / "masks/T1_debiased.nii.gz",
                )
            )
        if "fs" in backends:
            fs_backend = str(
                (config.get("mask_registration_fs") or {}).get(
                    "t1_to_dwi_backend", "fsl"
                )
            )
            nmi_pairs.append(
                (
                    "fs_mni_to_t1",
                    root / "masks/MNI_in_T1_fs.nii.gz",
                    root / "masks/T1_debiased.nii.gz",
                )
            )
            fs_moving, fs_fixed = {
                "fsl": (
                    root / "masks_dwi/DWI2T1_fsl.nii.gz",
                    root / "masks/T1_debiased.nii.gz",
                ),
                "ants": (root / "masks_dwi/T12DWI_ants_Warped.nii.gz", mean_b0),
                "fs": (root / "masks_dwi/T1_in_DWI_fs.nii.gz", mean_b0),
            }[fs_backend]
            nmi_pairs.append((f"fs_t1_to_dwi_{fs_backend}", fs_moving, fs_fixed))
        for name, moving, fixed in nmi_pairs:
            try:
                nmi = _normalized_mutual_information(
                    moving,
                    fixed,
                    affine_tolerance=affine_tolerance,
                )
                pair = _pair_dict(config, "registration_min_nmi")
                status = _threshold_status(nmi, pair, direction="min")
                checks.append(
                    _check(
                        f"registration.nmi.{name}",
                        status,
                        "Registration similarity was measured in the produced space.",
                        metrics={"normalized_mutual_information": nmi},
                        thresholds=pair,
                        artifacts=[_relative(moving, root), _relative(fixed, root)],
                    )
                )
            except (OSError, SubjectQcError) as exc:
                checks.append(_check(f"registration.nmi.{name}", "FAIL", str(exc)))
        sections.append(_section("registration", checks))

    masks_state = _stage_state(
        applicable=bool(registration_roles), level=1, boundary=boundary
    )
    dwi_brain = next(
        (path for path in brain_masks if "mean_b0" in path.name and path.is_file()),
        None,
    )
    if masks_state != "ACTIVE":
        sections.append(_stage_placeholder("registered_masks", masks_state))
    else:
        checks = []
        mask_paths = roles.get("registered_seed_masks", []) + roles.get(
            "registered_target_masks", []
        )
        for index, mask in enumerate(mask_paths):
            relative = _relative(mask, root)
            try:
                metrics, _, _ = _mask_metrics(
                    mask,
                    reference=mean_b0,
                    brain_mask=dwi_brain,
                    affine_tolerance=affine_tolerance,
                )
                overlap = metrics.get("brain_overlap_fraction")
                status = "PASS"
                pair = _pair_dict(config, "registered_mask_min_brain_overlap_fraction")
                if overlap is not None:
                    status = _threshold_status(float(overlap), pair, direction="min")
                asset_name = f"registered-mask-{index + 1:04d}.png"
                asset = assets / asset_name
                try:
                    _make_overlay(mean_b0, mask, asset)
                    metrics["overlay"] = f"assets/{asset_name}"
                except (
                    Exception
                ) as exc:  # presentation failure must not hide mask evidence
                    metrics["overlay_error"] = str(exc)
                    status = "WARNING" if status == "PASS" else status
                checks.append(
                    _check(
                        f"registered_mask.{index + 1}",
                        status,
                        "Registered mask is binary, nonempty and aligned to the DWI grid.",
                        metrics=metrics,
                        thresholds={"brain_overlap_fraction": pair},
                        artifacts=[relative],
                    )
                )
            except (OSError, SubjectQcError) as exc:
                checks.append(
                    _check(
                        f"registered_mask.{index + 1}",
                        "FAIL",
                        str(exc),
                        artifacts=[relative],
                        remediation="Inspect registration transforms and the source atlas mask.",
                    )
                )
        sections.append(_section("registered_masks", checks))

    ventricle_state = _stage_state(
        applicable=bool(roles.get("registered_seed_masks")), level=1, boundary=boundary
    )
    if ventricle_state != "ACTIVE":
        sections.append(_stage_placeholder("ventricle_correction", ventricle_state))
    else:
        checks = []
        atropos = root / "masks/Atropos_CSF_selection.json"
        if "ants" in backends:
            try:
                value = json.loads(atropos.read_text(encoding="utf-8"))
                status = "WARNING" if value.get("status") == "warning" else "PASS"
                checks.append(
                    _check(
                        "ventricle.atropos_csf",
                        status,
                        f"Atropos selected class {value.get('selected_class_index')} using measurable intensity and spatial evidence.",
                        metrics={
                            "selected_class_index": value.get("selected_class_index"),
                            "selection_method": value.get("selection_method"),
                            "warnings": value.get("warnings", []),
                        },
                        artifacts=[_relative(atropos, root)],
                    )
                )
            except (OSError, json.JSONDecodeError) as exc:
                checks.append(
                    _check(
                        "ventricle.atropos_csf",
                        "FAIL" if configured else "NOT_APPLICABLE",
                        f"Atropos CSF selection evidence is unavailable: {exc}"
                        if configured
                        else "No Atropos CSF selection and no run configuration, so the producing step cannot be confirmed.",
                        artifacts=[_relative(atropos, root)],
                    )
                )
        for index, corrected in enumerate(roles.get("registered_seed_masks", [])):
            thresholded = Path(
                str(corrected).replace("_corrected.nii.gz", "_thr.nii.gz")
            )
            relative = _relative(corrected, root)
            try:
                import numpy as np

                corrected_image, _ = _nifti_header(corrected)
                thresholded_image, _ = _nifti_header(thresholded)
                corrected_data = np.asarray(corrected_image.dataobj) > 0
                thresholded_data = np.asarray(thresholded_image.dataobj) > 0
                if corrected_data.shape != thresholded_data.shape or np.any(
                    corrected_data & ~thresholded_data
                ):
                    raise SubjectQcError(
                        "Corrected seed is not a subset of its thresholded seed"
                    )
                before = int(np.count_nonzero(thresholded_data))
                after = int(np.count_nonzero(corrected_data))
                if before < 1 or after < 1:
                    raise SubjectQcError("Pre- or post-correction seed is empty")
                retained = after / before
                pair = _pair_dict(
                    config, "ventricle_correction_min_retained_seed_fraction"
                )
                status = _threshold_status(retained, pair, direction="min")
                if before == after and status == "PASS":
                    status = "WARNING"
                    summary = "Ventricle correction retained the complete seed; verify that zero removal is anatomically expected."
                else:
                    summary = "Corrected seed is a nonempty subset of the pre-correction seed."
                checks.append(
                    _check(
                        f"ventricle.seed.{index + 1}",
                        status,
                        summary,
                        metrics={
                            "pre_correction_voxels": before,
                            "post_correction_voxels": after,
                            "removed_voxels": before - after,
                            "retained_fraction": retained,
                        },
                        thresholds=pair,
                        artifacts=[_relative(thresholded, root), relative],
                    )
                )
            except (OSError, SubjectQcError) as exc:
                checks.append(
                    _check(
                        f"ventricle.seed.{index + 1}",
                        "FAIL",
                        str(exc),
                        artifacts=[relative],
                        remediation="Re-run ventricle correction from the thresholded seed and verified ventricular mask.",
                    )
                )
        sections.append(_section("ventricle_correction", checks))

    mrtrix_model_paths = list(roles.get("mrtrix_tractography_model", []))
    mrtrix_applicable = mrtrix_model_applicable
    if "5tt_mrtrix" in stages:
        mrtrix_model_paths.extend([root / "fod/5TT_dwi.mif", root / "fod/gmwmSeed.mif"])
    if "multishell_fod_mrtrix" in stages:
        mrtrix_model_paths.extend(
            [
                root / "fod/wm_fod_norm.mif",
                root / "fod/gm_fod_norm.mif",
                root / "fod/csf_fod_norm.mif",
            ]
        )
    if "singleshell_fod_mrtrix" in stages:
        mrtrix_model_paths.append(root / "fod/wm_fod_norm.mif")
    mrtrix_model_paths = list(dict.fromkeys(mrtrix_model_paths))
    mrtrix_state = _stage_state(
        applicable=mrtrix_applicable, level=2, boundary=boundary
    )
    if mrtrix_state != "ACTIVE":
        sections.append(_stage_placeholder("fod_5tt_act", mrtrix_state))
    else:
        checks = []
        valid_sh_counts = {
            (maximum_order + 1) * (maximum_order + 2) // 2
            for maximum_order in range(2, 22, 2)
        }
        for index, path in enumerate(mrtrix_model_paths, start=1):
            check = _artifact_check(
                f"mrtrix_model.{index}",
                path,
                root,
                label="MRtrix ACT/model artifact",
            )
            shape = check.get("metrics", {}).get("shape", [])
            if (
                check["status"] == "PASS"
                and path.name == "5TT_dwi.mif"
                and (len(shape) != 4 or shape[3] != 5)
            ):
                check = _check(
                    f"mrtrix_model.{index}",
                    "FAIL",
                    "5TT_dwi.mif must contain exactly five tissue volumes.",
                    metrics=check["metrics"],
                    artifacts=[_relative(path, root)],
                    remediation="Rebuild the 5TT image and its DWI registration.",
                )
            if (
                check["status"] == "PASS"
                and path.name == "wm_fod_norm.mif"
                and (len(shape) != 4 or shape[3] not in valid_sh_counts)
            ):
                check = _check(
                    f"mrtrix_model.{index}",
                    "FAIL",
                    "Normalized WM FOD does not have a valid symmetric spherical-harmonic coefficient count.",
                    metrics=check["metrics"],
                    artifacts=[_relative(path, root)],
                    remediation="Re-run the resolved single- or multishell FOD route.",
                )
            checks.append(check)
        tt5_nifti = root / "fod/5TT_dwi.nii.gz"
        if tt5_nifti.is_file():
            try:
                import numpy as np

                image, header = _nifti_header(tt5_nifti)
                data = np.asarray(image.dataobj, dtype=float)
                if data.ndim != 4 or data.shape[3] != 5:
                    raise SubjectQcError(
                        f"5TT DWI image must contain five tissue volumes, found shape {tuple(data.shape)}"
                    )
                non_finite = int(np.count_nonzero(~np.isfinite(data)))
                if non_finite:
                    raise SubjectQcError(
                        f"5TT DWI image has {non_finite} non-finite value(s)"
                    )
                lowest = float(data.min())
                if lowest < -FIVE_TISSUE_NEGATIVE_TOLERANCE:
                    raise SubjectQcError(
                        f"5TT DWI image has negative tissue values (lowest {lowest:g}, "
                        f"tolerance {FIVE_TISSUE_NEGATIVE_TOLERANCE:g})"
                    )
                tissue_sum = np.clip(data, 0, None).sum(axis=3)
                support = tissue_sum > 1e-6
                if not np.any(support):
                    raise SubjectQcError("5TT DWI image has no tissue support")
                deviation = (
                    float(np.max(np.abs(tissue_sum[support] - 1)))
                    if np.any(support)
                    else 0.0
                )
                pair = _pair_dict(config, "five_tissue_max_sum_deviation")
                status = _threshold_status(deviation, pair, direction="max")
                checks.append(
                    _check(
                        "mrtrix_model.5tt",
                        status,
                        "5TT contains five finite nonnegative tissue volumes.",
                        metrics={
                            **header,
                            "support_voxels": int(np.count_nonzero(support)),
                            "maximum_tissue_sum_deviation": deviation,
                        },
                        thresholds=pair,
                        artifacts=[_relative(tt5_nifti, root)],
                    )
                )
            except SubjectQcError as exc:
                checks.append(
                    _check(
                        "mrtrix_model.5tt",
                        "FAIL",
                        str(exc),
                        artifacts=[_relative(tt5_nifti, root)],
                    )
                )
        sections.append(_section("fod_5tt_act", checks))

    fsl_model_paths = list(roles.get("fsl_tractography_model", []))
    bedpost_applicable = fsl_model_applicable
    bedpost_state = _stage_state(
        applicable=bedpost_applicable, level=2, boundary=boundary
    )
    if bedpost_state != "ACTIVE":
        sections.append(_stage_placeholder("bedpostx", bedpost_state))
    else:
        if not fsl_model_paths:
            selected_dir = (
                "bedpostx_cpu" if "bedpostx_cpu" in stages else "bedpostx_gpu"
            )
            fsl_model_paths = [root / selected_dir]
        checks = []
        for index, artifact in enumerate(fsl_model_paths, start=1):
            relative = _relative(artifact, root)
            try:
                _generic_artifact(artifact)
                if artifact.name == "hcp_bedpostx_reuse.json":
                    try:
                        receipt = json.loads(artifact.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        raise SubjectQcError(
                            "BedpostX reuse provenance is not valid JSON"
                        ) from exc
                    if not isinstance(receipt, Mapping):
                        raise SubjectQcError(
                            "BedpostX reuse provenance root must be an object"
                        )
                    receipt_files = receipt.get("files")
                    required_receipt_files = {
                        "nodif_brain_mask",
                        *(
                            f"merged_{prefix}{fibre}samples"
                            for fibre in range(1, 4)
                            for prefix in ("th", "ph", "f")
                        ),
                    }
                    if (
                        receipt.get("kind") != "hcp_bedpostx"
                        or str(receipt.get("subject")) != str(subject)
                        or not isinstance(receipt_files, Mapping)
                    ):
                        raise SubjectQcError(
                            "BedpostX reuse provenance identity is invalid"
                        )
                    missing_receipt_files = sorted(
                        required_receipt_files - set(receipt_files)
                    )
                    invalid_receipt_files = sorted(
                        name
                        for name in required_receipt_files & set(receipt_files)
                        if not isinstance(receipt_files[name], Mapping)
                        or re.fullmatch(
                            r"[0-9a-f]{64}",
                            str(receipt_files[name].get("sha256", "")),
                        )
                        is None
                        or not isinstance(
                            receipt_files[name].get("size_bytes"), int
                        )
                        or isinstance(receipt_files[name].get("size_bytes"), bool)
                        or receipt_files[name]["size_bytes"] <= 0
                    )
                    if missing_receipt_files or invalid_receipt_files:
                        raise SubjectQcError(
                            "BedpostX reuse provenance inventory is incomplete or invalid: "
                            f"missing={missing_receipt_files}, invalid={invalid_receipt_files}"
                        )
                    checks.append(
                        _check(
                            f"bedpostx.{index}",
                            "PASS",
                            "BedpostX reuse provenance identifies a complete hashed model inventory.",
                            metrics={
                                "kind": "hcp_bedpostx",
                                "required_file_count": len(required_receipt_files),
                            },
                            artifacts=[relative],
                        )
                    )
                    continue
                if not artifact.is_dir():
                    raise SubjectQcError(
                        f"Expected BedpostX model directory: {artifact}"
                    )
                required = [artifact / "nodif_brain_mask.nii.gz"]
                fibre_indices = sorted(
                    {
                        int(match.group(1))
                        for path in artifact.glob("merged_f*samples.nii.gz")
                        if (
                            match := re.fullmatch(
                                r"merged_f(\d+)samples\.nii\.gz", path.name
                            )
                        )
                    }
                )
                if not fibre_indices:
                    raise SubjectQcError(
                        "BedpostX has no merged fibre sample inventory"
                    )
                for fibre in fibre_indices:
                    required.extend(
                        artifact / f"merged_{prefix}{fibre}samples.nii.gz"
                        for prefix in ("th", "ph", "f")
                    )
                missing = [path.name for path in required if not path.is_file()]
                if missing:
                    raise SubjectQcError(f"BedpostX inventory is incomplete: {missing}")
                for path in required:
                    _nifti_header(path)
                checks.append(
                    _check(
                        f"bedpostx.{index}",
                        "PASS",
                        "BedpostX contains a complete, readable fibre-sample inventory.",
                        metrics={
                            "fibre_count": len(fibre_indices),
                            "required_file_count": len(required),
                        },
                        artifacts=[relative],
                    )
                )
            except (OSError, SubjectQcError) as exc:
                checks.append(
                    _check(
                        f"bedpostx.{index}",
                        "FAIL",
                        str(exc),
                        artifacts=[relative],
                        remediation="Recompute or re-import the complete BedpostX directory.",
                    )
                )
        sections.append(_section("bedpostx", checks))

    tract_paths = roles.get("tractography_runs", [])
    tract_state = _stage_state(applicable=bool(tract_paths), level=3, boundary=boundary)
    if tract_state != "ACTIVE":
        sections.append(_stage_placeholder("tractography", tract_state))
    else:
        checks = []
        receipt_paths = [
            path
            for path in tract_paths
            if path.name.startswith("artifact_validation") and path.suffix == ".json"
        ]
        direct_artifacts = [path for path in tract_paths if path not in receipt_paths]
        if not receipt_paths:
            checks.append(
                _check(
                    "tractography.semantic_receipt",
                    "FAIL",
                    "Configured tractography outputs lack a semantic validation receipt.",
                    remediation="Run the shared tractography artifact validator.",
                )
            )
        for index, artifact in enumerate(direct_artifacts, start=1):
            checks.append(
                _artifact_check(
                    f"tractography.artifact.{index}",
                    artifact,
                    root,
                    label="tractography artifact",
                )
            )
        for index, receipt in enumerate(receipt_paths, start=1):
            relative = _relative(receipt, root)
            try:
                value = json.loads(receipt.read_text(encoding="utf-8"))
                if value.get(
                    "schema_version"
                ) != "neurosnake.artifact-validation.v1" or value.get("status") not in {
                    "passed",
                    "passed_with_warnings",
                }:
                    raise SubjectQcError(
                        "Unsupported or non-passing tractography receipt"
                    )
                metrics = dict(value.get("metrics") or {})
                engine = value.get("engine")
                pair: dict[str, float | None] = {}
                if engine == "mrtrix":
                    accepted = float(metrics.get("accepted_seed_count", 0))
                    streamlines = float(metrics.get("streamline_count", 0))
                    if accepted <= 0 or streamlines <= 0:
                        raise SubjectQcError(
                            "MRtrix receipt has no accepted seeds or streamlines"
                        )
                    acceptance = streamlines / accepted
                    metrics["acceptance_fraction"] = acceptance
                    pair = _pair_dict(config, "tractography_min_acceptance_fraction")
                    status = _threshold_status(acceptance, pair, direction="min")
                elif engine == "fsl":
                    if (
                        float(metrics.get("waytotal", 0)) <= 0
                        or float(metrics.get("target_hit_voxels", 0)) <= 0
                    ):
                        raise SubjectQcError(
                            "ProbtrackX receipt has no positive waytotal or target hits"
                        )
                    status = "PASS"
                else:
                    raise SubjectQcError(
                        f"Unsupported tractography engine in receipt: {engine!r}"
                    )
                if value.get("status") == "passed_with_warnings" and status == "PASS":
                    status = "WARNING"
                checks.append(
                    _check(
                        f"tractography.{index}",
                        status,
                        "Semantic tractography evidence proves a nonempty result and target hits.",
                        metrics=metrics,
                        thresholds=pair,
                        artifacts=[relative],
                    )
                )
            except (OSError, json.JSONDecodeError, SubjectQcError) as exc:
                checks.append(
                    _check(
                        f"tractography.{index}",
                        "FAIL",
                        str(exc),
                        artifacts=[relative],
                        remediation="Re-run the exact tractography cell and its semantic validator.",
                    )
                )
        sections.append(_section("tractography", checks))

    probability_paths = roles.get("target_parcellation_evaluation", [])
    probability_applicable = bool(probability_paths) or bool(
        (config.get("connectivity_parcellation") or {}).get("enabled", False)
    )
    probability_state = _stage_state(
        applicable=probability_applicable, level=5, boundary=boundary
    )
    if probability_state != "ACTIVE":
        sections.append(
            _stage_placeholder("probability_uncertainty", probability_state)
        )
    else:
        sections.append(
            _section(
                "probability_uncertainty",
                [
                    _probability_directory_check(path, root, config)
                    for path in probability_paths
                ],
            )
        )

    if workflow_failure and not any(roles.values()):
        _mark_uninventoried(sections)
    _merge_stage_evidence(sections, root, plan)
    sections.sort(
        key=lambda item: _SECTION_ORDER.index(item["id"])
        if item["id"] in _SECTION_ORDER
        else len(_SECTION_ORDER)
    )

    section_statuses = [section["status"] for section in sections]
    partial = boundary in _BOUNDARY_LEVEL
    if "FAIL" in section_statuses:
        overall = "FAIL"
    elif "WARNING" in section_statuses or partial:
        overall = "WARNING"
    else:
        overall = "PASS"
    counts = {
        state: sum(
            check["status"] == state
            for section in sections
            for check in section["checks"]
        )
        for state in SUBJECT_QC_STATES
    }
    report = {
        "schema_version": SUBJECT_QC_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "subject": str(subject),
        "provider": provider,
        "processing_level": processing_level,
        "policy": str(
            (config.get("quality_control") or {}).get("policy", "general_research_v1")
        ),
        "execution_scope": dict(execution_scope),
        "selected_target_count": len(selected),
        "overall_status": overall,
        "summary": counts,
        "sections": sections,
        "artifacts": {
            "json": json_path.name,
            "html": html_path.name,
            "assets": "assets/",
        },
        "report_version": 2,
        "configuration": _configuration_summary(config),
        "configuration_recorded": configured,
        "run": dict(run_record) if run_record else None,
    }
    report["overview"] = _overview(sections, run_record)
    _atomic_json(json_path, report)
    _atomic_text(html_path, render_subject_qc_html(report))
    return report


def _mark_uninventoried(sections: list[dict[str, Any]]) -> None:
    """Without a QC plan, a failed run cannot tell 'not configured' apart."""

    for section in sections:
        checks = section.get("checks") or []
        if (
            len(checks) == 1
            and str(checks[0].get("id", "")).endswith(".state")
            and checks[0].get("status") == "NOT_APPLICABLE"
        ):
            section["checks"] = [
                _check(
                    f"{section['id']}.state",
                    "NOT_RUN",
                    "Not inventoried: the workflow failed before the QC plan was written.",
                )
            ]
            section["status"] = "NOT_RUN"


def _merge_stage_evidence(
    sections: list[dict[str, Any]],
    root: Path,
    plan: Mapping[str, Any] | None,
) -> None:
    from .stage_qc import STAGES, load_stage_evidence

    evidence = load_stage_evidence(root)
    applicable = set((plan or {}).get("stages") or [])
    by_id = {section["id"]: section for section in sections}
    for stage, (label, section_id) in STAGES.items():
        record = evidence.get(stage)
        section = by_id.get(section_id)
        if section is None:
            if record is None and stage not in applicable:
                continue
            section = {"id": section_id, "label": label, "status": "NOT_RUN", "checks": []}
            sections.append(section)
            by_id[section_id] = section
        checks = section.setdefault("checks", [])
        placeholder = len(checks) == 1 and str(checks[0].get("id", "")).endswith(".state")
        if record is None:
            if not checks and stage in applicable:
                checks.append(
                    _check(
                        f"{section_id}.evidence",
                        "NOT_RUN",
                        "Stage evidence is not available: the stage did not finish in this attempt.",
                    )
                )
            section["status"] = _reduce_status(checks)
            continue
        if placeholder and record.get("status") in {"PASS", "WARNING", "FAIL"}:
            checks.clear()
        checks.extend(dict(item) for item in record.get("checks") or [])
        errors = record.get("presentation_errors") or []
        if errors:
            checks.append(
                _check(
                    f"{section_id}.figures",
                    "WARNING",
                    "Some figures could not be rendered: " + "; ".join(errors)[:600],
                )
            )
        if not checks or all(item.get("status") == "NOT_RUN" for item in checks):
            if record.get("status") == "PASS":
                checks.append(
                    _check(
                        f"{section_id}.evidence",
                        "PASS",
                        "Stage products were read, measured and visualised.",
                    )
                )
        section["figures"] = list(record.get("figures") or [])
        section["values"] = list(record.get("values") or [])
        section["links"] = list(record.get("links") or [])
        section["headline"] = str(record.get("headline") or "")
        section["evidence_generated_at"] = record.get("generated_at")
        section["status"] = _reduce_status(checks)


def _configuration_summary(config: Mapping[str, Any]) -> dict[str, Any]:
    wta = (config.get("WTA_tractography") or {}).get("engines") or {}
    engines = sorted(
        name for name, value in wta.items() if isinstance(value, Mapping) and value.get("enabled")
    )
    containers = {
        str(key): Path(str(value)).name
        for key, value in (config.get("singularity") or {}).items()
        if isinstance(value, str) and value.endswith(".sif")
    }
    return {
        "connectivity_weighting": config.get("connectivity_weighting"),
        "enabled_stages": sorted(_flatten_stages(config.get("enabled_stages") or [])),
        "tractography_engines": engines,
        "hemispheres": list((config.get("pipeline_settings") or {}).get("hemispheres") or []),
        "compartments": list((config.get("pipeline_settings") or {}).get("compartments") or []),
        "containers": containers,
    }


def _overview(
    sections: Sequence[Mapping[str, Any]],
    run_record: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    stages = ((run_record or {}).get("log") or {}).get("stages") or {}
    rows = []
    for section in sections:
        status = str(section.get("status"))
        run_stage = _SECTION_RUN_STAGE.get(str(section["id"]), str(section["id"]))
        summary = stages.get(run_stage)
        aimed = status != "NOT_APPLICABLE"
        if not aimed:
            ran = "—"
        elif summary is None:
            ran = "not run" if status == "NOT_RUN" else "up to date"
        elif summary.get("failed"):
            ran = "failed"
        elif summary.get("incomplete"):
            ran = "interrupted"
        elif summary.get("finished"):
            ran = f"done ({summary['finished']} job{'s' if summary['finished'] != 1 else ''})"
        elif summary.get("planned"):
            ran = "not reached"
        else:
            ran = "up to date"
        rows.append(
            {
                "section": section["id"],
                "label": section.get("label"),
                "aimed": aimed,
                "ran": ran,
                "status": status,
                "headline": section.get("headline", ""),
                "seconds": (summary or {}).get("seconds"),
            }
        )
    return rows


_REPORT_CSS = """
:root{--pass:#137333;--warn:#9a6700;--fail:#b42318;--muted:#667085;--line:#d0d5dd;--paper:#fff;--ink:#101828}
body{font:15px/1.45 system-ui,sans-serif;color:var(--ink);background:#f2f4f7;margin:0}main{max-width:1500px;margin:auto;padding:24px}
header,section{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:18px}
h1,h2,h3{margin-top:0}h3{font-size:15px;margin:14px 0 6px}table{width:100%;border-collapse:collapse}
th,td{text-align:left;vertical-align:top;border-top:1px solid var(--line);padding:7px 9px}th{font-size:13px;color:var(--muted)}
.badge{display:inline-block;border-radius:999px;padding:2px 8px;font-weight:700;font-size:12px;background:#e4e7ec;white-space:nowrap}
.PASS{color:var(--pass);background:#dcfae6}.WARNING{color:var(--warn);background:#fef0c7}.FAIL{color:var(--fail);background:#fee4e2}
.NOT_RUN,.NOT_APPLICABLE{color:var(--muted)}.headline{color:var(--muted);margin:-6px 0 10px}
code,pre{font-family:ui-monospace,monospace;font-size:12px}pre{white-space:pre-wrap;max-width:60rem}.remediation{color:var(--fail)}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:14px;margin:10px 0;align-items:start}
figure{margin:0;background:#000;border-radius:8px;padding:6px}figure img{width:100%;height:auto;display:block;border-radius:4px}
figcaption{color:#d0d5dd;font-size:12px;padding:6px 2px 0}.values td:first-child{width:45%}.muted{color:var(--muted)}
nav a{margin-right:10px;font-size:13px}details summary{cursor:pointer;color:#344054}.kv td:first-child{width:220px;color:var(--muted)}
"""


def render_subject_qc_html(report: Mapping[str, Any]) -> str:
    """Render a dependency-free, local HTML view of a subject record."""

    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    def badge(status: Any) -> str:
        return f'<span class="badge {esc(status)}">{esc(status)}</span>'

    def fmt_seconds(value: Any) -> str:
        if not value:
            return ""
        value = float(value)
        if value >= 3600:
            return f"{value / 3600:.1f} h"
        if value >= 60:
            return f"{value / 60:.1f} min"
        return f"{value:.0f} s"

    overview_rows = []
    for row in report.get("overview") or []:
        overview_rows.append(
            "<tr>"
            f'<td><a href="#{esc(row["section"])}">{esc(row["label"])}</a></td>'
            f"<td>{'yes' if row.get('aimed') else '<span class=muted>no</span>'}</td>"
            f"<td>{esc(row.get('ran', ''))}</td>"
            f"<td>{badge(row.get('status'))}</td>"
            f"<td>{esc(row.get('headline') or '')}</td>"
            f"<td>{esc(fmt_seconds(row.get('seconds')))}</td>"
            "</tr>"
        )
    overview = (
        '<section id="overview"><h2>Overview</h2>'
        "<table><thead><tr><th>Stage</th><th>Aimed</th><th>Ran (this attempt)</th>"
        "<th>State</th><th>Key values</th><th>Time</th></tr></thead><tbody>"
        + "".join(overview_rows)
        + "</tbody></table></section>"
    )

    run = report.get("run") or {}
    attempt = run.get("attempt") or {}
    log = run.get("log") or {}
    if run:
        kv = []
        for label, key in (
            ("Attempt", "attempt_id"),
            ("Status", "status"),
            ("Exit code", "exit_code"),
            ("Started", "started_at"),
            ("Finished", "finished_at"),
            ("Release version", "release_version"),
            ("Git commit", "git_commit"),
            ("Profile", "profile"),
        ):
            value = attempt.get(key)
            if key == "git_commit" and not value:
                value = "not recorded (not a git clone)"
            if value not in (None, ""):
                kv.append(f"<tr><td>{esc(label)}</td><td>{esc(value)}</td></tr>")
        if attempt.get("duration_seconds"):
            kv.append(f"<tr><td>Duration</td><td>{esc(fmt_seconds(attempt['duration_seconds']))}</td></tr>")
        if attempt.get("config_layers"):
            kv.append(
                "<tr><td>Config layers</td><td>"
                + "<br>".join(esc(item) for item in attempt["config_layers"])
                + "</td></tr>"
            )
        identity = run.get("identity") or {}
        if identity.get("masks") is not None:
            kv.append(
                f"<tr><td>Masks</td><td>{esc(identity['masks'])} entries; combined SHA-256 "
                f"<code>{esc(identity.get('masks_sha256') or 'not recorded')}</code></td></tr>"
            )
        for label, key in (("Python", "python"), ("Snakemake", "snakemake")):
            if identity.get(key):
                kv.append(f"<tr><td>{label}</td><td>{esc(identity[key])}</td></tr>")
        if log.get("planned_total") is not None:
            kv.append(f"<tr><td>Planned jobs (all subjects)</td><td>{esc(log['planned_total'])}</td></tr>")
        failure = log.get("first_failure")
        if failure:
            kv.append(
                f"<tr><td>First failure</td><td><code>{esc(failure['rule'])}</code> "
                f"(stage {esc(failure['stage'])})</td></tr>"
            )
        if log.get("exception_classes"):
            kv.append(
                f"<tr><td>Exception classes</td><td>{esc(', '.join(log['exception_classes']))}</td></tr>"
            )
        rule_rows = "".join(
            "<tr>"
            f"<td><code>{esc(item['rule'])}</code></td><td>{esc(item['stage'])}</td>"
            f"<td>{esc(item.get('planned') if item.get('planned') is not None else '')}</td>"
            f"<td>{esc(item['finished'])}</td><td>{esc(item['failed'])}</td>"
            f"<td>{esc(item['state'])}</td><td>{esc(fmt_seconds(item.get('seconds')))}</td>"
            "</tr>"
            for item in log.get("rules") or []
        )
        run_html = (
            '<section id="run"><h2>Run: aimed vs executed</h2>'
            f'<table class="kv"><tbody>{"".join(kv)}</tbody></table>'
            + _run_identity_tables(run)
            + (
                "<details><summary>Per-rule jobs</summary><table><thead><tr><th>Rule</th><th>Stage</th>"
                "<th>Planned (all subjects)</th><th>Finished</th><th>Failed</th><th>State</th>"
                f"<th>Time</th></tr></thead><tbody>{rule_rows}</tbody></table></details>"
                if rule_rows
                else ""
            )
            + "</section>"
        )
    else:
        run_html = (
            '<section id="run"><h2>Run: aimed vs executed</h2><p class="muted">'
            "The attempt record is added by <code>neurosnake run</code> when the attempt finishes "
            "(or by <code>neurosnake report --rebuild-qc</code>).</p></section>"
        )

    configuration = report.get("configuration") or {}
    config_rows = []
    for label, key in (
        ("Connectivity weighting", "connectivity_weighting"),
        ("Tractography engines", "tractography_engines"),
        ("Hemispheres", "hemispheres"),
        ("Compartments", "compartments"),
        ("Enabled stages", "enabled_stages"),
    ):
        value = configuration.get(key)
        if value:
            text = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
            config_rows.append(f"<tr><td>{esc(label)}</td><td>{esc(text)}</td></tr>")
    containers = configuration.get("containers") or {}
    if containers:
        config_rows.append(
            "<tr><td>Containers</td><td>"
            + "<br>".join(f"{esc(k)}: {esc(v)}" for k, v in sorted(containers.items()))
            + "</td></tr>"
        )
    config_html = (
        '<section id="configuration"><h2>Configuration (what the run aimed to do)</h2>'
        f'<table class="kv"><tbody>{"".join(config_rows)}'
        f'<tr><td>Execution scope</td><td>{esc((report.get("execution_scope") or {}).get("boundary", "configured_outputs"))}</td></tr>'
        f'<tr><td>QC policy</td><td>{esc(report.get("policy"))}</td></tr>'
        "</tbody></table></section>"
    )

    sections = []
    for section in report.get("sections") or []:
        rows = []
        legacy_images = []
        attention = False
        for check in section.get("checks") or []:
            metrics = check.get("metrics") or {}
            overlay = metrics.get("overlay")
            if overlay:
                legacy_images.append(
                    f'<figure><a href="{esc(overlay)}"><img loading="lazy" src="{esc(overlay)}" alt="{esc(check.get("id"))}"></a>'
                    f"<figcaption>{esc(check.get('id'))}</figcaption></figure>"
                )
            if check.get("status") in {"FAIL", "WARNING"}:
                attention = True
            artifacts = "<br>".join(esc(path) for path in check.get("artifacts") or [])
            metrics_text = esc(json.dumps(metrics, indent=2, sort_keys=True)) if metrics else ""
            threshold_text = esc(json.dumps(check.get("thresholds") or {}, indent=2, sort_keys=True))
            remediation = esc(check.get("remediation", ""))
            rows.append(
                "<tr>"
                f"<td>{badge(check['status'])}</td>"
                f"<td><code>{esc(check['id'])}</code><br>{esc(check['summary'])}"
                + (f"<p class=remediation>{remediation}</p>" if remediation else "")
                + "</td>"
                f"<td>{artifacts}</td>"
                f"<td><details><summary>Measurements</summary><pre>{metrics_text}</pre><pre>{threshold_text}</pre></details></td>"
                "</tr>"
            )
        figures = "".join(
            f'<figure><a href="{esc(item["path"])}"><img loading="lazy" src="{esc(item["path"])}" alt="{esc(item.get("caption", ""))}"></a>'
            f"<figcaption>{esc(item.get('caption', ''))}</figcaption></figure>"
            for item in section.get("figures") or []
        )
        values = "".join(
            f"<tr><td>{esc(item.get('label'))}</td><td>{esc(item.get('value'))} {esc(item.get('unit') or '')}</td>"
            f"<td class=muted>{esc(item.get('note') or '')}</td></tr>"
            for item in section.get("values") or []
        )
        links = " · ".join(
            f'<a href="{esc(item["path"])}">{esc(item["label"])}</a>' for item in section.get("links") or []
        )
        headline = section.get("headline") or ""
        sections.append(
            f'<section id="{esc(section["id"])}"><h2>{esc(section["label"])} {badge(section["status"])}</h2>'
            + (f'<p class="headline">{esc(headline)}</p>' if headline else "")
            + (f'<div class="gallery">{figures}</div>' if figures else "")
            + (f'<h3>Values</h3><table class="values"><tbody>{values}</tbody></table>' if values else "")
            + (f"<p>{links}</p>" if links else "")
            + f"<details{' open' if attention or not (figures or values) else ''}><summary>Checks ({len(rows)})</summary>"
            "<table><thead><tr><th>Status</th><th>Check</th><th>Artifacts</th><th>Evidence</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></details>"
            + (f'<div class="gallery">{"".join(legacy_images)}</div>' if legacy_images else "")
            + "</section>"
        )
    status = esc(report.get("overall_status", "FAIL"))
    summary = report.get("summary") or {}
    unconfigured_note = (
        ""
        if report.get("configuration_recorded", True)
        else '<p class="muted"><strong>Rebuilt without run configuration:</strong> checks that depend on '
        "the configuration are not applicable.</p>"
    )
    nav = " ".join(
        f'<a href="#{esc(section["id"])}">{esc(section["label"])}</a>' for section in report.get("sections") or []
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroSnake QC — {esc(report.get("subject"))}</title>
<style>{_REPORT_CSS}</style></head><body><main><header><h1>NeuroSnake subject QC</h1>
<p><strong>Subject:</strong> {esc(report.get("subject"))} &nbsp; <strong>Provider:</strong> {esc(report.get("provider"))}
&nbsp; <strong>Generated:</strong> {esc(report.get("generated_at"))}</p>
<p><span class="badge {status}">{status}</span> &nbsp; PASS {esc(summary.get("PASS", 0))} · WARNING {esc(summary.get("WARNING", 0))} · FAIL {esc(summary.get("FAIL", 0))} · NOT RUN {esc(summary.get("NOT_RUN", 0))}</p>
<p class="muted">Policy {esc(report.get("policy"))}; scope {esc((report.get("execution_scope") or {}).get("boundary", "configured_outputs"))}; schema {esc(report.get("schema_version"))}. Axial and coronal panels use neurological orientation (L on the left).</p>{unconfigured_note}
<nav><a href="#overview">Overview</a> <a href="#run">Run</a> <a href="#configuration">Configuration</a> {nav}</nav></header>
{overview}{run_html}{config_html}{"".join(sections)}</main></body></html>"""


def gate_subject_qc(
    report_path: str | Path, accepted_path: str | Path
) -> dict[str, Any]:
    """Preserve the report, then reject only an overall FAIL decision."""

    path = Path(report_path)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SubjectQcError(f"Cannot read subject QC report: {path}") from exc
    if report.get("schema_version") != SUBJECT_QC_SCHEMA:
        raise SubjectQcError("Unsupported subject QC schema")
    status = report.get("overall_status")
    if status not in {"PASS", "WARNING", "FAIL"}:
        raise SubjectQcError("Subject QC report has an invalid overall status")
    if status == "FAIL":
        raise SubjectQcError(
            f"Subject {report.get('subject')} failed mandatory QC; inspect {path}"
        )
    _atomic_text(
        accepted_path,
        json.dumps(
            {
                "schema_version": SUBJECT_QC_SCHEMA,
                "subject": report.get("subject"),
                "status": status,
                "report": str(path),
            },
            sort_keys=True,
        )
        + "\n",
    )
    return report


def collect_subject_qc(root: str | Path) -> dict[str, Any]:
    """Collect the fixed per-subject report locations under one output root."""

    base = Path(root)
    records: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    candidates = (
        sorted(base.glob("*/qc/subject-report/report.json")) if base.is_dir() else []
    )
    for path in candidates:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("schema_version") != SUBJECT_QC_SCHEMA:
                raise ValueError("unsupported schema")
            if value.get("overall_status") not in {"PASS", "WARNING", "FAIL"}:
                raise ValueError("invalid overall status")
            records.append({"path": str(path), **value})
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            invalid.append({"path": str(path), "error": str(exc)})
    counts = {
        state: sum(item.get("overall_status") == state for item in records)
        for state in ("PASS", "WARNING", "FAIL")
    }
    return {
        "schema_version": SUBJECT_QC_SCHEMA,
        "report_count": len(records),
        "invalid_report_count": len(invalid),
        "counts": counts,
        "invalid": invalid,
        "reports": records,
    }


_PLAN_CONFIG_KEYS = (
    "output_path",
    "quality_control",
    "input_data",
    "enabled_stages",
    "pipeline_settings",
    "dwi_preprocessing",
    "mask_registration_fs",
    "connectivity_parcellation",
    "connectivity_weighting",
    "WTA_tractography",
    "tensor_fit",
    "singularity",
)


def plan_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """The configuration subset the QC report needs (no credentials)."""

    subset = {key: config.get(key) for key in _PLAN_CONFIG_KEYS if key in config}
    singularity = subset.get("singularity")
    if isinstance(singularity, Mapping):
        subset["singularity"] = {
            key: value
            for key, value in singularity.items()
            if isinstance(value, str) and value.endswith(".sif")
        }
    return json.loads(json.dumps(subset, default=str))


def build_qc_plan(
    *,
    subject: str,
    subject_root: str | Path,
    config: Mapping[str, Any],
    input_manifest: Mapping[str, Any],
    expected_by_role: Mapping[str, Sequence[str | Path]],
    selected_targets: Sequence[str | Path],
    execution_scope: Mapping[str, Any],
    stage_inputs: Mapping[str, Sequence[str | Path]],
    source: str = "workflow",
) -> dict[str, Any]:
    """Everything needed to rebuild a subject report outside Snakemake."""

    return {
        "schema_version": QC_PLAN_SCHEMA,
        "source": source,
        "subject": str(subject),
        "subject_root": str(Path(subject_root)),
        "config": plan_config(config),
        "input_manifest": json.loads(json.dumps(dict(input_manifest), default=str)),
        "execution_scope": dict(execution_scope),
        "roles": {role: [str(item) for item in values] for role, values in expected_by_role.items()},
        "selected_targets": [str(item) for item in selected_targets],
        "stage_inputs": {stage: [str(item) for item in values] for stage, values in stage_inputs.items()},
        "stages": [stage for stage, values in stage_inputs.items() if values or stage == "input_gradients"],
    }


def qc_plan_path(subject_root: str | Path) -> Path:
    return Path(subject_root) / "qc/subject-report/plan.json"


def write_qc_plan(plan: Mapping[str, Any]) -> Path:
    # The timestamp lives only in the file: the plan is also a Snakemake
    # param, and a changing value would rerun every QC job on each invocation.
    return _atomic_json(
        qc_plan_path(plan["subject_root"]),
        {**plan, "written_at": datetime.now(UTC).isoformat()},
    )


def load_qc_plan(subject_root: str | Path) -> dict[str, Any] | None:
    path = qc_plan_path(subject_root)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if value.get("schema_version") == QC_PLAN_SCHEMA else None


def recorded_plan_configuration(output_root: str | Path) -> dict[str, Any] | None:
    """Configuration of the first subject plan under ``output_root`` that records one."""

    for path in sorted(Path(output_root).glob("*/qc/subject-report/plan.json")):
        config = (load_qc_plan(path.parents[2]) or {}).get("config") or {}
        if has_run_configuration(config):
            return dict(config)
    return None


def discover_qc_plan(
    *,
    subject: str,
    subject_root: str | Path,
    config: Mapping[str, Any],
    input_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconstruct a plan from an existing output tree (older runs, no plan.json).

    Roles are discovered from NeuroSnake's fixed output layout.  Integrity checks
    then judge what exists; nothing missing can be reported as expected, so the
    report states that it was rebuilt by discovery.
    """

    root = Path(subject_root)

    def found(*patterns: str) -> list[str]:
        result: list[str] = []
        for pattern in patterns:
            result.extend(str(path) for path in sorted(root.glob(pattern)))
        return list(dict.fromkeys(result))

    roles = {
        "preprocessed_dwi": found("eddy/dwi_unbiased.nii.gz"),
        "registered_seed_masks": found("masks_dwi/seed_masks/seed_*_from_mni_in_DWI_*_corrected.nii.gz"),
        "registered_target_masks": found("masks_dwi/target_*/*/*_from_mni_in_DWI_*_thr.nii.gz"),
        "registered_exclusion_masks": found("masks_dwi/exclusion_masks/exclusion_in_DWI_*.nii.gz"),
        "fsl_tractography_model": found("bedpostx_gpu", "bedpostx_cpu", "provenance/hcp_bedpostx_reuse.json"),
        "mrtrix_tractography_model": found("fod/5TT_dwi.mif", "fod/wm_fod_norm.mif"),
        "tractography_runs": found(
            "fsl_tract/*_results/artifact_validation*.json",
            "mrtrix_tract_*/*_results/artifact_validation*.json",
        ),
        "wta_parcellations": found(
            "fsl_tract/*_results/compartment_voxels_manifest.tsv",
            "mrtrix_tract_*/*_results/compartment_voxels_manifest.tsv",
        ),
        "target_parcellation_evaluation": [],
    }
    candidates = {
        "input_gradients": found("mifs/*.mif"),
        "denoise_gibbs": found("denoising/*.mif", "degibbs/*.mif"),
        "topup_eddy": found("qc/eddy"),
        "bias_correction": found("eddy/dwi_unbiased.mif"),
        "brain_extraction": found("masks/T1_BE_BrainExtractionMask.nii.gz", "masks/mean_b0_brain_mask_*.nii.gz"),
        "registration": found(
            "masks_dwi/T12DWI_ants_Warped.nii.gz",
            "masks_dwi/DWI2T1_fsl.nii.gz",
            "masks/MNI_in_T1_fs.nii.gz",
            "masks_dwi/T1_in_DWI_fs.nii.gz",
        ),
        "registered_masks": roles["registered_seed_masks"] + roles["registered_target_masks"],
        "ventricle_correction": roles["registered_seed_masks"],
        "tensor_fit": found("dti/*/FA.nii.gz"),
        "fod_5tt": found("fod/5TT_dwi.nii.gz", "fod/wm_fod_norm.mif"),
        "bedpostx": roles["fsl_tractography_model"],
        "tractography": found("fsl_tract/tractography_*/fdt_paths.nii.gz", "mrtrix_tract_*/*/*_all.tck"),
        "wta_segmentation": roles["wta_parcellations"],
        "dwi_shell_summary": found("dwi_summary/shells.tsv"),
    }
    return build_qc_plan(
        subject=subject,
        subject_root=root,
        config=config,
        input_manifest=input_manifest or {"provider": "unknown", "artifacts": {}},
        expected_by_role=roles,
        selected_targets=[],
        execution_scope=dict(config.get("execution_scope") or {"boundary": "configured_outputs"}),
        stage_inputs=candidates,
        source="discovered",
    )


def _evidence_stale(subject_root: Path, plan: Mapping[str, Any], stage: str) -> bool:
    from .stage_qc import stage_json_path

    record = stage_json_path(subject_root, stage)
    if not record.is_file():
        return True
    stamp = record.stat().st_mtime
    for item in (plan.get("stage_inputs") or {}).get(stage, []):
        path = Path(item)
        try:
            if path.exists() and path.stat().st_mtime > stamp:
                return True
        except OSError:
            continue
    return False


def run_record_for_subject(attempt_dir: str | Path | None, subject: str) -> dict[str, Any] | None:
    """Planned-vs-executed record of one attempt, filtered to ``subject``."""

    if not attempt_dir:
        return None
    from .qc_runlog import parse_snakemake_log

    directory = Path(attempt_dir)
    attempt: dict[str, Any] = {}
    try:
        metadata = json.loads((directory / "attempt.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metadata = {}
    for key in (
        "attempt_id", "status", "exit_code", "started_at", "finished_at", "duration_seconds",
        "release_version", "git_commit",
    ):
        if metadata.get(key) is not None:
            attempt[key] = metadata[key]
    if metadata.get("profile"):
        attempt["profile"] = Path(str(metadata["profile"])).name
    layers = metadata.get("config_layers") or []
    attempt["config_layers"] = [
        "/".join(Path(str(layer)).parts[-2:]) for layer in layers if isinstance(layer, str)
    ]
    log_path = directory / "snakemake.log"
    log = None
    if log_path.is_file():
        try:
            log = parse_snakemake_log(log_path.read_text(encoding="utf-8", errors="replace"), subject)
        except Exception:  # never let log parsing break the report
            log = None
    record: dict[str, Any] = {"attempt": attempt, "log": log}
    try:
        identity = json.loads((directory / "run-identity.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        identity = None
    if isinstance(identity, dict):
        record["identity"] = _identity_summary(identity)
        record["containers"] = []
        for item in _identity_items(identity.get("containers")):
            name = _identity_name(item)
            if name:
                record["containers"].append(_identity_row(item, name=name))
        record["inputs"] = []
        for item in _identity_items(identity.get("inputs")):
            name = _identity_name(item)
            role = _text(item.get("role"))
            if name and role and item.get("subject") == subject:
                record["inputs"].append(_identity_row(item, name=name, role=role))
    return record


def _identity_summary(identity: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    masks = identity.get("masks")
    if isinstance(masks, list):
        summary["masks"] = len(_identity_items(masks))
        summary["masks_sha256"] = _text(identity.get("masks_sha256"))
    environment = identity.get("host_environment")
    if isinstance(environment, dict):
        summary["python"] = _text(environment.get("python"))
        summary["snakemake"] = _text(environment.get("snakemake"))
    return summary


def _identity_items(entries: Any) -> list[Mapping[str, Any]]:
    # A damaged run-identity.json must not break the report; non-object entries are skipped.
    if not isinstance(entries, list):
        return []
    return [item for item in entries if isinstance(item, dict)]


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _identity_name(item: Mapping[str, Any]) -> str | None:
    path = _text(item.get("path"))
    return (Path(path).name or None) if path else None


def _identity_row(item: Mapping[str, Any], **fields: str) -> dict[str, Any]:
    return {
        **fields,
        "sha256": _text(item.get("sha256")),
        "tree_sha256": _text(item.get("tree_sha256")),
        "error": _text(item.get("error")),
    }


def _run_identity_tables(run: Mapping[str, Any]) -> str:
    def digest(item: Mapping[str, Any]) -> str:
        if item.get("sha256"):
            return f"<code>{html.escape(str(item['sha256']))}</code>"
        if item.get("tree_sha256"):
            return (
                f"<code>{html.escape(str(item['tree_sha256']))}</code> "
                '<span class="muted">directory tree</span>'
            )
        return f'<span class="muted">{html.escape(str(item.get("error") or "not recorded"))}</span>'

    tables = []
    containers = run.get("containers") or []
    if containers:
        rows = "".join(
            f"<tr><td>{html.escape(str(item['name']))}</td><td>{digest(item)}</td></tr>"
            for item in containers
        )
        tables.append(
            "<h3>Container images</h3><table><thead><tr><th>File</th><th>SHA-256</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )
    inputs = run.get("inputs") or []
    if inputs:
        rows = "".join(
            f"<tr><td>{html.escape(str(item['role']))}</td><td>{html.escape(str(item['name']))}</td>"
            f"<td>{digest(item)}</td></tr>"
            for item in inputs
        )
        tables.append(
            "<h3>Input files</h3><table><thead><tr><th>Role</th><th>File</th><th>SHA-256</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )
    return "".join(tables)


def finalize_subject_reports(
    *,
    output_root: str | Path,
    attempt_dir: str | Path | None = None,
    workflow_failure: str = "",
    subjects: Sequence[str] | None = None,
    recompute_stages: bool = False,
    fallback_config: Mapping[str, Any] | None = None,
    fallback_manifests: Mapping[str, Mapping[str, Any]] | None = None,
    discover: bool = False,
) -> list[Path]:
    """(Re)build every subject report from its QC plan and stage evidence.

    Missing or stale stage evidence is computed in-process when the stage's
    planned inputs exist, so a run that stopped part-way still documents all
    finished stages.  Subjects without a plan use ``discover_qc_plan`` when
    ``discover`` is set (``neurosnake report --rebuild-qc``); otherwise they fall
    back to a manifest-only failure report.  Errors for one subject never stop
    the others, and never replace the workflow's original error.
    """

    from .stage_qc import build_stage_evidence, stage_inputs_ready

    root = Path(output_root).expanduser()
    wanted = set(subjects) if subjects else None
    candidates: dict[str, Path] = {}
    if root.is_dir():
        for path in sorted(root.glob("*/qc/subject-report/plan.json")):
            candidates[path.parents[2].name] = path.parents[2]
    for subject in fallback_manifests or {}:
        candidates.setdefault(str(subject), root / str(subject))
    if discover and root.is_dir():
        for path in sorted(root.iterdir()):
            if path.is_dir() and not path.name.startswith(".") and path.name != "qc":
                if any((path / marker).exists() for marker in ("masks", "eddy", "mifs", "fsl_tract", "dti")):
                    candidates.setdefault(path.name, path)
    written: list[Path] = []
    for subject, subject_root in sorted(candidates.items()):
        if wanted is not None and subject not in wanted:
            continue
        try:
            plan = load_qc_plan(subject_root)
            manifest = dict((fallback_manifests or {}).get(subject) or {})
            if plan is None and discover and fallback_config is not None:
                plan = discover_qc_plan(
                    subject=subject,
                    subject_root=subject_root,
                    config=fallback_config,
                    input_manifest=manifest or None,
                )
                write_qc_plan(plan)
            report_dir = subject_root / "qc/subject-report"
            if plan is not None:
                for stage in plan.get("stages") or []:
                    if not (recompute_stages or _evidence_stale(subject_root, plan, stage)):
                        continue
                    if stage != "input_gradients" and not stage_inputs_ready(plan, stage):
                        continue
                    try:
                        build_stage_evidence(stage, subject_root=subject_root, plan=plan)
                    except Exception:
                        continue
                config = dict(plan.get("config") or {})
                config.update(fallback_config or {})
                report = build_subject_qc_report(
                    subject=subject,
                    subject_root=subject_root,
                    config=config,
                    input_manifest=plan.get("input_manifest") or manifest,
                    expected_by_role=plan.get("roles") or {},
                    selected_targets=plan.get("selected_targets") or [],
                    execution_scope=plan.get("execution_scope") or {"boundary": "configured_outputs"},
                    report_json=report_dir / "report.json",
                    report_html=report_dir / "index.html",
                    workflow_failure=workflow_failure,
                    plan=plan,
                    run_record=run_record_for_subject(attempt_dir, subject),
                )
            elif (
                fallback_config is not None
                and manifest
                and (workflow_failure or not (report_dir / "report.json").is_file())
            ):
                # Without a plan, only a failed attempt (or a missing report)
                # justifies a manifest-only report; never replace a report
                # that the workflow itself built after a successful run.
                report = build_subject_qc_report(
                    subject=subject,
                    subject_root=subject_root,
                    config=fallback_config,
                    input_manifest=manifest,
                    expected_by_role={},
                    selected_targets=[],
                    execution_scope=dict(
                        fallback_config.get("execution_scope")
                        or {"mode": "boundary", "boundary": "configured_outputs"}
                    ),
                    report_json=report_dir / "report.json",
                    report_html=report_dir / "index.html",
                    workflow_failure=workflow_failure,
                    run_record=run_record_for_subject(attempt_dir, subject),
                )
            else:
                continue
            gate = report_dir / "qc.accepted.json"
            if (
                not workflow_failure
                and gate.is_file()
                and report.get("overall_status") in {"PASS", "WARNING"}
            ):
                # Keep the acceptance record newer than the rebuilt report so
                # Snakemake does not rerun the gate on the next invocation.
                os.utime(gate, None)
            written.append(report_dir / "report.json")
        except Exception:
            # The original workflow error remains authoritative.
            continue
    try:
        write_cohort_index(root)
    except Exception:
        pass
    return written


def finalize_failed_subject_reports(
    *,
    config: Mapping[str, Any],
    input_manifests: Mapping[str, Mapping[str, Any]],
    message: str,
    attempt_dir: str | Path | None = None,
) -> list[Path]:
    """Best-effort finalizer for workflow failures (kept for compatibility)."""

    return finalize_subject_reports(
        output_root=Path(str(config["output_path"])).expanduser(),
        attempt_dir=attempt_dir,
        workflow_failure=message,
        fallback_config=config,
        fallback_manifests=input_manifests,
    )


def write_cohort_index(output_root: str | Path) -> Path | None:
    """Write ``<output>/qc/index.html`` with one row per subject report."""

    root = Path(output_root)
    collected = collect_subject_qc(root)
    if not collected["reports"] and not collected["invalid"]:
        return None
    destination = root / "qc/index.html"
    _atomic_text(destination, render_cohort_html(collected, root))
    return destination


def render_cohort_html(collected: Mapping[str, Any], root: Path) -> str:
    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    order = [section_id for section_id in _SECTION_ORDER]
    present = []
    for report in collected.get("reports") or []:
        for section in report.get("sections") or []:
            if section["id"] not in present:
                present.append(section["id"])
    columns = [section_id for section_id in order if section_id in present]
    header = "".join(f"<th>{esc(_SECTION_LABELS.get(column, column))}</th>" for column in columns)
    rows = []
    for report in collected.get("reports") or []:
        subject = str(report.get("subject"))
        link = f"../{subject}/qc/subject-report/index.html"
        statuses = {section["id"]: section for section in report.get("sections") or []}
        thumbnail = ""
        for preferred in ("wta_segmentation", "registered_masks", "tractography", "registration"):
            figures = (statuses.get(preferred) or {}).get("figures") or []
            if figures:
                thumbnail = f'<img src="../{esc(subject)}/qc/subject-report/{esc(figures[0]["path"])}" alt="">'
                break
        run = report.get("run") or {}
        failure = ((run.get("log") or {}).get("first_failure") or {}).get("rule", "")
        cells = "".join(
            f'<td><span class="badge {esc(statuses[column]["status"])}" title="{esc(statuses[column].get("headline") or "")}">'
            f'{esc(statuses[column]["status"])}</span></td>'
            if column in statuses
            else "<td></td>"
            for column in columns
        )
        rows.append(
            f'<tr><td><a href="{esc(link)}">{esc(subject)}</a></td>'
            f'<td><span class="badge {esc(report.get("overall_status"))}">{esc(report.get("overall_status"))}</span></td>'
            f"<td>{esc(failure)}</td>{cells}<td class=thumb>{thumbnail}</td></tr>"
        )
    invalid = "".join(
        f"<li>{esc(Path(item['path']).parents[2].name)}: {esc(item['error'])}</li>"
        for item in collected.get("invalid") or []
    )
    counts = collected.get("counts") or {}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroSnake cohort QC</title><style>{_REPORT_CSS}
td.thumb img{{width:220px;border-radius:4px;background:#000}}table{{font-size:13px}}</style></head><body><main>
<header><h1>NeuroSnake cohort QC</h1><p>{esc(collected.get("report_count", 0))} subject reports ·
PASS {esc(counts.get("PASS", 0))} · WARNING {esc(counts.get("WARNING", 0))} · FAIL {esc(counts.get("FAIL", 0))}
· invalid {esc(collected.get("invalid_report_count", 0))}</p>
<p class="muted">Generated {esc(datetime.now(UTC).isoformat())}. Hover a stage badge for its key values; open a subject for figures.</p></header>
<section><table><thead><tr><th>Subject</th><th>Overall</th><th>First failed rule</th>{header}<th>Preview</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>{f"<h3>Unreadable reports</h3><ul>{invalid}</ul>" if invalid else ""}</section>
</main></body></html>"""
