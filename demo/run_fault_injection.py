#!/usr/bin/env python3
"""Catalog NeuroSnake QC/preflight checks and inject 5 faults into phantom copies.

Part A — Source-Grounded QC & Preflight Check Catalog:
  Dynamically inspects ``neurosnake.stage_qc`` (``STAGES``, ``STAGE_ORDER`` — no assumed
  fixed stage count), ``neurosnake.subject_qc`` (``_SECTION_ORDER``, tolerances, and
  section check rules), ``neurosnake.config`` (``QualityControl``, ``QualityControlThresholds``,
  ``AtroposCsfSelection``), ``neurosnake.input_audit`` (constants & ``finding(...)`` codes),
  ``neurosnake.failure_taxonomy`` (``_entries()``, ``CLASSES``, ``DETECTION_POINTS``,
  ``RETRIABLE``), ``neurosnake.artifact_validation``, and ``demo/verify_demo.py``
  (``build_verifier_threshold_catalog``).

Part B — Five Fault Injections on Phantom Copies:
  Generates a fresh synthetic phantom via ``demo/make_phantom.py``, verifies a positive
  baseline control, and calls the production NeuroSnake checks on five neuroimaging and
  pipeline faults. No FSL, MRtrix or container runs: the tractography bundles, streamlines,
  images and MRtrix runtime are host-side stand-ins, and the report says so
  (``evidence_grade: synthetic_host_fake``):
    1. Gradient count / ``.bvec`` mismatch & non-finite ``NaN`` gradient
       (``input_audit.py`` CLI & ``neurosnake validate`` / ``resolve_input_cohort``).
    2. Non-opposed phase-encoding (``AP``/``PA``) sidecars & ``qform``/``sform`` conflict
       (``input_audit.py`` CLI & ``neurosnake validate`` / ``resolve_input_cohort``).
    3. Empty or off-grid / out-of-brain target mask
       (``stage_qc``, ``subject_qc``, ``build_union_stop_mask``, & ``verify_demo.py``).
    4. Truncated or byte-tampered ``.tck`` tractogram & bundle
       (``validate_mrtrix_group``, ``assert_tractogram_unchanged``,
        ``run_traversal_mrtrix_postanalysis.py``, & ``verify_traversal_bundle``).
    5. CSF-untouched seed ``ventricle_correction`` ``WARNING`` + zero-hit pocket
       ``no_signal`` (``label=0``) + full zero-hit active seed ``FAIL``
       (``stage_qc``, ``subject_qc``, ``assign_winners``, & ``verify_demo.py``).

Emits ``qc_checks_and_faults.json`` and ``qc_checks_and_faults.md``, exiting ``0`` only
when the positive baseline control passes and every injected fault is genuinely caught.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
WORKFLOW_SCRIPTS = REPO_ROOT / "workflow" / "scripts"
for _p in (WORKFLOW_LIB, DEMO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import container_set as image_sets  # noqa: E402
import run_fsl_first_entry as rfe  # noqa: E402
import verify_demo  # noqa: E402
from neurosnake import (  # noqa: E402
    artifact_validation,
    config as ns_config,
    failure_taxonomy,
    fsl_provenance as fp,
    input_audit,
    inputs as ns_inputs,
    stage_qc,
    subject_qc,
    traversal_postanalysis as traversal,
    traversal_route,
)
from neurosnake.compartment_manifest import raw_unit_id  # noqa: E402
from neurosnake.errors import PreflightError  # noqa: E402
from neurosnake.labels import (  # noqa: E402
    ASSIGNMENT_CONTRACT_VERSION,
    ASSIGNMENT_STATE_CODEBOOK,
    AssignmentPolicy,
    AssignmentState,
    assign_winners,
)
from neurosnake.traversal_exclusion_gate import run_native_exclusion_gate  # noqa: E402
from p3prod.constants import AnalysisError  # noqa: E402

SCHEMA_VERSION = "neurosnake.qc-checks-and-faults.v1"
SUBJECT = "demo"
HEMISPHERES = ("left", "right")
TARGETS = ("target_a", "target_b", "target_c")
ZONES = ("S1", "S2", "S3", "pocket")
STARTS = 5000
TRACK_COUNT = 3
SOURCE_COMMIT = "a" * 40
MRTRIX_COMMIT = "c" * 40


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


# ---------------------------------------------------------------------------
# Part A: Dynamic Source-Grounded QC & Preflight Check Catalog
# ---------------------------------------------------------------------------


def _extract_input_audit_findings() -> list[dict[str, object]]:
    audit_path = WORKFLOW_LIB / "neurosnake" / "input_audit.py"
    tree = ast.parse(audit_path.read_text(encoding="utf-8"), filename=str(audit_path))
    severity_map = {"FAIL": "FAIL", "WARNING": "WARNING", "INFO": "INFO"}
    discovered: dict[str, dict[str, object]] = {}

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.func_stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.func_stack.append(node.name)
            self.generic_visit(node)
            self.func_stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name) and node.func.id == "finding" and len(node.args) >= 2:
                code_node, sev_node = node.args[0], node.args[1]
                if isinstance(code_node, ast.Constant) and isinstance(code_node.value, str):
                    code = code_node.value
                    if isinstance(sev_node, ast.Name) and sev_node.id in severity_map:
                        sev = severity_map[sev_node.id]
                    elif isinstance(sev_node, ast.Constant) and isinstance(sev_node.value, str):
                        sev = sev_node.value
                    else:
                        sev = "CONDITIONAL_FAIL_WARN_INFO"
                    fn = self.func_stack[-1] if self.func_stack else "<module>"
                    entry = discovered.setdefault(
                        code,
                        {
                            "code": code,
                            "severities": [],
                            "functions": [],
                            "failure_class": failure_taxonomy.classify(code),
                            "stops_neurosnake_validate": bool(
                                code in ns_inputs._ACQUISITION_STOP_CODES
                                or code
                                in {
                                    "INPUT_COUNT_MISMATCH",
                                    "INPUT_QFORM_SFORM_CONFLICT",
                                    "INPUT_PHASE_VOLUME_MISMATCH",
                                    "INPUT_PHASE_GRADIENT_MISMATCH",
                                    "INPUT_PROVIDER_INVALID",
                                    "INPUT_MISSING",
                                }
                            ),
                        },
                    )
                    if sev not in entry["severities"]:
                        entry["severities"].append(sev)
                    if fn not in entry["functions"]:
                        entry["functions"].append(fn)
            self.generic_visit(node)

    _Visitor().visit(tree)
    return [discovered[k] for k in sorted(discovered)]


def _extract_artifact_validation_codes() -> list[dict[str, object]]:
    av_path = WORKFLOW_LIB / "neurosnake" / "artifact_validation.py"
    tree = ast.parse(av_path.read_text(encoding="utf-8"), filename=str(av_path))
    codes: dict[str, list[str]] = {}

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.func_stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.func_stack.append(node.name)
            self.generic_visit(node)
            self.func_stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name) and node.func.id == "ArtifactValidationError" and node.args:
                cnode = node.args[0]
                if isinstance(cnode, ast.Constant) and isinstance(cnode.value, str):
                    fn = self.func_stack[-1] if self.func_stack else "<module>"
                    codes.setdefault(cnode.value, [])
                    if fn not in codes[cnode.value]:
                        codes[cnode.value].append(fn)
            self.generic_visit(node)

    _Visitor().visit(tree)
    return [
        {
            "code": code,
            "severity": "FAIL",
            "failure_class": failure_taxonomy.classify(code),
            "detected_at": "stage",
            "functions": fns,
        }
        for code, fns in sorted(codes.items())
    ]


def _stage_catalog_entries() -> list[dict[str, object]]:
    """Build dynamic catalog entries for every stage in `stage_qc.STAGE_ORDER`."""
    qc_defaults = ns_config.QualityControl()
    atropos_defaults = ns_config.AtroposCsfSelection()

    stage_rules: dict[str, dict[str, object]] = {
        "input_gradients": {
            "check_ids": ["input.resolved_manifest", "input.provider_warning", "execution.workflow_failure"],
            "pass_rule": "All required DWI/T1/bval/bvec/json roles resolve with known shell classification.",
            "warning_rule": "Provider warning recorded or legacy unrecorded tree.",
            "fail_rule": "Incomplete input manifest or workflow failure recorded.",
            "thresholds": {"b0_shell_cutoff_s_per_mm2": input_audit.B0_THRESHOLD},
        },
        "denoise_gibbs": {
            "check_ids": ["denoise_gibbs.<phase>.<product>", "denoise_gibbs.phases"],
            "pass_rule": "Denoised, noise-map, and Gibbs-corrected MIFs readable and positive-dimensional.",
            "warning_rule": "Figure rendering error downgrades stage without hiding numeric SNR/sigma.",
            "fail_rule": "Missing or unreadable denoised/noise/degibbs MIF product.",
            "thresholds": {},
        },
        "topup_eddy": {
            "check_ids": ["preprocess.<artifact>", "eddy.quad"],
            "pass_rule": "Preprocessed DWI readable and EddyQC motion/outlier metrics within configured thresholds.",
            "warning_rule": "Motion/outlier metric exceeds warning threshold or EddyQC lacks recognized metric keys.",
            "fail_rule": "Missing qc/eddy/qc.json (raw mode) or motion/outlier exceeds fail threshold.",
            "thresholds": {
                "eddy_max_absolute_motion_mm": qc_defaults.thresholds.eddy_max_absolute_motion_mm.model_dump(),
                "eddy_max_relative_motion_mm": qc_defaults.thresholds.eddy_max_relative_motion_mm.model_dump(),
                "eddy_max_outlier_slice_fraction": qc_defaults.thresholds.eddy_max_outlier_slice_fraction.model_dump(),
            },
        },
        "bias_correction": {
            "check_ids": ["bias_correction.products", "bias_correction.evidence"],
            "pass_rule": "eddy/dwi_unbiased.mif readable; multiplicative N4 bias field p5-p95 measured.",
            "warning_rule": "Presentation error while rendering bias comparison.",
            "fail_rule": "eddy/dwi_unbiased.mif missing or unreadable.",
            "thresholds": {},
        },
        "brain_extraction": {
            "check_ids": ["brain_mask.<index>"],
            "pass_rule": "T1 and DWI brain masks binary, nonempty, aligned to reference grid within affine_tolerance_mm.",
            "warning_rule": "brain_fraction outside optional warning bounds.",
            "fail_rule": "Empty/non-binary mask, grid mismatch, or brain_fraction outside fail bounds.",
            "thresholds": {
                "affine_tolerance_mm": qc_defaults.affine_tolerance_mm,
                "brain_mask_min_fraction": qc_defaults.thresholds.brain_mask_min_fraction.model_dump(),
                "brain_mask_max_fraction": qc_defaults.thresholds.brain_mask_max_fraction.model_dump(),
            },
        },
        "registration": {
            "check_ids": ["registration.<backend>.<index>", "registration.nmi.<pair>"],
            "pass_rule": "All configured ANTs/FSL/FS transform files nonempty and NMI >= registration_min_nmi.",
            "warning_rule": "NMI below warning threshold.",
            "fail_rule": "Missing transform/warped image, <64 common support voxels, or NMI below fail threshold.",
            "thresholds": {
                "affine_tolerance_mm": qc_defaults.affine_tolerance_mm,
                "min_common_support_voxels": 64,
                "registration_min_nmi": qc_defaults.thresholds.registration_min_nmi.model_dump(),
            },
        },
        "registered_masks": {
            "check_ids": [
                "registered_mask.<index>",
                "registered_masks.empty.<mask>",
                "registered_masks.side.<mask>",
                "registered_masks.reference",
            ],
            "pass_rule": "Registered seed and target masks binary, nonempty, aligned to mean_b0, positive brain overlap.",
            "warning_rule": "Mask centroid on opposite hemisphere of brain centre or overlay presentation error.",
            "fail_rule": "Empty mask (0 voxels), non-binary values, grid mismatch, or 0 brain-mask overlap voxels.",
            "thresholds": {
                "affine_tolerance_mm": qc_defaults.affine_tolerance_mm,
                "min_positive_voxels": 1,
                "min_brain_overlap_voxels": 1,
                "registered_mask_min_brain_overlap_fraction": (
                    qc_defaults.thresholds.registered_mask_min_brain_overlap_fraction.model_dump()
                ),
            },
        },
        "ventricle_correction": {
            "check_ids": ["ventricle.atropos_csf", "ventricle.seed.<index>"],
            "pass_rule": "Corrected seed is a nonempty strict subset of thresholded seed and retained_fraction >= threshold.",
            "warning_rule": "Zero voxels removed (before == after: CSF mask untouched seed) or Atropos CSF selection warning.",
            "fail_rule": "Empty pre/post seed, corrected seed not a subset of thresholded seed, or missing Atropos receipt.",
            "thresholds": {
                "zero_removed_voxels_triggers_warning": True,
                "ventricle_correction_min_retained_seed_fraction": (
                    qc_defaults.thresholds.ventricle_correction_min_retained_seed_fraction.model_dump()
                ),
                "atropos_csf_selection": atropos_defaults.model_dump(),
            },
        },
        "tensor_fit": {
            "check_ids": ["tensor_fit.products", "tensor_fit.evidence"],
            "pass_rule": "FA (and MD/V1) maps readable under dti/{fsl,mrtrix}/.",
            "warning_rule": "Figure rendering error.",
            "fail_rule": "No tensor-fit FA.nii.gz map found when tensor_fit stage is active.",
            "thresholds": {},
        },
        "fod_5tt": {
            "check_ids": ["mrtrix_model.<index>", "mrtrix_model.5tt"],
            "pass_rule": "wm_fod_norm.mif has valid even-order SH channels; 5TT_dwi has 5 finite nonnegative volumes summing to 1.",
            "warning_rule": "5TT tissue-sum deviation exceeds warning threshold.",
            "fail_rule": "Invalid SH channel count, non-5-volume 5TT, negative values below -1e-5, or empty tissue support.",
            "thresholds": {
                "five_tissue_negative_tolerance": subject_qc.FIVE_TISSUE_NEGATIVE_TOLERANCE,
                "five_tissue_max_sum_deviation": qc_defaults.thresholds.five_tissue_max_sum_deviation.model_dump(),
            },
        },
        "bedpostx": {
            "check_ids": ["bedpostx.<index>", "bedpostx.products"],
            "pass_rule": "Complete nodif_brain_mask and merged_{th,ph,f}<k>samples.nii.gz inventory (or verified HCP receipt).",
            "warning_rule": "Figure rendering error.",
            "fail_rule": "Missing mean_f1samples or incomplete merged fibre sample inventory.",
            "thresholds": {"min_fibre_populations": 1},
        },
        "tractography": {
            "check_ids": ["tractography.semantic_receipt", "tractography.artifact.<index>", "tractography.<index>"],
            "pass_rule": "Passing artifact_validation.json receipt with positive streamlines/waytotal and target hits.",
            "warning_rule": "Receipt status passed_with_warnings (zero signal on an individual target) or acceptance warning.",
            "fail_rule": "Missing semantic receipt, non-passing receipt, 0 streamlines/waytotal, or 0 target hits.",
            "thresholds": {
                "tractography_min_acceptance_fraction": (
                    qc_defaults.thresholds.tractography_min_acceptance_fraction.model_dump()
                ),
            },
        },
        "wta_segmentation": {
            "check_ids": ["wta_segmentation.reference", "wta_segmentation.products", "wta_segmentation.<key>.<engine>"],
            "pass_rule": "Indexed compartment and target-level WTA label NIfTI/MIF maps readable on mean_b0 grid.",
            "warning_rule": "Presentation error while rendering orthographic WTA panels.",
            "fail_rule": "Missing mean_b0 reference or unreadable WTA label volume.",
            "thresholds": {},
        },
        "dwi_shell_summary": {
            "check_ids": ["dwi_shell_summary.shells"],
            "pass_rule": "dwi_summary/shells.tsv exists with >= 1 valid integer (b_value, volume_count) row.",
            "warning_rule": "Presentation error.",
            "fail_rule": "dwi_summary/shells.tsv missing or contains zero valid shell rows.",
            "thresholds": {"min_shell_rows": 1},
        },
    }

    entries: list[dict[str, object]] = []
    for order_idx, stage_id in enumerate(stage_qc.STAGE_ORDER, start=1):
        label, section_id = stage_qc.STAGES[stage_id]
        meta = stage_rules.get(
            stage_id,
            {
                "check_ids": [f"{stage_id}.evidence"],
                "pass_rule": "Stage builder executes cleanly with readable outputs.",
                "warning_rule": "Presentation error or stage warning check.",
                "fail_rule": "Stage builder raises or emits FAIL check.",
                "thresholds": {},
            },
        )
        entries.append(
            {
                "order": order_idx,
                "stage_id": stage_id,
                "label": label,
                "report_section_id": section_id,
                "builder_function": f"neurosnake.stage_qc::{stage_qc.BUILDERS[stage_id].__name__}",
                **meta,
            }
        )
    return entries


def _subject_qc_section_entries() -> list[dict[str, object]]:
    qc_defaults = ns_config.QualityControl()
    entries: list[dict[str, object]] = []
    for idx, section_id in enumerate(subject_qc._SECTION_ORDER, start=1):
        extra: dict[str, object] = {}
        if section_id == "probability_uncertainty":
            extra = {
                "check_ids": ["probability.<engine>.<parcellation_dir>"],
                "pass_rule": "Target probabilities in [0, 1], sum to 1 within support, exact margin/entropy/assigned parity.",
                "warning_rule": "Mean entropy or assigned fraction crosses optional warning threshold.",
                "fail_rule": "Missing manifest, grid mismatch, zero nonzero support, sum error > 1e-4, or derived map mismatch.",
                "thresholds": {
                    "probability_tolerance": qc_defaults.probability_tolerance,
                    "probability_sum_tolerance": qc_defaults.probability_sum_tolerance,
                    "probability_max_mean_entropy": qc_defaults.thresholds.probability_max_mean_entropy.model_dump(),
                    "probability_min_assigned_fraction": (
                        qc_defaults.thresholds.probability_min_assigned_fraction.model_dump()
                    ),
                },
            }
        entries.append(
            {
                "order": idx,
                "section_id": section_id,
                "label": subject_qc._SECTION_LABELS[section_id],
                **extra,
            }
        )
    return entries


def build_qc_check_catalog(manifest: Mapping[str, object] | None = None) -> dict[str, object]:
    """Dynamically construct the complete NeuroSnake QC, preflight, taxonomy, and verifier catalog."""
    stage_entries = _stage_catalog_entries()
    section_entries = _subject_qc_section_entries()
    taxonomy_entries = [
        {
            **entry.as_dict(),
            "retriable": failure_taxonomy.is_retriable(entry.code),
            "exit_code": (
                75
                if failure_taxonomy.is_retriable(entry.code)
                else (2 if entry.failure_class in {"configuration", "resource"} else 3)
            ),
        }
        for entry in failure_taxonomy._entries()
    ]
    input_audit_thresholds = {
        "GRID_ATOL_MM": input_audit.GRID_ATOL_MM,
        "GRID_RTOL": input_audit.GRID_RTOL,
        "QUATERNION_ATOL": input_audit.QUATERNION_ATOL,
        "SFORM_ORTHOGONALITY_ATOL": input_audit.SFORM_ORTHOGONALITY_ATOL,
        "B0_THRESHOLD": input_audit.B0_THRESHOLD,
        "PAIR_MAX_BVALUE_DIFFERENCE": input_audit.PAIR_MAX_BVALUE_DIFFERENCE,
        "PAIR_MIN_ABS_COSINE": input_audit.PAIR_MIN_ABS_COSINE,
        "MIN_DWI_FOV_MM": input_audit.MIN_DWI_FOV_MM,
        "MIN_T1_FOV_MM": input_audit.MIN_T1_FOV_MM,
        "MAX_DWI_VOXEL_RATIO": input_audit.MAX_DWI_VOXEL_RATIO,
        "MAX_T1_VOXEL_MM": input_audit.MAX_T1_VOXEL_MM,
        "MAX_T1_VOXEL_RATIO": input_audit.MAX_T1_VOXEL_RATIO,
        "MIN_DIRECTIONS_FAIL": input_audit.MIN_DIRECTIONS_FAIL,
        "MIN_DIRECTIONS_WARN": input_audit.MIN_DIRECTIONS_WARN,
        "BVEC_NORM_TOLERANCE": input_audit.BVEC_NORM_TOLERANCE,
        "HALF_SPHERE_MEAN_NORM": input_audit.HALF_SPHERE_MEAN_NORM,
        "PHASE_GRID_ATOL_MM": input_audit.PHASE_GRID_ATOL_MM,
    }
    verifier_catalog = verify_demo.build_verifier_threshold_catalog(manifest, profile="full")

    return {
        "stage_qc_stage_count": len(stage_entries),
        "stage_qc_stages": stage_entries,
        "subject_qc_section_count": len(section_entries),
        "subject_qc_sections": section_entries,
        "input_audit": {
            "thresholds": input_audit_thresholds,
            "acquisition_stop_codes": list(ns_inputs._ACQUISITION_STOP_CODES),
            "findings": _extract_input_audit_findings(),
        },
        "failure_taxonomy": {
            "classes": list(failure_taxonomy.CLASSES),
            "detection_points": list(failure_taxonomy.DETECTION_POINTS),
            "retriable_codes": sorted(failure_taxonomy.RETRIABLE),
            "entry_count": len(taxonomy_entries),
            "entries": taxonomy_entries,
        },
        "artifact_validation": {
            "schema_version": artifact_validation.ARTIFACT_VALIDATION_SCHEMA,
            "codes": _extract_artifact_validation_codes(),
            "immutability_gates": [
                {
                    "code": "TRACTOGRAM_IMMUTABILITY_MISMATCH",
                    "function": "neurosnake.traversal_route::assert_tractogram_unchanged",
                    "rule": "sha256_cell == sha256_before == sha256_after required; mismatch raises TraversalRouteError.",
                },
                {
                    "code": "TRAVERSAL_BUNDLE_DIGEST_MISMATCH",
                    "function": "neurosnake.traversal_postanalysis::verify_traversal_bundle",
                    "rule": "Every bundle file size and SHA-256 must match complete.json files_sha256.",
                },
                {
                    "code": "EXCLUSION_BOUNDARY_MISMATCH_MAX",
                    "function": "neurosnake.traversal_postanalysis::verify_traversal_bundle",
                    "threshold": traversal.EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX,
                    "rule": "Densified chord exclusion mismatch fraction <= 0.001 and native violation count == 0.",
                },
            ],
        },
        "verifier_thresholds": verifier_catalog,
    }


# ---------------------------------------------------------------------------
# Helpers for building a genuine phantom bundle for positive & negative probes
# ---------------------------------------------------------------------------


def _save_nifti(path: Path, data: np.ndarray, affine: np.ndarray, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, str(path))


def _write_minimal_mif(path: Path, shape: tuple[int, ...], affine: np.ndarray) -> None:
    """Write a valid uncompressed MRtrix .mif image readable by qc_render and stage_qc."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ones(shape, dtype="<f4")
    dim_str = ",".join(str(s) for s in shape)
    vox_str = ",".join(["2"] * min(3, len(shape)) + (["1"] * max(0, len(shape) - 3)))
    layout_str = ",".join(f"+{i}" for i in range(len(shape)))
    transform_lines = "\n".join(
        "transform: " + ",".join(f"{float(affine[r, c]):.6g}" for c in range(4))
        for r in range(3)
    )
    header_body = (
        f"mrtrix image\n"
        f"dim: {dim_str}\n"
        f"vox: {vox_str}\n"
        f"layout: {layout_str}\n"
        f"datatype: Float32LE\n"
        f"{transform_lines}\n"
    )
    # Compute exact byte offset after `file: . <offset>\nEND\n`
    offset = len(header_body) + 32
    header_full = f"{header_body}file: . {offset}\nEND\n".encode("ascii")
    if len(header_full) > offset:
        offset = len(header_full) + 16
        header_full = f"{header_body}file: . {offset}\nEND\n".encode("ascii")
    padded = header_full + b"\x00" * (offset - len(header_full))
    path.write_bytes(padded + arr.tobytes(order="C"))


def _render_host_validation_config(
    dest_yaml: Path,
    *,
    phantom_dir: Path,
    input_dir: Path,
    output_dir: Path,
) -> Path:
    subprocess.run(
        [
            sys.executable,
            str(DEMO_DIR / "render_config.py"),
            str(DEMO_DIR / "config_demo.yaml"),
            str(dest_yaml),
            f"DEMO_DIR={phantom_dir}",
            f"DEMO_OUTPUT={output_dir}",
            "CONTAINER_RUNTIME=apptainer",
            f"NEUROSNAKE_ROOT={REPO_ROOT}",
            *(
                f"{name}={value}"
                for name, value in image_sets.placeholders(
                    image_sets.role_images(output_dir / "containers", "split", "fast")
                ).items()
            ),
        ],
        check=True,
    )
    doc = yaml.safe_load(dest_yaml.read_text(encoding="utf-8"))
    doc["input_path"] = str(input_dir)
    doc["singularity"]["enabled"] = False
    for k in ("fsl", "mrtrix", "mrtrix_ants", "ants", "bash_python"):
        doc["singularity"][k] = ""
    dest_yaml.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
    return dest_yaml


def _build_valid_phantom_bundle(root: Path, phantom_dir: Path) -> dict[str, Path]:
    """Construct a complete, genuine `fast`-profile phantom output & run bundle."""
    manifest = json.loads((phantom_dir / "phantom_manifest.json").read_text(encoding="utf-8"))
    shape = tuple(int(v) for v in manifest["shape"])
    affine = nib.load(str(phantom_dir / "masks" / "seeds" / "seed_left.nii.gz")).affine.copy()

    output_root = root / "output"
    subject_dir = output_root / SUBJECT
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    zones = {h: {} for h in HEMISPHERES}
    for h in HEMISPHERES:
        for z in ZONES:
            m = np.zeros(shape, dtype=bool)
            vox = manifest["zones"][h][z]
            if vox:
                m[tuple(np.asarray(vox).T)] = True
            zones[h][z] = m

    brain_mask = (
        np.asarray(nib.load(str(phantom_dir / "nodif_brain_mask.nii.gz")).dataobj) > 0
    ).astype(np.uint8)
    mean_b0 = brain_mask.astype(np.float32) * 800.0
    _save_nifti(subject_dir / "masks" / "mean_b0.nii.gz", mean_b0, affine, np.float32)
    _save_nifti(subject_dir / "masks" / "mean_b0_brain_mask_fsl.nii.gz", brain_mask, affine, np.uint8)
    _save_nifti(subject_dir / "masks" / "b0_brain_mask_fsl.nii.gz", brain_mask, affine, np.uint8)
    _save_nifti(subject_dir / "masks" / "T1_BE_BrainExtractionMask.nii.gz", brain_mask, affine, np.uint8)
    _atomic_write_json(
        subject_dir / "masks" / "Atropos_CSF_selection.json",
        {"status": "ok", "selected_class_index": 1, "selection_method": "intensity_and_ventricle_prior", "warnings": []},
    )
    for comp in ("th", "ph", "f"):
        _save_nifti(subject_dir / "bedpostx_cpu" / f"merged_{comp}1samples.nii.gz", brain_mask, affine, np.float32)
    _save_nifti(subject_dir / "bedpostx_cpu" / "nodif_brain_mask.nii.gz", brain_mask, affine, np.uint8)
    _write_minimal_mif(subject_dir / "fod" / "wm_fod_norm.mif", (*shape, 45), affine)

    excl_path_src = phantom_dir / "masks" / "avoid" / "exclusion_midline.nii.gz"
    excl_data = (np.asarray(nib.load(str(excl_path_src)).dataobj) > 0).astype(np.uint8)
    _save_nifti(
        subject_dir / "masks_dwi" / "exclusion_masks" / "exclusion_in_DWI_ants.nii.gz",
        excl_data,
        affine,
        np.uint8,
    )
    vent_mask = np.zeros(shape, dtype=np.uint8)
    vent_mask[16:19, 12:21, 10:15] = 1
    _save_nifti(subject_dir / "masks_dwi" / "ventriculars_in_DWI_ants_thr.nii.gz", vent_mask, affine, np.uint8)

    container_names = ("fsl", "ants", "bash_python", "mrtrix_with_fsl", "mrtrix_with_ants")
    containers = []
    image_paths: dict[str, Path] = {}
    for cname in container_names:
        cpath = root / "containers" / f"{cname}.sif"
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_bytes(f"synthetic-{cname}-sif".encode("utf-8"))
        image_paths[cname] = cpath
        containers.append(
            {"name": cname, "path": str(cpath), "sha256": _sha256_file(cpath), "size_bytes": cpath.stat().st_size}
        )

    design_by_readout = {
        "fsl_visit_count": {"S1": (800.0, 500.0, 0.0), "S2": (0.0, 750.0, 250.0), "S3": (0.0, 0.0, 900.0)},
        "fsl_first_entry": {"S1": (800.0, 20.0, 0.0), "S2": (0.0, 750.0, 250.0), "S3": (0.0, 0.0, 900.0)},
        "mrtrix_first_entry": {"S1": (800.0, 20.0, 0.0), "S2": (0.0, 750.0, 250.0), "S3": (0.0, 0.0, 900.0)},
        "mrtrix_traversal": {"S1": (800.0, 4800.0, 0.0), "S2": (0.0, 750.0, 250.0), "S3": (0.0, 0.0, 900.0)},
    }

    ftb_cells = []
    for h in HEMISPHERES:
        seed_mask = np.asarray(nib.load(str(phantom_dir / "masks" / "seeds" / f"seed_{h}.nii.gz")).dataobj) > 0
        # Pre-correction seed == post-correction seed (phantom ventricle is disjoint from seed!)
        _save_nifti(
            subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_ants_thr.nii.gz",
            seed_mask,
            affine,
            np.uint8,
        )
        _save_nifti(
            subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_ants_corrected.nii.gz",
            seed_mask,
            affine,
            np.uint8,
        )
        target_paths = []
        for t in TARGETS:
            t_arr = np.asarray(
                nib.load(str(phantom_dir / "masks" / "targets" / h / t / f"{t}.nii.gz")).dataobj
            ) > 0
            tp = subject_dir / "masks_dwi" / f"target_{h}" / t / f"{t}_from_mni_in_DWI_ants_thr.nii.gz"
            _save_nifti(tp, t_arr, affine, np.uint8)
            target_paths.append(tp)

        def _make_arr(rkey: str) -> np.ndarray:
            arr = np.zeros((*shape, 3), dtype=np.float64)
            for zname, vals in design_by_readout[rkey].items():
                arr[zones[h][zname] & seed_mask] = vals
            return arr

        # 1) FSL traversal + target parcellation + sealed receipt
        fsl_counts = _make_arr("fsl_visit_count")
        fsl_wta = rfe.compute_unthresholded_wta(np.moveaxis(fsl_counts, -1, 0), seed_mask)
        results = subject_dir / "fsl_tract" / f"tractography_st_{h}_ants_competitive_weight-unit_results"
        tract_dir = subject_dir / "fsl_tract" / f"tractography_st_{h}_ants_competitive_weight-unit"
        targets_dir = subject_dir / "fsl_tract" / "targets"
        targets_dir.mkdir(parents=True, exist_ok=True)
        for idx, t in enumerate(TARGETS):
            _save_nifti(results / f"{h}_{t}_raw.nii.gz", fsl_counts[..., idx], affine, np.float32)
        _save_nifti(results / f"{h}_compartments_indexed_voxels.nii.gz", fsl_wta["labels"], affine, np.int16)
        with (results / "compartment_voxels_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["compartment", "connectivity_weighting", "raw_unit"], delimiter="\t")
            w.writeheader()
            w.writerows({"compartment": t, "connectivity_weighting": "unit", "raw_unit": "sample_count"} for t in TARGETS)
        _atomic_write_json(
            results / "fsl_compartment_bundle.json",
            {"schema_version": "synthetic", "identity": {"hemisphere": h, "registration_backend": "ants"}, "random_seed": 42},
        )
        t_list = targets_dir / f"{h}_ants_st_competitive_targets.txt"
        t_list.write_text("".join(f"{p}\n" for p in target_paths), encoding="utf-8")
        t_map = targets_dir / f"{h}_ants_st_competitive_target_map.tsv"
        t_map.write_text(
            "seed_basename\tcompartment\ttarget_path\n"
            + "".join(f"seeds_to_{p.name}\t{t}\t{p}\n" for p, t in zip(target_paths, TARGETS, strict=True)),
            encoding="utf-8",
        )
        parc_dir = subject_dir / "target_parcellation" / "fsl" / f"{h}_ants_competitive_weight-unit"
        _save_nifti(parc_dir / f"{h}_targets_indexed_voxels.nii.gz", fsl_wta["labels"], affine, np.int16)
        _save_nifti(parc_dir / f"{h}_target_assignment_state.nii.gz", fsl_wta["assignment_state"], affine, np.uint8)
        _save_nifti(parc_dir / f"{h}_target_assigned_mask.nii.gz", fsl_wta["assigned_mask"], affine, np.uint8)
        _save_nifti(parc_dir / f"{h}_target_total_connectivity.nii.gz", fsl_wta["total_connectivity"], affine, np.float32)
        _save_nifti(parc_dir / f"{h}_target_dominant_probability.nii.gz", fsl_wta["dominant_probability"], affine, np.float32)
        _save_nifti(parc_dir / f"{h}_target_second_probability.nii.gz", fsl_wta["second_probability"], affine, np.float32)
        _save_nifti(parc_dir / f"{h}_target_margin.nii.gz", fsl_wta["margin"], affine, np.float32)
        _save_nifti(parc_dir / f"{h}_target_entropy.nii.gz", fsl_wta["entropy"], affine, np.float32)
        parc_rows = []
        source_maps = []
        for idx, t in enumerate(TARGETS, start=1):
            src_raw = tract_dir / f"seeds_to_{t}_from_mni_in_DWI_ants_thr.nii.gz"
            _save_nifti(src_raw, fsl_counts[..., idx - 1], affine, np.float32)
            source_maps.append(src_raw)
            _save_nifti(parc_dir / "raw" / f"{t}.nii.gz", fsl_counts[..., idx - 1], affine, np.float32)
            _save_nifti(parc_dir / "probability" / f"{t}.nii.gz", fsl_wta["probabilities"][idx - 1], affine, np.float32)
            parc_rows.append(
                {
                    "index": idx,
                    "hemisphere": h,
                    "engine": "fsl",
                    "registration_backend": "ants",
                    "mode": "competitive",
                    "connectivity_weighting": "unit",
                    "source_target_id": t,
                    "comparison_target_id": t,
                    "source_raw_map_path": str(src_raw),
                    "source_raw_sha256": _sha256_file(src_raw),
                    "raw_map_path": f"raw/{t}.nii.gz",
                    "probability_map_path": f"probability/{t}.nii.gz",
                }
            )
        out_seeds = tract_dir / "output_seeds.txt"
        fp.write_fsl_probtrackx_output_inventory(out_seeds, run_dir=tract_dir, target_list_path=t_list)
        seed_path = subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_ants_corrected.nii.gz"
        avoid_path = subject_dir / "masks_dwi" / "exclusion_masks" / "exclusion_in_DWI_ants.nii.gz"
        brain_path = subject_dir / "masks" / "b0_brain_mask_fsl.nii.gz"
        bpx_path = subject_dir / "bedpostx_cpu"
        ptx_inputs = {
            "artifact_root": subject_dir,
            "target_list_path": t_list,
            "seed_path": seed_path,
            "avoid_path": avoid_path,
            "brain_mask_path": brain_path,
            "bedpostx_path": bpx_path,
        }
        ptx_argv = fp.build_fsl_probtrackx_argv(
            **ptx_inputs,
            random_seed=42,
            weighting="unit",
            executable="probtrackx2",
            run_dir=tract_dir,
        )
        fsl_id = fp.build_fsl_identity(
            subject=SUBJECT,
            hemisphere=h,
            registration_backend="ants",
            tractography_type="st",
            mode="competitive",
            mode_suffix="_competitive_weight-unit",
            connectivity_weighting="unit",
            raw_unit=raw_unit_id("fsl", "unit"),
            compartment_scope="all",
        )
        receipt_path = results / "fsl_probtrackx_receipt.json"
        fp.write_fsl_probtrackx_receipt(
            receipt_path,
            **ptx_inputs,
            identity=fsl_id,
            configured_compartments=TARGETS,
            random_seed=42,
            run_dir=tract_dir,
            output_seeds_path=out_seeds,
            map_paths=source_maps,
            target_map_path=t_map,
            source_state_pre=fp.capture_fsl_probtrackx_input_state(**ptx_inputs, target_map_path=t_map),
            probtrackx_argv=ptx_argv,
        )
        with (parc_dir / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(parc_rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(parc_rows)
        _atomic_write_json(
            parc_dir / "target_parcellation_provenance.json",
            {"schema_version": "synthetic", "hemisphere": h, "registration_backend": "ants"},
        )
        (parc_dir / ".complete").write_text("{}\n", encoding="utf-8")
        (parc_dir / "upstream_receipts").mkdir(exist_ok=True)
        shutil.copy2(receipt_path, parc_dir / "upstream_receipts" / "fsl_probtrackx_receipt.json")

        # 2) FSL first-entry (--stop) companion
        root_sub = subject_dir.resolve(strict=True)
        src_info = rfe.load_source(root_sub, receipt_path)
        fe_dir = root_sub / "fsl_first_entry" / f"{h}_ants"
        fe_ptx = fe_dir / "probtrackx"
        fe_ptx.mkdir(parents=True, exist_ok=True)
        fe_counts = _make_arr("fsl_first_entry")
        fe_wta = rfe.compute_unthresholded_wta(np.moveaxis(fe_counts, -1, 0), seed_mask)
        stop_mask_path = fe_dir / "stop_mask.nii.gz"
        stop_info = rfe.build_union_stop_mask(src_info["target_paths"], stop_mask_path, reference_path=seed_path)

        fe_scalar_paths = {
            "labels": (fe_dir / "wta_labels.nii.gz", fe_wta["labels"], np.int16),
            "assignment_state": (fe_dir / "assignment_state.nii.gz", fe_wta["assignment_state"], np.uint8),
            "assigned_mask": (fe_dir / "assigned_mask.nii.gz", fe_wta["assigned_mask"], np.uint8),
            "total_connectivity": (fe_dir / "total_connectivity.nii.gz", fe_wta["total_connectivity"], np.float32),
            "dominant_probability": (fe_dir / "dominant_probability.nii.gz", fe_wta["dominant_probability"], np.float32),
            "second_probability": (fe_dir / "second_probability.nii.gz", fe_wta["second_probability"], np.float32),
            "margin": (fe_dir / "margin.nii.gz", fe_wta["margin"], np.float32),
            "entropy": (fe_dir / "entropy.nii.gz", fe_wta["entropy"], np.float32),
        }
        for p_out, arr_out, dt in fe_scalar_paths.values():
            _save_nifti(p_out, arr_out, affine, dt)

        fe_rows = []
        fe_map_recs = []
        hits_by_t = {}
        probs_by_t = {}
        for idx, (t, trec, thash) in enumerate(
            zip(TARGETS, src_info["target_inventory"], stop_info["target_sha256s"], strict=True),
            start=1,
        ):
            pmap = fe_ptx / f"seeds_to_{t}_from_mni_in_DWI_ants_thr.nii.gz"
            hmap = fe_dir / "hits" / f"{t}.nii.gz"
            prmap = fe_dir / "probabilities" / f"{t}.nii.gz"
            _save_nifti(pmap, fe_counts[..., idx - 1], affine, np.float32)
            _save_nifti(hmap, fe_counts[..., idx - 1] * seed_mask, affine, np.float32)
            _save_nifti(prmap, fe_wta["probabilities"][idx - 1], affine, np.float32)
            hits_by_t[t] = hmap
            probs_by_t[t] = prmap
            mrec = rfe._file_record(pmap, root=root_sub)
            fe_map_recs.append(
                {
                    "ordinal": idx,
                    "target_id": t,
                    "compartment": str(trec["compartment"]),
                    "basename": pmap.name,
                    "path": mrec["path"],
                    "size_bytes": mrec["size_bytes"],
                    "sha256": mrec["sha256"],
                    "target_sha256": thash,
                }
            )
            fe_rows.append(
                {
                    "index": idx,
                    "target_id": t,
                    "compartment": t,
                    "hemisphere": h,
                    "registration_backend": "ants",
                    "source_mask_path": str(trec["target_path"]),
                    "probtrackx_map_path": str(mrec["path"]),
                    "hit_map_path": f"hits/{t}.nii.gz",
                    "probability_map_path": f"probabilities/{t}.nii.gz",
                    "probtrackx_map_sha256": str(mrec["sha256"]),
                }
            )
        fe_out_seeds = fe_ptx / "output_seeds.txt"
        fp.write_fsl_probtrackx_output_inventory(fe_out_seeds, run_dir=fe_ptx, target_list_path=t_list)
        fe_manifest = fe_dir / "target_manifest.tsv"
        with fe_manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(fe_rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(fe_rows)
        fe_codebook = fe_dir / "assignment_state_codebook.json"
        _atomic_write_json(
            fe_codebook,
            {
                "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
                "assignment_policy_id": "neurosnake-target-argmax-abstention-v1",
                "indexed_unassigned_label": 0,
                "state_codes": {str(k): v for k, v in ASSIGNMENT_STATE_CODEBOOK.items()},
            },
        )
        pre_st = fp.capture_fsl_probtrackx_input_state(
            artifact_root=root_sub,
            target_list_path=t_list,
            seed_path=seed_path,
            avoid_path=avoid_path,
            brain_mask_path=brain_path,
            bedpostx_path=bpx_path,
            target_map_path=t_map,
        )
        parc_body = {
            **{k: rfe._file_record(v[0], root=root_sub) for k, v in fe_scalar_paths.items()},
            "codebook": rfe._file_record(fe_codebook, root=root_sub),
            "target_manifest": rfe._file_record(fe_manifest, root=root_sub),
            "hits": {t: rfe._file_record(hits_by_t[t], root=root_sub) for t in TARGETS},
            "probabilities": {t: rfe._file_record(probs_by_t[t], root=root_sub) for t in TARGETS},
        }
        tool_argv = rfe.build_first_entry_probtrackx_argv(
            source_argv=src_info["tool_argv"],
            run_relative=fe_ptx.relative_to(root_sub).as_posix(),
            stop_relative=stop_mask_path.relative_to(root_sub).as_posix(),
        )
        bind_flags = rfe.build_container_bind_flags(root_sub, artifact_root=root_sub, target_list_path=t_list)
        fe_receipt: dict[str, object] = {
            "schema_version": rfe.FSL_FIRST_ENTRY_RECEIPT_SCHEMA,
            "route": rfe.ROUTE_NAME,
            "identity": src_info["identity"],
            "random_seed": 42,
            "configured_compartments": list(TARGETS),
            "target_order": list(TARGETS),
            "source_receipt": {
                **rfe._file_record(receipt_path, root=root_sub),
                "receipt_payload_sha256": src_info["receipt_payload_sha256"],
            },
            "stop_mask": {
                **rfe._file_record(stop_mask_path, root=root_sub),
                "voxel_count": stop_info["voxel_count"],
                "target_sha256s": stop_info["target_sha256s"],
            },
            "command": {
                "runtime": "apptainer",
                "container_argv": ["apptainer", "exec", "--cleanenv", *bind_flags, str(image_paths["fsl"].resolve()), *tool_argv],
                "tool_argv": list(tool_argv),
                "cwd": "subject_artifact_root",
            },
            "container": {
                "path": str(image_paths["fsl"].resolve()),
                "size_bytes": image_paths["fsl"].stat().st_size,
                "sha256": _sha256_file(image_paths["fsl"]),
            },
            "causal_inputs": {
                "pre": pre_st,
                "post": pre_st,
                "equality_sha256": rfe._canonical_sha256({"pre": pre_st, "post": pre_st}),
            },
            "target_inventory": src_info["target_inventory"],
            "probtrackx_outputs": {
                "output_seeds": rfe._file_record(fe_out_seeds, root=root_sub),
                "maps": fe_map_recs,
                "map_inventory_sha256": rfe._canonical_sha256(fe_map_recs),
            },
            "parcellation_outputs": {
                **parc_body,
                "ledger_sha256": rfe._canonical_sha256(parc_body),
            },
        }
        fe_receipt["receipt_payload_sha256"] = rfe._payload_sha256(fe_receipt)
        _atomic_write_json(fe_dir / "fsl_first_entry_receipt.json", fe_receipt)

        # FTB parity cells
        for route_name, arr_src in (("fsl_traversal", fsl_counts), ("fsl_first_entry", fe_counts)):
            w = rfe.compute_unthresholded_wta(np.moveaxis(arr_src, -1, 0), seed_mask)
            slug = f"{route_name}_{h}_ants"
            ftb_p = subject_dir / "fsl_find_the_biggest" / slug / "find_the_biggest_labels.nii.gz"
            _save_nifti(ftb_p, w["labels"], affine, np.int16)
            u_vox = int(((w["assignment_state"] == 6) & seed_mask).sum())
            z_vox = int(((w["assignment_state"] == 1) & seed_mask).sum())
            ftb_cells.append(
                {
                    "schema_version": "neurosnake.find-the-biggest-cell.v1",
                    "status": "PASS",
                    "measured_in_container": False,
                    "evidence_grade": "synthetic_host_fake",
                    "route": route_name,
                    "cell_slug": slug,
                    "identity": {
                        "subject": SUBJECT,
                        "hemisphere": h,
                        "registration_backend": "ants",
                        "tractography_type": "st",
                        "mode": "competitive",
                        "connectivity_weighting": "unit",
                        "compartment_scope": "all",
                    },
                    "target_order": list(TARGETS),
                    "find_the_biggest_output": {
                        "path": ftb_p.relative_to(subject_dir).as_posix(),
                        "sha256": _sha256_file(ftb_p),
                    },
                    "partitions": {
                        "seed_voxels": int(seed_mask.sum()),
                        "outside_seed_voxels": int((~seed_mask).sum()),
                        "unique_positive_max_voxels": u_vox,
                        "unique_positive_max_matching_voxels": u_vox,
                        "unique_positive_max_mismatch_voxels": 0,
                        "unique_positive_max_parity": 1.0,
                        "zero_signal_voxels": z_vox,
                        "zero_signal_mismatch_voxels": 0,
                        "positive_tie_voxels": 0,
                        "ftb_first_listed_tie_voxels": 0,
                        "neurosnake_tie_unassigned_voxels": 0,
                        "threshold_abstained_voxels": 0,
                    },
                    "failures": [],
                }
            )

        # 3 & 4) MRtrix traversal cell + real validate_mrtrix_group + real write_traversal_outputs
        root_h = subject_dir / "mrtrix_traversal_st" / f"{h}_ants"
        stem = f"{SUBJECT}_{h}_ants"
        cell_dir = root_h / "cell" / stem
        cell_dir.mkdir(parents=True, exist_ok=True)
        tck_path = cell_dir / f"{stem}.tck"
        s1_vox = np.argwhere(zones[h]["S1"] & seed_mask)[:TRACK_COUNT]
        world_pts = [nib.affines.apply_affine(affine, v.astype(float)) for v in s1_vox]
        tracks = [
            np.vstack([pt, pt + np.array([0.0, 4.0 + i, 0.0])]).astype(np.float32)
            for i, pt in enumerate(world_pts)
        ]
        nib.streamlines.save(nib.streamlines.Tractogram(tracks, affine_to_rasmm=np.eye(4)), str(tck_path))
        seeds_csv = cell_dir / f"{stem}_seeds.csv"
        seeds_csv.write_text(
            "# Track_index, Seed_index, Pos_x, Pos_y, Pos_z\n"
            + "".join(
                f"{idx},0,{pt[0]:.6f},{pt[1]:.6f},{pt[2]:.6f}\n"
                for idx, pt in enumerate(world_pts)
            ),
            encoding="utf-8",
        )
        stats_txt = cell_dir / f"{stem}_stats.txt"
        stats_txt.write_text(f"count: {TRACK_COUNT}\n", encoding="utf-8")
        art_val = cell_dir / "artifact_validation.json"
        artifact_validation.validate_mrtrix_group(
            tck_paths=[tck_path],
            tckinfo_paths=[stats_txt],
            seed_paths=[seeds_csv],
            receipt_path=art_val,
            identity={"subject": SUBJECT, "hemisphere": h, "registration_backend": "ants"},
            allow_individual_zero=False,
        )

        # Native gate & cell_provenance
        evidence_dir = root_h / "postanalysis_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        fake_rt = root / f"fake_mrtrix_rt_{h}.py"
        fake_rt.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\nfrom pathlib import Path\n"
            "args = sys.argv[1:]\ntool = args[3]\n"
            "if tool == 'tckedit': Path(args[5]).write_bytes(b'zero')\n"
            "elif tool == 'tckinfo':\n"
            f"    c = 0 if Path(args[4]).name == 'native-exclusion-violations.tck' else {TRACK_COUNT}\n"
            "    print(f'count: {c}')\n",
            encoding="utf-8",
        )
        fake_rt.chmod(0o755)
        val_tsv = evidence_dir / "container-validation.tsv"
        val_tsv.write_text(
            "container\tfsl_version\tptx2_version\tprobtrackx2_gpu\tmrtrix_version\tstatus\n"
            f"{image_paths['mrtrix_with_fsl'].resolve()}\t6.0.7.22\t2602.0\t/opt/fsl/bin/probtrackx2_gpu\t"
            f"{MRTRIX_COMMIT}\taccepted\n",
            encoding="utf-8",
        )
        _atomic_write_json(evidence_dir / "mrtrix_commit.json", {"commit": MRTRIX_COMMIT, "source": "discovered"})
        gate = run_native_exclusion_gate(
            runtime=str(fake_rt),
            container_path=image_paths["mrtrix_with_fsl"],
            container_validation_path=val_tsv,
            expected_mrtrix_commit=MRTRIX_COMMIT,
            tck_path=tck_path,
            exclusion_mask_path=avoid_path,
            output_dir=evidence_dir / "native_gate",
            threads=1,
        )
        tck_sha = _sha256_file(tck_path)
        _atomic_write_json(
            cell_dir / "cell_provenance.json",
            {
                "schema_version": "neurosnake.traversal-cell.v2",
                "complete": True,
                "returncode": 0,
                "subject": SUBJECT,
                "hemisphere": h,
                "registration_backend": "ants",
                "source": {"branch": "main", "commit": SOURCE_COMMIT},
                "container": {
                    "path": str(image_paths["mrtrix_with_fsl"]),
                    "size_bytes": image_paths["mrtrix_with_fsl"].stat().st_size,
                    "sha256": _sha256_file(image_paths["mrtrix_with_fsl"]),
                },
                "rng": {"state": "controlled", "mode": "controlled", "stage_seed": 1111 if h == "left" else 2222},
                "outputs": {
                    "tck": {"path": str(tck_path), "size_bytes": tck_path.stat().st_size, "sha256": tck_sha},
                    "seeds": {"path": str(seeds_csv), "size_bytes": seeds_csv.stat().st_size, "sha256": _sha256_file(seeds_csv)},
                    "tckinfo": {"path": str(stats_txt), "size_bytes": stats_txt.stat().st_size, "sha256": _sha256_file(stats_txt)},
                    "artifact_validation": {"path": str(art_val), "size_bytes": art_val.stat().st_size, "sha256": _sha256_file(art_val)},
                },
            },
        )
        _atomic_write_json(
            evidence_dir / verify_demo.IMMUTABILITY_NAME,
            traversal_route.immutability_record(tck_sha, tck_sha, tck_sha, tck_path=str(tck_path)),
        )

        # Build traversal bundle via real write_traversal_outputs & verify_traversal_bundle
        mt_arr = _make_arr("mrtrix_traversal")
        mfe_arr = _make_arr("mrtrix_first_entry")
        seed_voxels = np.argwhere(seed_mask).astype(np.int32)
        n_seed = len(seed_voxels)
        attempts = np.full(n_seed, STARTS, dtype=np.int64)
        accepted = np.full(n_seed, STARTS, dtype=np.int64)

        def _bundle_wta(c3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            sub = c3d[seed_mask]
            tot = sub.sum(axis=1)
            mx = sub.max(axis=1)
            tied = (sub == mx[:, None]) & (tot[:, None] > 0)
            tc = tied.sum(axis=1)
            lbl = np.where((tot > 0) & (tc == 1), sub.argmax(axis=1) + 1, 0).astype(np.int16)
            st = np.where(tot == 0, 0, np.where(tc == 1, 1, 2)).astype(np.uint8)
            return lbl, st

        mt_lbl, mt_st = _bundle_wta(mt_arr)
        mfe_lbl, mfe_st = _bundle_wta(mfe_arr)
        reach = np.minimum(accepted, np.rint(mt_arr[seed_mask].max(axis=1)).astype(np.int64))
        src_obj = {"branch": "main", "commit": SOURCE_COMMIT}
        t_res = traversal.TraversalAnalysisResult(
            target_ids=TARGETS,
            seed_voxels=seed_voxels,
            attempts=attempts,
            accepted_counts=accepted,
            traversal_counts=mt_arr[seed_mask],
            first_entry_counts=mfe_arr[seed_mask],
            traversal_labels=mt_lbl,
            traversal_state=mt_st,
            traversal_ties=np.zeros((n_seed, 3), dtype=bool),
            first_entry_labels=mfe_lbl,
            first_entry_state=mfe_st,
            first_entry_ties=np.zeros((n_seed, 3), dtype=bool),
            seed_shape=shape,
            seed_affine=affine,
            metadata={
                "schema_version": traversal.SCHEMA_VERSION,
                "campaign": "neurosnake-mrtrix-traversal-v1",
                "policy": traversal.POLICY,
                "estimator_policy": dict(traversal.TWO_ARM_FIRST_ENTRY_POLICY),
                "identity": {"subject": SUBJECT, "hemisphere": h, "registration_backend": "ants"},
                "source": dict(src_obj),
                "producer_sources": {"traversal": dict(src_obj)},
                "producer": {
                    "source": dict(src_obj),
                    "argv": ["tckgen", "wm_fod_norm.mif", "-seed_random_per_voxel", "seed.nii.gz", str(STARTS)],
                    "rng": {"state": "controlled", "stage_seed": 1111 if h == "left" else 2222},
                    "container": {"path": str(image_paths["mrtrix_with_fsl"]), "sha256": _sha256_file(image_paths["mrtrix_with_fsl"])},
                },
                "target_ids": list(TARGETS),
                "target_contract": "dynamic",
                "starts_per_voxel": STARTS,
                "starts_per_declared_seed_voxel": STARTS,
                "declared_seed_voxel_count": n_seed,
                "configured_attempt_count": n_seed * STARTS,
                "track_count": TRACK_COUNT,
                "native_exclusion_gate": gate,
                "parameters": {
                    "exclusion_boundary_mismatch_maximum_fraction": traversal.EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX,
                    "normalization_denominator": "configured_starts_per_seed_voxel",
                    **traversal.TWO_ARM_FIRST_ENTRY_POLICY,
                },
                "integrity": {
                    "native_exclusion_violation_count": 0,
                    "native_exclusion_gate_passed": True,
                    "independent_densified_chord_exclusion_intersection_count": 0,
                    "independent_densified_chord_exclusion_mismatch_fraction": 0.0,
                    "independent_densified_chord_exclusion_mismatch_gate_passed": True,
                },
                "input_file_ledger": [
                    {"role": "tck", "path": str(tck_path), "size_bytes": tck_path.stat().st_size, "sha256": tck_sha}
                ],
            },
            target_contract="dynamic",
            starts_per_voxel=STARTS,
            target_reaching_counts=reach,
            target_free_accepted_counts=accepted - reach,
            first_entry_reaching_counts=reach,
        )
        traversal.write_traversal_outputs(t_res, root_h / "postanalysis")
        traversal.verify_traversal_bundle(root_h / "postanalysis")

    # Write FTB parity report, containers.json, snakemake.log, dryrun.log
    tot_u = sum(int(c["partitions"]["unique_positive_max_voxels"]) for c in ftb_cells)
    tot_z = sum(int(c["partitions"]["zero_signal_voxels"]) for c in ftb_cells)
    _atomic_write_json(
        run_dir / "find_the_biggest_parity.json",
        {
            "schema_version": "neurosnake.find-the-biggest-parity.v1",
            "subject_root": str(subject_dir),
            "runtime": "apptainer",
            "overall_status": "PASS",
            "measured_in_container": False,
            "evidence_grade": "synthetic_host_fake",
            "cell_count": len(ftb_cells),
            "totals": {
                "seed_voxels": sum(int(c["partitions"]["seed_voxels"]) for c in ftb_cells),
                "outside_seed_voxels": sum(int(c["partitions"]["outside_seed_voxels"]) for c in ftb_cells),
                "unique_positive_max_voxels": tot_u,
                "unique_positive_max_matching_voxels": tot_u,
                "unique_positive_max_mismatch_voxels": 0,
                "unique_positive_max_parity": 1.0,
                "zero_signal_voxels": tot_z,
                "zero_signal_mismatch_voxels": 0,
                "positive_tie_voxels": 0,
                "ftb_first_listed_tie_voxels": 0,
                "threshold_abstained_voxels": 0,
            },
            "cells": ftb_cells,
            "failures": [],
        },
    )
    (run_dir / "containers.json").write_text(json.dumps(containers, indent=2) + "\n", encoding="utf-8")

    ts = "[Sat Oct 24 18:08:28 2026]"
    jobs = [
        ("traversal_cell_mrtrix_st", "left"),
        ("traversal_cell_mrtrix_st", "right"),
        ("build_subject_qc_report", None),
        ("gate_subject_qc", None),
        ("all", None),
    ]
    counts = Counter(r for r, _ in jobs)
    log_lines = ["Building DAG of jobs...", "Job stats:", "job      count", "-----  -------"]
    log_lines += [f"{r:<5}  {n:>7}" for r, n in sorted(counts.items())]
    log_lines += [f"{'total':<5}  {len(jobs):>7}", ""]
    for jid, (rule, hemi) in enumerate(jobs, start=1):
        hdr = "localrule" if rule == "all" else "rule"
        log_lines += [ts, f"{hdr} {rule}:", f"    jobid: {jid}"]
        if rule != "all":
            wc = [f"subject={SUBJECT}", "alg=ants"]
            if hemi:
                wc.append(f"hemisphere={hemi}")
            log_lines.append(f"    wildcards: {', '.join(wc)}")
        sh = (
            f"python3 run_traversal_cell.py --subject {SUBJECT} --hemisphere {hemi} --starts {STARTS}"
            if rule == "traversal_cell_mrtrix_st"
            else ("None" if rule == "all" else f"echo {rule}")
        )
        log_lines += [f"Shell command: {sh}", ts, f"Finished jobid: {jid} (Rule: {rule})"]
        log_lines.append(f"{jid} of {len(jobs)} steps ({100 * jid // len(jobs)}%) done")
    (run_dir / "snakemake.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (run_dir / "dryrun.log").write_text("dry run: 5 jobs\n", encoding="utf-8")

    return {"output_root": output_root, "subject_dir": subject_dir, "run_dir": run_dir}


def _copy_bundle(src_root: Path, dst_root: Path) -> dict[str, Path]:
    shutil.copytree(src_root, dst_root, symlinks=False)
    return {
        "output_root": dst_root / "output",
        "subject_dir": dst_root / "output" / SUBJECT,
        "run_dir": dst_root / "run",
    }


# ---------------------------------------------------------------------------
# Part B: Execution of Positive Baseline Control & All 5 Real Fault Injections
# ---------------------------------------------------------------------------


def _run_input_audit_cli(input_dir: Path, out_json: Path) -> tuple[int, dict[str, Any]]:
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(WORKFLOW_LIB / "neurosnake" / "input_audit.py"),
            "--input-dir",
            str(input_dir),
            "--subjects",
            SUBJECT,
            "--phase-pair",
            "AP",
            "PA",
            "--json",
            str(out_json),
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    return completed.returncode, payload


def _run_neurosnake_validate_and_cohort(
    cfg_path: Path,
    *,
    subcommand: str = "plan",
) -> tuple[int, str, str, list[str]]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORKFLOW_LIB)
    argv = [sys.executable, "-m", "neurosnake", subcommand, "--config", str(cfg_path), "--format", "json"]
    if subcommand == "plan":
        argv.extend(["--cores", "1"])
    cli = subprocess.run(
        argv,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    outer_code = ""
    inner_codes: list[str] = []
    for stream_text in (cli.stdout, cli.stderr):
        for chunk in stream_text.splitlines():
            chunk = chunk.strip()
            if chunk.startswith("{") and chunk.endswith("}"):
                try:
                    err_doc = json.loads(chunk)
                except ValueError:
                    continue
                if isinstance(err_doc, Mapping):
                    top_code = str(err_doc.get("code") or "")
                    if top_code and top_code not in inner_codes:
                        inner_codes.append(top_code)
                    sub_err = err_doc.get("error")
                    if isinstance(sub_err, Mapping) and sub_err.get("code"):
                        sub_code = str(sub_err["code"])
                        if sub_code not in inner_codes:
                            inner_codes.append(sub_code)
        if "COHORT_NO_SUBJECT_LEFT" in stream_text and "COHORT_NO_SUBJECT_LEFT" not in inner_codes:
            inner_codes.append("COHORT_NO_SUBJECT_LEFT")
    resolved = ns_config.resolve_run_spec([cfg_path])
    try:
        ns_inputs.resolve_input_cohort(resolved.config, validate_content=True)
    except PreflightError as exc:
        outer_code = exc.record.code
        if isinstance(exc.details, list):
            for item in exc.details:
                if isinstance(item, Mapping) and item.get("code"):
                    code_str = str(item["code"])
                    if code_str not in inner_codes:
                        inner_codes.append(code_str)
    return cli.returncode, cli.stderr.strip(), outer_code, inner_codes


def _run_verify_demo_cli(phantom_dir: Path, output_root: Path, run_dir: Path) -> tuple[int, dict[str, Any]]:
    completed = subprocess.run(
        [
            sys.executable,
            str(DEMO_DIR / "verify_demo.py"),
            "--demo-dir",
            str(phantom_dir),
            "--output-root",
            str(output_root),
            "--run-dir",
            str(run_dir),
            "--profile",
            "fast",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    vpath = run_dir / "verification.json"
    doc = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
    return completed.returncode, doc


def evaluate_fault_suite_verdict(
    *,
    positive_control_passed: bool,
    fault_results: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    """Compute fail-closed overall status; any uncaught fault or broken baseline fails."""
    uncaught = [
        str(f["fault_id"])
        for f in fault_results
        if not bool(f.get("caught_as_expected"))
        or not all(bool(p.get("passed_expectation")) for p in f.get("probes", []))
    ]
    all_caught = bool(fault_results) and len(uncaught) == 0
    overall = "PASS" if (positive_control_passed and all_caught) else "FAIL"
    return {
        "overall_status": overall,
        "positive_control_passed": bool(positive_control_passed),
        "all_faults_caught": all_caught,
        "fault_count": len(fault_results),
        "caught_fault_count": len(fault_results) - len(uncaught),
        "uncaught_faults": uncaught,
    }


def run_fault_injection_suite(output_dir: str | Path) -> dict[str, object]:
    """Generate phantom copies, execute positive control + all 5 real fault injections, and write the report."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="neurosnake-fault-suite-") as tmp_raw:
        ws = Path(tmp_raw)
        phantom_dir = ws / "phantom"

        spec = importlib.util.spec_from_file_location("demo_make_phantom_fi", DEMO_DIR / "make_phantom.py")
        assert spec is not None and spec.loader is not None
        phantom_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(phantom_mod)
        phantom_mod.write_outputs(phantom_dir, seed=20260804)
        manifest = json.loads((phantom_dir / "phantom_manifest.json").read_text(encoding="utf-8"))

        # Build baseline valid bundle & run positive controls
        base_bundle_root = ws / "baseline_bundle"
        base_bundle = _build_valid_phantom_bundle(base_bundle_root, phantom_dir)
        clean_audit_rc, clean_audit_doc = _run_input_audit_cli(
            phantom_dir / "input",
            ws / "clean_input_audit.json",
        )
        clean_cfg = _render_host_validation_config(
            ws / "clean_validate.yaml",
            phantom_dir=phantom_dir,
            input_dir=phantom_dir / "input",
            output_dir=ws / "clean_out",
        )
        clean_val_rc, _, clean_outer, clean_inner = _run_neurosnake_validate_and_cohort(
            clean_cfg, subcommand="validate"
        )
        clean_ver_rc, clean_ver_doc = _run_verify_demo_cli(
            phantom_dir,
            base_bundle["output_root"],
            base_bundle["run_dir"],
        )
        positive_control = {
            "input_audit_exit_code": clean_audit_rc,
            "input_audit_fail_subjects": clean_audit_doc.get("summary", {}).get("fail"),
            "neurosnake_validate_exit_code": clean_val_rc,
            "verify_demo_exit_code": clean_ver_rc,
            "verify_demo_overall_status": clean_ver_doc.get("overall"),
            "passed": bool(
                clean_audit_rc == 0
                and clean_audit_doc.get("summary", {}).get("fail") == 0
                and clean_val_rc == 0
                and not clean_outer
                and not clean_inner
                and clean_ver_rc == 0
                and clean_ver_doc.get("overall") == "PASS"
            ),
        }

        fault_results: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # Fault 1: Gradient count / .bvec mismatch & non-finite NaN gradient
        # ------------------------------------------------------------------
        f1a_in = ws / "fault1a_input"
        shutil.copytree(phantom_dir / "input", f1a_in)
        bvec_1a = f1a_in / SUBJECT / "base" / "AP.bvec"
        bvec_rows = [line.split() for line in bvec_1a.read_text(encoding="utf-8").splitlines() if line.strip()]
        bvec_1a.write_text("\n".join(" ".join(r[:-1]) for r in bvec_rows) + "\n", encoding="utf-8")

        rc_1a_aud, doc_1a_aud = _run_input_audit_cli(f1a_in, ws / "f1a_audit.json")
        codes_1a_aud = [f["code"] for f in doc_1a_aud["results"][0]["findings"] if f["severity"] == "FAIL"]
        cfg_1a = _render_host_validation_config(
            ws / "f1a.yaml",
            phantom_dir=phantom_dir,
            input_dir=f1a_in,
            output_dir=ws / "f1a_out",
        )
        rc_1a_val, _, outer_1a, inner_1a = _run_neurosnake_validate_and_cohort(cfg_1a)

        f1b_in = ws / "fault1b_input"
        shutil.copytree(phantom_dir / "input", f1b_in)
        bvec_1b = f1b_in / SUBJECT / "base" / "AP.bvec"
        rows_1b = [line.split() for line in bvec_1b.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows_1b[0][5] = "NaN"
        bvec_1b.write_text("\n".join(" ".join(r) for r in rows_1b) + "\n", encoding="utf-8")

        rc_1b_aud, doc_1b_aud = _run_input_audit_cli(f1b_in, ws / "f1b_audit.json")
        codes_1b_aud = [f["code"] for f in doc_1b_aud["results"][0]["findings"] if f["severity"] == "FAIL"]
        cfg_1b = _render_host_validation_config(
            ws / "f1b.yaml",
            phantom_dir=phantom_dir,
            input_dir=f1b_in,
            output_dir=ws / "f1b_out",
        )
        rc_1b_val, _, outer_1b, inner_1b = _run_neurosnake_validate_and_cohort(cfg_1b)

        f1_probes = [
            {
                "name": "bvec_column_drop_input_audit_cli",
                "entrypoint": "python -I workflow/lib/neurosnake/input_audit.py",
                "exit_code": rc_1a_aud,
                "grade": doc_1a_aud["results"][0]["verdict"],
                "codes": codes_1a_aud,
                "passed_expectation": rc_1a_aud == 3 and "INPUT_COUNT_MISMATCH" in codes_1a_aud,
            },
            {
                "name": "bvec_column_drop_neurosnake_preflight_cli",
                "entrypoint": "python -m neurosnake plan",
                "exit_code": rc_1a_val,
                "grade": "FAIL" if rc_1a_val != 0 else "PASS",
                "codes": [outer_1a, *inner_1a],
                "passed_expectation": rc_1a_val == 65
                and "COHORT_NO_SUBJECT_LEFT" in inner_1a
                and "INPUT_COUNT_MISMATCH" in inner_1a,
            },
            {
                "name": "bvec_nan_input_audit_cli",
                "entrypoint": "python -I workflow/lib/neurosnake/input_audit.py",
                "exit_code": rc_1b_aud,
                "grade": doc_1b_aud["results"][0]["verdict"],
                "codes": codes_1b_aud,
                "passed_expectation": rc_1b_aud == 3 and "INPUT_GRADIENT_TABLE_INVALID" in codes_1b_aud,
            },
            {
                "name": "bvec_nan_neurosnake_preflight_cli",
                "entrypoint": "python -m neurosnake plan",
                "exit_code": rc_1b_val,
                "grade": "FAIL" if rc_1b_val != 0 else "PASS",
                "codes": [outer_1b, *inner_1b],
                "passed_expectation": rc_1b_val == PreflightError.exit_code and "INPUT_PROVIDER_INVALID" in inner_1b,
            },
        ]
        f1_codes = sorted({c for p in f1_probes for c in p["codes"] if c})
        fault_results.append(
            {
                "fault_id": "fault_1_gradient_bvec_corruptions",
                "title": "Gradient count (.bvec column drop) and non-finite NaN gradient table",
                "failure_class": failure_taxonomy.classify("INPUT_COUNT_MISMATCH"),
                "detected_at": "cohort_audit / run_preflight",
                "observed_grades": sorted({p["grade"] for p in f1_probes}),
                "observed_codes": f1_codes,
                "probes": f1_probes,
                "caught_as_expected": all(p["passed_expectation"] for p in f1_probes),
            }
        )

        # ------------------------------------------------------------------
        # Fault 2: Non-opposed AP/PA phase-encoding & qform/sform conflict
        # ------------------------------------------------------------------
        f2a_in = ws / "fault2a_input"
        shutil.copytree(phantom_dir / "input", f2a_in)
        pa_json = f2a_in / SUBJECT / "base" / "PA.json"
        pa_doc = json.loads(pa_json.read_text(encoding="utf-8"))
        ap_doc = json.loads((f2a_in / SUBJECT / "base" / "AP.json").read_text(encoding="utf-8"))
        pa_doc["PhaseEncodingDirection"] = ap_doc["PhaseEncodingDirection"]  # non-opposed ("j-" == "j-")
        pa_json.write_text(json.dumps(pa_doc, indent=2) + "\n", encoding="utf-8")

        rc_2a_aud, doc_2a_aud = _run_input_audit_cli(f2a_in, ws / "f2a_audit.json")
        codes_2a_aud = [f["code"] for f in doc_2a_aud["results"][0]["findings"] if f["severity"] == "FAIL"]
        cfg_2a = _render_host_validation_config(
            ws / "f2a.yaml",
            phantom_dir=phantom_dir,
            input_dir=f2a_in,
            output_dir=ws / "f2a_out",
        )
        rc_2a_val, _, outer_2a, inner_2a = _run_neurosnake_validate_and_cohort(cfg_2a)

        f2b_in = ws / "fault2b_input"
        shutil.copytree(phantom_dir / "input", f2b_in)
        ap_nii_path = f2b_in / SUBJECT / "base" / "AP.nii.gz"
        ap_img = nib.load(str(ap_nii_path))
        ap_data = np.asarray(ap_img.dataobj)
        sform_mat = ap_img.affine.copy()
        qform_mat = ap_img.affine.copy()
        qform_mat[0, 3] += 12.0  # 12 mm translation conflict between qform and sform
        corrupt_ap = nib.Nifti1Image(ap_data, sform_mat, ap_img.header.copy())
        corrupt_ap.set_sform(sform_mat, code=1)
        corrupt_ap.set_qform(qform_mat, code=1)
        nib.save(corrupt_ap, str(ap_nii_path))

        rc_2b_aud, doc_2b_aud = _run_input_audit_cli(f2b_in, ws / "f2b_audit.json")
        codes_2b_aud = [f["code"] for f in doc_2b_aud["results"][0]["findings"] if f["severity"] == "FAIL"]
        cfg_2b = _render_host_validation_config(
            ws / "f2b.yaml",
            phantom_dir=phantom_dir,
            input_dir=f2b_in,
            output_dir=ws / "f2b_out",
        )
        rc_2b_val, _, outer_2b, inner_2b = _run_neurosnake_validate_and_cohort(cfg_2b)

        f2_probes = [
            {
                "name": "non_opposed_phase_encoding_input_audit_cli",
                "entrypoint": "python -I workflow/lib/neurosnake/input_audit.py",
                "exit_code": rc_2a_aud,
                "grade": doc_2a_aud["results"][0]["verdict"],
                "codes": codes_2a_aud,
                "passed_expectation": rc_2a_aud == 3 and "INPUT_PHASE_ENCODING_NOT_OPPOSED" in codes_2a_aud,
            },
            {
                "name": "non_opposed_phase_encoding_neurosnake_preflight_cli",
                "entrypoint": "python -m neurosnake plan",
                "exit_code": rc_2a_val,
                "grade": "FAIL" if rc_2a_val != 0 else "PASS",
                "codes": [outer_2a, *inner_2a],
                "passed_expectation": rc_2a_val == 65
                and "COHORT_NO_SUBJECT_LEFT" in inner_2a
                and "INPUT_PHASE_ENCODING_NOT_OPPOSED" in inner_2a,
            },
            {
                "name": "qform_sform_conflict_input_audit_cli",
                "entrypoint": "python -I workflow/lib/neurosnake/input_audit.py",
                "exit_code": rc_2b_aud,
                "grade": doc_2b_aud["results"][0]["verdict"],
                "codes": codes_2b_aud,
                "passed_expectation": rc_2b_aud == 3 and "INPUT_QFORM_SFORM_CONFLICT" in codes_2b_aud,
            },
            {
                "name": "qform_sform_conflict_neurosnake_preflight_cli",
                "entrypoint": "python -m neurosnake plan",
                "exit_code": rc_2b_val,
                "grade": "FAIL" if rc_2b_val != 0 else "PASS",
                "codes": [outer_2b, *inner_2b],
                "passed_expectation": rc_2b_val == 65
                and "COHORT_NO_SUBJECT_LEFT" in inner_2b
                and "INPUT_QFORM_SFORM_CONFLICT" in inner_2b,
            },
        ]
        f2_codes = sorted({c for p in f2_probes for c in p["codes"] if c})
        fault_results.append(
            {
                "fault_id": "fault_2_phase_encoding_and_qform_conflict",
                "title": "Swapped / non-opposed phase-encoding sidecars and NIfTI qform/sform conflict",
                "failure_class": failure_taxonomy.classify("INPUT_QFORM_SFORM_CONFLICT"),
                "detected_at": "cohort_audit / run_preflight",
                "observed_grades": sorted({p["grade"] for p in f2_probes}),
                "observed_codes": f2_codes,
                "probes": f2_probes,
                "caught_as_expected": all(p["passed_expectation"] for p in f2_probes),
            }
        )

        # ------------------------------------------------------------------
        # Fault 3: Shifted / out-of-brain or empty target mask
        # ------------------------------------------------------------------
        b3a = _copy_bundle(base_bundle_root, ws / "fault3a_empty_target")
        s3a = b3a["subject_dir"]
        ref_seed_img = nib.load(
            str(s3a / "masks_dwi" / "seed_masks" / "seed_left_from_mni_in_DWI_ants_corrected.nii.gz")
        )
        shape3 = tuple(int(v) for v in ref_seed_img.shape[:3])
        affine3 = ref_seed_img.affine.copy()

        # Zero out target_c in both hemispheres and zero its hit maps + recompute WTA labels
        for h in HEMISPHERES:
            tc_mask_p = s3a / "masks_dwi" / f"target_{h}" / "target_c" / "target_c_from_mni_in_DWI_ants_thr.nii.gz"
            _save_nifti(tc_mask_p, np.zeros(shape3, dtype=np.uint8), affine3, np.uint8)
            s_mask = np.asarray(
                nib.load(str(s3a / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_ants_corrected.nii.gz")).dataobj
            ) > 0
            fsl_res = s3a / "fsl_tract" / f"tractography_st_{h}_ants_competitive_weight-unit_results"
            _save_nifti(fsl_res / f"{h}_target_c_raw.nii.gz", np.zeros(shape3, dtype=np.float32), affine3, np.float32)
            raw_stack = np.stack(
                [np.asarray(nib.load(str(fsl_res / f"{h}_{t}_raw.nii.gz")).dataobj, dtype=np.float64) for t in TARGETS],
                axis=0,
            )
            w_fsl = rfe.compute_unthresholded_wta(raw_stack, s_mask)
            fsl_parc = s3a / "target_parcellation" / "fsl" / f"{h}_ants_competitive_weight-unit"
            _save_nifti(fsl_parc / f"{h}_targets_indexed_voxels.nii.gz", w_fsl["labels"], affine3, np.int16)

        # Invoke real stage_qc & subject_qc on empty target_c
        roles_3a = {
            "registered_seed_masks": [
                str(s3a / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_ants_corrected.nii.gz")
                for h in HEMISPHERES
            ],
            "registered_target_masks": [
                str(s3a / "masks_dwi" / f"target_{h}" / t / f"{t}_from_mni_in_DWI_ants_thr.nii.gz")
                for h in HEMISPHERES
                for t in TARGETS
            ],
        }
        stage_ev_3a = stage_qc.build_stage_evidence(
            "registered_masks",
            subject_root=s3a,
            plan={"roles": roles_3a, "config": {"enabled_stages": ["seed_mni2dwi_ants"]}},
        )
        subj_rep_3a = subject_qc.build_subject_qc_report(
            subject=SUBJECT,
            subject_root=s3a,
            config={"enabled_stages": ["seed_mni2dwi_ants"]},
            input_manifest={"provider": "custom", "shell_classification": "single_shell", "artifacts": {"t1": {"path": "T1.nii.gz"}}},
            expected_by_role=roles_3a,
            selected_targets=roles_3a["registered_target_masks"],
            execution_scope={"boundary": "registered_masks"},
            report_json=s3a / "qc" / "subject-report" / "report.json",
            report_html=s3a / "qc" / "subject-report" / "index.html",
        )
        reg_masks_sec_3a = next(sec for sec in subj_rep_3a["sections"] if sec["id"] == "registered_masks")
        rc_3a_ver, doc_3a_ver = _run_verify_demo_cli(phantom_dir, b3a["output_root"], b3a["run_dir"])
        failed_checks_3a = [c["name"] for c in doc_3a_ver.get("checks", []) if c.get("status") == "FAIL"]

        # Sub-case 3b: Shifted off-grid target_c mask
        b3b = _copy_bundle(base_bundle_root, ws / "fault3b_shifted_target")
        s3b = b3b["subject_dir"]
        shifted_aff = affine3.copy()
        shifted_aff[0, 3] += 24.0  # Shift target_c 24 mm off-grid
        tc_3b = s3b / "masks_dwi" / "target_left" / "target_c" / "target_c_from_mni_in_DWI_ants_thr.nii.gz"
        tc_3b_data = np.asarray(nib.load(str(tc_3b)).dataobj)
        _save_nifti(tc_3b, tc_3b_data, shifted_aff, np.uint8)

        stop_grid_err = ""
        try:
            rfe.build_union_stop_mask(
                [
                    s3b / "masks_dwi" / "target_left" / t / f"{t}_from_mni_in_DWI_ants_thr.nii.gz"
                    for t in TARGETS
                ],
                ws / "bad_stop_mask.nii.gz",
            )
        except Exception as exc:  # SpatialContractError / ValueError
            stop_grid_err = type(exc).__name__

        rc_3b_ver, doc_3b_ver = _run_verify_demo_cli(phantom_dir, b3b["output_root"], b3b["run_dir"])
        failed_checks_3b = [c["name"] for c in doc_3b_ver.get("checks", []) if c.get("status") == "FAIL"]

        f3_probes = [
            {
                "name": "empty_target_mask_stage_and_subject_qc",
                "entrypoint": "neurosnake.stage_qc::build_stage_evidence & subject_qc::build_subject_qc_report",
                "exit_code": 1 if (stage_ev_3a["status"] == "FAIL" and reg_masks_sec_3a["status"] == "FAIL") else 0,
                "grade": reg_masks_sec_3a["status"],
                "codes": [c["id"] for c in stage_ev_3a["checks"] if c["status"] == "FAIL"]
                + [c["id"] for c in reg_masks_sec_3a["checks"] if c["status"] == "FAIL"],
                "passed_expectation": stage_ev_3a["status"] == "FAIL" and reg_masks_sec_3a["status"] == "FAIL",
            },
            {
                "name": "empty_target_mask_verify_demo_cli",
                "entrypoint": "demo/verify_demo.py",
                "exit_code": rc_3a_ver,
                "grade": doc_3a_ver.get("overall", "FAIL"),
                "codes": failed_checks_3a,
                "passed_expectation": rc_3a_ver != 0
                and {"bilateral_targets", "expected_winners"}.issubset(set(failed_checks_3a)),
            },
            {
                "name": "shifted_off_grid_target_mask_union_stop_and_verify_demo",
                "entrypoint": "demo/run_fsl_first_entry.py::build_union_stop_mask & demo/verify_demo.py",
                "exit_code": rc_3b_ver,
                "grade": doc_3b_ver.get("overall", "FAIL"),
                "codes": ([stop_grid_err] if stop_grid_err else []) + failed_checks_3b,
                "passed_expectation": bool(stop_grid_err)
                and rc_3b_ver != 0
                and "integrity" in failed_checks_3b,
            },
        ]
        f3_codes = sorted({c for p in f3_probes for c in p["codes"] if c})
        fault_results.append(
            {
                "fault_id": "fault_3_target_mask_empty_and_shifted",
                "title": "Empty or shifted off-grid target mask (target_c)",
                "failure_class": "scientific_contract",
                "detected_at": "stage / subject_qc / demo_verifier",
                "observed_grades": sorted({p["grade"] for p in f3_probes}),
                "observed_codes": f3_codes,
                "probes": f3_probes,
                "caught_as_expected": all(p["passed_expectation"] for p in f3_probes),
            }
        )

        # ------------------------------------------------------------------
        # Fault 4: Truncated / tampered .tck tractogram & bundle
        # ------------------------------------------------------------------
        b4 = _copy_bundle(base_bundle_root, ws / "fault4_tck_tamper")
        s4 = b4["subject_dir"]
        cell_dir_4 = s4 / "mrtrix_traversal_st" / "left_ants" / "cell" / f"{SUBJECT}_left_ants"
        tck_4 = cell_dir_4 / f"{SUBJECT}_left_ants.tck"
        seeds_4 = cell_dir_4 / f"{SUBJECT}_left_ants_seeds.csv"
        prov_4 = cell_dir_4 / "cell_provenance.json"

        # 4a: Truncate streamline count in stats (1 vs 3 accepted seeds) -> validate_mrtrix_group
        stats_trunc = ws / "truncated_stats.txt"
        stats_trunc.write_text("count: 1\n", encoding="utf-8")
        av_code = ""
        try:
            artifact_validation.validate_mrtrix_group(
                tck_paths=[tck_4],
                tckinfo_paths=[stats_trunc],
                seed_paths=[seeds_4],
                receipt_path=ws / "f4a_receipt.json",
                identity={"subject": SUBJECT, "hemisphere": "left", "registration_backend": "ants"},
            )
        except artifact_validation.ArtifactValidationError as exc:
            av_code = exc.code

        # 4b: Byte-flip / truncate .tck after cell sealing -> immutability check & postanalysis driver CLI
        raw_tck = bytearray(tck_4.read_bytes())
        raw_tck[-8] ^= 0xFF
        tck_4.write_bytes(bytes(raw_tck[:-4]))  # both flipped and truncated!

        cell_recorded_sha = traversal_route.cell_tck_sha256(prov_4)
        tampered_sha = traversal_route.sha256_file(tck_4)
        imm_rec = traversal_route.immutability_record(
            cell_recorded_sha,
            tampered_sha,
            tampered_sha,
            tck_path=str(tck_4),
        )
        imm_raised = False
        try:
            traversal_route.assert_tractogram_unchanged(imm_rec)
        except traversal_route.TraversalRouteError:
            imm_raised = True

        # Also invoke real subprocess run_traversal_mrtrix_postanalysis.py on a fresh bundle target
        driver_ev_dir = ws / "f4_driver_evidence"
        driver_out_dir = ws / "f4_driver_bundle"
        driver_proc = subprocess.run(
            [
                sys.executable,
                str(WORKFLOW_SCRIPTS / "run_traversal_mrtrix_postanalysis.py"),
                "--subject-dir",
                str(s4),
                "--cell-dir",
                str(cell_dir_4),
                "--subject",
                SUBJECT,
                "--hemisphere",
                "left",
                "--alg",
                "ants",
                "--output-dir",
                str(driver_out_dir),
                "--evidence-dir",
                str(driver_ev_dir),
                "--container",
                str(ws / "fault4_tck_tamper" / "containers" / "mrtrix_with_fsl.sif"),
                "--runtime",
                "apptainer",
                "--threads",
                "1",
                "--starts-per-voxel",
                str(STARTS),
                "--campaign",
                "neurosnake-mrtrix-traversal-v1",
                "--expected-source-commit",
                SOURCE_COMMIT,
                "--target",
                f"target_a={s4 / 'masks_dwi/target_left/target_a/target_a_from_mni_in_DWI_ants_thr.nii.gz'}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        failed_imm_file = driver_ev_dir / "failed" / verify_demo.IMMUTABILITY_NAME
        failed_imm_doc = (
            json.loads(failed_imm_file.read_text(encoding="utf-8"))
            if failed_imm_file.is_file()
            else {}
        )

        # 4c: Tamper postanalysis hit map inside sealed bundle -> verify_traversal_bundle
        bundle_4 = s4 / "mrtrix_traversal_st" / "left_ants" / "postanalysis"
        hit_a_4 = bundle_4 / "traversal" / "hits" / "target_a.nii.gz"
        ha_img = nib.load(str(hit_a_4))
        ha_arr = np.asarray(ha_img.dataobj, dtype=np.float32).copy()
        ha_arr[0, 0, 0] += 99.0
        _save_nifti(hit_a_4, ha_arr, ha_img.affine, np.float32)
        bundle_tamper_raised = False
        try:
            traversal.verify_traversal_bundle(bundle_4)
        except AnalysisError:
            bundle_tamper_raised = True

        f4_probes = [
            {
                "name": "truncated_tck_count_mismatch_artifact_validation",
                "entrypoint": "neurosnake.artifact_validation::validate_mrtrix_group",
                "exit_code": 1 if av_code == "ARTIFACT_COUNT_MISMATCH" else 0,
                "grade": "FAIL" if av_code else "PASS",
                "codes": [av_code] if av_code else [],
                "passed_expectation": av_code == "ARTIFACT_COUNT_MISMATCH",
            },
            {
                "name": "tampered_tck_immutability_and_postanalysis_driver_cli",
                "entrypoint": "workflow/scripts/run_traversal_mrtrix_postanalysis.py & assert_tractogram_unchanged",
                "exit_code": driver_proc.returncode,
                "grade": "FAIL" if (imm_raised and driver_proc.returncode != 0) else "PASS",
                "codes": ["TRACTOGRAM_IMMUTABILITY_MISMATCH"] if (imm_raised and driver_proc.returncode != 0) else [],
                "passed_expectation": bool(
                    imm_raised
                    and driver_proc.returncode != 0
                    and failed_imm_doc.get("unchanged") is False
                ),
            },
            {
                "name": "tampered_bundle_verify_traversal_bundle",
                "entrypoint": "neurosnake.traversal_postanalysis::verify_traversal_bundle",
                "exit_code": 1 if bundle_tamper_raised else 0,
                "grade": "FAIL" if bundle_tamper_raised else "PASS",
                "codes": ["TRAVERSAL_BUNDLE_DIGEST_MISMATCH"] if bundle_tamper_raised else [],
                "passed_expectation": bundle_tamper_raised,
            },
        ]
        f4_codes = sorted({c for p in f4_probes for c in p["codes"] if c})
        fault_results.append(
            {
                "fault_id": "fault_4_tampered_and_truncated_tck",
                "title": "Truncated or byte-tampered MRtrix .tck tractogram and postanalysis bundle",
                "failure_class": failure_taxonomy.classify("ARTIFACT_COUNT_MISMATCH"),
                "detected_at": "stage",
                "observed_grades": sorted({p["grade"] for p in f4_probes}),
                "observed_codes": f4_codes,
                "probes": f4_probes,
                "caught_as_expected": all(p["passed_expectation"] for p in f4_probes),
            }
        )

        # ------------------------------------------------------------------
        # Fault 5: CSF-untouched seed WARNING + zero-hit pocket + full zero-hit seed FAIL
        # ------------------------------------------------------------------
        b5 = _copy_bundle(base_bundle_root, ws / "fault5_ventricle_and_zero_hit")
        s5 = b5["subject_dir"]

        # 5a: Run real stage_qc ("ventricle_correction") + subject_qc where seed_thr == seed_corrected (0 removed)
        roles_5a = {
            "registered_seed_masks": [
                str(s5 / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_ants_corrected.nii.gz")
                for h in HEMISPHERES
            ],
            "registered_target_masks": [
                str(s5 / "masks_dwi" / f"target_{h}" / t / f"{t}_from_mni_in_DWI_ants_thr.nii.gz")
                for h in HEMISPHERES
                for t in TARGETS
            ],
        }
        vent_stage_ev = stage_qc.build_stage_evidence(
            "ventricle_correction",
            subject_root=s5,
            plan={"roles": roles_5a, "config": {"enabled_stages": ["seed_mni2dwi_ants"]}},
        )
        vent_subj_rep = subject_qc.build_subject_qc_report(
            subject=SUBJECT,
            subject_root=s5,
            config={"enabled_stages": ["seed_mni2dwi_ants"]},
            input_manifest={"provider": "custom", "shell_classification": "single_shell", "artifacts": {"t1": {"path": "T1.nii.gz"}}},
            expected_by_role=roles_5a,
            selected_targets=roles_5a["registered_seed_masks"],
            execution_scope={"boundary": "registered_masks"},
            report_json=s5 / "qc" / "subject-report" / "report.json",
            report_html=s5 / "qc" / "subject-report" / "index.html",
        )
        vent_sec = next(sec for sec in vent_subj_rep["sections"] if sec["id"] == "ventricle_correction")
        vent_warn_checks = [c for c in vent_sec["checks"] if c["status"] == "WARNING"]

        # 5b: Verify assign_winners on zero-hit pocket voxels -> label=0, AssignmentState.NO_SIGNAL
        seed_left_mask = np.asarray(
            nib.load(str(s5 / "masks_dwi" / "seed_masks" / "seed_left_from_mni_in_DWI_ants_corrected.nii.gz")).dataobj
        ) > 0
        pocket_mask = np.zeros(shape3, dtype=bool)
        pocket_mask[tuple(np.asarray(manifest["zones"]["left"]["pocket"]).T)] = True
        pocket_in_seed = pocket_mask & seed_left_mask
        fsl_res_left = s5 / "fsl_tract" / "tractography_st_left_ants_competitive_weight-unit_results"
        raw_left = np.stack(
            [np.asarray(nib.load(str(fsl_res_left / f"left_{t}_raw.nii.gz")).dataobj, dtype=np.float64) for t in TARGETS],
            axis=0,
        )
        tot_left = raw_left.sum(axis=0)
        probs_left = np.divide(raw_left, tot_left, out=np.zeros_like(raw_left), where=tot_left > 0)
        aw_res = assign_winners(
            probs_left,
            seed_left_mask,
            total_connectivity=tot_left,
            policy=AssignmentPolicy(policy_id="neurosnake-target-argmax-abstention-v1"),
        )
        pocket_labels = aw_res.labels[pocket_in_seed]
        pocket_states = aw_res.states[pocket_in_seed]
        pocket_ok = bool(
            pocket_in_seed.any()
            and np.all(pocket_labels == 0)
            and np.all(pocket_states == int(AssignmentState.NO_SIGNAL))
        )

        # 5c: Zero out ALL hits across the entire active seed mask -> subject_qc & verify_demo FAIL!
        b5c = _copy_bundle(base_bundle_root, ws / "fault5c_all_zero_hits")
        s5c = b5c["subject_dir"]
        for h in HEMISPHERES:
            s_mask = np.asarray(
                nib.load(str(s5c / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_ants_corrected.nii.gz")).dataobj
            ) > 0
            zeros_f = np.zeros(shape3, dtype=np.float32)
            zeros_i = np.zeros(shape3, dtype=np.int16)
            zeros_st = np.where(s_mask, int(AssignmentState.NO_SIGNAL), int(AssignmentState.OUTSIDE_SUPPORT)).astype(np.uint8)
            fsl_r = s5c / "fsl_tract" / f"tractography_st_{h}_ants_competitive_weight-unit_results"
            fsl_p = s5c / "target_parcellation" / "fsl" / f"{h}_ants_competitive_weight-unit"
            for t in TARGETS:
                _save_nifti(fsl_r / f"{h}_{t}_raw.nii.gz", zeros_f, affine3, np.float32)
                _save_nifti(fsl_p / "raw" / f"{t}.nii.gz", zeros_f, affine3, np.float32)
                _save_nifti(fsl_p / "probability" / f"{t}.nii.gz", zeros_f, affine3, np.float32)
            _save_nifti(fsl_p / f"{h}_targets_indexed_voxels.nii.gz", zeros_i, affine3, np.int16)
            _save_nifti(fsl_p / f"{h}_target_assignment_state.nii.gz", zeros_st, affine3, np.uint8)
            _save_nifti(fsl_p / f"{h}_target_assigned_mask.nii.gz", np.zeros(shape3, dtype=np.uint8), affine3, np.uint8)
            _save_nifti(fsl_p / f"{h}_target_total_connectivity.nii.gz", zeros_f, affine3, np.float32)

        prob_qc_5c = subject_qc._probability_directory_check(
            s5c / "target_parcellation" / "fsl" / "left_ants_competitive_weight-unit",
            s5c,
            {},
        )
        rc_5c_ver, doc_5c_ver = _run_verify_demo_cli(phantom_dir, b5c["output_root"], b5c["run_dir"])
        failed_checks_5c = [c["name"] for c in doc_5c_ver.get("checks", []) if c.get("status") == "FAIL"]

        f5_probes = [
            {
                "name": "csf_untouched_seed_ventricle_correction_warning",
                "entrypoint": "neurosnake.stage_qc::build_stage_evidence & subject_qc::build_subject_qc_report",
                "exit_code": 0,  # WARNING is non-fatal by design unless gate_subject_qc rejects FAIL
                "grade": vent_sec["status"],
                "codes": [c["id"] for c in vent_warn_checks],
                "passed_expectation": vent_sec["status"] == "WARNING"
                and any(c["id"] == "ventricle.seed.1" and c["metrics"].get("removed_voxels") == 0 for c in vent_warn_checks)
                and any(v["value"] == 0 for v in vent_stage_ev["values"]),
            },
            {
                "name": "zero_hit_sealed_pocket_assign_winners_no_signal",
                "entrypoint": "neurosnake.labels::assign_winners",
                "exit_code": 0,
                "grade": "PASS",
                "codes": [ASSIGNMENT_STATE_CODEBOOK[int(AssignmentState.NO_SIGNAL)]],
                "passed_expectation": pocket_ok,
            },
            {
                "name": "all_zero_hit_active_seed_qc_and_verify_demo_fail",
                "entrypoint": "neurosnake.subject_qc & demo/verify_demo.py",
                "exit_code": rc_5c_ver,
                "grade": "FAIL" if (prob_qc_5c["status"] == "FAIL" and rc_5c_ver != 0) else "PASS",
                "codes": [prob_qc_5c["id"], *failed_checks_5c],
                "passed_expectation": prob_qc_5c["status"] == "FAIL"
                and rc_5c_ver != 0
                and {"bilateral_targets", "expected_winners"}.issubset(set(failed_checks_5c)),
            },
        ]
        f5_codes = sorted({c for p in f5_probes for c in p["codes"] if c})
        fault_results.append(
            {
                "fault_id": "fault_5_zero_hit_pocket_and_ventricle_warning",
                "title": "CSF-untouched ventricle_correction WARNING, zero-hit pocket abstention, and full zero-hit seed FAIL",
                "failure_class": "scientific_contract",
                "detected_at": "stage / subject_qc / demo_verifier",
                "observed_grades": sorted({p["grade"] for p in f5_probes}),
                "observed_codes": f5_codes,
                "details": {
                    "pocket_zero_hit_state": {
                        "pocket_seed_voxels": int(pocket_in_seed.sum()),
                        "all_pocket_label_zero": bool(np.all(pocket_labels == 0)),
                        "assign_winners_state_code": int(AssignmentState.NO_SIGNAL),
                        "assign_winners_state_name": ASSIGNMENT_STATE_CODEBOOK[int(AssignmentState.NO_SIGNAL)],
                    }
                },
                "probes": f5_probes,
                "caught_as_expected": all(p["passed_expectation"] for p in f5_probes),
            }
        )

        catalog = build_qc_check_catalog(manifest)

    verdict = evaluate_fault_suite_verdict(
        positive_control_passed=bool(positive_control["passed"]),
        fault_results=fault_results,
    )
    scope_note = {
        "preflight_header_and_table_scope": (
            "neurosnake.input_audit and resolve_input_cohort(..., validate_content=True) inspect "
            "NIfTI-1 headers, qform/sform transforms, AP/PA volume counts, bval/bvec finiteness, "
            "unit-vector norms (|norm - 1| <= 0.05), shell direction counts (>= 6 FAIL, >= 28 WARN), "
            "half-sphere concentration (mean vector norm <= 0.30), and opposed phase-encoding sidecars "
            "before any container or cluster job starts."
        ),
        "orientation_sign_flip_detection": (
            "A pure coordinate sign flip or axis permutation applied consistently to unit b-vectors "
            "(for example x -> -x or x <-> y across both phase-encoding series) preserves vector "
            "length, volume count, shell membership, and AP/PA pairing, and therefore cannot be "
            "decided from headers and gradient tables alone without fitting fibre orientations against "
            "image anatomy (such as MRtrix3 dwigradcheck). On the wide-angle (64.8-degree) synthetic "
            "phantom, demo/verify_demo.py immediately catches axis swaps and sign permutations "
            "downstream via bilateral_targets, sub_dominant, and expected_winners when lateral (-x) "
            "streamlines fail to reach Target C or anterior (+y) streamlines miss Targets A/B."
        ),
    }

    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "evidence_grade": "synthetic_host_fake",
        **verdict,
        "positive_baseline_control": positive_control,
        "catalog": catalog,
        "fault_injections": fault_results,
        "gradient_orientation_scope_note": scope_note,
    }
    _atomic_write_json(out_dir / "qc_checks_and_faults.json", report)
    _atomic_write_text(out_dir / "qc_checks_and_faults.md", render_fault_report_markdown(report))
    return report


def render_fault_report_markdown(report: Mapping[str, Any]) -> str:
    cat = report["catalog"]
    lines = [
        "# NeuroSnake production QC check catalog and fault-injection verification",
        "",
        f"- Schema: `{report['schema_version']}`",
        f"- Overall suite verdict: `{report['overall_status']}` "
        f"(`{report['caught_fault_count']}/{report['fault_count']}` fault families caught; "
        f"positive baseline control passed: `{report['positive_control_passed']}`)",
        f"- Evidence grade: `{report['evidence_grade']}` (production checks on host-side stand-in bundles; "
        "no FSL, MRtrix or container was run)",
        f"- Dynamic `stage_qc.STAGE_ORDER` count: `{cat['stage_qc_stage_count']}` stages",
        f"- Registered `failure_taxonomy` error codes: `{cat['failure_taxonomy']['entry_count']}`",
        "",
        "## 1. Visual & numeric QC stage catalog (`neurosnake.stage_qc` & `neurosnake.subject_qc`)",
        "",
        "| # | Stage ID | Report Section | Check IDs | PASS Rule | WARNING Rule | FAIL Rule |",
        "|---:|---|---|---|---|---|---|",
    ]
    for s in cat["stage_qc_stages"]:
        cids = ", ".join(f"`{c}`" for c in s["check_ids"])
        lines.append(
            f"| {s['order']} | `{s['stage_id']}` | `{s['report_section_id']}` | {cids} "
            f"| {s['pass_rule']} | {s['warning_rule']} | {s['fail_rule']} |"
        )

    prob_sec = next(
        (sec for sec in cat["subject_qc_sections"] if sec["section_id"] == "probability_uncertainty"),
        None,
    )
    if prob_sec and "pass_rule" in prob_sec:
        lines.extend(
            [
                "",
                f"Additional report-level evaluation section: `probability_uncertainty` "
                f"(`{', '.join(prob_sec['check_ids'])}`) — PASS: {prob_sec['pass_rule']} "
                f"FAIL: {prob_sec['fail_rule']}",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Preflight `input_audit` constants and finding codes",
            "",
            "| Constant | Value |",
            "|---|---:|",
        ]
    )
    for k, v in sorted(cat["input_audit"]["thresholds"].items()):
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend(
        [
            "",
            "| Finding Code | Severities | Failure Class | Stops `neurosnake validate` | Functions |",
            "|---|---|---|---|---|",
        ]
    )
    for item in cat["input_audit"]["findings"]:
        sevs = ", ".join(item["severities"])
        fns = ", ".join(f"`{fn}`" for fn in item["functions"])
        lines.append(
            f"| `{item['code']}` | `{sevs}` | `{item['failure_class']}` "
            f"| `{item['stops_neurosnake_validate']}` | {fns} |"
        )

    lines.extend(
        [
            "",
            "## 3. Registered failure taxonomy (`neurosnake.failure_taxonomy`)",
            "",
            "| Code | Class | Earliest Detection | Retriable | Exit | Detector |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for entry in cat["failure_taxonomy"]["entries"]:
        lines.append(
            f"| `{entry['code']}` | `{entry['failure_class']}` | `{entry['detected_at']}` "
            f"| `{entry['retriable']}` | {entry['exit_code']} | `{entry['check']}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Automated fault-injection negative-control results (5 phantom faults)",
            "",
            "| Fault ID | Failure Class | Observed Grades | Observed Codes / Checks | Caught |",
            "|---|---|---|---|---|",
        ]
    )
    for f in report["fault_injections"]:
        grades = ", ".join(f"`{g}`" for g in f["observed_grades"])
        codes = ", ".join(f"`{c}`" for c in f["observed_codes"])
        lines.append(
            f"| `{f['fault_id']}` | `{f['failure_class']}` | {grades} | {codes} "
            f"| `{'yes' if f['caught_as_expected'] else 'NO'}` |"
        )

    note = report["gradient_orientation_scope_note"]
    lines.extend(
        [
            "",
            "## 5. Scope note: preflight gradient table audit vs fibre-orientation sign flips (`dwigradcheck`)",
            "",
            f"- **Preflight header & table audit:** {note['preflight_header_and_table_scope']}",
            f"- **Pure sign-flip & axis-permutation detection:** {note['orientation_sign_flip_detection']}",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory where qc_checks_and_faults.{json,md} will be written",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_fault_injection_suite(args.output_dir)
    out = args.output_dir.resolve()
    print(
        f"[fault-injection] status={report['overall_status']} "
        f"caught={report['caught_fault_count']}/{report['fault_count']} -> {out / 'qc_checks_and_faults.json'}"
    )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
