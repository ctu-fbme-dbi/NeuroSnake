#!/usr/bin/env python3
"""Verify voxel-by-voxel parity between FSL `find_the_biggest` and NeuroSnake WTA.

Executes `find_the_biggest` inside `fsl.sif` on raw `seeds_to_*` target maps in
exact `target_order` for sealed FSL routes (`fsl_traversal` and `fsl_first_entry`),
partitioning seed voxels into:
  1. `unique_positive_max` (must achieve 100% exact label parity; FAIL on mismatch),
  2. `zero_signal` (must emit 0 in both `find_the_biggest` and NeuroSnake `NO_SIGNAL`),
  3. `positive_tie` (`find_the_biggest` picks first-listed target; NeuroSnake emits `TIE -> 0`),
  4. `threshold_abstained` (explicitly reported when comparing thresholded policies).

Marks `measured_in_container: true/false` honestly and refuses to claim real FSL
container parity when invoked with a synthetic stub image or monkeypatched runner.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
for _p in (DEMO_DIR, WORKFLOW_LIB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neurosnake import fsl_provenance as fp  # noqa: E402
from neurosnake.labels import AssignmentState  # noqa: E402
from neurosnake.spatial import GridSpec, require_same_grid  # noqa: E402
from run_fsl_first_entry import (  # noqa: E402
    DEFAULT_TIE_TOLERANCE,
    VALID_RUNTIMES,
    _atomic_write_json,
    _atomic_write_text,
    _load_3d_nifti,
    build_container_bind_flags,
    compute_unthresholded_wta,
    discover_fsl_first_entry_receipts,
    discover_fsl_traversal_receipts,
    load_source,
    resolve_container_runtime,
    sha256_file,
)

PARITY_REPORT_SCHEMA = "neurosnake.find-the-biggest-parity.v1"
PARITY_CELL_SCHEMA = "neurosnake.find-the-biggest-cell.v1"
_REAL_SUBPROCESS_RUN = subprocess.run


class FindTheBiggestParityError(AssertionError):
    """Raised when `find_the_biggest` parity fails or container provenance is invalid."""


def _is_sif_container(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            header = handle.read(128)
    except OSError:
        return False
    return (
        b"SIF_MAGIC" in header
        or header.startswith(b"#!/usr/bin/env run-singularity")
        or header.startswith(b"hsqs")
    )


def _is_real_container_execution(runtime: str, container_path: Path) -> bool:
    runner_is_real = (
        subprocess.run is _REAL_SUBPROCESS_RUN
        and getattr(subprocess.run, "__module__", "") == "subprocess"
    )
    runtime_installed = shutil.which(runtime) is not None
    return bool(runner_is_real and runtime_installed and _is_sif_container(container_path))


def ftb_cell_slug(route: str, identity: Mapping[str, str]) -> str:
    """Return a non-colliding cell identifier across ST/CT, scopes, and weighting suffixes."""
    tract_type = identity.get("tractography_type", "st")
    mode = identity.get("mode", "competitive")
    weighting = identity.get("connectivity_weighting", "unit")
    scope = identity.get("compartment_scope", "all")
    hemi = identity["hemisphere"]
    backend = identity["registration_backend"]
    if tract_type == "st" and mode == "competitive" and weighting == "unit" and scope == "all":
        return f"{route}_{hemi}_{backend}"
    scope_part = "" if scope == "all" else f"_{scope}"
    suffix = identity.get("mode_suffix") or f"_{mode}_weight-{weighting}"
    return f"{route}_{tract_type}_{hemi}{scope_part}_{backend}{suffix}"


def _verify_on_disk_wta_if_present(
    verified: Mapping[str, object],
    unthresholded_labels: np.ndarray,
    unthresholded_states: np.ndarray,
    seed_mask: np.ndarray,
) -> tuple[dict[str, object], np.ndarray | None]:
    """Cross-check any sealed on-disk NeuroSnake WTA artifact for this cell."""
    route = str(verified["route"])
    if route == "fsl_first_entry":
        disk_labels = np.rint(_load_3d_nifti(verified["labels_path"])[1]).astype(np.int16)
        disk_states = np.rint(_load_3d_nifti(verified["states_path"])[1]).astype(np.uint8)
        if not np.array_equal(disk_labels, unthresholded_labels) or not np.array_equal(
            disk_states, unthresholded_states
        ):
            raise FindTheBiggestParityError(
                f"fsl_first_entry on-disk WTA labels/states diverge from unthresholded assign_winners: "
                f"{verified['labels_path']}"
            )
        return (
            {
                "checked": True,
                "path": Path(verified["labels_path"]).relative_to(verified["artifact_root"]).as_posix(),
                "thresholded": False,
                "exact_match_unthresholded": True,
            },
            None,
        )

    ident = verified["identity"]
    if ident.get("tractography_type") != "st" or ident.get("mode") != "competitive":
        return (
            {"checked": False, "path": None, "thresholded": None, "exact_match_unthresholded": None},
            None,
        )

    root: Path = verified["artifact_root"]
    parc_dir = (
        root
        / "target_parcellation"
        / "fsl"
        / f"{ident['hemisphere']}_{ident['registration_backend']}{ident['mode_suffix']}"
    )
    complete_marker = parc_dir / ".complete"
    prov_path = parc_dir / "target_parcellation_provenance.json"
    manifest_path = parc_dir / "target_manifest.tsv"
    indexed_path = parc_dir / f"{ident['hemisphere']}_targets_indexed_voxels.nii.gz"
    state_path = parc_dir / f"{ident['hemisphere']}_target_assignment_state.nii.gz"
    if not (complete_marker.is_file() and prov_path.is_file() and manifest_path.is_file() and indexed_path.is_file()):
        return (
            {"checked": False, "path": None, "thresholded": None, "exact_match_unthresholded": None},
            None,
        )

    prov = fp._load_json_object(prov_path, context="target_parcellation_provenance")
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    disk_raw_labels = np.rint(_load_3d_nifti(indexed_path)[1]).astype(np.int16)
    map_index_by_resolved = {
        Path(p).resolve(strict=True): idx
        for idx, p in enumerate(verified["map_paths"], start=1)
    }
    remapped = np.zeros_like(disk_raw_labels, dtype=np.int16)
    for row in rows:
        src_map = Path(row["source_raw_map_path"]).resolve(strict=True)
        disk_idx = int(row["index"])
        if src_map not in map_index_by_resolved:
            raise FindTheBiggestParityError(
                f"target_parcellation manifest references unknown map {src_map}"
            )
        remapped[disk_raw_labels == disk_idx] = map_index_by_resolved[src_map]

    is_thresholded = bool(
        float(prov.get("minimum_total_connectivity") or 0.0) > 0.0
        or prov.get("minimum_dominant_probability") is not None
        or prov.get("minimum_margin") is not None
    )
    exact_match = bool(np.array_equal(remapped, unthresholded_labels))
    if not is_thresholded and not exact_match:
        raise FindTheBiggestParityError(
            f"On-disk unthresholded target_parcellation disagrees with assign_winners: {indexed_path}"
        )
    assigned_on_disk = seed_mask & (remapped > 0)
    if np.any(remapped[assigned_on_disk] != unthresholded_labels[assigned_on_disk]):
        raise FindTheBiggestParityError(
            f"On-disk thresholded target_parcellation assigns conflicting labels: {indexed_path}"
        )
    abstained_mask: np.ndarray | None = None
    if is_thresholded:
        if state_path.is_file():
            disk_states = np.rint(_load_3d_nifti(state_path)[1]).astype(np.uint8)
            abstain_codes = (
                int(AssignmentState.BELOW_MINIMUM_TOTAL),
                int(AssignmentState.BELOW_DOMINANT),
                int(AssignmentState.BELOW_MARGIN),
            )
            abstained_mask = seed_mask & np.isin(disk_states, abstain_codes)
        else:
            abstained_mask = (
                seed_mask
                & (unthresholded_states == int(AssignmentState.ASSIGNED))
                & (remapped == 0)
            )
    return (
        {
            "checked": True,
            "path": indexed_path.relative_to(root).as_posix(),
            "thresholded": is_thresholded,
            "exact_match_unthresholded": exact_match,
        },
        abstained_mask,
    )


def check_find_the_biggest(
    *,
    artifact_root: str | Path,
    receipt_path: str | Path,
    container: str | Path,
    runtime: str = "apptainer",
    work_subdir: str | Path | None = None,
    bind_paths: Sequence[str | Path] = (),
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
    minimum_total_connectivity: float = 0.0,
    minimum_dominant_probability: float | None = None,
    minimum_margin: float | None = None,
    measured_in_container: bool | None = None,
    output_json: str | Path | None = None,
    raise_on_failure: bool = True,
) -> dict[str, object]:
    """Run FSL `find_the_biggest` on one sealed FSL receipt and check WTA parity."""
    if runtime not in VALID_RUNTIMES:
        raise ValueError(f"Unsupported container runtime {runtime!r}; expected {sorted(VALID_RUNTIMES)}")
    container_path = Path(container).resolve(strict=True)
    if not container_path.is_file():
        raise ValueError(f"FSL container image is not a regular file: {container}")

    real_container = _is_real_container_execution(runtime, container_path)
    if measured_in_container is True and not real_container:
        raise FindTheBiggestParityError(
            "Refusing to claim measured_in_container=True: container is not a verified SIF image "
            "or subprocess/runtime is synthetic."
        )
    effective_measured = real_container if measured_in_container is None else bool(measured_in_container)
    evidence_grade = "measured_container_fsl" if effective_measured else "synthetic_host_fake"

    verified = load_source(artifact_root, receipt_path)
    root: Path = verified["artifact_root"]
    ident: dict[str, str] = verified["identity"]
    route = str(verified["route"])
    target_order: list[str] = list(verified["target_order"])
    map_paths: list[Path] = list(verified["map_paths"])

    cell_slug = ftb_cell_slug(route, ident)
    if work_subdir is None:
        out_dir = root / "fsl_find_the_biggest" / cell_slug
    else:
        rel_work = fp._safe_relative_path(str(work_subdir), context="work_subdir")
        out_dir = root / rel_work
    out_dir.mkdir(parents=True, exist_ok=True)
    ftb_output_path = out_dir / "find_the_biggest_labels.nii.gz"
    ftb_output_path.unlink(missing_ok=True)

    map_rel_paths = [p.relative_to(root).as_posix() for p in map_paths]
    ftb_rel_path = ftb_output_path.relative_to(root).as_posix()
    tool_argv = ["find_the_biggest", *map_rel_paths, ftb_rel_path]

    bind_flags = build_container_bind_flags(
        root,
        artifact_root=artifact_root,
        target_list_path=verified.get("target_list_path"),
        bind_paths=bind_paths,
    )

    container_argv = [
        runtime,
        "exec",
        "--cleanenv",
        *bind_flags,
        str(container_path),
        *tool_argv,
    ]
    run_env = os.environ.copy()
    run_env["APPTAINERENV_FSLOUTPUTTYPE"] = "NIFTI_GZ"
    run_env["SINGULARITYENV_FSLOUTPUTTYPE"] = "NIFTI_GZ"

    completed = subprocess.run(
        container_argv,
        cwd=root,
        capture_output=True,
        text=True,
        env=run_env,
    )
    if completed.returncode != 0:
        stderr_tail = "\n".join((completed.stderr or "").strip().splitlines()[-15:])
        raise RuntimeError(
            f"find_the_biggest failed (rc={completed.returncode}) for {route} "
            f"{ident['hemisphere']}_{ident['registration_backend']}:\n{stderr_tail}"
        )
    if not ftb_output_path.is_file():
        raise RuntimeError(f"find_the_biggest did not produce expected output {ftb_output_path}")

    seed_img, seed_data = _load_3d_nifti(verified["seed_path"])
    seed_grid = GridSpec.from_image(seed_img)
    seed_mask = seed_data > 0

    raw_arrays: list[np.ndarray] = []
    for map_path in map_paths:
        map_img, map_data = _load_3d_nifti(map_path)
        require_same_grid(seed_grid, GridSpec.from_image(map_img), context=f"raw map {map_path}")
        raw_arrays.append(map_data)
    raw_stack = np.stack(raw_arrays, axis=0)

    ftb_img, ftb_raw = _load_3d_nifti(ftb_output_path)
    require_same_grid(seed_grid, GridSpec.from_image(ftb_img), context="find_the_biggest output")
    if not np.isfinite(ftb_raw).all() or not np.allclose(ftb_raw, np.rint(ftb_raw), atol=1e-6):
        raise FindTheBiggestParityError("find_the_biggest output contains non-finite or non-integer values")
    ftb_labels = np.rint(ftb_raw).astype(np.int32)
    allowed_labels = set(range(0, len(target_order) + 1))
    observed_ftb = set(np.unique(ftb_labels[seed_mask]).tolist())
    if not observed_ftb.issubset(allowed_labels):
        raise FindTheBiggestParityError(
            f"find_the_biggest emitted out-of-range labels inside seed: {sorted(observed_ftb - allowed_labels)}"
        )

    unthresholded = compute_unthresholded_wta(
        raw_stack,
        seed_mask,
        tie_tolerance=tie_tolerance,
    )
    ns_labels = unthresholded["labels"].astype(np.int32)
    ns_states = unthresholded["assignment_state"]

    on_disk_check, on_disk_abstained = _verify_on_disk_wta_if_present(
        verified, unthresholded["labels"], ns_states, seed_mask
    )

    has_threshold = (
        float(minimum_total_connectivity) > 0.0
        or minimum_dominant_probability is not None
        or minimum_margin is not None
    )
    if has_threshold:
        thresholded = compute_unthresholded_wta(
            raw_stack,
            seed_mask,
            tie_tolerance=tie_tolerance,
            minimum_total_connectivity=minimum_total_connectivity,
            minimum_dominant_probability=minimum_dominant_probability,
            minimum_margin=minimum_margin,
        )
        thr_states = thresholded["assignment_state"]
        abstain_codes = (
            int(AssignmentState.BELOW_MINIMUM_TOTAL),
            int(AssignmentState.BELOW_DOMINANT),
            int(AssignmentState.BELOW_MARGIN),
        )
        threshold_abstained_mask = seed_mask & np.isin(thr_states, abstain_codes)
    elif on_disk_abstained is not None:
        threshold_abstained_mask = on_disk_abstained
    else:
        threshold_abstained_mask = np.zeros_like(seed_mask, dtype=bool)

    unique_pos_mask = seed_mask & (ns_states == int(AssignmentState.ASSIGNED))
    zero_sig_mask = seed_mask & (ns_states == int(AssignmentState.NO_SIGNAL))
    pos_tie_mask = seed_mask & (ns_states == int(AssignmentState.TIE))

    seed_voxels = int(np.count_nonzero(seed_mask))
    outside_seed_voxels = int(np.count_nonzero(~seed_mask))
    unique_pos_voxels = int(np.count_nonzero(unique_pos_mask))
    zero_sig_voxels = int(np.count_nonzero(zero_sig_mask))
    pos_tie_voxels = int(np.count_nonzero(pos_tie_mask))
    if unique_pos_voxels + zero_sig_voxels + pos_tie_voxels != seed_voxels:
        raise FindTheBiggestParityError("Seed voxel partitions do not sum to total seed_voxels")

    unique_pos_matching = int(np.count_nonzero((ftb_labels == ns_labels) & unique_pos_mask))
    unique_pos_mismatch = int(np.count_nonzero((ftb_labels != ns_labels) & unique_pos_mask))
    unique_pos_parity = (
        float(unique_pos_matching / unique_pos_voxels) if unique_pos_voxels > 0 else None
    )

    zero_sig_mismatch = int(
        np.count_nonzero(((ftb_labels != 0) | (ns_labels != 0)) & zero_sig_mask)
    )
    first_listed_tie = np.argmax(raw_stack, axis=0) + 1
    ftb_first_listed_ties = int(np.count_nonzero((ftb_labels == first_listed_tie) & pos_tie_mask))
    ns_unassigned_ties = int(np.count_nonzero((ns_labels == 0) & pos_tie_mask))
    threshold_abstained_voxels = int(np.count_nonzero(threshold_abstained_mask))

    failures: list[str] = []
    if unique_pos_voxels == 0:
        failures.append("unique_positive_max_voxels is 0 (vacuous parity rejected)")
    if unique_pos_mismatch > 0:
        failures.append(
            f"unique_positive_max label mismatch on {unique_pos_mismatch}/{unique_pos_voxels} voxel(s)"
        )
    if zero_sig_mismatch > 0:
        failures.append(f"zero_signal non-zero label on {zero_sig_mismatch}/{zero_sig_voxels} voxel(s)")

    status = "PASS" if not failures else "FAIL"
    report: dict[str, object] = {
        "schema_version": PARITY_CELL_SCHEMA,
        "status": status,
        "measured_in_container": effective_measured,
        "evidence_grade": evidence_grade,
        "route": route,
        "cell_slug": cell_slug,
        "identity": ident,
        "target_order": target_order,
        "receipt": {
            "path": Path(verified["receipt_path"]).relative_to(root).as_posix(),
            "sha256": verified["receipt_sha256"],
        },
        "command": {
            "runtime": runtime,
            "container_argv": container_argv,
            "tool_argv": tool_argv,
            "cwd": "subject_artifact_root",
        },
        "find_the_biggest_output": {
            "path": ftb_rel_path,
            "sha256": sha256_file(ftb_output_path),
        },
        "on_disk_wta": on_disk_check,
        "partitions": {
            "seed_voxels": seed_voxels,
            "outside_seed_voxels": outside_seed_voxels,
            "unique_positive_max_voxels": unique_pos_voxels,
            "unique_positive_max_matching_voxels": unique_pos_matching,
            "unique_positive_max_mismatch_voxels": unique_pos_mismatch,
            "unique_positive_max_parity": unique_pos_parity,
            "zero_signal_voxels": zero_sig_voxels,
            "zero_signal_mismatch_voxels": zero_sig_mismatch,
            "positive_tie_voxels": pos_tie_voxels,
            "ftb_first_listed_tie_voxels": ftb_first_listed_ties,
            "neurosnake_tie_unassigned_voxels": ns_unassigned_ties,
            "threshold_abstained_voxels": threshold_abstained_voxels,
        },
        "policy_notes": {
            "tie_handling": (
                "FSL find_the_biggest updates strictly (val > maxval) and therefore assigns "
                "positive ties to the first-listed input map, whereas NeuroSnake assign_winners "
                "emits typed state TIE (label=0)."
            ),
            "threshold_handling": (
                "FSL find_the_biggest performs unthresholded argmax; optional NeuroSnake "
                "total/dominant/margin thresholds abstain with typed states and are tallied "
                "in threshold_abstained_voxels."
            ),
        },
        "failures": failures,
    }

    if output_json is not None:
        _atomic_write_json(Path(output_json), report)

    if status != "PASS" and raise_on_failure:
        raise FindTheBiggestParityError(
            f"find_the_biggest parity FAIL ({cell_slug}): " + "; ".join(failures)
        )
    return report


def check_subject_find_the_biggest(
    *,
    subject_root: str | Path,
    container: str | Path,
    runtime: str | None = None,
    hemispheres: Sequence[str] | None = None,
    backends: Sequence[str] | None = None,
    bind_paths: Sequence[str | Path] = (),
    require_measured_container: bool = False,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
    raise_on_failure: bool = True,
) -> dict[str, object]:
    """Run `find_the_biggest` parity across all FSL traversal and first-entry cells of a subject."""
    root = fp._artifact_root(subject_root)
    resolved_runtime = resolve_container_runtime(runtime)

    receipts = [
        *discover_fsl_traversal_receipts(root, hemispheres=hemispheres, backends=backends),
        *discover_fsl_first_entry_receipts(root, hemispheres=hemispheres, backends=backends),
    ]
    if not receipts:
        raise FindTheBiggestParityError(f"No sealed FSL receipts found under {root}")

    cells: list[dict[str, object]] = []
    for receipt in receipts:
        cell_report = check_find_the_biggest(
            artifact_root=subject_root,
            receipt_path=receipt,
            container=container,
            runtime=resolved_runtime,
            bind_paths=bind_paths,
            raise_on_failure=False,
        )
        cells.append(cell_report)

    all_measured = bool(cells) and all(bool(c["measured_in_container"]) for c in cells)
    failures: list[str] = []
    for cell in cells:
        if cell["status"] != "PASS":
            failures.append(f"{cell['cell_slug']}: " + "; ".join(cell["failures"]))
    if require_measured_container and not all_measured:
        failures.append("require_measured_container=True but execution was not in a verified SIF container")

    def _sum_part(field: str) -> int:
        return sum(int(c["partitions"][field]) for c in cells)

    total_unique = _sum_part("unique_positive_max_voxels")
    total_matching = _sum_part("unique_positive_max_matching_voxels")
    total_mismatch = _sum_part("unique_positive_max_mismatch_voxels")
    overall_parity = float(total_matching / total_unique) if total_unique > 0 else None
    overall_status = "PASS" if not failures else "FAIL"

    summary: dict[str, object] = {
        "schema_version": PARITY_REPORT_SCHEMA,
        "subject_root": str(root),
        "runtime": resolved_runtime,
        "overall_status": overall_status,
        "measured_in_container": all_measured,
        "evidence_grade": "measured_container_fsl" if all_measured else "synthetic_host_fake",
        "cell_count": len(cells),
        "totals": {
            "seed_voxels": _sum_part("seed_voxels"),
            "outside_seed_voxels": _sum_part("outside_seed_voxels"),
            "unique_positive_max_voxels": total_unique,
            "unique_positive_max_matching_voxels": total_matching,
            "unique_positive_max_mismatch_voxels": total_mismatch,
            "unique_positive_max_parity": overall_parity,
            "zero_signal_voxels": _sum_part("zero_signal_voxels"),
            "zero_signal_mismatch_voxels": _sum_part("zero_signal_mismatch_voxels"),
            "positive_tie_voxels": _sum_part("positive_tie_voxels"),
            "ftb_first_listed_tie_voxels": _sum_part("ftb_first_listed_tie_voxels"),
            "threshold_abstained_voxels": _sum_part("threshold_abstained_voxels"),
        },
        "cells": cells,
        "failures": failures,
    }

    if output_json is not None:
        _atomic_write_json(Path(output_json), summary)
    if output_md is not None:
        _atomic_write_text(Path(output_md), render_parity_markdown(summary))

    if overall_status != "PASS" and raise_on_failure:
        raise FindTheBiggestParityError("Subject find_the_biggest parity FAIL: " + " | ".join(failures))
    return summary


def render_parity_markdown(summary: Mapping[str, object]) -> str:
    """Render a concise Markdown summary table for `find_the_biggest` parity."""
    totals = summary["totals"]
    parity_val = totals["unique_positive_max_parity"]
    parity_str = f"{parity_val:.6f}" if isinstance(parity_val, float) else "N/A"
    lines = [
        "# FSL `find_the_biggest` vs NeuroSnake WTA Parity",
        "",
        f"- Overall status: **{summary['overall_status']}**",
        f"- Measured in real container: `{summary['measured_in_container']}` (`{summary['evidence_grade']}`)",
        f"- Cells checked: `{summary['cell_count']}`",
        f"- Pooled `unique_positive_max` parity: `{totals['unique_positive_max_matching_voxels']} / {totals['unique_positive_max_voxels']}` (`{parity_str}`)",
        "",
        "| cell | route | type | hemisphere | backend | seed | unique_pos_max | matching | mismatch | parity | zero_signal | pos_tie (FTB/NS) | thr_abstained | status |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cell in summary["cells"]:
        ident = cell["identity"]
        p = cell["partitions"]
        cp = p["unique_positive_max_parity"]
        cp_str = f"{cp:.6f}" if isinstance(cp, float) else "N/A"
        lines.append(
            f"| {cell['cell_slug']} | {cell['route']} | {ident['tractography_type']} "
            f"| {ident['hemisphere']} | {ident['registration_backend']} "
            f"| {p['seed_voxels']} | {p['unique_positive_max_voxels']} "
            f"| {p['unique_positive_max_matching_voxels']} | {p['unique_positive_max_mismatch_voxels']} "
            f"| {cp_str} | {p['zero_signal_voxels']} "
            f"| {p['positive_tie_voxels']} ({p['ftb_first_listed_tie_voxels']}/{p['neurosnake_tie_unassigned_voxels']}) "
            f"| {p['threshold_abstained_voxels']} | {cell['status']} |"
        )
    lines += [
        "",
        "> **Tie & threshold note:** FSL `find_the_biggest` uses strict `>` (`val > maxval`), "
        "assigning exact positive ties to the first-listed target, whereas NeuroSnake "
        "`assign_winners` emits typed `TIE` (`label=0`). Both emit `0` on `zero_signal` voxels.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--subject-root",
        type=Path,
        help="Subject artifact root (<output_path>/<subject>) to check all discovered FSL routes.",
    )
    group.add_argument(
        "--artifact-root",
        type=Path,
        help="Subject artifact root (<output_path>/<subject>) for a single --receipt.",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Single FSL receipt path (required with --artifact-root).",
    )
    parser.add_argument(
        "--container",
        type=Path,
        required=True,
        help="Path to fsl.sif Singularity/Apptainer image.",
    )
    parser.add_argument(
        "--runtime",
        default=None,
        help="Container runtime: apptainer or singularity (default: CONTAINER_RUNTIME or auto-detect).",
    )
    parser.add_argument(
        "--hemisphere",
        action="append",
        choices=["left", "right"],
        default=None,
        help="Optional hemisphere filter in --subject-root mode (repeatable).",
    )
    parser.add_argument(
        "--backend",
        action="append",
        choices=["ants", "fsl", "fs"],
        default=None,
        help="Optional registration backend filter in --subject-root mode (repeatable).",
    )
    parser.add_argument(
        "--bind",
        action="append",
        default=[],
        help="Additional host directory to bind (-B) into the container (repeatable).",
    )
    parser.add_argument(
        "--require-measured-container",
        action="store_true",
        help="Fail unless find_the_biggest actually executed inside a verified SIF image.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write find_the_biggest_parity.json.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to write human-readable Markdown parity table.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        resolved_runtime = resolve_container_runtime(args.runtime)
        if args.artifact_root is not None:
            if args.receipt is None:
                parser.error("--receipt is required when --artifact-root is used")
            cell = check_find_the_biggest(
                artifact_root=args.artifact_root,
                receipt_path=args.receipt,
                container=args.container,
                runtime=resolved_runtime,
                bind_paths=args.bind,
                measured_in_container=True if args.require_measured_container else None,
                output_json=args.output_json,
                raise_on_failure=True,
            )
            p = cell["partitions"]
            print(
                f"[find_the_biggest] {cell['route']} "
                f"{cell['identity']['hemisphere']}_{cell['identity']['registration_backend']}: "
                f"{cell['status']} (unique_pos_max={p['unique_positive_max_matching_voxels']}/"
                f"{p['unique_positive_max_voxels']}, zero={p['zero_signal_voxels']}, "
                f"ties={p['positive_tie_voxels']}, measured_in_container={cell['measured_in_container']})"
            )
            return 0

        summary = check_subject_find_the_biggest(
            subject_root=args.subject_root,
            container=args.container,
            runtime=resolved_runtime,
            hemispheres=args.hemisphere,
            backends=args.backend,
            bind_paths=args.bind,
            require_measured_container=args.require_measured_container,
            output_json=args.output_json,
            output_md=args.output_md,
            raise_on_failure=True,
        )
        print(render_parity_markdown(summary))
        return 0
    except FindTheBiggestParityError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
