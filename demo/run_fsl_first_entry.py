#!/usr/bin/env python3
"""Run additive FSL first-entry comparison (`probtrackx2 --os2t --stop`) on sealed inputs.

Reuses the exact causal inputs, `bedpostx_cpu` model, ordered target inventory,
and RNG seed recorded in a sealed NeuroSnake `fsl_probtrackx_receipt.json`,
appending `--stop=<union_stop_mask>` under a distinct `fsl_first_entry/` tree so
production FSL traversal outputs and canonical producer contracts remain untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake import fsl_provenance as fp  # noqa: E402
from neurosnake.fsl_provenance import sha256_file  # noqa: E402
from neurosnake.labels import (  # noqa: E402
    ASSIGNMENT_CONTRACT_VERSION,
    ASSIGNMENT_STATE_CODEBOOK,
    AssignmentPolicy,
    assign_winners,
)
from neurosnake.spatial import GridSpec, require_same_grid  # noqa: E402

FSL_FIRST_ENTRY_RECEIPT_SCHEMA = "neurosnake.fsl-first-entry-receipt.v1"
FSL_FIRST_ENTRY_SUMMARY_SCHEMA = "neurosnake.fsl-first-entry-summary.v1"
ROUTE_NAME = "fsl_first_entry"
TRAVERSAL_ROUTE_NAME = "fsl_traversal"
ASSIGNMENT_POLICY_ID = "neurosnake-target-argmax-abstention-v1"
DEFAULT_TIE_TOLERANCE = 1e-7
RECEIPT_FILENAME = "fsl_first_entry_receipt.json"
VALID_RUNTIMES = frozenset({"apptainer", "singularity"})


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _payload_sha256(mapping: Mapping[str, object], field: str = "receipt_payload_sha256") -> str:
    body = dict(mapping)
    body.pop(field, None)
    return _canonical_sha256(body)


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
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


def _atomic_save_nifti(
    data: np.ndarray,
    reference_image: nib.Nifti1Image,
    path: Path,
    *,
    dtype,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_image.header.copy()
    header.set_data_dtype(dtype)
    image = nib.Nifti1Image(np.asarray(data, dtype=dtype), reference_image.affine, header)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp.nii.gz",
        dir=path.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        nib.save(image, str(tmp_path))
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _load_3d_nifti(path: str | Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[3] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3-D NIfTI volume at {path}, got shape {arr.shape}")
    return img, arr


def resolve_container_runtime(runtime: str | None = None) -> str:
    """Resolve container runtime (`apptainer` or `singularity`), defaulting cleanly."""
    candidate = (runtime or os.environ.get("CONTAINER_RUNTIME", "")).strip()
    if candidate:
        if candidate not in VALID_RUNTIMES:
            raise ValueError(
                f"Unsupported container runtime {candidate!r}; expected one of {sorted(VALID_RUNTIMES)}"
            )
        return candidate
    for name in ("apptainer", "singularity"):
        if shutil.which(name):
            return name
    return "apptainer"


def build_container_bind_flags(
    root: str | Path,
    *,
    artifact_root: str | Path | None = None,
    target_list_path: str | Path | None = None,
    bind_paths: Sequence[str | Path] = (),
) -> list[str]:
    """Build `-B` flags preserving resolved roots, symlinked lexical paths, and `src:dest` binds."""
    real_root = Path(root).resolve(strict=True)
    specs: list[str] = []
    mapped_pairs: list[tuple[str, str]] = []

    def _add_spec(spec: str) -> None:
        if spec not in specs:
            specs.append(spec)

    def _is_covered(real_dir: str, lexical_dir: str) -> bool:
        for r_pref, l_pref in mapped_pairs:
            if lexical_dir == l_pref and real_dir == r_pref:
                return True
            l_slash = l_pref.rstrip("/") + "/"
            if lexical_dir.startswith(l_slash):
                rel_tail = lexical_dir[len(l_slash) :]
                if os.path.normpath(os.path.join(r_pref, rel_tail)) == real_dir:
                    return True
        return False

    def _ensure_lexical_mounted(real_dir: Path, lexical_dir_raw: str) -> None:
        lexical_norm = os.path.abspath(lexical_dir_raw)
        real_str = str(real_dir)
        if _is_covered(real_str, lexical_norm):
            return
        _add_spec(f"{real_str}:{lexical_norm}")
        mapped_pairs.append((real_str, lexical_norm))

    _add_spec(str(real_root))
    mapped_pairs.append((str(real_root), str(real_root)))

    if artifact_root is not None:
        lexical_root = os.path.abspath(os.fspath(artifact_root))
        if lexical_root != str(real_root):
            _ensure_lexical_mounted(real_root, lexical_root)

    if target_list_path is not None:
        target_list = Path(target_list_path)
        if target_list.is_file():
            for raw_line in target_list.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped or not os.path.isabs(stripped):
                    continue
                lexical_file = os.path.abspath(stripped)
                real_file = Path(stripped).resolve(strict=True)
                if lexical_file != str(real_file):
                    _ensure_lexical_mounted(real_file.parent, os.path.dirname(lexical_file))

    for extra in bind_paths:
        raw_extra = os.fspath(extra).strip()
        if not raw_extra:
            raise ValueError("Container bind path must not be empty")
        if ":" in raw_extra:
            parts = raw_extra.split(":")
            src_part = parts[0]
            dst_part = parts[1] if len(parts) >= 2 else ""
            if not src_part or not dst_part:
                raise ValueError(f"Invalid container src:dest bind specification: {raw_extra!r}")
            resolved_src = Path(src_part).resolve(strict=True)
            _add_spec(raw_extra)
            mapped_pairs.append((str(resolved_src), os.path.abspath(dst_part)))
        else:
            real_extra = Path(raw_extra).resolve(strict=True)
            _add_spec(str(real_extra))
            mapped_pairs.append((str(real_extra), str(real_extra)))
            lexical_extra = os.path.abspath(raw_extra)
            if lexical_extra != str(real_extra):
                _ensure_lexical_mounted(real_extra, lexical_extra)

    return [token for spec in specs for token in ("-B", spec)]


def first_entry_cell_dir(
    artifact_root: str | Path,
    hemisphere: str,
    registration_backend: str,
    *,
    tractography_type: str = "st",
    mode: str = "competitive",
    connectivity_weighting: str = "unit",
    mode_suffix: str | None = None,
    compartment_scope: str = "all",
) -> Path:
    """Return the non-colliding `fsl_first_entry/...` cell directory for one identity."""
    root = Path(artifact_root)
    if (
        tractography_type == "st"
        and mode == "competitive"
        and connectivity_weighting == "unit"
        and compartment_scope == "all"
    ):
        return root / ROUTE_NAME / f"{hemisphere}_{registration_backend}"
    suffix = mode_suffix or f"_{mode}_weight-{connectivity_weighting}"
    scope_part = "" if compartment_scope == "all" else f"_{compartment_scope}"
    return root / ROUTE_NAME / f"{tractography_type}_{hemisphere}{scope_part}_{registration_backend}{suffix}"


def _derive_target_order(target_inventory: Sequence[Mapping[str, object]]) -> list[str]:
    compartments = [str(record["compartment"]) for record in target_inventory]
    if len(set(compartments)) == len(compartments):
        return compartments
    stems: list[str] = []
    for record in target_inventory:
        name = Path(str(record["target_path"])).name
        stem = name[:-7] if name.endswith(".nii.gz") else Path(name).stem
        stems.append(stem)
    if len(set(stems)) != len(stems):
        raise ValueError(f"Derived target identifiers are not unique: {stems!r}")
    return stems


def _file_record(path: Path, *, root: Path, role: str | None = None) -> dict[str, object]:
    return fp._file_record(path, root=root, role=role)


def _verify_file_record(
    record: object,
    *,
    root: Path,
    context: str,
    with_role: bool = False,
) -> Path:
    return fp._validate_file_record(
        record,
        root=root,
        context=context,
        with_role=with_role,
        rehash=True,
    )


def build_union_stop_mask(
    target_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    reference_path: str | Path | None = None,
) -> dict[str, object]:
    """Build and atomically save the binary union stop mask across ordered target NIfTIs."""
    if not target_paths:
        raise ValueError("Cannot build union stop mask from an empty target inventory")
    resolved_targets = [Path(p).resolve(strict=True) for p in target_paths]
    ref_source = Path(reference_path).resolve(strict=True) if reference_path is not None else resolved_targets[0]
    ref_img, _ = _load_3d_nifti(ref_source)
    ref_grid = GridSpec.from_image(ref_img)

    union = np.zeros(ref_img.shape[:3], dtype=np.uint8)
    target_hashes: list[str] = []
    for target_path in resolved_targets:
        img, data = _load_3d_nifti(target_path)
        require_same_grid(ref_grid, GridSpec.from_image(img), context=f"stop target mask {target_path}")
        if not np.isfinite(data).all() or np.min(data) < 0:
            raise ValueError(f"Target mask contains non-finite or negative values: {target_path}")
        union |= (data > 0).astype(np.uint8)
        target_hashes.append(sha256_file(target_path))

    voxel_count = int(np.count_nonzero(union))
    if voxel_count == 0:
        raise ValueError("Union stop mask is empty: all target masks have zero positive voxels")

    destination = Path(output_path)
    _atomic_save_nifti(union, ref_img, destination, dtype=np.uint8)
    return {
        "path": destination.resolve(strict=True),
        "voxel_count": voxel_count,
        "target_sha256s": target_hashes,
        "sha256": sha256_file(destination),
    }


def build_first_entry_probtrackx_argv(
    *,
    source_argv: Sequence[str],
    run_relative: str,
    stop_relative: str,
) -> tuple[str, ...]:
    """Derive exact first-entry `probtrackx2` argv from sealed traversal argv."""
    if not source_argv:
        raise ValueError("Source ProbtrackX argv is empty")
    executable = fp.normalize_probtrackx_executable(source_argv[0])
    if executable != fp.PROBTRACKX_CPU_EXECUTABLE:
        raise ValueError(
            f"fsl_first_entry CPU companion requires {fp.PROBTRACKX_CPU_EXECUTABLE!r}, got {executable!r}"
        )
    if not run_relative.startswith(f"{ROUTE_NAME}/"):
        raise ValueError(f"First-entry --dir must live under {ROUTE_NAME}/, got {run_relative!r}")
    if not stop_relative.startswith(f"{ROUTE_NAME}/"):
        raise ValueError(f"First-entry --stop must live under {ROUTE_NAME}/, got {stop_relative!r}")
    if any(token.startswith("--stop=") or token == "--stop" for token in source_argv):
        raise ValueError("Source traversal ProbtrackX argv already contains --stop")

    replaced_dir = False
    rebuilt: list[str] = []
    for token in source_argv:
        if token.startswith("--dir="):
            if replaced_dir:
                raise ValueError("Source ProbtrackX argv contains duplicate --dir flags")
            rebuilt.append(f"--dir={run_relative}")
            replaced_dir = True
        else:
            rebuilt.append(str(token))
    if not replaced_dir:
        raise ValueError("Source ProbtrackX argv lacks --dir=<path>")
    rebuilt.append(f"--stop={stop_relative}")
    return tuple(rebuilt)


def compute_unthresholded_wta(
    raw_stack: np.ndarray,
    seed_mask: np.ndarray,
    *,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
    minimum_total_connectivity: float = 0.0,
    minimum_dominant_probability: float | None = None,
    minimum_margin: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute NeuroSnake WTA labels, typed assignment states, and normalized maps."""
    raw = np.asarray(raw_stack, dtype=np.float64)
    seed = np.asarray(seed_mask) > 0
    if raw.ndim != 4 or raw.shape[1:] != seed.shape:
        raise ValueError(f"Expected raw stack shaped (targets, {seed.shape}), got {raw.shape}")
    if raw.shape[0] < 2:
        raise ValueError("WTA parcellation requires at least two target channels")
    if not np.isfinite(raw).all():
        raise ValueError("Target connectivity maps contain NaN or infinite values")
    if np.min(raw) < -1e-8:
        raise ValueError("Target connectivity maps contain negative values")

    masked_raw = np.maximum(raw, 0.0) * seed[np.newaxis, ...]
    total = masked_raw.sum(axis=0)
    probabilities = np.zeros_like(masked_raw, dtype=np.float64)
    np.divide(masked_raw, total, out=probabilities, where=total > 0)

    assignment = assign_winners(
        probabilities,
        seed,
        total_connectivity=total,
        policy=AssignmentPolicy(
            policy_id=ASSIGNMENT_POLICY_ID,
            tie_tolerance=float(tie_tolerance),
            tie_comparison="inclusive",
            minimum_total=float(minimum_total_connectivity),
            minimum_dominant=minimum_dominant_probability,
            minimum_margin=minimum_margin,
        ),
    )

    entropy = np.zeros_like(total, dtype=np.float64)
    positive = probabilities > 0
    terms = np.zeros_like(probabilities, dtype=np.float64)
    terms[positive] = probabilities[positive] * np.log(probabilities[positive])
    entropy = -terms.sum(axis=0) / math.log(raw.shape[0])
    entropy[total <= 0] = 0.0

    return {
        "raw_masked": masked_raw.astype(np.float32),
        "probabilities": probabilities.astype(np.float32),
        "labels": assignment.labels.astype(np.int16),
        "assignment_state": assignment.states.astype(np.uint8),
        "assigned_mask": assignment.assigned.astype(np.uint8),
        "total_connectivity": total.astype(np.float32),
        "dominant_probability": assignment.dominant.astype(np.float32),
        "second_probability": assignment.second.astype(np.float32),
        "margin": assignment.margin.astype(np.float32),
        "entropy": entropy.astype(np.float32),
    }


def _load_traversal_source(root: Path, resolved_receipt: Path, payload: Mapping[str, object]) -> dict[str, object]:
    identity = payload.get("identity")
    command = payload.get("command_contract")
    if not isinstance(identity, Mapping) or not isinstance(command, Mapping):
        raise ValueError(f"Malformed FSL ProbtrackX receipt: {resolved_receipt}")
    compartments = command.get("configured_compartments")
    if not isinstance(compartments, list) or not compartments:
        raise ValueError(f"FSL ProbtrackX receipt lacks configured_compartments: {resolved_receipt}")
    random_seed = command.get("random_seed")
    verified = fp.verify_fsl_probtrackx_receipt(
        resolved_receipt,
        expected_identity=identity,
        expected_compartments=compartments,
        expected_random_seed=random_seed,
        artifact_root=root,
        rehash_sources=True,
    )

    causal_post = payload["causal_inputs"]["post"]
    files_by_role = {str(rec["role"]): rec for rec in causal_post["files"]}
    bedpostx_rel = fp._safe_relative_path(
        causal_post["directories"][0]["path"],
        context="bedpostx directory",
    )
    bedpostx_path = (root / bedpostx_rel).resolve(strict=True)
    target_list_path = fp._resolve_record_path(files_by_role["target_list"], root, context="target list")
    seed_path = fp._resolve_record_path(files_by_role["seed_mask"], root, context="seed mask")
    avoid_path = fp._resolve_record_path(files_by_role["avoid_mask"], root, context="avoid mask")
    brain_mask_path = fp._resolve_record_path(files_by_role["brain_mask"], root, context="brain mask")
    target_map_path = (
        fp._resolve_record_path(files_by_role["st_target_map"], root, context="ST target map")
        if "st_target_map" in files_by_role
        else None
    )
    output_seeds_path = fp._resolve_record_path(
        payload["probtrackx_outputs"]["output_seeds"],
        root,
        context="ProbtrackX output_seeds",
    )

    target_inventory = payload["target_inventory"]
    target_paths = [
        (root / fp._safe_relative_path(rec["target_path"], context="target mask")).resolve(strict=True)
        for rec in target_inventory
    ]
    target_order = _derive_target_order(target_inventory)

    return {
        "route": TRAVERSAL_ROUTE_NAME,
        "schema_version": fp.FSL_PROBTRACKX_RECEIPT_SCHEMA,
        "artifact_root": root,
        "receipt_path": resolved_receipt,
        "receipt_sha256": sha256_file(resolved_receipt),
        "receipt_payload_sha256": verified.receipt_payload_sha256,
        "identity": dict(verified.identity),
        "random_seed": int(random_seed),
        "configured_compartments": list(verified.configured_compartments),
        "target_order": target_order,
        "target_inventory": list(target_inventory),
        "target_paths": target_paths,
        "map_paths": list(verified.map_paths),
        "output_seeds_path": output_seeds_path,
        "run_dir": verified.map_paths[0].parent,
        "target_list_path": target_list_path,
        "target_map_path": target_map_path,
        "seed_path": seed_path,
        "avoid_path": avoid_path,
        "brain_mask_path": brain_mask_path,
        "bedpostx_path": bedpostx_path,
        "tool_argv": list(command["argv"]),
    }


def _load_first_entry_source(root: Path, resolved_receipt: Path, payload: Mapping[str, object]) -> dict[str, object]:
    expected_keys = {
        "schema_version",
        "route",
        "identity",
        "random_seed",
        "configured_compartments",
        "target_order",
        "source_receipt",
        "stop_mask",
        "command",
        "container",
        "causal_inputs",
        "target_inventory",
        "probtrackx_outputs",
        "parcellation_outputs",
        "receipt_payload_sha256",
    }
    fp._require_exact_keys(payload, expected_keys, context="FSL first-entry receipt")
    if payload["route"] != ROUTE_NAME:
        raise ValueError(f"Expected route={ROUTE_NAME!r}, got {payload['route']!r}")
    claimed_payload = fp._require_sha256(
        payload["receipt_payload_sha256"],
        context="first-entry receipt payload",
    )
    if claimed_payload != _payload_sha256(payload):
        raise ValueError(f"FSL first-entry receipt payload hash mismatch: {resolved_receipt}")

    source_rec = payload["source_receipt"]
    if not isinstance(source_rec, dict):
        raise ValueError("Malformed source_receipt record in first-entry receipt")
    source_receipt_path = _verify_file_record(
        {
            "path": source_rec.get("path"),
            "size_bytes": source_rec.get("size_bytes"),
            "sha256": source_rec.get("sha256"),
        },
        root=root,
        context="upstream source FSL receipt",
    )
    upstream = load_source(root, source_receipt_path)
    if upstream["route"] != TRAVERSAL_ROUTE_NAME:
        raise ValueError("Upstream source receipt must be a traversal FSL ProbtrackX receipt")
    if upstream["receipt_payload_sha256"] != source_rec.get("receipt_payload_sha256"):
        raise ValueError("Upstream FSL ProbtrackX receipt payload changed after first-entry run")
    if (
        payload["identity"] != upstream["identity"]
        or payload["random_seed"] != upstream["random_seed"]
        or payload["configured_compartments"] != upstream["configured_compartments"]
        or payload["target_order"] != upstream["target_order"]
    ):
        raise ValueError("First-entry receipt identity/targets diverge from upstream traversal receipt")

    causal = fp._require_exact_keys(
        payload["causal_inputs"],
        {"pre", "post", "equality_sha256"},
        context="first-entry causal_inputs",
    )
    if _canonical_sha256({"pre": causal["pre"], "post": causal["post"]}) != causal["equality_sha256"]:
        raise ValueError("First-entry causal_inputs equality hash mismatch")
    pre_state = fp._validate_probtrackx_input_state(
        causal["pre"],
        root=root,
        context="first-entry pre causal state",
        rehash=True,
    )
    post_state = fp._validate_probtrackx_input_state(
        causal["post"],
        root=root,
        context="first-entry post causal state",
        rehash=True,
    )
    if pre_state != post_state:
        raise ValueError("First-entry causal inputs differ between pre and post snapshots")

    stop_rec = payload["stop_mask"]
    if not isinstance(stop_rec, dict):
        raise ValueError("Malformed stop_mask record")
    stop_mask_path = _verify_file_record(
        {
            "path": stop_rec.get("path"),
            "size_bytes": stop_rec.get("size_bytes"),
            "sha256": stop_rec.get("sha256"),
        },
        root=root,
        context="union stop_mask",
    )
    expected_target_hashes = [sha256_file(p) for p in upstream["target_paths"]]
    if stop_rec.get("target_sha256s") != expected_target_hashes:
        raise ValueError("Stop mask target_sha256s differ from verified target masks")

    outputs = fp._require_exact_keys(
        payload["probtrackx_outputs"],
        {"output_seeds", "maps", "map_inventory_sha256"},
        context="first-entry probtrackx_outputs",
    )
    output_seeds_path = _verify_file_record(
        outputs["output_seeds"],
        root=root,
        context="first-entry output_seeds",
    )
    maps = outputs["maps"]
    if not isinstance(maps, list) or len(maps) != len(upstream["target_paths"]):
        raise ValueError("First-entry map inventory length differs from target count")
    if _canonical_sha256(maps) != outputs["map_inventory_sha256"]:
        raise ValueError("First-entry map_inventory_sha256 mismatch")

    map_paths: list[Path] = []
    for ordinal, (rec, target_id, target_hash, upstream_rec) in enumerate(
        zip(
            maps,
            upstream["target_order"],
            expected_target_hashes,
            upstream["target_inventory"],
            strict=True,
        ),
        start=1,
    ):
        fp._require_exact_keys(
            rec,
            {"ordinal", "target_id", "compartment", "basename", "path", "size_bytes", "sha256", "target_sha256"},
            context="first-entry map record",
        )
        if (
            rec["ordinal"] != ordinal
            or rec["target_id"] != target_id
            or rec["compartment"] != upstream_rec["compartment"]
            or rec["basename"] != upstream_rec["expected_map_basename"]
            or rec["target_sha256"] != target_hash
        ):
            raise ValueError("First-entry map record target linkage mismatch")
        verified_map = _verify_file_record(
            {"path": rec["path"], "size_bytes": rec["size_bytes"], "sha256": rec["sha256"]},
            root=root,
            context=f"first-entry map {rec['basename']}",
        )
        map_paths.append(verified_map)

    run_dir = map_paths[0].parent
    fp.resolve_probtrackx_map_inventory(
        output_seeds_path,
        upstream["target_list_path"],
        run_dir,
        expected_map_paths=map_paths,
    )

    cmd = payload["command"]
    if not isinstance(cmd, dict):
        raise ValueError("Malformed command block in first-entry receipt")
    expected_tool_argv = list(
        build_first_entry_probtrackx_argv(
            source_argv=upstream["tool_argv"],
            run_relative=run_dir.relative_to(root).as_posix(),
            stop_relative=stop_mask_path.relative_to(root).as_posix(),
        )
    )
    if cmd.get("tool_argv") != expected_tool_argv or cmd.get("cwd") != "subject_artifact_root":
        raise ValueError("First-entry command tool_argv differs from expected stop-augmented command")
    container_argv = cmd.get("container_argv")
    if not isinstance(container_argv, list) or "--nv" in container_argv:
        raise ValueError("First-entry container_argv is malformed or unexpectedly enables --nv")

    parc = payload["parcellation_outputs"]
    if not isinstance(parc, dict):
        raise ValueError("Malformed parcellation_outputs in first-entry receipt")
    scalar_roles = (
        "labels",
        "assignment_state",
        "assigned_mask",
        "total_connectivity",
        "dominant_probability",
        "second_probability",
        "margin",
        "entropy",
        "codebook",
        "target_manifest",
    )
    verified_scalars: dict[str, Path] = {}
    for role in scalar_roles:
        verified_scalars[role] = _verify_file_record(
            parc.get(role),
            root=root,
            context=f"first-entry parcellation {role}",
        )

    hits_records = parc.get("hits")
    probs_records = parc.get("probabilities")
    if not isinstance(hits_records, dict) or not isinstance(probs_records, dict):
        raise ValueError("First-entry parcellation hits/probabilities records missing")
    if set(hits_records.keys()) != set(upstream["target_order"]) or set(probs_records.keys()) != set(
        upstream["target_order"]
    ):
        raise ValueError("First-entry parcellation per-target keys do not match target_order")
    hits_paths = {
        tid: _verify_file_record(hits_records[tid], root=root, context=f"first-entry hit {tid}")
        for tid in upstream["target_order"]
    }
    probs_paths = {
        tid: _verify_file_record(probs_records[tid], root=root, context=f"first-entry prob {tid}")
        for tid in upstream["target_order"]
    }
    ledger_body = {
        key: parc[key]
        for key in (*scalar_roles, "hits", "probabilities")
    }
    if _canonical_sha256(ledger_body) != parc.get("ledger_sha256"):
        raise ValueError("First-entry parcellation ledger_sha256 mismatch")

    return {
        "route": ROUTE_NAME,
        "schema_version": FSL_FIRST_ENTRY_RECEIPT_SCHEMA,
        "artifact_root": root,
        "receipt_path": resolved_receipt,
        "receipt_sha256": sha256_file(resolved_receipt),
        "receipt_payload_sha256": claimed_payload,
        "source_receipt_path": source_receipt_path,
        "identity": dict(upstream["identity"]),
        "random_seed": upstream["random_seed"],
        "configured_compartments": list(upstream["configured_compartments"]),
        "target_order": list(upstream["target_order"]),
        "target_inventory": list(upstream["target_inventory"]),
        "target_paths": list(upstream["target_paths"]),
        "map_paths": map_paths,
        "output_seeds_path": output_seeds_path,
        "run_dir": run_dir,
        "cell_dir": resolved_receipt.parent,
        "stop_mask_path": stop_mask_path,
        "labels_path": verified_scalars["labels"],
        "states_path": verified_scalars["assignment_state"],
        "assigned_mask_path": verified_scalars["assigned_mask"],
        "total_connectivity_path": verified_scalars["total_connectivity"],
        "target_manifest_path": verified_scalars["target_manifest"],
        "codebook_path": verified_scalars["codebook"],
        "hits_paths": hits_paths,
        "probabilities_paths": probs_paths,
        "seed_path": upstream["seed_path"],
        "avoid_path": upstream["avoid_path"],
        "brain_mask_path": upstream["brain_mask_path"],
        "bedpostx_path": upstream["bedpostx_path"],
        "target_list_path": upstream["target_list_path"],
        "target_map_path": upstream["target_map_path"],
        "tool_argv": expected_tool_argv,
    }


def load_source(artifact_root: str | Path, receipt_path: str | Path) -> dict[str, object]:
    """Verify and load either a canonical FSL ProbtrackX receipt or an `fsl_first_entry` receipt."""
    root = fp._artifact_root(artifact_root)
    resolved_receipt = fp._contained_regular(receipt_path, root, context="FSL receipt")
    payload = fp._load_json_object(resolved_receipt, context="FSL receipt")
    schema = payload.get("schema_version")
    if schema == fp.FSL_PROBTRACKX_RECEIPT_SCHEMA:
        return _load_traversal_source(root, resolved_receipt, payload)
    if schema == FSL_FIRST_ENTRY_RECEIPT_SCHEMA:
        return _load_first_entry_source(root, resolved_receipt, payload)
    raise ValueError(f"Unsupported FSL receipt schema_version {schema!r} in {resolved_receipt}")


def run_first_entry(
    *,
    artifact_root: str | Path,
    source_receipt: str | Path,
    container: str | Path,
    runtime: str = "apptainer",
    output_subdir: str | Path | None = None,
    bind_paths: Sequence[str | Path] = (),
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> dict[str, object]:
    """Execute `probtrackx2 --os2t --stop` and NeuroSnake WTA parcellation from a sealed receipt."""
    if runtime not in VALID_RUNTIMES:
        raise ValueError(f"Unsupported container runtime {runtime!r}; expected {sorted(VALID_RUNTIMES)}")
    container_path = Path(container).resolve(strict=True)
    if not container_path.is_file():
        raise ValueError(f"FSL container image is not a regular file: {container}")

    source = load_source(artifact_root, source_receipt)
    if source["route"] != TRAVERSAL_ROUTE_NAME:
        raise ValueError(
            f"run_first_entry requires a traversal FSL ProbtrackX receipt, got route={source['route']!r}"
        )
    root: Path = source["artifact_root"]
    identity: dict[str, str] = source["identity"]

    if output_subdir is None:
        cell_dir = first_entry_cell_dir(
            root,
            identity["hemisphere"],
            identity["registration_backend"],
            tractography_type=identity["tractography_type"],
            mode=identity["mode"],
            connectivity_weighting=identity["connectivity_weighting"],
            mode_suffix=identity["mode_suffix"],
            compartment_scope=identity["compartment_scope"],
        )
    else:
        rel_sub = fp._safe_relative_path(str(output_subdir), context="output_subdir")
        if rel_sub.parts[0] != ROUTE_NAME:
            raise ValueError(f"output_subdir must start with '{ROUTE_NAME}/', got {output_subdir!r}")
        cell_dir = root / rel_sub

    receipt_path = cell_dir / RECEIPT_FILENAME
    probtrackx_dir = cell_dir / "probtrackx"
    hits_dir = cell_dir / "hits"
    probs_dir = cell_dir / "probabilities"
    stop_mask_path = cell_dir / "stop_mask.nii.gz"

    # Remove any prior receipt first and clean stale probtrackx/per-target maps before running.
    receipt_path.unlink(missing_ok=True)
    for stale_dir in (probtrackx_dir, hits_dir, probs_dir):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    probtrackx_dir.mkdir(parents=True, exist_ok=True)

    pre_state = fp.capture_fsl_probtrackx_input_state(
        artifact_root=root,
        target_list_path=source["target_list_path"],
        seed_path=source["seed_path"],
        avoid_path=source["avoid_path"],
        brain_mask_path=source["brain_mask_path"],
        bedpostx_path=source["bedpostx_path"],
        target_map_path=source["target_map_path"],
    )

    stop_info = build_union_stop_mask(
        source["target_paths"],
        stop_mask_path,
        reference_path=source["seed_path"],
    )

    run_rel = probtrackx_dir.relative_to(root).as_posix()
    stop_rel = stop_mask_path.relative_to(root).as_posix()
    tool_argv = build_first_entry_probtrackx_argv(
        source_argv=source["tool_argv"],
        run_relative=run_rel,
        stop_relative=stop_rel,
    )

    bind_flags = build_container_bind_flags(
        root,
        artifact_root=artifact_root,
        target_list_path=source["target_list_path"],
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
            f"probtrackx2 --stop failed (rc={completed.returncode}) for "
            f"{identity['hemisphere']}_{identity['registration_backend']}:\n{stderr_tail}"
        )

    output_seeds_path = probtrackx_dir / "output_seeds.txt"
    produced_maps = fp.write_fsl_probtrackx_output_inventory(
        output_seeds_path,
        run_dir=probtrackx_dir,
        target_list_path=source["target_list_path"],
    )
    resolved_maps = fp.resolve_probtrackx_map_inventory(
        output_seeds_path,
        source["target_list_path"],
        probtrackx_dir,
        expected_map_paths=produced_maps,
    )

    seed_img, seed_data = _load_3d_nifti(source["seed_path"])
    seed_grid = GridSpec.from_image(seed_img)
    raw_arrays: list[np.ndarray] = []
    for map_path in resolved_maps:
        map_img, map_data = _load_3d_nifti(map_path)
        require_same_grid(seed_grid, GridSpec.from_image(map_img), context=f"first-entry map {map_path}")
        raw_arrays.append(map_data)

    wta = compute_unthresholded_wta(
        np.stack(raw_arrays, axis=0),
        seed_data,
        tie_tolerance=tie_tolerance,
    )

    labels_path = _atomic_save_nifti(wta["labels"], seed_img, cell_dir / "wta_labels.nii.gz", dtype=np.int16)
    state_path = _atomic_save_nifti(
        wta["assignment_state"], seed_img, cell_dir / "assignment_state.nii.gz", dtype=np.uint8
    )
    assigned_path = _atomic_save_nifti(
        wta["assigned_mask"], seed_img, cell_dir / "assigned_mask.nii.gz", dtype=np.uint8
    )
    total_path = _atomic_save_nifti(
        wta["total_connectivity"], seed_img, cell_dir / "total_connectivity.nii.gz", dtype=np.float32
    )
    dom_path = _atomic_save_nifti(
        wta["dominant_probability"], seed_img, cell_dir / "dominant_probability.nii.gz", dtype=np.float32
    )
    sec_path = _atomic_save_nifti(
        wta["second_probability"], seed_img, cell_dir / "second_probability.nii.gz", dtype=np.float32
    )
    margin_path = _atomic_save_nifti(
        wta["margin"], seed_img, cell_dir / "margin.nii.gz", dtype=np.float32
    )
    entropy_path = _atomic_save_nifti(
        wta["entropy"], seed_img, cell_dir / "entropy.nii.gz", dtype=np.float32
    )

    hits_by_target: dict[str, Path] = {}
    probs_by_target: dict[str, Path] = {}
    target_order: list[str] = source["target_order"]
    for idx, target_id in enumerate(target_order):
        hits_by_target[target_id] = _atomic_save_nifti(
            wta["raw_masked"][idx],
            seed_img,
            hits_dir / f"{target_id}.nii.gz",
            dtype=np.float32,
        )
        probs_by_target[target_id] = _atomic_save_nifti(
            wta["probabilities"][idx],
            seed_img,
            probs_dir / f"{target_id}.nii.gz",
            dtype=np.float32,
        )

    codebook_path = _atomic_write_json(
        cell_dir / "assignment_state_codebook.json",
        {
            "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
            "assignment_policy_id": ASSIGNMENT_POLICY_ID,
            "indexed_unassigned_label": 0,
            "state_codes": {str(k): v for k, v in ASSIGNMENT_STATE_CODEBOOK.items()},
        },
    )

    manifest_lines = [
        "\t".join(
            [
                "index",
                "target_id",
                "compartment",
                "hemisphere",
                "registration_backend",
                "source_mask_path",
                "probtrackx_map_path",
                "hit_map_path",
                "probability_map_path",
                "probtrackx_map_sha256",
            ]
        )
    ]
    output_map_records: list[dict[str, object]] = []
    for ordinal, (target_id, target_rec, map_path, target_hash) in enumerate(
        zip(
            target_order,
            source["target_inventory"],
            resolved_maps,
            stop_info["target_sha256s"],
            strict=True,
        ),
        start=1,
    ):
        map_rec = _file_record(map_path, root=root)
        output_map_records.append(
            {
                "ordinal": ordinal,
                "target_id": target_id,
                "compartment": str(target_rec["compartment"]),
                "basename": map_path.name,
                "path": map_rec["path"],
                "size_bytes": map_rec["size_bytes"],
                "sha256": map_rec["sha256"],
                "target_sha256": target_hash,
            }
        )
        manifest_lines.append(
            "\t".join(
                [
                    str(ordinal),
                    target_id,
                    str(target_rec["compartment"]),
                    identity["hemisphere"],
                    identity["registration_backend"],
                    str(target_rec["target_path"]),
                    str(map_rec["path"]),
                    hits_by_target[target_id].relative_to(cell_dir).as_posix(),
                    probs_by_target[target_id].relative_to(cell_dir).as_posix(),
                    str(map_rec["sha256"]),
                ]
            )
        )
    manifest_path = _atomic_write_text(
        cell_dir / "target_manifest.tsv",
        "\n".join(manifest_lines) + "\n",
    )

    post_state = fp.capture_fsl_probtrackx_input_state(
        artifact_root=root,
        target_list_path=source["target_list_path"],
        seed_path=source["seed_path"],
        avoid_path=source["avoid_path"],
        brain_mask_path=source["brain_mask_path"],
        bedpostx_path=source["bedpostx_path"],
        target_map_path=source["target_map_path"],
    )
    if pre_state != post_state:
        raise ValueError("Causal FSL inputs changed while fsl_first_entry was executing")

    causal_inputs = {
        "pre": pre_state,
        "post": post_state,
        "equality_sha256": _canonical_sha256({"pre": pre_state, "post": post_state}),
    }

    parcellation_body: dict[str, object] = {
        "labels": _file_record(labels_path, root=root),
        "assignment_state": _file_record(state_path, root=root),
        "assigned_mask": _file_record(assigned_path, root=root),
        "total_connectivity": _file_record(total_path, root=root),
        "dominant_probability": _file_record(dom_path, root=root),
        "second_probability": _file_record(sec_path, root=root),
        "margin": _file_record(margin_path, root=root),
        "entropy": _file_record(entropy_path, root=root),
        "codebook": _file_record(codebook_path, root=root),
        "target_manifest": _file_record(manifest_path, root=root),
        "hits": {tid: _file_record(hits_by_target[tid], root=root) for tid in target_order},
        "probabilities": {tid: _file_record(probs_by_target[tid], root=root) for tid in target_order},
    }
    parcellation_outputs = {
        **parcellation_body,
        "ledger_sha256": _canonical_sha256(parcellation_body),
    }

    source_file_rec = _file_record(source["receipt_path"], root=root)
    stop_file_rec = _file_record(stop_mask_path, root=root)

    receipt_payload: dict[str, object] = {
        "schema_version": FSL_FIRST_ENTRY_RECEIPT_SCHEMA,
        "route": ROUTE_NAME,
        "identity": identity,
        "random_seed": source["random_seed"],
        "configured_compartments": source["configured_compartments"],
        "target_order": target_order,
        "source_receipt": {
            **source_file_rec,
            "receipt_payload_sha256": source["receipt_payload_sha256"],
        },
        "stop_mask": {
            **stop_file_rec,
            "voxel_count": stop_info["voxel_count"],
            "target_sha256s": stop_info["target_sha256s"],
        },
        "command": {
            "runtime": runtime,
            "container_argv": list(container_argv),
            "tool_argv": list(tool_argv),
            "cwd": "subject_artifact_root",
        },
        "container": {
            "path": str(container_path),
            "size_bytes": container_path.stat().st_size,
            "sha256": sha256_file(container_path),
        },
        "causal_inputs": causal_inputs,
        "target_inventory": source["target_inventory"],
        "probtrackx_outputs": {
            "output_seeds": _file_record(output_seeds_path, root=root),
            "maps": output_map_records,
            "map_inventory_sha256": _canonical_sha256(output_map_records),
        },
        "parcellation_outputs": parcellation_outputs,
    }
    receipt_payload["receipt_payload_sha256"] = _payload_sha256(receipt_payload)
    _atomic_write_json(receipt_path, receipt_payload)

    return {
        "route": ROUTE_NAME,
        "artifact_root": root,
        "cell_dir": cell_dir,
        "probtrackx_dir": probtrackx_dir,
        "receipt": receipt_path,
        "source_receipt": source["receipt_path"],
        "stop_mask": stop_mask_path,
        "labels": labels_path,
        "assignment_state": state_path,
        "assigned_mask": assigned_path,
        "total_connectivity": total_path,
        "target_manifest": manifest_path,
        "codebook": codebook_path,
        "target_order": list(target_order),
        "maps": list(resolved_maps),
        "hits": hits_by_target,
        "probabilities": probs_by_target,
        "identity": dict(identity),
        "random_seed": source["random_seed"],
    }


def _summary_cell_record(res: Mapping[str, object], root: Path) -> dict[str, object]:
    ident = res["identity"]
    return {
        "hemisphere": ident["hemisphere"],
        "registration_backend": ident["registration_backend"],
        "tractography_type": ident["tractography_type"],
        "mode": ident["mode"],
        "connectivity_weighting": ident["connectivity_weighting"],
        "random_seed": res["random_seed"],
        "target_order": list(res["target_order"]),
        "cell_dir": Path(res["cell_dir"]).relative_to(root).as_posix(),
        "receipt": Path(res["receipt"]).relative_to(root).as_posix(),
        "source_receipt": Path(res["source_receipt"]).relative_to(root).as_posix(),
        "labels": Path(res["labels"]).relative_to(root).as_posix(),
        "assignment_state": Path(res["assignment_state"]).relative_to(root).as_posix(),
        "stop_mask": Path(res["stop_mask"]).relative_to(root).as_posix(),
    }


def discover_fsl_traversal_receipts(
    subject_root: str | Path,
    *,
    hemispheres: Sequence[str] | None = None,
    backends: Sequence[str] | None = None,
    cpu_only: bool = False,
) -> list[Path]:
    """Discover competitive multi-target FSL traversal receipts under `{subject_root}/fsl_tract`."""
    root = fp._artifact_root(subject_root)
    fsl_tract = root / "fsl_tract"
    if not fsl_tract.is_dir():
        return []
    hemi_filter = set(hemispheres) if hemispheres else None
    backend_filter = set(backends) if backends else None
    matched: list[Path] = []
    for candidate in sorted(fsl_tract.glob("*_results/fsl_probtrackx_receipt*.json")):
        if not candidate.is_file() or candidate.is_symlink():
            continue
        verified = load_source(root, candidate)
        ident = verified["identity"]
        if ident["mode"] != "competitive" or len(verified["target_paths"]) < 2:
            continue
        if cpu_only and verified["tool_argv"][0] != fp.PROBTRACKX_CPU_EXECUTABLE:
            continue
        if hemi_filter is not None and ident["hemisphere"] not in hemi_filter:
            continue
        if backend_filter is not None and ident["registration_backend"] not in backend_filter:
            continue
        matched.append(candidate)
    return matched


def discover_fsl_first_entry_receipts(
    subject_root: str | Path,
    *,
    hemispheres: Sequence[str] | None = None,
    backends: Sequence[str] | None = None,
) -> list[Path]:
    """Discover competitive multi-target `fsl_first_entry` receipts under `{subject_root}/fsl_first_entry`."""
    root = fp._artifact_root(subject_root)
    fe_root = root / ROUTE_NAME
    if not fe_root.is_dir():
        return []
    hemi_filter = set(hemispheres) if hemispheres else None
    backend_filter = set(backends) if backends else None
    matched: list[Path] = []
    for candidate in sorted(fe_root.rglob(RECEIPT_FILENAME)):
        if not candidate.is_file() or candidate.is_symlink():
            continue
        verified = load_source(root, candidate)
        ident = verified["identity"]
        if ident["mode"] != "competitive" or len(verified["target_paths"]) < 2:
            continue
        if hemi_filter is not None and ident["hemisphere"] not in hemi_filter:
            continue
        if backend_filter is not None and ident["registration_backend"] not in backend_filter:
            continue
        matched.append(candidate)
    return matched


def run_subject_first_entry(
    *,
    subject_root: str | Path,
    container: str | Path,
    runtime: str | None = None,
    hemispheres: Sequence[str] | None = None,
    backends: Sequence[str] | None = None,
    bind_paths: Sequence[str | Path] = (),
    summary_json: str | Path | None = None,
) -> dict[str, object]:
    """Run `fsl_first_entry` across all discovered CPU traversal FSL receipts in a subject root."""
    root = fp._artifact_root(subject_root)
    resolved_runtime = resolve_container_runtime(runtime)
    receipts = discover_fsl_traversal_receipts(
        root,
        hemispheres=hemispheres,
        backends=backends,
        cpu_only=True,
    )
    if not receipts:
        raise ValueError(f"No sealed CPU competitive FSL traversal receipts found under {root / 'fsl_tract'}")

    cells: list[dict[str, object]] = []
    for src_receipt in receipts:
        res = run_first_entry(
            artifact_root=subject_root,
            source_receipt=src_receipt,
            container=container,
            runtime=resolved_runtime,
            bind_paths=bind_paths,
        )
        cells.append(_summary_cell_record(res, root))

    summary = {
        "schema_version": FSL_FIRST_ENTRY_SUMMARY_SCHEMA,
        "route": ROUTE_NAME,
        "subject_root": str(root),
        "runtime": resolved_runtime,
        "cell_count": len(cells),
        "cells": cells,
    }
    if summary_json is not None:
        _atomic_write_json(Path(summary_json), summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--subject-root",
        type=Path,
        help="Subject artifact root (<output_path>/<subject>) to process all discovered FSL receipts.",
    )
    group.add_argument(
        "--artifact-root",
        type=Path,
        help="Subject artifact root (<output_path>/<subject>) for a single --source-receipt.",
    )
    parser.add_argument(
        "--source-receipt",
        type=Path,
        default=None,
        help="Path to one fsl_probtrackx_receipt.json (required with --artifact-root).",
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
        "--output-subdir",
        default=None,
        help="Optional relative output directory under fsl_first_entry/ (single-receipt mode only).",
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
        "--summary-json",
        type=Path,
        default=None,
        help="Optional JSON file recording executed fsl_first_entry cells.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        resolved_runtime = resolve_container_runtime(args.runtime)
        if args.artifact_root is not None:
            if args.source_receipt is None:
                parser.error("--source-receipt is required when --artifact-root is used")
            res = run_first_entry(
                artifact_root=args.artifact_root,
                source_receipt=args.source_receipt,
                container=args.container,
                runtime=resolved_runtime,
                output_subdir=args.output_subdir,
                bind_paths=args.bind,
            )
            ident = res["identity"]
            root = res["artifact_root"]
            if args.summary_json is not None:
                _atomic_write_json(
                    args.summary_json,
                    {
                        "schema_version": FSL_FIRST_ENTRY_SUMMARY_SCHEMA,
                        "route": ROUTE_NAME,
                        "subject_root": str(root),
                        "runtime": resolved_runtime,
                        "cell_count": 1,
                        "cells": [_summary_cell_record(res, root)],
                    },
                )
            print(
                f"[fsl_first_entry] {ident['hemisphere']}_{ident['registration_backend']} "
                f"-> {res['receipt']}"
            )
            return 0

        summary = run_subject_first_entry(
            subject_root=args.subject_root,
            container=args.container,
            runtime=resolved_runtime,
            hemispheres=args.hemisphere,
            backends=args.backend,
            bind_paths=args.bind,
            summary_json=args.summary_json,
        )
        for cell in summary["cells"]:
            print(
                f"[fsl_first_entry] {cell['hemisphere']}_{cell['registration_backend']} "
                f"-> {cell['receipt']}"
            )
        return 0
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
