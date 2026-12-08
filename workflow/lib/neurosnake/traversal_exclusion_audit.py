"""Bounded evidence audit for one traversal exclusion disagreement.

This module is diagnostic only.  It never changes a tractogram or produces a
scientific map.  It binds one stored streamline to its immutable producer
receipt, compares native MRtrix ROI selection with NeuroSnake's retained-path
sampling, and publishes the evidence as an atomic bundle.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import nibabel as nib
import numpy as np

from p3prod.constants import (
    AnalysisError,
    DEFAULT_SEED_VERTEX_TOLERANCE_MM,
    MAX_VOXEL_STEP,
)
from p3prod.ledger import AcceptedSeedStream, SeedRow
from p3prod.masks import Mask, load_mask
from p3prod.streaming import MaskMembershipStack
from neurosnake.artifact_validation import (
    ARTIFACT_VALIDATION_SCHEMA,
    parse_tckinfo_count,
)
from neurosnake.file_access import normalize_shared_output_tree
from neurosnake.traversal_postanalysis import (
    _file_record,
    _read_json,
    _sha256,
    _tck_count,
    _verify_cell_provenance,
)


SCHEMA_VERSION = "neurosnake.traversal-exclusion-audit.v1"
BUNDLE_SCHEMA_VERSION = "neurosnake.traversal-exclusion-audit.bundle.v1"
EXPECTED_FSL_VERSION = "6.0.7.22"
MINIMUM_PTX2_VERSION = "2602.0"


def _require_sha(value: str, label: str) -> None:
    if re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise AnalysisError(f"{label} must be a 40-character lowercase SHA")


def _version_key(value: str) -> tuple[int, ...]:
    parts = tuple(int(part) for part in re.findall(r"\d+", value))
    if not parts:
        raise AnalysisError(f"version has no numeric components: {value!r}")
    return parts


def _json_safe(value: object) -> object:
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _verified_record(
    path: str | Path, role: str, receipt_record: Mapping[str, object]
) -> dict[str, object]:
    candidate = Path(path).resolve(strict=True)
    return {
        "role": role,
        "path": str(candidate),
        "size_bytes": int(receipt_record["size_bytes"]),
        "sha256": str(receipt_record["sha256"]),
    }


def _parse_container_validation(
    path: str | Path,
    *,
    container_path: str | Path,
    expected_mrtrix_commit: str,
) -> dict[str, str]:
    candidate = Path(path)
    try:
        with candidate.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
    except OSError as error:
        raise AnalysisError(f"container validation is unreadable: {candidate}") from error
    if len(rows) != 1:
        raise AnalysisError("container validation must contain exactly one record")
    row = rows[0]
    expected_fields = {
        "container",
        "fsl_version",
        "ptx2_version",
        "probtrackx2_gpu",
        "mrtrix_version",
        "status",
    }
    if set(row) != expected_fields:
        raise AnalysisError("container validation columns differ from the contract")
    try:
        same_container = Path(row["container"]).samefile(container_path)
    except OSError as error:
        raise AnalysisError("container validation path cannot be resolved") from error
    if not same_container:
        raise AnalysisError("container validation describes a different image")
    if row["status"] != "accepted":
        raise AnalysisError("container validation did not accept the image")
    if row["fsl_version"] != EXPECTED_FSL_VERSION:
        raise AnalysisError(
            f"container FSL {row['fsl_version']!r} differs from "
            f"{EXPECTED_FSL_VERSION}"
        )
    if _version_key(row["ptx2_version"]) < _version_key(MINIMUM_PTX2_VERSION):
        raise AnalysisError("container fsl-ptx2 is older than the frozen minimum")
    if row["mrtrix_version"] != expected_mrtrix_commit:
        raise AnalysisError("container MRtrix commit differs from the frozen commit")
    if not row["probtrackx2_gpu"].startswith("/"):
        raise AnalysisError("container validation has an invalid ProbtrackX path")
    return row


def _cpp_round_away_from_zero(values: np.ndarray) -> np.ndarray:
    """Emulate C++ round-to-nearest with half values away from zero."""

    array = np.asarray(values)
    return np.where(array >= 0, np.floor(array + 0.5), np.ceil(array - 0.5)).astype(
        np.int64
    )


def _mrtrix_float32_membership(
    mask: Mask, world_points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an explicitly labelled float32 nearest-voxel emulation.

    Native ``tckedit`` is the authoritative MRtrix result.  This calculation
    only helps localise any float-versus-double boundary disagreement.
    """

    points = np.asarray(world_points, dtype=np.float32)
    linear = np.asarray(mask.inverse_affine[:3, :3], dtype=np.float32)
    offset = np.asarray(mask.inverse_affine[:3, 3], dtype=np.float32)
    voxel = points @ linear.T + offset[None, :]
    index = _cpp_round_away_from_zero(voxel)
    shape = np.asarray(mask.data.shape, dtype=np.int64)
    inside = np.all((index >= 0) & (index < shape), axis=1)
    membership = np.zeros(len(index), dtype=bool)
    if np.any(inside):
        valid = index[inside]
        membership[inside] = mask.data[valid[:, 0], valid[:, 1], valid[:, 2]]
    return membership, voxel, index


def _point_record(mask: Mask, world_point: np.ndarray) -> dict[str, object]:
    point = np.asarray(world_point, dtype=np.float64)
    voxel = nib.affines.apply_affine(mask.inverse_affine, point)
    index = np.floor(voxel + 0.5).astype(np.int64)
    shape = np.asarray(mask.data.shape, dtype=np.int64)
    inside = bool(np.all((index >= 0) & (index < shape)))
    value = bool(mask.data[tuple(index)]) if inside else False

    inverse_row_norms = np.linalg.norm(mask.inverse_affine[:3, :3], axis=1)
    if np.any(inverse_row_norms <= 0):
        raise AnalysisError("exclusion-mask transform has a degenerate axis")
    face_distances: list[dict[str, object]] = []
    for axis in range(3):
        for side, face in (
            ("lower", float(index[axis]) - 0.5),
            ("upper", float(index[axis]) + 0.5),
        ):
            face_distances.append(
                {
                    "axis": axis,
                    "side": side,
                    "distance_mm": abs(float(voxel[axis]) - face)
                    / float(inverse_row_norms[axis]),
                }
            )
    return {
        "world_mm": point.tolist(),
        "consumer_voxel": voxel.tolist(),
        "consumer_rounded_index": index.tolist(),
        "inside_image": inside,
        "mask_value": value,
        "voxel_face_distances_mm": face_distances,
        "nearest_voxel_face_distance_mm": min(
            float(item["distance_mm"]) for item in face_distances
        ),
    }


def _first_densified_contact(
    mask: Mask,
    streamline: np.ndarray,
    *,
    max_voxel_step: float = MAX_VOXEL_STEP,
) -> dict[str, object] | None:
    """Reproduce the current retained-chord exclusion sampler exactly."""

    vertices = np.asarray(streamline, dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) == 0
        or not np.all(np.isfinite(vertices))
    ):
        raise AnalysisError("streamline must be a finite non-empty Nx3 array")
    if not math.isfinite(max_voxel_step) or not 0 < max_voxel_step <= MAX_VOXEL_STEP:
        raise AnalysisError(f"max voxel step must be in (0, {MAX_VOXEL_STEP}]")

    sampler = MaskMembershipStack([mask])
    if bool(sampler.membership(vertices[0:1])[0, 0]):
        record = _point_record(mask, vertices[0])
        record.update(
            {
                "segment_index": None,
                "sample_ordinal": 0,
                "sample_index_within_segment": None,
                "step_count": None,
                "fraction": 0.0,
                "is_stored_vertex": True,
                "chord_distance_from_start_mm": 0.0,
                "chord_distance_to_finish_mm": 0.0,
            }
        )
        return record

    sample_ordinal = 0
    for segment_index in range(len(vertices) - 1):
        start = vertices[segment_index]
        finish = vertices[segment_index + 1]
        delta = finish - start
        segment_length = float(np.linalg.norm(delta))
        step_count = max(
            1,
            int(math.ceil(sampler.max_delta_voxel(delta) / max_voxel_step)),
        )
        fractions = np.arange(1, step_count + 1, dtype=np.float64) / float(
            step_count
        )
        points = start[None, :] + fractions[:, None] * delta[None, :]
        membership = sampler.membership(points)[:, 0]
        if np.any(membership):
            local_index = int(np.flatnonzero(membership)[0])
            fraction = float(fractions[local_index])
            record = _point_record(mask, points[local_index])
            record.update(
                {
                    "segment_index": segment_index,
                    "sample_ordinal": sample_ordinal + local_index + 1,
                    "sample_index_within_segment": local_index + 1,
                    "step_count": step_count,
                    "fraction": fraction,
                    "is_stored_vertex": local_index + 1 == step_count,
                    "chord_distance_from_start_mm": fraction * segment_length,
                    "chord_distance_to_finish_mm": (1.0 - fraction)
                    * segment_length,
                }
            )
            return record
        sample_ordinal += step_count
    return None


def _stored_membership_summary(
    mask: Mask, streamline: np.ndarray
) -> dict[str, object]:
    vertices = np.asarray(streamline, dtype=np.float64)
    consumer_membership = mask.membership(vertices)
    emulated_membership, emulated_voxel, emulated_index = (
        _mrtrix_float32_membership(mask, vertices)
    )

    def first_contact(membership: np.ndarray) -> dict[str, object] | None:
        if not np.any(membership):
            return None
        index = int(np.flatnonzero(membership)[0])
        record = _point_record(mask, vertices[index])
        record["vertex_index"] = index
        return record

    emulated_first = None
    if np.any(emulated_membership):
        vertex_index = int(np.flatnonzero(emulated_membership)[0])
        emulated_first = {
            "vertex_index": vertex_index,
            "world_mm": vertices[vertex_index].tolist(),
            "emulated_voxel_float32": emulated_voxel[vertex_index].tolist(),
            "emulated_rounded_index": emulated_index[vertex_index].tolist(),
            "mask_value": True,
        }
    return {
        "consumer_float64_nearest": {
            "intersection": bool(np.any(consumer_membership)),
            "intersection_count": int(np.count_nonzero(consumer_membership)),
            "first_contact": first_contact(consumer_membership),
        },
        "mrtrix_float32_nearest_emulation_non_authoritative": {
            "intersection": bool(np.any(emulated_membership)),
            "intersection_count": int(np.count_nonzero(emulated_membership)),
            "first_contact": emulated_first,
        },
        "consumer_membership": consumer_membership,
        "emulated_membership": emulated_membership,
        "emulated_voxel": emulated_voxel,
        "emulated_index": emulated_index,
    }


def _extract_track(
    tck_path: str | Path, track_index: int
) -> tuple[np.ndarray, int, dict[str, object]]:
    tck_file = nib.streamlines.load(str(tck_path), lazy_load=True)
    track_count = _tck_count(tck_file)
    if track_index < 0 or track_index >= track_count:
        raise AnalysisError(
            f"track index {track_index} is outside TCK count {track_count}"
        )
    selected: np.ndarray | None = None
    for index, raw_streamline in enumerate(tck_file.tractogram.streamlines):
        if index == track_index:
            selected = np.asarray(raw_streamline, dtype=np.float64)
            break
    if selected is None:
        raise AnalysisError(f"TCK ended before track index {track_index}")
    if (
        selected.ndim != 2
        or selected.shape[1] != 3
        or len(selected) == 0
        or not np.all(np.isfinite(selected))
    ):
        raise AnalysisError(f"track {track_index} is not a finite Nx3 path")
    return selected, track_count, _json_safe(dict(tck_file.header))


def _seed_for_track(path: str | Path, track_count: int, track_index: int) -> SeedRow:
    selected: SeedRow | None = None
    with AcceptedSeedStream(str(path), track_count) as stream:
        for index in range(track_index + 1):
            selected = stream.next_for_track(index)
    if selected is None:
        raise AnalysisError(f"accepted-seed ledger lacks track {track_index}")
    return selected


def _write_stored_vertices(
    path: Path,
    mask: Mask,
    streamline: np.ndarray,
    stored: Mapping[str, object],
) -> None:
    emulated_voxel = np.asarray(stored["emulated_voxel"])
    emulated_index = np.asarray(stored["emulated_index"])
    consumer_membership = np.asarray(stored["consumer_membership"])
    emulated_membership = np.asarray(stored["emulated_membership"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "vertex_index",
                "world_x_mm",
                "world_y_mm",
                "world_z_mm",
                "consumer_voxel_i",
                "consumer_voxel_j",
                "consumer_voxel_k",
                "consumer_index_i",
                "consumer_index_j",
                "consumer_index_k",
                "consumer_mask_value",
                "emulated_voxel_i",
                "emulated_voxel_j",
                "emulated_voxel_k",
                "emulated_index_i",
                "emulated_index_j",
                "emulated_index_k",
                "emulated_mask_value",
            )
        )
        for vertex_index, point in enumerate(streamline):
            consumer_voxel = nib.affines.apply_affine(mask.inverse_affine, point)
            consumer_index = np.floor(consumer_voxel + 0.5).astype(np.int64)
            writer.writerow(
                (
                    vertex_index,
                    *point.tolist(),
                    *consumer_voxel.tolist(),
                    *consumer_index.tolist(),
                    int(consumer_membership[vertex_index]),
                    *emulated_voxel[vertex_index].tolist(),
                    *emulated_index[vertex_index].tolist(),
                    int(emulated_membership[vertex_index]),
                )
            )


def _run_command(
    argv: Sequence[str], output_dir: Path, label: str
) -> dict[str, object]:
    completed = subprocess.run(
        list(argv),
        check=False,
        capture_output=True,
        text=True,
        cwd=output_dir,
    )
    stdout_path = output_dir / f"{label}.stdout"
    stderr_path = output_dir / f"{label}.stderr"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    record = {
        "label": label,
        "argv": list(argv),
        "returncode": completed.returncode,
        "stdout": stdout_path.name,
        "stderr": stderr_path.name,
    }
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "no output").strip()
        raise AnalysisError(f"{label} failed: {detail[-1000:]}")
    return record


def _native_probe(
    *,
    runtime: str,
    container_path: str | Path,
    extracted_tck: Path,
    exclusion_mask_path: str | Path,
    output_dir: Path,
) -> dict[str, object]:
    accepted_tck = output_dir / "native-exclusion-accepted.tck"
    violation_tck = output_dir / "native-exclusion-violations.tck"
    prefix = [runtime, "exec", "--cleanenv", str(container_path)]
    commands = []
    commands.append(
        _run_command(
            [*prefix, "tckinfo", str(extracted_tck), "-count"],
            output_dir,
            "extracted-track.tckinfo",
        )
    )
    commands.append(
        _run_command(
            [
                *prefix,
                "tckedit",
                str(extracted_tck),
                str(accepted_tck),
                "-exclude",
                str(exclusion_mask_path),
                "-nthreads",
                "1",
                "-force",
            ],
            output_dir,
            "native-exclusion-accepted.tckedit",
        )
    )
    commands.append(
        _run_command(
            [*prefix, "tckinfo", str(accepted_tck), "-count"],
            output_dir,
            "native-exclusion-accepted.tckinfo",
        )
    )
    commands.append(
        _run_command(
            [
                *prefix,
                "tckedit",
                str(extracted_tck),
                str(violation_tck),
                "-include",
                str(exclusion_mask_path),
                "-nthreads",
                "1",
                "-force",
            ],
            output_dir,
            "native-exclusion-violations.tckedit",
        )
    )
    commands.append(
        _run_command(
            [*prefix, "tckinfo", str(violation_tck), "-count"],
            output_dir,
            "native-exclusion-violations.tckinfo",
        )
    )
    _write_json(output_dir / "native-commands.json", commands)

    extracted_count = parse_tckinfo_count(
        output_dir / "extracted-track.tckinfo.stdout"
    )
    accepted_count = parse_tckinfo_count(
        output_dir / "native-exclusion-accepted.tckinfo.stdout"
    )
    violation_count = parse_tckinfo_count(
        output_dir / "native-exclusion-violations.tckinfo.stdout"
    )
    if extracted_count != 1:
        raise AnalysisError(
            f"extracted diagnostic TCK contains {extracted_count} tracks, expected 1"
        )
    if accepted_count not in {0, 1} or violation_count not in {0, 1}:
        raise AnalysisError("native one-track selection returned an invalid count")
    if accepted_count + violation_count != 1:
        raise AnalysisError("native include/exclude selections do not conserve one track")
    return {
        "authority": "pinned-container-tckedit-stored-vertex-selection",
        "extracted_count": extracted_count,
        "exclude_accepted_count": accepted_count,
        "include_violation_count": violation_count,
        "avoids_exclusion": accepted_count == 1,
        "commands": commands,
    }


def _classify(
    *,
    native_avoids: bool,
    consumer_stored_intersection: bool,
    emulated_stored_intersection: bool,
    densified_intersection: bool,
) -> str:
    if native_avoids:
        if (
            densified_intersection
            and not consumer_stored_intersection
            and not emulated_stored_intersection
        ):
            return "native_compliant_densified_chord_only_contact"
        if densified_intersection:
            return "native_consumer_boundary_disagreement"
        return "reported_contact_not_reproduced"
    if consumer_stored_intersection or emulated_stored_intersection:
        return "native_stored_vertex_contact"
    if densified_intersection:
        return "native_contact_without_stored_vertex_emulation"
    return "native_contact_without_consumer_reproduction"


def _bundle_ledger(root: Path) -> list[dict[str, object]]:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise AnalysisError(f"diagnostic bundle contains a symlink: {path}")
        if path.is_file() and path.name != "complete.json":
            records.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return records


def _publish(scratch: Path, destination: Path) -> Path:
    if destination.exists():
        raise AnalysisError(f"diagnostic output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    payload = temporary_parent / "payload"
    try:
        shutil.copytree(scratch, payload)
        normalize_shared_output_tree(payload)
        payload.rename(destination)
        temporary_parent.rmdir()
    except BaseException:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
    return destination


def run_exclusion_audit(
    *,
    fod_path: str,
    tck_path: str,
    seeds_path: str,
    tckinfo_path: str,
    artifact_validation_path: str,
    cell_provenance_path: str,
    seed_mask_path: str,
    exclusion_mask_path: str,
    identity: Mapping[str, str],
    source_commit: str,
    traversal_source_commit: str,
    expected_mrtrix_commit: str,
    container_path: str,
    container_validation_path: str,
    runtime: str,
    track_index: int,
    trigger_job_id: str,
    scratch_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    """Run and atomically publish one immutable track-level audit."""

    required_identity = {"subject", "hemisphere", "registration_backend"}
    if set(identity) != required_identity:
        raise AnalysisError(f"identity must contain exactly {sorted(required_identity)}")
    if identity["hemisphere"] not in {"left", "right"}:
        raise AnalysisError("invalid hemisphere")
    if identity["registration_backend"] not in {"ants", "fsl", "fs"}:
        raise AnalysisError("invalid registration backend")
    _require_sha(source_commit, "source commit")
    _require_sha(traversal_source_commit, "traversal source commit")
    _require_sha(expected_mrtrix_commit, "MRtrix commit")
    if track_index < 0:
        raise AnalysisError("track index must be non-negative")
    if re.fullmatch(r"[A-Za-z0-9._-]+", trigger_job_id) is None:
        raise AnalysisError("trigger job id contains unsafe characters")
    if not runtime or "/" in runtime:
        raise AnalysisError("container runtime must be a command name")

    scratch = Path(scratch_dir)
    destination = Path(output_dir)
    if scratch.exists():
        raise AnalysisError(f"diagnostic scratch directory already exists: {scratch}")
    if destination.exists():
        raise AnalysisError(f"diagnostic output already exists: {destination}")
    scratch.mkdir(parents=True)

    cell_files = {
        "tck": tck_path,
        "seeds": seeds_path,
        "tckinfo": tckinfo_path,
        "artifact_validation": artifact_validation_path,
    }
    cell_receipt = _verify_cell_provenance(
        cell_provenance_path,
        identity=identity,
        traversal_source_commit=traversal_source_commit,
        files=cell_files,
        producer_inputs={
            "fod": fod_path,
            "seed": seed_mask_path,
            "exclude": exclusion_mask_path,
        },
    )
    semantic = _read_json(artifact_validation_path, "cell artifact validation")
    if (
        semantic.get("schema_version") != ARTIFACT_VALIDATION_SCHEMA
        or semantic.get("status") not in {"passed", "passed_with_warnings"}
    ):
        raise AnalysisError("cell artifact validation did not pass")

    validation = _parse_container_validation(
        container_validation_path,
        container_path=container_path,
        expected_mrtrix_commit=expected_mrtrix_commit,
    )
    container = _file_record(container_path, "mrtrix_container")
    producer_container = cell_receipt["container"]
    if (
        container["size_bytes"] != producer_container["size_bytes"]
        or container["sha256"] != producer_container["sha256"]
    ):
        raise AnalysisError("native diagnostic container differs from producer bytes")

    streamline, track_count, tck_header = _extract_track(tck_path, track_index)
    recorded_count = parse_tckinfo_count(tckinfo_path)
    if recorded_count != track_count:
        raise AnalysisError(
            f"TCK header count {track_count} differs from tckinfo {recorded_count}"
        )
    seed = _seed_for_track(seeds_path, track_count, track_index)
    if seed.seed_index >= len(streamline):
        raise AnalysisError(f"track {track_index} seed index is out of bounds")
    seed_xyz = np.asarray(seed.xyz, dtype=np.float64)
    seed_vertex_error = float(
        np.linalg.norm(streamline[seed.seed_index] - seed_xyz)
    )
    if seed_vertex_error > DEFAULT_SEED_VERTEX_TOLERANCE_MM:
        raise AnalysisError(
            f"track {track_index} seed vertex differs by "
            f"{seed_vertex_error:.9g} mm"
        )

    exclusion = load_mask(exclusion_mask_path, "exclusion")
    stored = _stored_membership_summary(exclusion, streamline)
    densified_contact = _first_densified_contact(exclusion, streamline)

    extracted_tck = scratch / f"track-{track_index}.tck"
    nib.streamlines.save(
        nib.streamlines.Tractogram(
            [np.asarray(streamline, dtype=np.float32)],
            affine_to_rasmm=np.eye(4),
        ),
        str(extracted_tck),
    )
    _write_stored_vertices(
        scratch / "stored-vertices.tsv",
        exclusion,
        streamline,
        stored,
    )
    shutil.copy2(container_validation_path, scratch / "container-validation.tsv")
    native = _native_probe(
        runtime=runtime,
        container_path=container_path,
        extracted_tck=extracted_tck,
        exclusion_mask_path=exclusion_mask_path,
        output_dir=scratch,
    )

    consumer_stored = bool(
        stored["consumer_float64_nearest"]["intersection"]
    )
    emulated_stored = bool(
        stored["mrtrix_float32_nearest_emulation_non_authoritative"][
            "intersection"
        ]
    )
    classification = _classify(
        native_avoids=bool(native["avoids_exclusion"]),
        consumer_stored_intersection=consumer_stored,
        emulated_stored_intersection=emulated_stored,
        densified_intersection=densified_contact is not None,
    )

    producer_inputs = cell_receipt["inputs"]
    producer_outputs = cell_receipt["outputs"]
    input_ledger = [
        _verified_record(fod_path, "fod", producer_inputs["fod"]),
        _verified_record(seed_mask_path, "seed_mask", producer_inputs["seed"]),
        _verified_record(
            exclusion_mask_path, "exclusion_mask", producer_inputs["exclude"]
        ),
        *(
            _verified_record(cell_files[role], role, producer_outputs[role])
            for role in cell_files
        ),
        _file_record(cell_provenance_path, "cell_provenance"),
        container,
        _file_record(container_validation_path, "container_validation"),
    ]
    public_stored = {
        key: value
        for key, value in stored.items()
        if key
        not in {
            "consumer_membership",
            "emulated_membership",
            "emulated_voxel",
            "emulated_index",
        }
    }
    result: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "diagnostic_status": "completed",
        "scope": {
            "diagnostic_only": True,
            "scientific_map_outputs_created_or_modified": False,
            "full_cell_policy_changed": False,
        },
        "identity": dict(identity),
        "cell": (
            f"{identity['subject']}_{identity['hemisphere']}_"
            f"{identity['registration_backend']}"
        ),
        "source": {"branch": "main", "commit": source_commit},
        "producer_source": dict(cell_receipt["source"]),
        "mrtrix": {
            "expected_commit": expected_mrtrix_commit,
            "container_validation": validation,
            "native_result_is_authoritative": True,
            "float32_calculation_is_non_authoritative": True,
        },
        "trigger": {
            "failed_postanalysis_job_id": trigger_job_id,
            "reported_zero_based_track_index": track_index,
        },
        "input_file_ledger": input_ledger,
        "track": {
            "zero_based_index": track_index,
            "tck_track_count": track_count,
            "stored_vertex_count": len(streamline),
            "stored_length_mm": float(
                np.sum(np.linalg.norm(np.diff(streamline, axis=0), axis=1))
            ),
            "header": tck_header,
            "accepted_seed": {
                "track_index": seed.track_index,
                "seed_index": seed.seed_index,
                "xyz_mm": list(seed.xyz),
                "source_row": seed.source_row,
                "seed_vertex_error_mm": seed_vertex_error,
            },
        },
        "stored_vertex_checks": public_stored,
        "current_densified_chord_check": {
            "max_voxel_step": MAX_VOXEL_STEP,
            "intersection": densified_contact is not None,
            "first_contact": densified_contact,
        },
        "native_mrtrix_check": native,
        "interpretation": {
            "classification": classification,
            "densified_chord_only_mechanism_confirmed": classification
            == "native_compliant_densified_chord_only_contact",
            "policy_or_threshold_change_authorized": False,
        },
    }
    _write_json(scratch / "audit.json", result)
    complete = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "complete": True,
        "diagnostic_status": "completed",
        "classification": classification,
        "file_ledger": _bundle_ledger(scratch),
    }
    _write_json(scratch / "complete.json", complete)
    _publish(scratch, destination)
    return result
