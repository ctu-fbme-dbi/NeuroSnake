#!/usr/bin/env python3
"""Execute and analyze multi-condition phantom repeatability and thread determinism.

Supports two complementary modes:
  1. ``--execute``: Given a completed baseline ``fast`` (or ``full``) run directory—or
     executing a fresh baseline run via ``demo/run_demo.sh --execute`` when
     ``--baseline-run-dir`` is omitted—stages shared pre-tractography artifacts
     (``eddy/``, ``masks/``, ``masks_dwi/``, ``bedpostx_cpu/``, ``fod/``, ``5tt/``, etc.,
     strictly excluding sealed tractography and parcellation trees and verifying via
     ``rebase_seeded_output_paths.py``) into isolated replicate workspaces and runs:
       - Condition A (``single_thread_fixed_seed``): ``threads=1``, fixed RNG seeds
         (``master_seed=20260804``, ``random_seed=42``), default ``N=5`` replicates.
       - Condition B (``multithread_fixed_seed``): ``threads=4`` (plus optional
         ``mrtrix_p3`` at ``--p3-threads 18``), fixed RNG seeds, default ``N=10`` replicates.
       - Condition C (``multithread_varied_seed``): ``threads=4``, ``N=10`` distinct
         deterministic Monte Carlo seeds (``master_seed + k``, ``random_seed + k``).
  2. ``--analyze-only`` / ``--compare-platform``: Evaluates an existing repeatability
     workspace and optionally compares Condition D (``cross_platform_fixed_seed``,
     ``--platform-a-run-dir`` vs ``--platform-b-run-dir``).

Provenance & honesty invariants:
  - Separates whole-file SHA-256 byte identity (on ``.tck`` tractograms, raw hit NIfTIs,
    and WTA label NIfTIs) from ``.tck`` binary streamline payload SHA-256 (stripping the
    variable ASCII ``timestamp:`` header) and voxel/vertex numerical equality.
  - Reuses shared agreement metrics from ``demo/compute_demo_agreement.py`` alongside
    continuous Pearson ``r`` and per-zone (``S1``, ``S2``, ``S3``, ``pocket``) maximum
    WTA voxel count swing across replicates.
  - Records Condition D explicitly as ``"status": "NOT_PROVIDED"`` whenever
    ``--platform-b-run-dir`` is absent (never ``"PASS"`` or fabricated metrics), and
    records ``evidence_grade`` as ``"synthetic_fixture"`` vs
    ``"measured_container_execution"``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Iterator, Mapping, Sequence

import nibabel as nib
import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
WORKFLOW_SCRIPTS = REPO_ROOT / "workflow" / "scripts"
for _p in (WORKFLOW_LIB, WORKFLOW_SCRIPTS, DEMO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import compute_demo_agreement as agreement  # noqa: E402
import container_set as image_sets  # noqa: E402
import rebase_seeded_output_paths as rebase_mod  # noqa: E402
import run_fsl_first_entry as rfe  # noqa: E402
from neurosnake.artifact_validation import validate_mrtrix_group  # noqa: E402
from neurosnake.file_access import normalize_shared_output_tree  # noqa: E402
from neurosnake.p3_maps import (  # noqa: E402
    P3_TCKGEN_PARAMETERS,
    TRAVERSAL_POLICY,
    TRAVERSAL_TCKGEN_MECHANICS,
    build_traversal_tckgen_argv,
    traversal_rng_record_for_replicate,
    traversal_tckgen_parameters,
)
from neurosnake.spatial import GridSpec  # noqa: E402
from neurosnake.traversal_exclusion_gate import run_native_exclusion_gate  # noqa: E402
from neurosnake.traversal_postanalysis import (  # noqa: E402
    DYNAMIC_TARGET_CONTRACT,
    analyze_traversal,
    verify_traversal_bundle,
    write_traversal_outputs,
)
from neurosnake.traversal_route import (  # noqa: E402
    IMMUTABILITY_NAME,
    assert_tractogram_unchanged,
    checkout_policy_error,
    immutability_record,
    project_source,
    resolve_mrtrix_commit,
)

SCHEMA_VERSION = "neurosnake.demo-repeatability.v1"
SCIENTIFIC_RUN_ID = "neurosnake-demo-repeatability-v1"
TRAVERSAL_CAMPAIGN = "neurosnake-demo-repeatability-v1"
DEFAULT_SUBJECT = "demo"
DEFAULT_MASTER_SEED = 20260804
DEFAULT_RANDOM_SEED = 42
DEFAULT_STARTS_PER_VOXEL = 1000
DEFAULT_P3_THREADS = int(P3_TCKGEN_PARAMETERS["threads"])

CONDITION_ORDER = (
    "single_thread_fixed_seed",
    "multithread_fixed_seed",
    "multithread_varied_seed",
    "cross_platform_fixed_seed",
)

CONDITION_CODES = {
    "single_thread_fixed_seed": "A",
    "multithread_fixed_seed": "B",
    "multithread_varied_seed": "C",
    "cross_platform_fixed_seed": "D",
}

SEALED_TRACTOGRAPHY_ENTRIES = frozenset(
    {
        "fsl_tract",
        "fsl_first_entry",
        "fsl_find_the_biggest",
        "mrtrix_tract_st",
        "mrtrix_tract_ct",
        "mrtrix_traversal_st",
        "target_parcellation",
        ".snakemake",
        ".neurosnake",
    }
)

EXCLUDED_QC_SUBENTRIES = frozenset({"stages", "subject-report", "qc.accepted.json"})
CORE_ROUTES = ("fsl_visit_count", "fsl_first_entry", "mrtrix_traversal", "mrtrix_first_entry")
OPTIONAL_ROUTES = frozenset({"mrtrix_p3"})


class RepeatabilityError(RuntimeError):
    """Raised when staging, execution, or repeatability analysis violates an invariant."""


@dataclass(frozen=True)
class ReplicateRunSpec:
    condition_name: str
    condition_code: str
    replicate_index: int
    replicate_id: str
    run_dir: Path
    output_root: Path
    subject_root: Path
    subject: str
    profile: str
    backends: tuple[str, ...]
    include_p3: bool
    threads: int
    p3_threads: int
    starts_per_voxel: int
    master_seed: int
    random_seed: int
    stochastic_mode: str
    stochastic_replicate_tag: str
    mrtrix_stage_seeds: dict[str, int]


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


def pearson_r(x: np.ndarray, y: np.ndarray) -> float | None:
    """Linear Pearson correlation coefficient matching scipy.stats.pearsonr."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    if xv.shape != yv.shape:
        raise ValueError(f"Vectors must share shape, got {xv.shape} vs {yv.shape}")
    if xv.size < 2:
        return None
    dx = xv - xv.mean()
    dy = yv - yv.mean()
    nx = float(np.dot(dx, dx))
    ny = float(np.dot(dy, dy))
    if nx <= 1e-15 and ny <= 1e-15:
        return 1.0 if np.allclose(xv, yv) else None
    if nx <= 1e-15 or ny <= 1e-15:
        return None
    val = float(np.dot(dx, dy) / math.sqrt(nx * ny))
    return max(-1.0, min(1.0, val))


# ---------------------------------------------------------------------------
# Pre-tractography staging & isolation
# ---------------------------------------------------------------------------


def stage_pre_tractography_subject(
    baseline_subject_dir: str | Path,
    destination_subject_dir: str | Path,
) -> dict[str, object]:
    """Copy shared pre-tractography artifacts into an empty isolated replicate subject tree.

    Never copies sealed tractography or parcellation directories, and validates
    via ``rebase_subject_manifests`` so any leaked sealed evidence fails closed.
    """
    src = Path(baseline_subject_dir).resolve()
    dst = Path(destination_subject_dir).resolve()
    if not src.is_dir():
        raise RepeatabilityError(f"Baseline subject directory does not exist: {src}")
    if src == dst or src in dst.parents or dst in src.parents:
        raise RepeatabilityError(f"Baseline and destination subject directories must be disjoint: {src} vs {dst}")
    if dst.exists() and any(dst.iterdir()):
        raise RepeatabilityError(f"Destination subject directory must be empty before staging: {dst}")

    dst.mkdir(parents=True, exist_ok=True)
    seeded_entries: list[str] = []
    skipped_entries: list[str] = []

    for entry in sorted(src.iterdir(), key=lambda p: p.name):
        if entry.name in SEALED_TRACTOGRAPHY_ENTRIES:
            skipped_entries.append(entry.name)
            continue
        if entry.is_symlink():
            raise RepeatabilityError(f"Baseline pre-tractography tree contains a symlink: {entry}")
        if entry.name == "qc":
            if not entry.is_dir():
                raise RepeatabilityError(f"Expected baseline qc entry to be a directory: {entry}")
            qc_seeded = False
            for qc_child in sorted(entry.iterdir(), key=lambda p: p.name):
                if qc_child.name in EXCLUDED_QC_SUBENTRIES:
                    skipped_entries.append(f"qc/{qc_child.name}")
                    continue
                if qc_child.is_symlink():
                    raise RepeatabilityError(f"Baseline pre-tractography qc tree contains a symlink: {qc_child}")
                qc_dst = dst / "qc" / qc_child.name
                qc_dst.parent.mkdir(parents=True, exist_ok=True)
                if qc_child.is_dir():
                    shutil.copytree(qc_child, qc_dst, symlinks=False, copy_function=shutil.copy2)
                elif qc_child.is_file():
                    shutil.copy2(qc_child, qc_dst)
                qc_seeded = True
            if qc_seeded:
                seeded_entries.append("qc")
            continue
        target = dst / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target, symlinks=False, copy_function=shutil.copy2)
        elif entry.is_file():
            shutil.copy2(entry, target)
        seeded_entries.append(entry.name)

    if not seeded_entries:
        raise RepeatabilityError(f"Baseline subject tree {src} held no pre-tractography artifacts to stage")

    try:
        changed_files, replacements, replaced_roots = rebase_mod.rebase_subject_manifests(dst)
    except rebase_mod.SealedWeightedEvidenceError as exc:
        raise RepeatabilityError(f"Sealed tractography evidence leaked into staged tree {dst}: {exc}") from exc

    return {
        "baseline_subject_dir": str(src),
        "destination_subject_dir": str(dst),
        "seeded_entries": seeded_entries,
        "skipped_tractography_entries": skipped_entries,
        "rebased_files": changed_files,
        "rebased_replacements": replacements,
        "rebased_old_roots": sorted(replaced_roots),
    }


# ---------------------------------------------------------------------------
# Controlled container execution (--execute)
# ---------------------------------------------------------------------------


def _derive_mrtrix_stage_seeds(
    *,
    subject: str,
    backends: Sequence[str],
    threads: int,
    master_seed: int,
    stochastic_mode: str,
    replicate_tag: str,
) -> dict[str, int]:
    control = {
        "mode": stochastic_mode,
        "master_seed": int(master_seed),
        "replicate_id": replicate_tag,
        "scientific_run_id": SCIENTIFIC_RUN_ID,
    }
    seeds: dict[str, int] = {}
    for backend in backends:
        for hemi in agreement.HEMISPHERES:
            rec = traversal_rng_record_for_replicate(
                subject=subject,
                hemisphere=hemi,
                registration_backend=backend,
                replicate_id=replicate_tag,
                threads=int(threads),
                control=control,
            )
            seeds[f"{hemi}_{backend}"] = int(rec["stage_seed"])
    return seeds


def _render_replicate_configs(
    *,
    spec: ReplicateRunSpec,
    demo_dir: Path,
    container_dir: Path,
    container_set: str,
    container_runtime: str,
    synthmorph_sif: Path | None,
    fs_license_path: Path | None,
) -> tuple[Path, list[Path]]:
    render_script = DEMO_DIR / "render_config.py"
    base_cfg = spec.run_dir / "config.resolved.yaml"
    images = image_sets.placeholders(
        image_sets.role_images(container_dir, container_set, spec.profile)
    )
    image_values = [f"{name}={value}" for name, value in images.items()]
    subprocess.run(
        [
            sys.executable,
            str(render_script),
            str(DEMO_DIR / "config_demo.yaml"),
            str(base_cfg),
            f"DEMO_DIR={demo_dir}",
            f"DEMO_OUTPUT={spec.output_root}",
            f"CONTAINER_RUNTIME={container_runtime}",
            f"NEUROSNAKE_ROOT={REPO_ROOT}",
            *image_values,
        ],
        check=True,
    )
    overlays: list[Path] = []
    if spec.profile == "full":
        full_cfg = spec.run_dir / "config_full.resolved.yaml"
        subprocess.run(
            [
                sys.executable,
                str(render_script),
                str(DEMO_DIR / "config_demo_full.yaml"),
                str(full_cfg),
                f"DEMO_DIR={demo_dir}",
                f"DEMO_OUTPUT={spec.output_root}",
                f"CONTAINER_RUNTIME={container_runtime}",
                f"NEUROSNAKE_ROOT={REPO_ROOT}",
                f"SYNTHMORPH_SIF={synthmorph_sif or (container_dir / 'freesurfer_fsl_ants.sif')}",
                f"FS_LICENSE_PATH={fs_license_path or ''}",
                *image_values,
            ],
            check=True,
        )
        overlays.append(full_cfg)

    p3_active = bool(spec.include_p3 and spec.threads > 1)
    rep_overlay = spec.run_dir / "config_repeatability_overlay.yaml"
    overlay_doc: dict[str, object] = {
        "random_seed": int(spec.random_seed),
        "threads": int(spec.threads),
        "stochastic_control": {
            "mode": spec.stochastic_mode,
            "master_seed": int(spec.master_seed),
            "replicate_id": spec.stochastic_replicate_tag,
            "scientific_run_id": SCIENTIFIC_RUN_ID,
        },
        # Run mrtrix_traversal directly via _execute_mrtrix_traversal_cell_and_postanalysis
        # so Condition A/B/C master_seed and thread overrides govern MRTRIX_RNG_SEED directly.
        "WTA_tractography": {
            "mrtrix_traversal": {
                "enabled": False,
                "mask_algs": list(spec.backends),
                "starts_per_voxel": int(spec.starts_per_voxel),
                "threads": int(spec.threads),
                "campaign": TRAVERSAL_CAMPAIGN,
            },
            "engines": {
                "fsl": {
                    "enabled": True,
                    "mask_algs": list(spec.backends),
                    "target_types": ["single"],
                    "modes": ["competitive"],
                },
                "mrtrix": (
                    {
                        "enabled": True,
                        "mask_algs": list(spec.backends),
                        "target_types": ["composite"],
                        "modes": ["competitive"],
                    }
                    if p3_active
                    else False
                ),
            },
        },
        "resources": {
            "rules": {
                "probtrackx2_cpu": {
                    "threads": int(spec.threads),
                    "mem_mb": 6000,
                    "runtime": 120,
                }
            }
        },
    }
    if p3_active:
        overlay_doc["mrtrix_nifti_export"] = True
        overlay_doc["tckgen"] = {
            "profile": "p3_native_union_stop",
            "spv": 5000,
            "threads": int(spec.p3_threads),
            "algorithm": "iFOD2",
            "step": 0.5,
            "angle": 45,
            "minlength": 10,
            "maxlength": 200,
            "cutoff": 0.05,
        }
    rep_overlay.write_text(yaml.safe_dump(overlay_doc, sort_keys=True), encoding="utf-8")
    overlays.append(rep_overlay)
    return base_cfg, overlays


def _build_bind_entries(raw_paths: Sequence[str | Path]) -> list[str]:
    """Build Apptainer/Singularity bind specs covering resolved and lexical symlink paths."""
    entries: list[str] = []
    for raw in raw_paths:
        raw_str = str(raw)
        if ":" in raw_str:
            if raw_str not in entries:
                entries.append(raw_str)
            continue
        lexical = Path(os.path.abspath(raw_str))
        resolved = lexical.resolve(strict=False)
        res_str = str(resolved)
        if res_str not in entries:
            entries.append(res_str)
        lex_str = str(lexical)
        if lex_str != res_str:
            mapped = f"{res_str}:{lex_str}"
            if mapped not in entries:
                entries.append(mapped)
    return entries


@contextmanager
def _scoped_environ(overrides: Mapping[str, str]) -> Iterator[None]:
    """Temporarily set environment variables around in-process helpers and restore in finally."""
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            os.environ[key] = value
        yield
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def _execute_mrtrix_traversal_cell_and_postanalysis(
    *,
    spec: ReplicateRunSpec,
    hemisphere: str,
    backend: str,
    mrtrix_container: Path,
    container_runtime: str,
    bind_entries: Sequence[str | Path] = (),
    bind_paths: Sequence[str | Path] = (),
) -> None:
    """Execute one MRtrix traversal cell + dynamic two-arm postanalysis with controlled RNG."""
    subject_dir = spec.subject_root
    cell = f"{spec.subject}_{hemisphere}_{backend}"
    root_h = subject_dir / "mrtrix_traversal_st" / f"{hemisphere}_{backend}"
    results_dir = root_h / "cell"
    out_dir = results_dir / cell
    scratch_dir = root_h / "scratch"
    evidence_dir = root_h / "postanalysis_evidence"
    bundle_dir = root_h / "postanalysis"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    fod_path = (subject_dir / "fod" / "wm_fod_norm.mif").resolve(strict=True)
    seed_path = (
        subject_dir
        / "masks_dwi"
        / "seed_masks"
        / f"seed_{hemisphere}_from_mni_in_DWI_{backend}_corrected.nii.gz"
    ).resolve(strict=True)
    excl_path = (
        subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz"
    ).resolve(strict=True)
    targets = {
        tid: str(
            (
                subject_dir
                / "masks_dwi"
                / f"target_{hemisphere}"
                / tid
                / f"{tid}_from_mni_in_DWI_{backend}_thr.nii.gz"
            ).resolve(strict=True)
        )
        for tid in ("target_a", "target_b", "target_c")
    }

    scratch_tck = scratch_dir / f"{cell}.tck"
    scratch_seeds = scratch_dir / f"{cell}_seeds.csv"
    scratch_stats = scratch_dir / f"{cell}_stats.txt"
    scratch_val = scratch_dir / f"{cell}_artifact_validation.json"

    parameters = traversal_tckgen_parameters(
        starts_per_voxel=spec.starts_per_voxel,
        threads=spec.threads,
    )
    argv = list(
        build_traversal_tckgen_argv(
            fod=str(fod_path),
            output_tck=str(scratch_tck),
            output_seeds=str(scratch_seeds),
            seed_mask=str(seed_path),
            exclude_mask=str(excl_path),
            threads=spec.threads,
            parameters=parameters,
        )
    ) + ["-force"]

    control = {
        "mode": spec.stochastic_mode,
        "master_seed": int(spec.master_seed),
        "replicate_id": spec.stochastic_replicate_tag,
        "scientific_run_id": SCIENTIFIC_RUN_ID,
    }
    rng_record = traversal_rng_record_for_replicate(
        subject=spec.subject,
        hemisphere=hemisphere,
        registration_backend=backend,
        replicate_id=spec.stochastic_replicate_tag,
        threads=spec.threads,
        control=control,
    )
    stage_seed_str = str(rng_record["stage_seed"])
    active_binds = _build_bind_entries(list(bind_entries) if bind_entries else list(bind_paths))
    bind_csv = ",".join(active_binds)
    bind_flags: list[str] = []
    for bp in active_binds:
        bind_flags.extend(["-B", bp])

    env = os.environ.copy()
    env["MRTRIX_RNG_SEED"] = stage_seed_str
    env["APPTAINERENV_MRTRIX_RNG_SEED"] = stage_seed_str
    env["SINGULARITYENV_MRTRIX_RNG_SEED"] = stage_seed_str
    env["OMP_NUM_THREADS"] = str(spec.threads)
    env["APPTAINERENV_OMP_NUM_THREADS"] = str(spec.threads)
    env["SINGULARITYENV_OMP_NUM_THREADS"] = str(spec.threads)
    if bind_csv:
        env["APPTAINER_BIND"] = bind_csv
        env["SINGULARITY_BIND"] = bind_csv

    src_state = project_source(REPO_ROOT)
    problem = checkout_policy_error(src_state)
    if problem is not None:
        raise RepeatabilityError(problem)
    source_commit = str(src_state.get("commit", ""))
    source_record = (
        {"branch": str(src_state["branch"]), "commit": source_commit}
        if source_commit
        else {
            "branch": "",
            "commit": "",
            "release_version": str(src_state.get("release_version", "1.0.0")),
        }
    )

    started_utc = datetime.now(UTC).isoformat()
    t0 = time.monotonic()
    completed = subprocess.run(
        [container_runtime, "exec", "--cleanenv", *bind_flags, str(mrtrix_container), *argv],
        cwd=scratch_dir,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    elapsed = time.monotonic() - t0
    finished_utc = datetime.now(UTC).isoformat()
    if completed.returncode != 0:
        raise RepeatabilityError(
            f"tckgen failed for {cell} (rc={completed.returncode}):\n{completed.stderr[-800:]}"
        )

    tckinfo = subprocess.run(
        [
            container_runtime,
            "exec",
            "--cleanenv",
            *bind_flags,
            str(mrtrix_container),
            "tckinfo",
            str(scratch_tck),
            "-count",
        ],
        cwd=scratch_dir,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if tckinfo.returncode != 0:
        raise RepeatabilityError(f"tckinfo failed for {cell}: {tckinfo.stderr[-500:]}")
    scratch_stats.write_text(tckinfo.stdout, encoding="utf-8")

    semantic = validate_mrtrix_group(
        tck_paths=[scratch_tck],
        tckinfo_paths=[scratch_stats],
        seed_paths=[scratch_seeds],
        receipt_path=scratch_val,
        identity={
            "campaign": TRAVERSAL_CAMPAIGN,
            "cell": cell,
            "subject": spec.subject,
            "hemisphere": hemisphere,
            "registration_backend": backend,
            "tractography_type": "traversal",
        },
        allow_individual_zero=False,
    )

    def _frec(p: Path, pub: Path | None = None) -> dict[str, object]:
        return {
            "path": str((pub or p).resolve(strict=False)),
            "size_bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    pub_tck = out_dir / f"{cell}.tck"
    pub_seeds = out_dir / f"{cell}_seeds.csv"
    pub_stats = out_dir / f"{cell}_stats.txt"
    pub_val = out_dir / "artifact_validation.json"
    for s_file, d_file in (
        (scratch_tck, pub_tck),
        (scratch_seeds, pub_seeds),
        (scratch_stats, pub_stats),
        (scratch_val, pub_val),
    ):
        shutil.move(str(s_file), str(d_file))
    shutil.rmtree(scratch_dir, ignore_errors=True)

    cell_prov = {
        "schema_version": "neurosnake.traversal-cell.v2",
        "campaign": TRAVERSAL_CAMPAIGN,
        "policy": TRAVERSAL_POLICY,
        "cell": cell,
        "subject": spec.subject,
        "hemisphere": hemisphere,
        "registration_backend": backend,
        "host": os.uname().nodename,
        "threads": spec.threads,
        "source": source_record,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "seconds": round(elapsed, 1),
        "returncode": 0,
        "tckinfo_returncode": 0,
        "tckinfo_stderr_tail": tckinfo.stderr.strip().splitlines()[-12:],
        "argv": argv,
        "tckgen_mechanics": TRAVERSAL_TCKGEN_MECHANICS,
        "tckgen_parameters": parameters,
        "rng": rng_record,
        "inputs": {
            "fod": _frec(fod_path),
            "seed": _frec(seed_path),
            "exclude": _frec(excl_path),
        },
        "container": _frec(mrtrix_container),
        "outputs": {
            "tck": _frec(pub_tck),
            "seeds": _frec(pub_seeds),
            "tckinfo": _frec(pub_stats),
            "artifact_validation": _frec(pub_val),
        },
        "semantic_validation": {
            "schema_version": semantic["schema_version"],
            "status": semantic["status"],
            "metrics": semantic["metrics"],
        },
        "stderr_tail": completed.stderr.strip().splitlines()[-12:],
        "complete": True,
    }
    prov_path = out_dir / "cell_provenance.json"
    _atomic_write_json(prov_path, cell_prov)
    normalize_shared_output_tree(out_dir)

    # Validate container & run native gate + dynamic two-arm postanalysis
    validation_tsv = evidence_dir / "container-validation.tsv"
    subprocess.run(
        [
            sys.executable,
            str(WORKFLOW_SCRIPTS / "validate_fsl_container.py"),
            "--runtime",
            container_runtime,
            "--output",
            str(validation_tsv),
            str(mrtrix_container),
        ],
        env=env,
        check=True,
    )
    commit_info = resolve_mrtrix_commit(None, validation_tsv)
    _atomic_write_json(evidence_dir / "mrtrix_commit.json", commit_info)

    sha_before = _sha256_file(pub_tck)
    scoped_binds = {"APPTAINER_BIND": bind_csv, "SINGULARITY_BIND": bind_csv} if bind_csv else {}
    with _scoped_environ(scoped_binds):
        native_gate = run_native_exclusion_gate(
            runtime=container_runtime,
            container_path=mrtrix_container,
            container_validation_path=validation_tsv,
            expected_mrtrix_commit=commit_info["commit"],
            tck_path=pub_tck,
            exclusion_mask_path=excl_path,
            output_dir=evidence_dir / "native_gate",
            threads=spec.threads,
        )
    result = analyze_traversal(
        fod_path=str(fod_path),
        tck_path=str(pub_tck),
        seeds_path=str(pub_seeds),
        tckinfo_path=str(pub_stats),
        artifact_validation_path=str(pub_val),
        cell_provenance_path=str(prov_path),
        seed_mask_path=str(seed_path),
        exclusion_mask_path=str(excl_path),
        target_paths=targets,
        identity={
            "subject": spec.subject,
            "hemisphere": hemisphere,
            "registration_backend": backend,
        },
        source_commit=source_commit,
        traversal_source_commit=source_commit,
        expected_mrtrix_commit=commit_info["commit"],
        native_exclusion_gate=native_gate,
        traversal_release_version=str(src_state.get("release_version", "1.0.0")),
        analysis_campaign=TRAVERSAL_CAMPAIGN,
        expected_cell_campaign=TRAVERSAL_CAMPAIGN,
        expected_rng_record=rng_record,
        target_contract=DYNAMIC_TARGET_CONTRACT,
        starts_per_voxel=spec.starts_per_voxel,
    )
    write_traversal_outputs(result, bundle_dir)
    verify_traversal_bundle(bundle_dir)
    sha_after = _sha256_file(pub_tck)
    imm_rec = immutability_record(
        cell_prov["outputs"]["tck"]["sha256"],
        sha_before,
        sha_after,
        tck_path=str(pub_tck),
    )
    assert_tractogram_unchanged(imm_rec)
    _atomic_write_json(evidence_dir / IMMUTABILITY_NAME, imm_rec)


def _make_container_replicate_executor(
    *,
    demo_dir: Path,
    container_dir: Path,
    container_runtime: str,
    synthmorph_sif: Path | None,
    fs_license_path: Path | None,
    container_set: str = "core",
    extra_bind_roots: Sequence[str | Path] = (),
) -> Callable[[ReplicateRunSpec], None]:
    role_images = image_sets.role_images(container_dir, container_set, "fast")
    fsl_sif = role_images["fsl"].resolve(strict=True)
    mrtrix_sif = role_images["mrtrix_with_fsl"].resolve(strict=True)
    shared_profile = REPO_ROOT / "profiles" / "singularity" / "cpu" / "config.yaml"

    def _execute(spec: ReplicateRunSpec) -> None:
        base_cfg, overlays = _render_replicate_configs(
            spec=spec,
            demo_dir=demo_dir,
            container_dir=container_dir,
            container_set=container_set,
            container_runtime=container_runtime,
            synthmorph_sif=synthmorph_sif,
            fs_license_path=fs_license_path,
        )
        raw_binds: list[str | Path] = [
            Path(__file__).parent.parent,
            REPO_ROOT,
            Path.cwd(),
            demo_dir,
            spec.output_root,
            spec.run_dir,
            *extra_bind_roots,
        ]
        if fs_license_path is not None:
            raw_binds.append(fs_license_path.parent)
        bind_entries = _build_bind_entries(raw_binds)

        run_profile_dir = spec.run_dir / "profile"
        run_profile_dir.mkdir(parents=True, exist_ok=True)
        prof_doc = yaml.safe_load(shared_profile.read_text(encoding="utf-8")) or {}
        prof_doc["apptainer-args"] = " ".join(["--cleanenv", *(f"-B {bp}" for bp in bind_entries)])
        prof_doc["set-threads"] = {"probtrackx2_cpu": int(spec.threads)}
        (run_profile_dir / "config.yaml").write_text(
            yaml.safe_dump(prof_doc, sort_keys=True),
            encoding="utf-8",
        )

        p3_active = bool(spec.include_p3 and spec.threads > 1)
        cores = max(int(spec.threads), int(spec.p3_threads) if p3_active else 1)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(WORKFLOW_LIB)
        bind_csv = ",".join(bind_entries)
        env["APPTAINER_BIND"] = bind_csv
        env["SINGULARITY_BIND"] = bind_csv
        env["OMP_NUM_THREADS"] = str(spec.threads)
        env["APPTAINERENV_OMP_NUM_THREADS"] = str(spec.threads)
        env["SINGULARITYENV_OMP_NUM_THREADS"] = str(spec.threads)
        if fs_license_path is not None:
            env["APPTAINERENV_FS_LICENSE"] = str(fs_license_path)
            env["SINGULARITYENV_FS_LICENSE"] = str(fs_license_path)

        overlay_flags: list[str] = []
        for ov in overlays:
            overlay_flags.extend(["--overlay", str(ov)])

        smk = subprocess.run(
            [
                sys.executable,
                "-m",
                "neurosnake",
                "run",
                "--config",
                str(base_cfg),
                *overlay_flags,
                "--project-root",
                str(REPO_ROOT),
                "--profile",
                str(run_profile_dir),
                "--cores",
                str(cores),
                "--touch-then-run",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        (spec.run_dir / "run.out").write_text(smk.stdout + smk.stderr, encoding="utf-8")
        if smk.returncode != 0:
            raise RepeatabilityError(
                f"Snakemake replicate {spec.condition_name}/{spec.replicate_id} failed "
                f"(exit {smk.returncode}):\n{(smk.stdout + smk.stderr)[-1000:]}"
            )

        bind_cli: list[str] = []
        for bp in bind_entries:
            bind_cli.extend(["--bind", bp])
        fsl_fe = subprocess.run(
            [
                sys.executable,
                str(DEMO_DIR / "run_fsl_first_entry.py"),
                "--subject-root",
                str(spec.subject_root),
                "--container",
                str(fsl_sif),
                "--runtime",
                container_runtime,
                *bind_cli,
                "--summary-json",
                str(spec.run_dir / "fsl_first_entry_summary.json"),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if fsl_fe.returncode != 0:
            raise RepeatabilityError(
                f"run_fsl_first_entry.py failed for {spec.condition_name}/{spec.replicate_id}: "
                f"{fsl_fe.stderr[-800:]}"
            )

        for backend in spec.backends:
            for hemi in agreement.HEMISPHERES:
                _execute_mrtrix_traversal_cell_and_postanalysis(
                    spec=spec,
                    hemisphere=hemi,
                    backend=backend,
                    mrtrix_container=mrtrix_sif,
                    container_runtime=container_runtime,
                    bind_entries=bind_entries,
                )

    return _execute


# ---------------------------------------------------------------------------
# Byte-hash, .tck vertex/payload, pairwise agreement & zone-swing analysis
# ---------------------------------------------------------------------------


def _inspect_tck_file(path: Path) -> dict[str, object]:
    """Extract whole-file SHA-256, binary payload SHA-256 after header, and float32 streamlines."""
    raw_bytes = path.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    end_idx = raw_bytes.find(b"END\n")
    data_offset: int | None = None
    if end_idx >= 0:
        header_text = raw_bytes[: end_idx + 4].decode("latin-1", errors="replace")
        for line in header_text.splitlines():
            if line.startswith("file:"):
                tokens = line.split(":", 1)[1].strip().split()
                if len(tokens) >= 2 and tokens[0] == "." and tokens[1].isdigit():
                    data_offset = int(tokens[1])
                    break
    payload_bytes = raw_bytes[data_offset:] if data_offset is not None and data_offset <= len(raw_bytes) else raw_bytes
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()

    loaded = nib.streamlines.load(str(path), lazy_load=False)
    tracks = [np.asarray(s, dtype=np.float32) for s in loaded.streamlines]
    return {
        "path": str(path),
        "file_sha256": file_sha256,
        "payload_sha256": payload_sha256,
        "streamline_count": len(tracks),
        "tracks": tracks,
    }


def _route_artifact_paths(
    subject_dir: Path,
    subject: str,
    hemisphere: str,
    backend: str,
    route: str,
    targets: Sequence[str],
) -> tuple[Path, list[Path], Path | None]:
    """Return `(wta_path, hit_paths, optional_tck_path)` for one `(route, hemisphere, backend)`."""
    if route == "fsl_visit_count":
        res_dir = subject_dir / "fsl_tract" / f"tractography_st_{hemisphere}_{backend}_competitive_weight-unit_results"
        parc_dir = subject_dir / "target_parcellation" / "fsl" / f"{hemisphere}_{backend}_competitive_weight-unit"
        return (
            parc_dir / f"{hemisphere}_targets_indexed_voxels.nii.gz",
            [res_dir / f"{hemisphere}_{t}_raw.nii.gz" for t in targets],
            None,
        )
    if route == "fsl_first_entry":
        cell_dir = subject_dir / "fsl_first_entry" / f"{hemisphere}_{backend}"
        return (
            cell_dir / "wta_labels.nii.gz",
            [cell_dir / "hits" / f"{t}.nii.gz" for t in targets],
            None,
        )
    if route in {"mrtrix_traversal", "mrtrix_first_entry"}:
        estimator = "traversal" if route == "mrtrix_traversal" else "first_entry"
        root_h = subject_dir / "mrtrix_traversal_st" / f"{hemisphere}_{backend}"
        bundle = root_h / "postanalysis"
        stem = f"{subject}_{hemisphere}_{backend}"
        tck_candidate = root_h / "cell" / stem / f"{stem}.tck"
        return (
            bundle / "state" / f"{estimator}_wta_labels.nii.gz",
            [bundle / estimator / "hits" / f"{t}.nii.gz" for t in targets],
            tck_candidate if tck_candidate.is_file() else None,
        )
    if route == "mrtrix_p3":
        res_dir = subject_dir / "mrtrix_tract_ct" / f"{hemisphere}_{backend}_competitive_weight-unit_results"
        tck_dir = subject_dir / "mrtrix_tract_ct" / f"{hemisphere}_{backend}_competitive_weight-unit"
        tck_candidate = tck_dir / f"{hemisphere}_all.tck"
        return (
            res_dir / "nifti" / f"{hemisphere}_compartments_indexed_voxels.nii.gz",
            [res_dir / "nifti" / f"{hemisphere}_{t}_raw.nii.gz" for t in targets],
            tck_candidate if tck_candidate.is_file() else None,
        )
    raise RepeatabilityError(f"Unsupported route {route!r}")


def _tracks_equal(tracks_a: Sequence[np.ndarray], tracks_b: Sequence[np.ndarray], *, exact: bool) -> bool:
    if len(tracks_a) != len(tracks_b):
        return False
    for ta, tb in zip(tracks_a, tracks_b, strict=True):
        if ta.shape != tb.shape:
            return False
        if exact:
            if not np.array_equal(ta, tb):
                return False
        else:
            if not np.allclose(ta, tb, rtol=0.0, atol=1e-6):
                return False
    return True


def _metric_stats(values: Sequence[float | None]) -> dict[str, float | int | None]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return {
        "pair_count": len(values),
        "defined_count": len(finite),
        "mean": float(np.mean(finite)) if finite else None,
        "sd": float(np.std(finite, ddof=1)) if len(finite) >= 2 else (0.0 if len(finite) == 1 else None),
        "min": float(np.min(finite)) if finite else None,
        "max": float(np.max(finite)) if finite else None,
    }


def _evaluate_replicate_pair(
    labels_a: np.ndarray,
    hits_a: np.ndarray,
    labels_b: np.ndarray,
    hits_b: np.ndarray,
    domain_mask: np.ndarray,
    targets: Sequence[str],
) -> dict[str, object]:
    base = agreement._evaluate_domain_pair(labels_a, hits_a, labels_b, hits_b, domain_mask, targets)
    ha = hits_a[:, domain_mask]
    hb = hits_b[:, domain_mask]
    tot_a = ha.sum(axis=0)
    tot_b = hb.sum(axis=0)
    pa = np.divide(ha, tot_a, out=np.zeros_like(ha, dtype=np.float64), where=tot_a > 0)
    pb = np.divide(hb, tot_b, out=np.zeros_like(hb, dtype=np.float64), where=tot_b > 0)

    cont = dict(base["continuous"])
    cont["prob_pearson_r"] = pearson_r(pa.ravel(), pb.ravel())
    cont["raw_pearson_r"] = pearson_r(ha.ravel(), hb.ravel())
    cont["per_target_prob_pearson_r"] = {t: pearson_r(pa[i], pb[i]) for i, t in enumerate(targets)}
    cont["per_target_raw_pearson_r"] = {t: pearson_r(ha[i], hb[i]) for i, t in enumerate(targets)}
    base["continuous"] = cont
    return base


def _compute_zone_swing(
    labels_per_rep: Sequence[np.ndarray],
    zone_masks_per_rep: Sequence[Mapping[str, np.ndarray]],
    targets: Sequence[str],
) -> dict[str, object]:
    label_names = {0: "unassigned", **{idx: t for idx, t in enumerate(targets, start=1)}}
    zone_report: dict[str, object] = {}
    for z in agreement.ZONES:
        per_label: dict[str, dict[str, float | int]] = {}
        max_swing = 0
        voxels_per_rep = [int(zm[z].sum()) for zm in zone_masks_per_rep]
        for code, lname in label_names.items():
            counts = [
                int(np.count_nonzero(lbl[zm[z]] == code))
                for lbl, zm in zip(labels_per_rep, zone_masks_per_rep, strict=True)
            ]
            c_min = min(counts)
            c_max = max(counts)
            swing = int(c_max - c_min)
            max_swing = max(max_swing, swing)
            per_label[lname] = {
                "min_voxels": int(c_min),
                "max_voxels": int(c_max),
                "mean_voxels": float(np.mean(counts)),
                "swing_voxels": swing,
            }
        zone_report[z] = {
            "zone_seed_voxels_min": min(voxels_per_rep),
            "zone_seed_voxels_max": max(voxels_per_rep),
            "max_voxel_count_swing": max_swing,
            "per_label": per_label,
        }
    return zone_report


def _analyze_replicate_set(
    *,
    replicate_Subject_dirs: Sequence[tuple[str, Path]],
    subject: str,
    backends: Sequence[str],
    routes: Sequence[str],
    targets: Sequence[str],
    zones_design: Mapping[str, Mapping[str, np.ndarray]],
    ref_grid: GridSpec,
    expected_shape: tuple[int, int, int],
) -> tuple[dict[str, object], list[str]]:
    """Analyze >= 2 replicate subject directories across all active `(route, backend)` cells."""
    if len(replicate_Subject_dirs) < 2:
        raise RepeatabilityError(f"Repeatability evaluation requires >= 2 replicates, got {len(replicate_Subject_dirs)}")

    cells_out: dict[str, object] = {}
    skipped_routes: list[str] = []

    for backend in backends:
        for route in routes:
            cell_id = f"{route}@{backend}"
            first_wta, _, _ = _route_artifact_paths(
                replicate_Subject_dirs[0][1],
                subject,
                "left",
                backend,
                route,
                targets,
            )
            if not first_wta.is_file():
                if route in OPTIONAL_ROUTES:
                    for rep_name, other_subj in replicate_Subject_dirs[1:]:
                        other_wta, _, _ = _route_artifact_paths(
                            other_subj,
                            subject,
                            "left",
                            backend,
                            route,
                            targets,
                        )
                        if other_wta.is_file():
                            raise RepeatabilityError(
                                f"Optional route {cell_id!r} is absent in {replicate_Subject_dirs[0][0]} "
                                f"but present in {rep_name}"
                            )
                    skipped_routes.append(cell_id)
                    continue
                raise RepeatabilityError(
                    f"Required core route {cell_id!r} is missing WTA artifact in "
                    f"{replicate_Subject_dirs[0][0]}: {first_wta}"
                )

            hemi_loaded: dict[str, list[tuple[str, agreement.RouteCellData, dict[str, object]]]] = {
                h: [] for h in agreement.HEMISPHERES
            }
            for rep_name, subj_dir in replicate_Subject_dirs:
                for h in agreement.HEMISPHERES:
                    seed_path = (
                        subj_dir
                        / "masks_dwi"
                        / "seed_masks"
                        / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz"
                    )
                    try:
                        seed_mask = (
                            agreement._load_checked_3d(
                                seed_path,
                                ref_grid,
                                expected_shape,
                                context=f"seed mask ({rep_name}, {h}, {backend})",
                            )
                            > 0
                        )
                        rcell = agreement._load_route_cell(
                            subj_dir,
                            h,
                            backend,
                            route,
                            seed_mask=seed_mask,
                            targets=targets,
                            ref_grid=ref_grid,
                            expected_shape=expected_shape,
                        )
                    except agreement.AgreementError as exc:
                        raise RepeatabilityError(
                            f"Route {cell_id!r} failed validation in replicate {rep_name}: {exc}"
                        ) from exc
                    wta_p, hit_ps, tck_p = _route_artifact_paths(
                        subj_dir,
                        subject,
                        h,
                        backend,
                        route,
                        targets,
                    )
                    art_info: dict[str, object] = {
                        "wta_sha256": _sha256_file(wta_p),
                        "hit_sha256s": {t: _sha256_file(hp) for t, hp in zip(targets, hit_ps, strict=True)},
                        "tck": _inspect_tck_file(tck_p) if tck_p is not None else None,
                    }
                    hemi_loaded[h].append((rep_name, rcell, art_info))

            cell_entry: dict[str, object] = {
                "cell_id": cell_id,
                "route": route,
                "backend": backend,
                "engine": agreement.ROUTE_SPECS[route]["engine"],
                "attribution": agreement.ROUTE_SPECS[route]["attribution"],
            }

            # Evaluate per hemisphere and pooled
            for scope in (*agreement.HEMISPHERES, "pooled"):
                if scope in agreement.HEMISPHERES:
                    rep_items = hemi_loaded[scope]
                    labels_list = [rc.wta_labels for _, rc, _ in rep_items]
                    hits_list = [rc.hits for _, rc, _ in rep_items]
                    seeds_list = [rc.seed_mask for _, rc, _ in rep_items]
                    zone_masks_list = [
                        {z: zones_design[scope][z] & rc.seed_mask for z in agreement.ZONES}
                        for _, rc, _ in rep_items
                    ]
                    wta_hashes = [str(ai["wta_sha256"]) for _, _, ai in rep_items]
                    hit_hashes = [json.dumps(ai["hit_sha256s"], sort_keys=True) for _, _, ai in rep_items]
                    tck_infos = [ai["tck"] for _, _, ai in rep_items]
                    tck_groups = [[ti] for ti in tck_infos] if all(ti is not None for ti in tck_infos) else None
                else:
                    n_reps = len(hemi_loaded["left"])
                    labels_list = [
                        np.concatenate(
                            [hemi_loaded["left"][i][1].wta_labels, hemi_loaded["right"][i][1].wta_labels],
                            axis=0,
                        )
                        for i in range(n_reps)
                    ]
                    hits_list = [
                        np.concatenate(
                            [hemi_loaded["left"][i][1].hits, hemi_loaded["right"][i][1].hits],
                            axis=1,
                        )
                        for i in range(n_reps)
                    ]
                    seeds_list = [
                        np.concatenate(
                            [hemi_loaded["left"][i][1].seed_mask, hemi_loaded["right"][i][1].seed_mask],
                            axis=0,
                        )
                        for i in range(n_reps)
                    ]
                    zone_masks_list = [
                        {
                            z: np.concatenate(
                                [
                                    zones_design["left"][z] & hemi_loaded["left"][i][1].seed_mask,
                                    zones_design["right"][z] & hemi_loaded["right"][i][1].seed_mask,
                                ],
                                axis=0,
                            )
                            for z in agreement.ZONES
                        }
                        for i in range(n_reps)
                    ]
                    wta_hashes = [
                        f"{hemi_loaded['left'][i][2]['wta_sha256']}|{hemi_loaded['right'][i][2]['wta_sha256']}"
                        for i in range(n_reps)
                    ]
                    hit_hashes = [
                        json.dumps(
                            {
                                "left": hemi_loaded["left"][i][2]["hit_sha256s"],
                                "right": hemi_loaded["right"][i][2]["hit_sha256s"],
                            },
                            sort_keys=True,
                        )
                        for i in range(n_reps)
                    ]
                    has_tcks = all(
                        hemi_loaded["left"][i][2]["tck"] is not None
                        and hemi_loaded["right"][i][2]["tck"] is not None
                        for i in range(n_reps)
                    )
                    tck_groups = (
                        [
                            [hemi_loaded["left"][i][2]["tck"], hemi_loaded["right"][i][2]["tck"]]
                            for i in range(n_reps)
                        ]
                        if has_tcks
                        else None
                    )

                wta_sha_identical = len(set(wta_hashes)) == 1
                hits_sha_identical = len(set(hit_hashes)) == 1
                wta_exact_match_all = all(np.array_equal(labels_list[0], lbl) for lbl in labels_list[1:])
                hits_exact_all = all(np.array_equal(hits_list[0], h_arr) for h_arr in hits_list[1:])
                hits_allclose_all = all(
                    np.allclose(hits_list[0], h_arr, rtol=1e-6, atol=1e-6) for h_arr in hits_list[1:]
                )

                if tck_groups is not None:
                    tck_file_hashes = [
                        "|".join(str(ti["file_sha256"]) for ti in grp) for grp in tck_groups
                    ]
                    tck_payload_hashes = [
                        "|".join(str(ti["payload_sha256"]) for ti in grp) for grp in tck_groups
                    ]
                    tck_counts = [
                        tuple(int(ti["streamline_count"]) for ti in grp) for grp in tck_groups
                    ]
                    tck_file_sha_id: bool | None = len(set(tck_file_hashes)) == 1
                    tck_payload_sha_id: bool | None = len(set(tck_payload_hashes)) == 1
                    tck_count_id: bool | None = len(set(tck_counts)) == 1
                    tck_vert_exact: bool | None = all(
                        all(
                            _tracks_equal(g0["tracks"], gk["tracks"], exact=True)
                            for g0, gk in zip(tck_groups[0], grp, strict=True)
                        )
                        for grp in tck_groups[1:]
                    )
                    tck_vert_close: bool | None = all(
                        all(
                            _tracks_equal(g0["tracks"], gk["tracks"], exact=False)
                            for g0, gk in zip(tck_groups[0], grp, strict=True)
                        )
                        for grp in tck_groups[1:]
                    )
                else:
                    tck_file_sha_id = None
                    tck_payload_sha_id = None
                    tck_count_id = None
                    tck_vert_exact = None
                    tck_vert_close = None

                # Pairwise combinations across replicates
                pair_records: list[dict[str, object]] = []
                rep_names = [rname for rname, _ in replicate_Subject_dirs]
                for i, j in itertools.combinations(range(len(rep_names)), 2):
                    common_domain = seeds_list[i] & seeds_list[j]
                    ev = _evaluate_replicate_pair(
                        labels_list[i],
                        hits_list[i],
                        labels_list[j],
                        hits_list[j],
                        common_domain,
                        targets,
                    )
                    pair_records.append(
                        {
                            "replicate_a": rep_names[i],
                            "replicate_b": rep_names[j],
                            **ev,
                        }
                    )

                pairwise_summary = {
                    "exact_wta_agreement_pct": _metric_stats(
                        [float(p["exact_wta_agreement_pct"]) for p in pair_records]
                    ),
                    "macro_dice": _metric_stats([p["macro_dice"] for p in pair_records]),
                    "ari": _metric_stats([p["ari"] for p in pair_records]),
                    "prob_pearson_r": _metric_stats(
                        [p["continuous"]["prob_pearson_r"] for p in pair_records]
                    ),
                    "prob_spearman_rho": _metric_stats(
                        [p["continuous"]["prob_spearman_rho"] for p in pair_records]
                    ),
                    "prob_lins_ccc": _metric_stats(
                        [p["continuous"]["prob_lins_ccc"] for p in pair_records]
                    ),
                    "raw_pearson_r": _metric_stats(
                        [p["continuous"]["raw_pearson_r"] for p in pair_records]
                    ),
                    "raw_spearman_rho": _metric_stats(
                        [p["continuous"]["raw_spearman_rho"] for p in pair_records]
                    ),
                    "raw_lins_ccc": _metric_stats(
                        [p["continuous"]["raw_lins_ccc"] for p in pair_records]
                    ),
                }

                zone_swing = _compute_zone_swing(labels_list, zone_masks_list, targets)

                cell_entry[scope] = {
                    "identity": {
                        "sha256_identical_all_replicates": bool(
                            wta_sha_identical
                            and hits_sha_identical
                            and (tck_file_sha_id is not False)
                        ),
                        "wta_file_sha256_identical_all_replicates": wta_sha_identical,
                        "raw_hits_file_sha256_identical_all_replicates": hits_sha_identical,
                        "tck_file_sha256_identical_all_replicates": tck_file_sha_id,
                        "tck_payload_sha256_identical_all_replicates": tck_payload_sha_id,
                        "tck_streamline_count_identical_all_replicates": tck_count_id,
                        "tck_vertices_exact_equal_all_replicates": tck_vert_exact,
                        "tck_vertices_allclose_all_replicates": tck_vert_close,
                        "raw_hits_exact_equal_all_replicates": hits_exact_all,
                        "raw_hits_numeric_allclose_all_replicates": hits_allclose_all,
                        "wta_exact_voxel_match_all_replicates": wta_exact_match_all,
                    },
                    "pairwise_summary": pairwise_summary,
                    "zone_swing": zone_swing,
                    "pairs": pair_records,
                }

            cells_out[cell_id] = cell_entry

    if not cells_out:
        raise RepeatabilityError("No route cells were evaluated across replicate set")
    missing_core_cells = [
        f"{core_route}@{backend}"
        for backend in backends
        for core_route in CORE_ROUTES
        if f"{core_route}@{backend}" not in cells_out
    ]
    if missing_core_cells:
        raise RepeatabilityError(
            f"Missing required core route cell(s) in replicate evaluation: {missing_core_cells}"
        )

    return cells_out, skipped_routes


def _detect_evidence_grade(
    workspace_dir: Path,
    platform_dirs: Sequence[Path | None],
    explicit_grade: str | None,
) -> str:
    if explicit_grade in {"synthetic_fixture", "measured_container_execution"}:
        return explicit_grade
    ws_prov = workspace_dir / "workspace_provenance.json"
    if ws_prov.is_file():
        try:
            doc = json.loads(ws_prov.read_text(encoding="utf-8"))
            recorded = doc.get("evidence_grade")
            if recorded in {"synthetic_fixture", "measured_container_execution"}:
                return str(recorded)
        except (OSError, json.JSONDecodeError):
            pass
    candidate_roots = [workspace_dir / "baseline_run", *[p for p in platform_dirs if p is not None]]
    for root in candidate_roots:
        ftb = root / "find_the_biggest_parity.json"
        if ftb.is_file():
            try:
                doc = json.loads(ftb.read_text(encoding="utf-8"))
                if doc.get("measured_in_container") is True:
                    return "measured_container_execution"
                if doc.get("measured_in_container") is False:
                    return "synthetic_fixture"
            except (OSError, json.JSONDecodeError):
                pass
        cjson = root / "containers.json"
        if cjson.is_file():
            try:
                entries = json.loads(cjson.read_text(encoding="utf-8"))
                if isinstance(entries, list) and entries:
                    if all(int(e.get("size_bytes", 0)) > 1_000_000 for e in entries if isinstance(e, dict)):
                        return "measured_container_execution"
                    return "synthetic_fixture"
            except (OSError, json.JSONDecodeError):
                pass
    cell_prov_paths = sorted(
        workspace_dir.glob("conditions/*/replicates/*/output/*/mrtrix_traversal_st/*/cell/*/cell_provenance.json")
    )
    for root in candidate_roots:
        if root.is_dir():
            cell_prov_paths.extend(
                sorted(root.glob("**/mrtrix_traversal_st/*/cell/*/cell_provenance.json"))
            )
    for cprov in cell_prov_paths:
        try:
            doc = json.loads(cprov.read_text(encoding="utf-8"))
            cinfo = doc.get("container")
            if isinstance(cinfo, dict) and "size_bytes" in cinfo:
                if int(cinfo.get("size_bytes", 0)) > 1_000_000:
                    return "measured_container_execution"
                return "synthetic_fixture"
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return "synthetic_fixture"


def render_repeatability_markdown(summary: Mapping[str, object]) -> str:
    lines = [
        "# NeuroSnake synthetic phantom repeatability and thread-determinism summary",
        "",
        f"- Schema: `{summary['schema_version']}`",
        f"- Profile: `{summary['profile']}` (backends: `{', '.join(summary['active_backends'])}`)",
        f"- Evidence grade: `{summary['evidence_grade']}`",
        "",
        "## Condition status overview",
        "",
        "| Code | Condition | Status | Replicates | Threads | Notes |",
        "|---|---|---|---:|---:|---|",
    ]
    conditions = summary["conditions"]
    for cname in CONDITION_ORDER:
        cond = conditions[cname]
        code = cond["condition_id"]
        status = cond["status"]
        n_rep = cond.get("replicate_count") or 0
        thr = cond.get("threads") if cond.get("threads") is not None else "-"
        note = cond.get("reason") or cond.get("seed_policy") or ""
        lines.append(f"| `{code}` | `{cname}` | `{status}` | {n_rep} | {thr} | {note} |")

    for cname in CONDITION_ORDER:
        cond = conditions[cname]
        lines.extend(["", f"## Condition {cond['condition_id']}: `{cname}` (`{cond['status']}`)", ""])
        if cond["status"] != "EVALUATED" or not cond.get("cells"):
            lines.append(f"_{cond.get('reason', 'No replicates evaluated for this condition.')}_")
            continue
        lines.extend(
            [
                "| Cell (`route@backend`) | WTA File SHA-256 Identical | TCK File SHA-256 Identical | TCK Payload SHA-256 Identical | Numeric Array/Vertex Identical | Mean WTA Match (%) | Mean Macro Dice | Mean ARI | Mean Prob Pearson r | Mean Prob Spearman rho | Max Zone Swing (S1/S2/S3/pocket) |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for cid, cell in sorted(cond["cells"].items()):
            pooled = cell["pooled"]
            ident = pooled["identity"]
            ps = pooled["pairwise_summary"]
            zs = pooled["zone_swing"]

            def _fmt_bool(val: object) -> str:
                if val is None:
                    return "n/a"
                return "yes" if val else "no"

            def _fmt_num(stat_block: Mapping[str, object], digits: int = 4) -> str:
                val = stat_block.get("mean")
                return f"{float(val):.{digits}f}" if val is not None else "n/a"

            numeric_id = bool(
                ident["raw_hits_numeric_allclose_all_replicates"]
                and ident["wta_exact_voxel_match_all_replicates"]
                and (ident["tck_vertices_allclose_all_replicates"] is not False)
            )
            swings = "/".join(str(zs[z]["max_voxel_count_swing"]) for z in agreement.ZONES)
            lines.append(
                f"| `{cid}` | {_fmt_bool(ident['wta_file_sha256_identical_all_replicates'])} "
                f"| {_fmt_bool(ident['tck_file_sha256_identical_all_replicates'])} "
                f"| {_fmt_bool(ident['tck_payload_sha256_identical_all_replicates'])} "
                f"| {_fmt_bool(numeric_id)} "
                f"| {_fmt_num(ps['exact_wta_agreement_pct'], 2)} "
                f"| {_fmt_num(ps['macro_dice'], 4)} "
                f"| {_fmt_num(ps['ari'], 4)} "
                f"| {_fmt_num(ps['prob_pearson_r'], 4)} "
                f"| {_fmt_num(ps['prob_spearman_rho'], 4)} "
                f"| `{swings}` |"
            )
    lines.append("")
    return "\n".join(lines)


def analyze_repeatability_workspace(
    *,
    workspace_dir: str | Path,
    demo_dir: str | Path,
    profile: str = "fast",
    subject: str = DEFAULT_SUBJECT,
    include_p3: bool | None = None,
    platform_a_run_dir: str | Path | None = None,
    platform_b_run_dir: str | Path | None = None,
    platform_a_label: str = "platform_a",
    platform_b_label: str = "platform_b",
    evidence_grade: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    """Evaluate all present repeatability conditions and write `repeatability_summary.{json,md}`."""
    ws = Path(workspace_dir).resolve()
    ddir = Path(demo_dir).resolve()
    out_dir = Path(output_dir).resolve() if output_dir is not None else ws

    if profile not in agreement.PROFILE_BACKENDS:
        raise RepeatabilityError(f"Unsupported profile {profile!r}; expected {sorted(agreement.PROFILE_BACKENDS)}")
    manifest = agreement._read_json(ddir / "phantom_manifest.json", "phantom manifest")
    expected_shape = tuple(int(v) for v in manifest["shape"])
    targets = ["target_a", "target_b", "target_c"]
    ref_img = nib.load(str(ddir / "masks" / "seeds" / "seed_left.nii.gz"))
    ref_grid = GridSpec.from_image(ref_img)

    zones_design: dict[str, dict[str, np.ndarray]] = {}
    for h in agreement.HEMISPHERES:
        zones_design[h] = {}
        for z in agreement.ZONES:
            m = np.zeros(expected_shape, dtype=bool)
            vox = manifest["zones"][h][z]
            if vox:
                m[tuple(np.asarray(vox).T)] = True
            zones_design[h][z] = m

    backends = agreement.PROFILE_BACKENDS[profile]
    want_p3 = (profile == "full") if include_p3 is None else bool(include_p3)
    routes = (
        ("fsl_visit_count", "fsl_first_entry", "mrtrix_traversal", "mrtrix_first_entry", "mrtrix_p3")
        if want_p3
        else ("fsl_visit_count", "fsl_first_entry", "mrtrix_traversal", "mrtrix_first_entry")
    )

    conditions_out: dict[str, object] = {}
    cond_meta = {
        "single_thread_fixed_seed": (1, "fixed_seed (master_seed, random_seed)"),
        "multithread_fixed_seed": (4, "fixed_seed (master_seed, random_seed)"),
        "multithread_varied_seed": (4, "varied_seed (master_seed + k, random_seed + k)"),
    }
    for cname in ("single_thread_fixed_seed", "multithread_fixed_seed", "multithread_varied_seed"):
        rep_parent = ws / "conditions" / cname / "replicates"
        rep_dirs = (
            sorted(p for p in rep_parent.iterdir() if p.is_dir() and (p / "output" / subject).is_dir())
            if rep_parent.is_dir()
            else []
        )
        default_thr, seed_policy = cond_meta[cname]
        resolved_thr = default_thr
        if rep_dirs:
            spec_json_path = rep_dirs[0] / "replicate_spec.json"
            if spec_json_path.is_file():
                try:
                    spec_doc = json.loads(spec_json_path.read_text(encoding="utf-8"))
                    if isinstance(spec_doc.get("threads"), int):
                        resolved_thr = int(spec_doc["threads"])
                except (OSError, json.JSONDecodeError):
                    pass
        if len(rep_dirs) < 2:
            conditions_out[cname] = {
                "condition_id": CONDITION_CODES[cname],
                "name": cname,
                "status": "NOT_PROVIDED",
                "replicate_count": len(rep_dirs),
                "threads": resolved_thr,
                "seed_policy": seed_policy,
                "reason": f"Condition {cname} workspace holds {len(rep_dirs)} replicate(s); >= 2 required.",
                "cells": None,
            }
            continue

        try:
            cells, skipped = _analyze_replicate_set(
                replicate_Subject_dirs=[(p.name, p / "output" / subject) for p in rep_dirs],
                subject=subject,
                backends=backends,
                routes=routes,
                targets=targets,
                zones_design=zones_design,
                ref_grid=ref_grid,
                expected_shape=expected_shape,
            )
        except agreement.AgreementError as exc:
            raise RepeatabilityError(str(exc)) from exc
        conditions_out[cname] = {
            "condition_id": CONDITION_CODES[cname],
            "name": cname,
            "status": "EVALUATED",
            "replicate_count": len(rep_dirs),
            "replicates": [p.name for p in rep_dirs],
            "threads": resolved_thr,
            "seed_policy": seed_policy,
            "skipped_cells": skipped,
            "cells": cells,
        }

    # Condition D: Cross-platform fixed seed
    plat_a = Path(platform_a_run_dir).resolve() if platform_a_run_dir is not None else None
    plat_b = Path(platform_b_run_dir).resolve() if platform_b_run_dir is not None else None
    if plat_b is None:
        conditions_out["cross_platform_fixed_seed"] = {
            "condition_id": "D",
            "name": "cross_platform_fixed_seed",
            "status": "NOT_PROVIDED",
            "replicate_count": 0,
            "threads": None,
            "platform_a_label": platform_a_label if plat_a is not None else None,
            "platform_b_label": None,
            "reason": "Cross-platform comparison run directory (--platform-b-run-dir) was not provided.",
            "cells": None,
        }
    else:
        if plat_a is None:
            raise RepeatabilityError(
                "--platform-b-run-dir requires --platform-a-run-dir (or --baseline-run-dir) for Condition D comparison"
            )
        subj_a = plat_a / "output" / subject if (plat_a / "output" / subject).is_dir() else plat_a / subject
        subj_b = plat_b / "output" / subject if (plat_b / "output" / subject).is_dir() else plat_b / subject
        if not subj_a.is_dir() or not subj_b.is_dir():
            raise RepeatabilityError(
                f"Platform run directories lack subject output trees: {subj_a} vs {subj_b}"
            )
        cells_d, skipped_d = _analyze_replicate_set(
            replicate_Subject_dirs=[(platform_a_label, subj_a), (platform_b_label, subj_b)],
            subject=subject,
            backends=backends,
            routes=routes,
            targets=targets,
            zones_design=zones_design,
            ref_grid=ref_grid,
            expected_shape=expected_shape,
        )
        conditions_out["cross_platform_fixed_seed"] = {
            "condition_id": "D",
            "name": "cross_platform_fixed_seed",
            "status": "EVALUATED",
            "replicate_count": 2,
            "replicates": [platform_a_label, platform_b_label],
            "threads": 4,
            "seed_policy": "cross_platform_fixed_seed",
            "platform_a_label": platform_a_label,
            "platform_b_label": platform_b_label,
            "skipped_cells": skipped_d,
            "cells": cells_d,
        }

    resolved_grade = _detect_evidence_grade(ws, (plat_a, plat_b), evidence_grade)
    evaluated_count = sum(1 for c in conditions_out.values() if c["status"] == "EVALUATED")
    if evaluated_count == 0:
        raise RepeatabilityError(
            f"No repeatability conditions had >= 2 replicates to evaluate under {ws}"
        )

    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "workspace_dir": str(ws),
        "demo_dir": str(ddir),
        "subject": subject,
        "profile": profile,
        "active_backends": list(backends),
        "configured_routes": list(routes),
        "evidence_grade": resolved_grade,
        "evaluated_condition_count": evaluated_count,
        "conditions": conditions_out,
    }
    _atomic_write_json(out_dir / "repeatability_summary.json", summary)
    _atomic_write_text(out_dir / "repeatability_summary.md", render_repeatability_markdown(summary))
    return summary


# ---------------------------------------------------------------------------
# Top-level orchestration (execute + analyze)
# ---------------------------------------------------------------------------


def run_repeatability(
    *,
    workspace_dir: str | Path,
    demo_dir: str | Path | None = None,
    baseline_run_dir: str | Path | None = None,
    profile: str = "fast",
    subject: str = DEFAULT_SUBJECT,
    include_p3: bool | None = None,
    n_single_thread: int = 5,
    n_multithread: int = 10,
    n_varied_seed: int = 10,
    multithread_threads: int = 4,
    p3_threads: int = DEFAULT_P3_THREADS,
    starts_per_voxel: int = DEFAULT_STARTS_PER_VOXEL,
    master_seed: int = DEFAULT_MASTER_SEED,
    random_seed: int = DEFAULT_RANDOM_SEED,
    execute: bool = False,
    replicate_executor: Callable[[ReplicateRunSpec], None] | None = None,
    container_dir: str | Path | None = None,
    container_set: str = "core",
    container_runtime: str | None = None,
    synthmorph_sif: str | Path | None = None,
    fs_license: str | Path | None = None,
    platform_a_run_dir: str | Path | None = None,
    platform_b_run_dir: str | Path | None = None,
    platform_a_label: str = "platform_a",
    platform_b_label: str = "platform_b",
    evidence_grade: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    raw_bind_roots: list[str | Path] = [workspace_dir]
    if demo_dir is not None:
        raw_bind_roots.append(demo_dir)
    if container_dir is not None:
        raw_bind_roots.append(container_dir)
    if fs_license is not None:
        raw_bind_roots.append(Path(fs_license).parent)

    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    ddir = Path(demo_dir).resolve() if demo_dir is not None else (DEMO_DIR / "phantom").resolve()
    cdir = Path(container_dir).resolve() if container_dir is not None else (REPO_ROOT / "profiles" / "containers").resolve()
    runtime = rfe.resolve_container_runtime(container_runtime)
    want_p3 = (profile == "full") if include_p3 is None else bool(include_p3)
    if want_p3 and int(p3_threads) != DEFAULT_P3_THREADS:
        raise RepeatabilityError(
            f"mrtrix_p3 requires frozen p3_threads={DEFAULT_P3_THREADS}, got {p3_threads}"
        )
    backends = agreement.PROFILE_BACKENDS[profile]

    if execute:
        for flag_name, count in (
            ("n_single_thread", n_single_thread),
            ("n_multithread", n_multithread),
            ("n_varied_seed", n_varied_seed),
        ):
            if count != 0 and count < 2:
                raise RepeatabilityError(f"{flag_name} must be 0 (skip) or >= 2, got {count}")

        if baseline_run_dir is None:
            auto_baseline = ws / "baseline_run"
            env = os.environ.copy()
            env["DEMO_DIR"] = str(ddir)
            env["DEMO_PROFILE"] = profile
            env["RUN_DIR"] = str(auto_baseline)
            env["CONTAINER_DIR"] = str(cdir)
            env["CONTAINER_SET"] = container_set
            env["CONTAINER_RUNTIME"] = runtime
            if synthmorph_sif is not None:
                env["SYNTHMORPH_SIF"] = str(Path(synthmorph_sif).resolve())
            if fs_license is not None:
                env["FS_LICENSE"] = str(Path(fs_license).resolve())
            completed = subprocess.run(
                ["bash", str(DEMO_DIR / "run_demo.sh"), "--execute"],
                cwd=REPO_ROOT,
                env=env,
                check=False,
            )
            if completed.returncode != 0:
                raise RepeatabilityError(
                    f"Baseline demo run failed with exit code {completed.returncode}; inspect {auto_baseline}"
                )
            base_run = auto_baseline
        else:
            base_run = Path(baseline_run_dir).resolve()

        baseline_subj = (
            base_run / "output" / subject if (base_run / "output" / subject).is_dir() else base_run / subject
        )
        if not baseline_subj.is_dir():
            raise RepeatabilityError(f"Baseline run lacks subject directory: {baseline_subj}")

        # Ensure phantom manifest exists in demo_dir
        if not (ddir / "phantom_manifest.json").is_file():
            subprocess.run(
                [sys.executable, str(DEMO_DIR / "make_phantom.py"), "--output", str(ddir), "--if-stale"],
                check=True,
            )

        executor = replicate_executor
        if executor is None:
            if want_p3:
                missing_p3_prereqs = [
                    rel
                    for rel in ("fod/gmwmSeed.mif", "fod/5TT_dwi.nii.gz")
                    if not (baseline_subj / rel).is_file()
                ]
                if missing_p3_prereqs:
                    raise RepeatabilityError(
                        f"Baseline subject {baseline_subj} is missing ACT/P3 prerequisites "
                        f"{missing_p3_prereqs}; run baseline with --profile full (which runs "
                        f"5tt_mrtrix) before executing --include-p3 repeatability"
                    )
            executor = _make_container_replicate_executor(
                demo_dir=ddir,
                container_dir=cdir,
                container_set=container_set,
                container_runtime=runtime,
                synthmorph_sif=Path(synthmorph_sif).resolve() if synthmorph_sif else None,
                fs_license_path=Path(fs_license).resolve() if fs_license else None,
                extra_bind_roots=raw_bind_roots,
            )

        schedule = [
            ("single_thread_fixed_seed", n_single_thread, 1, False),
            ("multithread_fixed_seed", n_multithread, multithread_threads, False),
            ("multithread_varied_seed", n_varied_seed, multithread_threads, True),
        ]
        for cname, n_reps, thr, vary_seed in schedule:
            for k in range(n_reps):
                rep_id = f"rep_{k + 1:02d}"
                rep_dir = ws / "conditions" / cname / "replicates" / rep_id
                rep_out = rep_dir / "output"
                rep_subj = rep_out / subject
                stage_info = stage_pre_tractography_subject(baseline_subj, rep_subj)

                m_seed = int(master_seed + k) if vary_seed else int(master_seed)
                r_seed = int(random_seed + k) if vary_seed else int(random_seed)
                stoch_mode = "scientific_ensemble" if vary_seed else "regression"
                stoch_tag = f"r{k + 1:02d}" if vary_seed else "fixed"
                stage_seeds = _derive_mrtrix_stage_seeds(
                    subject=subject,
                    backends=backends,
                    threads=thr,
                    master_seed=m_seed,
                    stochastic_mode=stoch_mode,
                    replicate_tag=stoch_tag,
                )
                spec = ReplicateRunSpec(
                    condition_name=cname,
                    condition_code=CONDITION_CODES[cname],
                    replicate_index=k,
                    replicate_id=rep_id,
                    run_dir=rep_dir,
                    output_root=rep_out,
                    subject_root=rep_subj,
                    subject=subject,
                    profile=profile,
                    backends=backends,
                    include_p3=want_p3,
                    threads=thr,
                    p3_threads=p3_threads,
                    starts_per_voxel=starts_per_voxel,
                    master_seed=m_seed,
                    random_seed=r_seed,
                    stochastic_mode=stoch_mode,
                    stochastic_replicate_tag=stoch_tag,
                    mrtrix_stage_seeds=stage_seeds,
                )
                _atomic_write_json(
                    rep_dir / "replicate_spec.json",
                    {
                        "condition_name": spec.condition_name,
                        "condition_code": spec.condition_code,
                        "replicate_index": spec.replicate_index,
                        "replicate_id": spec.replicate_id,
                        "threads": spec.threads,
                        "p3_threads": spec.p3_threads,
                        "include_p3": spec.include_p3,
                        "starts_per_voxel": spec.starts_per_voxel,
                        "master_seed": spec.master_seed,
                        "random_seed": spec.random_seed,
                        "mrtrix_stage_seeds": spec.mrtrix_stage_seeds,
                        "staging": stage_info,
                    },
                )
                executor(spec)

        if platform_b_run_dir is not None and platform_a_run_dir is None:
            platform_a_run_dir = base_run

        ws_grade = _detect_evidence_grade(
            ws,
            (
                base_run,
                Path(platform_a_run_dir).resolve() if platform_a_run_dir is not None else None,
                Path(platform_b_run_dir).resolve() if platform_b_run_dir is not None else None,
            ),
            evidence_grade,
        )
        _atomic_write_json(
            ws / "workspace_provenance.json",
            {
                "schema_version": "neurosnake.demo-repeatability-workspace.v1",
                "generated_at": datetime.now(UTC).isoformat(),
                "baseline_run_dir": str(base_run),
                "profile": profile,
                "subject": subject,
                "include_p3": want_p3,
                "evidence_grade": ws_grade,
            },
        )

    return analyze_repeatability_workspace(
        workspace_dir=ws,
        demo_dir=ddir,
        profile=profile,
        subject=subject,
        include_p3=want_p3,
        platform_a_run_dir=platform_a_run_dir or baseline_run_dir,
        platform_b_run_dir=platform_b_run_dir,
        platform_a_label=platform_a_label,
        platform_b_label=platform_b_label,
        evidence_grade=evidence_grade,
        output_dir=output_dir,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="stage and execute repeatability replicates, then analyze")
    mode.add_argument("--analyze-only", action="store_true", help="analyze an existing repeatability workspace")
    mode.add_argument("--compare-platform", action="store_true", help="alias for --analyze-only with cross-platform runs")

    parser.add_argument("--workspace-dir", type=Path, required=True, help="repeatability workspace directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="directory for repeatability_summary.{json,md}")
    parser.add_argument("--demo-dir", type=Path, default=DEMO_DIR / "phantom", help="phantom directory")
    parser.add_argument("--baseline-run-dir", type=Path, default=None, help="completed baseline demo run directory")
    parser.add_argument("--profile", choices=("fast", "full"), default="fast")
    parser.add_argument("--subject", default=DEFAULT_SUBJECT)
    parser.add_argument("--include-p3", action="store_true", help="enable MRtrix P3 composite repeats in Conditions B/C")

    parser.add_argument("--n-single-thread", type=int, default=5)
    parser.add_argument("--n-multithread", type=int, default=10)
    parser.add_argument("--n-varied-seed", type=int, default=10)
    parser.add_argument("--multithread-threads", type=int, default=4)
    parser.add_argument("--p3-threads", type=int, default=DEFAULT_P3_THREADS)
    parser.add_argument("--starts-per-voxel", type=int, default=DEFAULT_STARTS_PER_VOXEL)
    parser.add_argument("--master-seed", type=int, default=DEFAULT_MASTER_SEED)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)

    parser.add_argument("--container-dir", type=Path, default=REPO_ROOT / "profiles" / "containers")
    parser.add_argument(
        "--container-set",
        choices=image_sets.SETS,
        default="core",
        help="core: neurosnake-core.sif for FSL, MRtrix and ANTs; split: the per-tool images",
    )
    parser.add_argument("--container-runtime", choices=("apptainer", "singularity"), default=None)
    parser.add_argument("--synthmorph-sif", type=Path, default=None)
    parser.add_argument("--fs-license", type=Path, default=None)
    parser.add_argument(
        "--runner-hook",
        type=Path,
        default=None,
        help="optional executable hook invoked as `<hook> <rep_dir>/replicate_spec.json` for synthetic testing",
    )

    parser.add_argument("--platform-a-run-dir", type=Path, default=None)
    parser.add_argument("--platform-b-run-dir", type=Path, default=None)
    parser.add_argument("--platform-a-label", default="platform_a")
    parser.add_argument("--platform-b-label", default="platform_b")
    parser.add_argument("--synthetic-fixture", action="store_true", help="mark evidence_grade as synthetic_fixture")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    hook_executor: Callable[[ReplicateRunSpec], None] | None = None
    if args.runner_hook is not None:
        hook_path = args.runner_hook.resolve(strict=True)

        def _run_hook(spec: ReplicateRunSpec) -> None:
            cmd = (
                [sys.executable, str(hook_path), str(spec.run_dir / "replicate_spec.json")]
                if hook_path.suffix == ".py"
                else [str(hook_path), str(spec.run_dir / "replicate_spec.json")]
            )
            subprocess.run(cmd, check=True)

        hook_executor = _run_hook

    explicit_grade = "synthetic_fixture" if (args.synthetic_fixture or args.runner_hook is not None) else None
    try:
        summary = run_repeatability(
            workspace_dir=args.workspace_dir,
            output_dir=args.output_dir,
            demo_dir=args.demo_dir,
            baseline_run_dir=args.baseline_run_dir,
            profile=args.profile,
            subject=args.subject,
            include_p3=True if args.include_p3 else None,
            n_single_thread=args.n_single_thread,
            n_multithread=args.n_multithread,
            n_varied_seed=args.n_varied_seed,
            multithread_threads=args.multithread_threads,
            p3_threads=args.p3_threads,
            starts_per_voxel=args.starts_per_voxel,
            master_seed=args.master_seed,
            random_seed=args.random_seed,
            execute=bool(args.execute),
            replicate_executor=hook_executor,
            container_dir=args.container_dir,
            container_set=args.container_set,
            container_runtime=args.container_runtime,
            synthmorph_sif=args.synthmorph_sif,
            fs_license=args.fs_license,
            platform_a_run_dir=args.platform_a_run_dir,
            platform_b_run_dir=args.platform_b_run_dir,
            platform_a_label=args.platform_a_label,
            platform_b_label=args.platform_b_label,
            evidence_grade=explicit_grade,
        )
    except (RepeatabilityError, agreement.AgreementError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_dir = (args.output_dir or args.workspace_dir).resolve()
    print(
        f"[repeatability] evaluated {summary['evaluated_condition_count']} condition(s) "
        f"(grade={summary['evidence_grade']}) -> {out_dir / 'repeatability_summary.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
