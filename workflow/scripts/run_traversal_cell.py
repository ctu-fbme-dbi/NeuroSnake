#!/usr/bin/env python3
"""Run one traversal tckgen cell for a named campaign.

One cell is one subject x hemisphere x registration backend. The command comes
from neurosnake.p3_maps.build_traversal_tckgen_argv, which is the single source of
truth for the traversal route: no -stop, no -include, no -seed_unidirectional,
minimum length 0.

Tractography only. Both estimators (traversal and first-entry) are derived from
this tractogram afterwards in post-analysis, which is the whole point of running
untruncated: the two estimates then differ only by definition, never by
stochastic draw.

Writes the tractogram, the seed ledger, and a provenance record carrying the
exact argv, the resolved input paths with sizes, and the elapsed time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path


def _neurosnake_lib() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "workflow" / "lib" / "neurosnake"
        if candidate.is_dir():
            return candidate.parent
    raise SystemExit("ERROR: could not locate workflow/lib above this script")


def _register_neurosnake_package() -> Path:
    """Make ``neurosnake.*`` importable without running neurosnake/__init__.

    The host interpreter (for example a cluster conda env) need not have
    neurosnake installed, so the package is located relative to this script.
    ``__init__`` is skipped because it needs nibabel, which is checked first.
    """
    import types

    lib = _neurosnake_lib()
    package = types.ModuleType("neurosnake")
    package.__path__ = [str(lib / "neurosnake")]
    sys.modules.setdefault("neurosnake", package)
    return lib


def _claim_unpublished_cell(out_dir: Path) -> str | None:
    """Return a refusal message if ``out_dir`` already holds a published cell.

    A published cell is never overwritten. An *empty* directory is not a
    published cell: Snakemake creates the parent directory of every declared
    output before the job starts, and leaves it behind after a failed attempt.
    Such a directory is removed so the atomic rename below can take its place.
    """
    if not out_dir.exists() and not out_dir.is_symlink():
        return None
    if out_dir.is_dir() and not out_dir.is_symlink() and not any(out_dir.iterdir()):
        out_dir.rmdir()
        return None
    return f"refusing to overwrite published cell {out_dir}"


def _load_p3_maps():
    """Import p3_maps without executing neurosnake/__init__ (needs nibabel)."""
    import importlib.util

    lib = _register_neurosnake_package()
    spec = importlib.util.spec_from_file_location(
        "neurosnake.p3_maps", lib / "neurosnake" / "p3_maps.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["neurosnake.p3_maps"] = module
    spec.loader.exec_module(module)
    return module


_register_neurosnake_package()

from neurosnake.traversal_route import (  # noqa: E402
    TraversalRouteError,
    checkout_policy_error,
    project_source,
    require_host_imports,
)

# Fail with a readable message before numpy/nibabel are imported below.
require_host_imports()
_p3 = _load_p3_maps()
from neurosnake.artifact_validation import (  # noqa: E402
    ArtifactValidationError,
    validate_mrtrix_group,
)
from neurosnake.errors import PreflightError  # noqa: E402
from neurosnake.file_access import normalize_shared_output_tree  # noqa: E402
from neurosnake.inputs import resolve_exactly_one  # noqa: E402

DEFAULT_STARTS_PER_VOXEL = _p3.TRAVERSAL_TCKGEN_PARAMETERS["spv"]


class InputResolutionError(RuntimeError):
    """A required input could not be resolved unambiguously."""


def _positive_int(text: str) -> int:
    message = f"expected a positive integer, got {text!r}"
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(message) from error
    if value < 1:
        raise argparse.ArgumentTypeError(message)
    return value


def _campaign(text: str) -> str:
    if re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", text) is None:
        raise argparse.ArgumentTypeError(f"invalid campaign identifier {text!r}")
    return text


def build_traversal_command(
    *,
    inputs: dict[str, Path],
    scratch_tck: Path,
    scratch_seeds: Path,
    threads: int,
    starts_per_voxel: int = DEFAULT_STARTS_PER_VOXEL,
) -> tuple[list[str], dict]:
    """Return the producer argv and the tckgen parameters recorded beside it."""

    parameters = _p3.traversal_tckgen_parameters(
        starts_per_voxel=starts_per_voxel, threads=threads
    )
    argv = list(
        _p3.build_traversal_tckgen_argv(
            fod=str(inputs["fod"]),
            output_tck=str(scratch_tck),
            output_seeds=str(scratch_seeds),
            seed_mask=str(inputs["seed"]),
            exclude_mask=str(inputs["exclude"]),
            threads=threads,
            parameters=parameters,
        )
    ) + ["-force"]
    return argv, parameters


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path, *, published_path: Path | None = None) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"provenance input is not a regular file: {path}")
    return {
        "path": str((published_path or path).resolve(strict=False)),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _write_failure_record(results: Path, cell: str, record: dict) -> Path:
    """Atomically retain a scientific failure without blocking a clean retry."""

    raw_job = os.environ.get("PBS_JOBID", f"direct-{os.getpid()}")
    job = raw_job if re.fullmatch(r"[A-Za-z0-9._-]+", raw_job) else f"pid-{os.getpid()}"
    directory = results / "failures" / cell
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{job}.json"
    if destination.exists():
        raise RuntimeError(f"refusing to overwrite failure provenance {destination}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=directory
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fchmod(handle.fileno(), 0o660)
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _source_identity(expected_commit: str) -> dict[str, str]:
    """Return the checkout's branch and commit, or raise when the run may not start.

    HEAD must equal ``expected_commit`` and the tracked tree must be clean. An empty
    ``expected_commit`` means the tree has no git checkout: the identity then holds
    the release version and no commit.
    """
    if expected_commit and re.fullmatch(r"[0-9a-f]{40}", expected_commit) is None:
        raise RuntimeError("expected source commit must be a 40-character SHA, or empty")
    state = project_source(_neurosnake_lib().parents[1])
    if state["commit"] != expected_commit:
        raise RuntimeError(
            f"source commit {state['commit']} differs from expected {expected_commit}"
        )
    if not expected_commit:
        return {"branch": "", "commit": "", "release_version": str(state["release_version"])}
    policy = checkout_policy_error(state)
    if policy is not None:
        raise RuntimeError(policy)
    return {"branch": str(state["branch"]), "commit": str(state["commit"])}


def _exactly_one(directory: Path, pattern: str, *, role: str) -> Path:
    """Use NeuroSnake's shared exact-cardinality resolver."""
    try:
        return resolve_exactly_one(directory, pattern, role=role)
    except PreflightError as error:
        raise InputResolutionError(str(error)) from error


def _resolve(subject_dir: Path, hemisphere: str, alg: str) -> dict[str, Path]:
    seeds = subject_dir / "masks_dwi" / "seed_masks"
    excl = subject_dir / "masks_dwi" / "exclusion_masks"
    # The products the tractography rules consume: seeds are the _corrected
    # variant, exclusions are exclusion_in_DWI_<alg>. The _thr seed is a
    # different product and would make these runs incomparable.
    return {
        "fod": subject_dir / "fod" / "wm_fod_norm.mif",
        "seed": _exactly_one(
            seeds,
            f"seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
            role="seed mask",
        ),
        "exclude": _exactly_one(
            excl,
            f"exclusion_in_DWI_{alg}.nii.gz",
            role="exclusion mask",
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject-dir", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--hemisphere", required=True, choices=["left", "right"])
    parser.add_argument("--alg", required=True, choices=["ants", "fsl", "fs"])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--runtime", default="singularity")
    parser.add_argument("--threads", type=int, default=18)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument(
        "--starts-per-voxel",
        type=_positive_int,
        default=DEFAULT_STARTS_PER_VOXEL,
        help="Random starts per declared seed voxel (-seed_random_per_voxel count).",
    )
    parser.add_argument(
        "--campaign",
        type=_campaign,
        required=True,
        help="Campaign identity recorded in the cell provenance.",
    )
    args = parser.parse_args()

    cell = f"{args.subject}_{args.hemisphere}_{args.alg}"
    if args.threads < 1:
        print("ERROR: --threads must be a positive integer", file=sys.stderr)
        return 2
    try:
        source_identity = _source_identity(args.expected_source_commit)
    except (RuntimeError, TraversalRouteError) as error:
        print(f"ERROR: cell {cell}: {error}", file=sys.stderr)
        return 2
    try:
        inputs = _resolve(args.subject_dir, args.hemisphere, args.alg)
    except InputResolutionError as error:
        print(f"ERROR: cell {cell}: {error}", file=sys.stderr)
        return 2
    missing = [name for name, path in inputs.items() if path is None or not path.exists()]
    if missing:
        print(f"ERROR: cell {cell} missing inputs {missing}", file=sys.stderr)
        for name, path in inputs.items():
            print(f"  {name}: {path}", file=sys.stderr)
        return 2

    args.scratch.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    out_dir = args.results / cell
    refusal = _claim_unpublished_cell(out_dir)
    if refusal is not None:
        print(f"ERROR: {refusal}", file=sys.stderr)
        return 2

    scratch_tck = args.scratch / f"{cell}.tck"
    scratch_seeds = args.scratch / f"{cell}_seeds.csv"
    scratch_stats = args.scratch / f"{cell}_stats.txt"
    scratch_validation = args.scratch / f"{cell}_artifact_validation.json"

    argv, parameters = build_traversal_command(
        inputs=inputs,
        scratch_tck=scratch_tck,
        scratch_seeds=scratch_seeds,
        threads=args.threads,
        starts_per_voxel=args.starts_per_voxel,
    )
    rng_record = _p3.traversal_rng_record(
        subject=args.subject,
        hemisphere=args.hemisphere,
        registration_backend=args.alg,
        threads=args.threads,
    )
    run_environment = os.environ.copy()
    run_environment["MRTRIX_RNG_SEED"] = str(rng_record["stage_seed"])
    input_records = {name: _file_record(path) for name, path in inputs.items()}
    container_record = _file_record(Path(args.container))

    print(f"[cell] {cell}")
    print(f"[cell] MRTRIX_RNG_SEED={rng_record['stage_seed']}")
    print(f"[cell] argv: {' '.join(argv)}")
    started_utc = datetime.now(UTC).isoformat()
    started = time.monotonic()
    completed = subprocess.run(
        [args.runtime, "exec", args.container, *argv],
        cwd=args.scratch,
        capture_output=True,
        text=True,
        env=run_environment,
    )
    elapsed = time.monotonic() - started
    finished_utc = datetime.now(UTC).isoformat()

    record = {
        "schema_version": "neurosnake.traversal-cell.v2",
        "campaign": args.campaign,
        "policy": _p3.TRAVERSAL_POLICY,
        "cell": cell,
        "subject": args.subject,
        "hemisphere": args.hemisphere,
        "registration_backend": args.alg,
        "host": os.uname().nodename,
        "threads": args.threads,
        "source": source_identity,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "seconds": round(elapsed, 1),
        "returncode": completed.returncode,
        "argv": argv,
        "tckgen_mechanics": _p3.TRAVERSAL_TCKGEN_MECHANICS,
        "tckgen_parameters": parameters,
        "rng": rng_record,
        "inputs": input_records,
        "container": container_record,
        "stderr_tail": completed.stderr.strip().splitlines()[-12:],
    }

    if completed.returncode != 0:
        record["complete"] = False
        failure_path = _write_failure_record(args.results, cell, record)
        print(f"ERROR: tckgen failed for {cell} rc={completed.returncode}", file=sys.stderr)
        print(f"ERROR: failure provenance: {failure_path}", file=sys.stderr)
        for line in record["stderr_tail"]:
            print(f"  {line}", file=sys.stderr)
        return 1

    tckinfo = subprocess.run(
        [
            args.runtime,
            "exec",
            args.container,
            "tckinfo",
            str(scratch_tck),
            "-count",
        ],
        cwd=args.scratch,
        capture_output=True,
        text=True,
    )
    scratch_stats.write_text(tckinfo.stdout, encoding="utf-8")
    record["tckinfo_returncode"] = tckinfo.returncode
    record["tckinfo_stderr_tail"] = tckinfo.stderr.strip().splitlines()[-12:]
    if tckinfo.returncode:
        record["semantic_validation_error"] = (
            tckinfo.stderr.strip() or f"tckinfo exited {tckinfo.returncode}"
        )
        record["complete"] = False
        failure_path = _write_failure_record(args.results, cell, record)
        print(f"ERROR: tckinfo failed for {cell}", file=sys.stderr)
        print(f"ERROR: failure provenance: {failure_path}", file=sys.stderr)
        return 1
    try:
        semantic = validate_mrtrix_group(
            tck_paths=[scratch_tck],
            tckinfo_paths=[scratch_stats],
            seed_paths=[scratch_seeds],
            receipt_path=scratch_validation,
            identity={
                "campaign": args.campaign,
                "cell": cell,
                "subject": args.subject,
                "hemisphere": args.hemisphere,
                "registration_backend": args.alg,
                "tractography_type": "traversal",
            },
            allow_individual_zero=False,
        )
    except ArtifactValidationError as error:
        record["semantic_validation_error"] = str(error)
        record["complete"] = False
        failure_path = _write_failure_record(args.results, cell, record)
        print(f"ERROR: semantic validation failed for {cell}: {error}", file=sys.stderr)
        print(f"ERROR: failure provenance: {failure_path}", file=sys.stderr)
        return 1

    # Publish from scratch only after a clean exit, so a failed or killed run
    # never leaves a partial tractogram that looks complete.
    #
    # Scratch and the results store are different filesystems, so os.replace
    # cannot move between them (EXDEV). Copy to a temporary name in the
    # destination first, then rename within that filesystem, which keeps the
    # publish atomic: a reader never sees the final name until the bytes are
    # fully there.
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{cell}.incoming-", dir=args.results)
    )
    try:
        published = {
            "tck": (scratch_tck, temporary / f"{cell}.tck"),
            "seeds": (scratch_seeds, temporary / f"{cell}_seeds.csv"),
            "tckinfo": (scratch_stats, temporary / f"{cell}_stats.txt"),
            "artifact_validation": (
                scratch_validation,
                temporary / "artifact_validation.json",
            ),
        }
        for source, destination in published.values():
            shutil.move(str(source), str(destination))

        record["outputs"] = {
            role: _file_record(
                destination,
                published_path=out_dir / destination.name,
            )
            for role, (_, destination) in published.items()
        }
        record["semantic_validation"] = {
            "schema_version": semantic["schema_version"],
            "status": semantic["status"],
            "metrics": semantic["metrics"],
        }
        record["complete"] = True
        (temporary / "cell_provenance.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        normalize_shared_output_tree(temporary)
        temporary.replace(out_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(
        f"[cell] {cell} done in {record['seconds']}s, "
        f"tck={record['outputs']['tck']['size_bytes'] / 1e9:.2f} GB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
