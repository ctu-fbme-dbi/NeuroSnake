#!/usr/bin/env python3
"""Run post-analysis for one traversal tractogram without rewriting it.

Sequence, all for one subject x hemisphere x alg cell:

1. Read the tractogram SHA-256 that the completed cell recorded for itself, and
   hash the tractogram. Both must agree before anything else runs.
2. Validate the MRtrix container, record the report beside the bundle, and
   resolve the MRtrix commit: pinned when configured, discovered otherwise.
3. Run ``run_traversal_postanalysis.py``, then hash the tractogram
   again. Success writes ``tractogram_immutability.json`` (a declared output).
   Any failure writes the same record to ``failed/`` inside the evidence
   directory, which Snakemake does not treat as an output, and re-raises.

This script never runs ``tckgen``.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import UTC, datetime
import subprocess
import sys
from pathlib import Path

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.traversal_route import (  # noqa: E402
    FAILED_EVIDENCE_DIR,
    IMMUTABILITY_NAME,
    TraversalRouteError,
    assert_tractogram_unchanged,
    build_postanalysis_arguments,
    cell_tck_sha256,
    immutability_record,
    require_host_imports,
    resolve_mrtrix_commit,
    sha256_file,
    write_json,
)

# Fail with a readable message before the heavier imports of the post-analysis.
require_host_imports()

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = REPO_ROOT / "workflow" / "scripts" / "validate_fsl_container.py"
POSTANALYSIS = REPO_ROOT / "workflow" / "analyzes" / "run_traversal_postanalysis.py"


SUPERSEDED_DIR = "superseded"


def _run(argv: list[str], label: str) -> None:
    print(f"[traversal-postanalysis] {label}: {' '.join(argv)}", flush=True)
    completed = subprocess.run(argv, check=False)
    if completed.returncode:
        raise SystemExit(f"ERROR: {label} exited {completed.returncode}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject-dir", type=Path, required=True)
    parser.add_argument("--cell-dir", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--hemisphere", choices=("left", "right"), required=True)
    parser.add_argument("--alg", choices=("ants", "fsl", "fs"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--container", type=Path, required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--starts-per-voxel", type=int, required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--expected-mrtrix-commit", default=None)
    parser.add_argument("--target", action="append", default=[], metavar="ID=PATH")
    args = parser.parse_args(argv)

    cell = f"{args.subject}_{args.hemisphere}_{args.alg}"
    tck = args.cell_dir / f"{cell}.tck"
    evidence = args.evidence_dir
    evidence.mkdir(parents=True, exist_ok=True)
    validation = evidence / "container-validation.tsv"
    native_gate = evidence / "native_gate"
    failed_record = evidence / FAILED_EVIDENCE_DIR / IMMUTABILITY_NAME
    # A completed bundle (complete.json present) is never replaced, and its
    # evidence is never touched: refuse before anything is cleared.
    if (args.output_dir / "complete.json").exists():
        print(
            f"ERROR: refusing to replace completed traversal bundle {args.output_dir}",
            file=sys.stderr,
        )
        return 1
    # The native gate refuses an existing directory. Its contents are fully
    # regenerated on every attempt, so clearing a stale attempt is safe.
    if native_gate.exists():
        shutil.rmtree(native_gate)
    # The bundle writer refuses an existing output directory. Snakemake creates
    # the parent directory of the declared bundle files before the job starts,
    # so an EMPTY directory is expected and removed. On a rerun Snakemake
    # deletes only the declared files (complete.json, summary.json), so a
    # bundle without its completion receipt is a superseded attempt: it is
    # moved aside into the evidence directory, never deleted.
    if args.output_dir.is_dir() and not args.output_dir.is_symlink():
        if not any(args.output_dir.iterdir()):
            args.output_dir.rmdir()
        else:
            superseded = evidence / SUPERSEDED_DIR
            superseded.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            target = superseded / f"{args.output_dir.name}-{stamp}"
            args.output_dir.rename(target)
            print(f"[traversal-postanalysis] moved superseded bundle to {target}")

    cell_sha256: str | None = None
    before: str | None = None
    after: str | None = None
    succeeded = False
    try:
        # Compare against the cell's own record first, so a tractogram swapped
        # after the cell finished is refused before any analysis reads it.
        cell_sha256 = cell_tck_sha256(args.cell_dir / "cell_provenance.json")
        before = sha256_file(tck)
        if before != cell_sha256:
            raise TraversalRouteError(
                f"tractogram differs from the cell record before post-analysis: {tck}"
            )

        validator_argv = [sys.executable, str(VALIDATOR), "--runtime", args.runtime,
                          "--output", str(validation)]
        if args.expected_mrtrix_commit is not None:
            validator_argv += ["--expected-mrtrix", args.expected_mrtrix_commit]
        _run([*validator_argv, str(args.container)], "container-validation")

        commit = resolve_mrtrix_commit(args.expected_mrtrix_commit, validation)
        write_json(evidence / "mrtrix_commit.json", commit)
        print(f"[traversal-postanalysis] MRtrix commit {commit['commit']} ({commit['source']})")

        postanalysis_argv = build_postanalysis_arguments(
            subject_dir=str(args.subject_dir),
            cell_dir=str(args.cell_dir),
            subject=args.subject,
            hemisphere=args.hemisphere,
            alg=args.alg,
            output_dir=str(args.output_dir),
            native_gate_dir=str(native_gate),
            container=str(args.container),
            container_validation=str(validation),
            runtime=args.runtime,
            threads=args.threads,
            starts_per_voxel=args.starts_per_voxel,
            campaign=args.campaign,
            expected_source_commit=args.expected_source_commit,
            expected_mrtrix_commit=commit["commit"],
            target_specs=args.target,
        )
        _run([sys.executable, str(POSTANALYSIS), *postanalysis_argv[1:]], "postanalysis")
        after = sha256_file(tck)

        record = immutability_record(cell_sha256, before, after, tck_path=str(tck))
        # Raises before the declared record is written, so a changed tractogram
        # never leaves a passing record behind.
        assert_tractogram_unchanged(record)
        write_json(evidence / IMMUTABILITY_NAME, record)
        failed_record.unlink(missing_ok=True)
        succeeded = True
    except TraversalRouteError as error:
        # Evidence is written in `finally`; report the contract breach plainly.
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        if not succeeded:
            failure = immutability_record(cell_sha256, before, after, tck_path=str(tck))
            try:
                write_json(failed_record, failure)
            except OSError as write_error:
                # Never let an unwritable evidence path mask the original failure.
                print(f"WARNING: could not write {failed_record}: {write_error}", file=sys.stderr)

    print(f"[traversal-postanalysis] {cell}: tractogram sha256 matches the cell record")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
