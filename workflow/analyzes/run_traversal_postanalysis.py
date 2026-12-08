#!/usr/bin/env python3
"""Build one verified traversal/first-entry map bundle."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from p3prod.constants import (  # noqa: E402
    DYNAMIC_TARGET_CONTRACT,
    FROZEN_TARGET_CONTRACT,
    STARTS_PER_VOXEL,
    TARGET_CONTRACTS,
    TARGET_IDS,
    AnalysisError,
)
from neurosnake.errors import PreflightError  # noqa: E402
from neurosnake.inputs import resolve_exactly_one  # noqa: E402
from neurosnake.source_identity import read_release_version  # noqa: E402
from neurosnake.traversal_exclusion_gate import (  # noqa: E402
    run_native_exclusion_gate,
)
from neurosnake.traversal_postanalysis import (  # noqa: E402
    analyze_traversal,
    verify_traversal_bundle,
    write_traversal_outputs,
)


def _one(directory: Path, pattern: str, role: str) -> Path:
    try:
        return resolve_exactly_one(directory, pattern, role=role)
    except PreflightError as error:
        raise AnalysisError(str(error)) from error


def _targets(subject_dir: Path, hemisphere: str, backend: str) -> dict[str, str]:
    suffix = "L" if hemisphere == "left" else "R"
    directory = subject_dir / "masks_dwi" / f"target_{hemisphere}" / "thalamus"
    pattern = re.compile(
        rf"^mask_(?P<target>[A-Za-z0-9._-]+)_{suffix}_from_mni_in_DWI_"
        rf"{backend}_thr\.nii\.gz$"
    )
    found: dict[str, str] = {}
    if not directory.is_dir():
        raise AnalysisError(f"target directory is absent: {directory}")
    for candidate in sorted(directory.iterdir()):
        match = pattern.fullmatch(candidate.name)
        if match is None:
            continue
        target = match.group("target")
        if target in found:
            raise AnalysisError(f"duplicate target {target!r} in {directory}")
        found[target] = str(candidate)
    if set(found) != set(TARGET_IDS):
        raise AnalysisError(
            f"target inventory differs; missing={sorted(set(TARGET_IDS) - set(found))}, "
            f"extra={sorted(set(found) - set(TARGET_IDS))}"
        )
    return {target: found[target] for target in TARGET_IDS}


def _dynamic_targets(specs: list[str]) -> dict[str, str]:
    """Parse repeated ID=PATH options, preserving the declared order."""

    found: dict[str, str] = {}
    for spec in specs:
        target, separator, path = spec.partition("=")
        if not separator or not target or not path:
            raise AnalysisError(f"--target must be ID=PATH, got {spec!r}")
        # A dict would silently keep the last duplicate, so reject it here.
        if target in found:
            raise AnalysisError(f"duplicate --target id {target!r}")
        found[target] = path
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subject-dir", type=Path, required=True)
    parser.add_argument(
        "--target-subject-dir",
        type=Path,
        help=(
            "Optional subject tree providing registered target masks. The main "
            "--subject-dir continues to provide the producer-pinned FOD, seed, "
            "and exclusion inputs. Defaults to --subject-dir."
        ),
    )
    parser.add_argument("--cell-dir", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--hemisphere", choices=("left", "right"), required=True)
    parser.add_argument("--alg", choices=("ants", "fsl", "fs"), required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--expected-traversal-source-commit", required=True)
    parser.add_argument("--expected-mrtrix-commit", required=True)
    parser.add_argument(
        "--analysis-campaign",
        required=True,
        help="Identity recorded for this target-classification campaign.",
    )
    parser.add_argument(
        "--expected-cell-campaign",
        required=True,
        help="Campaign that the traversal cell provenance must record.",
    )
    parser.add_argument("--container", type=Path, required=True)
    parser.add_argument("--container-validation", type=Path, required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--native-gate-dir", type=Path, required=True)
    parser.add_argument("--native-gate-threads", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--classification-worker-processes", type=int, default=0
    )
    parser.add_argument("--classification-batch-size", type=int, default=256)
    parser.add_argument("--progress-interval-tracks", type=int, default=0)
    parser.add_argument(
        "--target-contract",
        choices=TARGET_CONTRACTS,
        default=FROZEN_TARGET_CONTRACT,
        help=(
            "frozen-thalamus uses the seven discovered thalamus targets; dynamic "
            "takes the ordered --target list."
        ),
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="Dynamic contract only: one target mask, repeated in declared order.",
    )
    parser.add_argument("--starts-per-voxel", type=int, default=STARTS_PER_VOXEL)
    args = parser.parse_args(argv)
    if args.target_contract == DYNAMIC_TARGET_CONTRACT and not args.target:
        parser.error("--target-contract dynamic requires at least one --target")
    if args.target_contract == FROZEN_TARGET_CONTRACT and args.target:
        parser.error("--target is only valid with --target-contract dynamic")
    if args.target_contract == DYNAMIC_TARGET_CONTRACT and args.target_subject_dir:
        parser.error(
            "--target-subject-dir is only valid with --target-contract frozen-thalamus"
        )

    cell = f"{args.subject}_{args.hemisphere}_{args.alg}"
    try:
        seed = _one(
            args.subject_dir / "masks_dwi" / "seed_masks",
            f"seed_{args.hemisphere}_from_mni_in_DWI_{args.alg}_corrected.nii.gz",
            "seed mask",
        )
        exclusion = _one(
            args.subject_dir / "masks_dwi" / "exclusion_masks",
            f"exclusion_in_DWI_{args.alg}.nii.gz",
            "exclusion mask",
        )
        fod = _one(
            args.subject_dir / "fod",
            "wm_fod_norm.mif",
            "white-matter FOD",
        )
        if args.target_contract == DYNAMIC_TARGET_CONTRACT:
            targets = _dynamic_targets(args.target)
        else:
            targets = _targets(
                args.target_subject_dir or args.subject_dir,
                args.hemisphere,
                args.alg,
            )
        tck = _one(args.cell_dir, f"{cell}.tck", "traversal TCK")
        print(
            f"[post-stage] {cell}: native_exclusion_gate starting",
            file=sys.stderr,
            flush=True,
        )
        native_gate = run_native_exclusion_gate(
            runtime=args.runtime,
            container_path=args.container,
            container_validation_path=args.container_validation,
            expected_mrtrix_commit=args.expected_mrtrix_commit,
            tck_path=tck,
            exclusion_mask_path=exclusion,
            output_dir=args.native_gate_dir,
            threads=args.native_gate_threads,
        )
        print(
            f"[post-stage] {cell}: native_exclusion_gate complete; "
            "classification starting",
            file=sys.stderr,
            flush=True,
        )
        result = analyze_traversal(
            fod_path=str(fod),
            tck_path=str(tck),
            seeds_path=str(
                _one(args.cell_dir, f"{cell}_seeds.csv", "accepted-seed ledger")
            ),
            tckinfo_path=str(
                _one(args.cell_dir, f"{cell}_stats.txt", "tckinfo record")
            ),
            artifact_validation_path=str(
                _one(args.cell_dir, "artifact_validation.json", "artifact validation")
            ),
            cell_provenance_path=str(
                _one(args.cell_dir, "cell_provenance.json", "cell provenance")
            ),
            seed_mask_path=str(seed),
            exclusion_mask_path=str(exclusion),
            target_paths=targets,
            identity={
                "subject": args.subject,
                "hemisphere": args.hemisphere,
                "registration_backend": args.alg,
            },
            source_commit=args.expected_source_commit,
            traversal_source_commit=args.expected_traversal_source_commit,
            expected_mrtrix_commit=args.expected_mrtrix_commit,
            native_exclusion_gate=native_gate,
            traversal_release_version=read_release_version(
                Path(__file__).resolve().parents[2]
            ),
            analysis_campaign=args.analysis_campaign,
            expected_cell_campaign=args.expected_cell_campaign,
            target_contract=args.target_contract,
            starts_per_voxel=args.starts_per_voxel,
            classification_worker_processes=(
                args.classification_worker_processes
            ),
            classification_batch_size=args.classification_batch_size,
            progress_interval_tracks=args.progress_interval_tracks,
        )
        print(
            f"[post-stage] {cell}: classification complete; "
            "atomic_publication starting",
            file=sys.stderr,
            flush=True,
        )
        write_traversal_outputs(result, args.output_dir)
        print(
            f"[post-stage] {cell}: atomic_publication complete; "
            "bundle_verification starting",
            file=sys.stderr,
            flush=True,
        )
        summary = verify_traversal_bundle(args.output_dir)
    except (AnalysisError, OSError, ValueError) as error:
        print(f"ERROR: {cell}: {error}", file=sys.stderr)
        return 1

    traversal = summary["estimators"]["traversal"]
    print(
        f"[post] {cell}: tracks={summary['track_count']} "
        f"reach_any={traversal['reach_any']} "
        f"multi_hit_excess={traversal['multi_hit_excess']}"
    )
    print(f"[post] verified {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
