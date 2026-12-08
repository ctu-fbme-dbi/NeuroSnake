"""Command-line interface for one production P3 post-analysis unit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .analysis import analyze_p3
from .constants import (
    DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM,
    AnalysisError,
    FROZEN_TARGET_CONTRACT,
    TARGET_CONTRACTS,
    TARGET_IDS,
)
from .output import write_outputs


def _target(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("target must be ID=PATH")
    target_id, path = value.split("=", 1)
    if not target_id or not path:
        raise argparse.ArgumentTypeError("target must be ID=PATH")
    return target_id, path


def _edges(value: str) -> list[float]:
    try:
        edges = [float(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "histogram edges must be comma-separated numbers"
        ) from exc
    if len(edges) < 2:
        raise argparse.ArgumentTypeError(
            "at least two histogram edges are required"
        )
    return edges


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Stream one P3 TCK and output-seeds ledger into seed-voxel maps. "
            "This command does not run tractography."
        )
    )
    result.add_argument("--tck", required=True)
    result.add_argument("--seeds", required=True)
    result.add_argument("--seed-mask", required=True)
    result.add_argument("--midline-mask", required=True)
    result.add_argument(
        "--target-contract",
        choices=TARGET_CONTRACTS,
        default=FROZEN_TARGET_CONTRACT,
        help=(
            "Keep frozen-thalamus for the validated seven-target P3 contract; "
            "use dynamic only for an explicitly ordered non-thalamus channel set."
        ),
    )
    result.add_argument(
        "--target",
        action="append",
        type=_target,
        required=True,
        metavar="ID=PATH",
        help=(
            "Repeat exactly once for each of: " + ", ".join(TARGET_IDS)
        ),
    )
    result.add_argument(
        "--length-histogram-edges-mm",
        type=_edges,
        required=True,
        help=(
            "Frozen comma-separated descriptive bin edges starting at zero; "
            "the last edge begins the overflow bin"
        ),
    )
    result.add_argument("--output-dir", required=True)
    result.add_argument("--max-voxel-step", type=float, default=0.25)
    result.add_argument("--tracking-step-mm", type=float, default=0.5)
    result.add_argument(
        "--seed-vertex-tolerance-mm", type=float, default=1.0e-3
    )
    result.add_argument(
        "--seed-mask-boundary-tolerance-mm",
        type=float,
        default=DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM,
    )
    result.add_argument(
        "--core-tie-tolerance-mm", type=float, default=1.0e-9
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    targets: dict[str, str] = {}
    for target_id, path in arguments.target:
        if target_id in targets:
            raise AnalysisError(f"duplicate --target ID: {target_id}")
        targets[target_id] = path
    analysis = analyze_p3(
        tck_path=arguments.tck,
        seeds_path=arguments.seeds,
        seed_mask_path=arguments.seed_mask,
        midline_mask_path=arguments.midline_mask,
        target_paths=targets,
        target_contract=arguments.target_contract,
        length_histogram_edges_mm=arguments.length_histogram_edges_mm,
        max_voxel_step=arguments.max_voxel_step,
        tracking_step_mm=arguments.tracking_step_mm,
        seed_vertex_tolerance_mm=arguments.seed_vertex_tolerance_mm,
        seed_mask_boundary_tolerance_mm=(
            arguments.seed_mask_boundary_tolerance_mm
        ),
        core_tie_tolerance_mm=arguments.core_tie_tolerance_mm,
    )
    output = write_outputs(analysis, arguments.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(Path(output)),
                "track_count": analysis.metadata["track_count"],
                "declared_seed_voxel_count": len(analysis.seed_voxels),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
