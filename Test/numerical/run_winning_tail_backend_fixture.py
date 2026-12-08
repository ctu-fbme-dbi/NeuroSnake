#!/usr/bin/env python3
"""Execute the legacy two-compartment winning-tail classifier in local images.

This complements ``run_wta_backend_fixture.py`` by applying the live tail
contract to within-voxel probabilities: a candidate must meet the inclusive
effective threshold and lie strictly within ``1e-6`` of the row maximum; only
one candidate may survive. The fixture covers the production legacy label
domain (background plus two compartments), zero support, a two-way tie at a
permissive threshold, near ties, and the inclusive threshold boundary.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np

from run_wta_backend_fixture import (
    DEFAULT_FSL_CONTAINER,
    DEFAULT_MRTRIX_CONTAINER,
    ContainerRunner,
    _as_integer,
    _read_nifti,
    _sha256,
    _validate_paths,
)


DEFAULT_CASES = Path(__file__).with_name("winning_tail_cases.tsv")
TIE_TOLERANCE = 1e-6
N_CHANNELS = 2


@dataclass(frozen=True)
class TailCase:
    group: str
    threshold: float
    name: str
    channels: tuple[float, float]
    expected_label: int
    expected_candidates: tuple[int, int]
    expected_winner_count: int
    expected_unique_winner: int


@dataclass
class TailResult:
    labels: np.ndarray
    positive_total: np.ndarray
    ratios: np.ndarray
    candidates: np.ndarray
    winner_count: np.ndarray
    unique_winner: np.ndarray


def _load_cases(path: Path) -> list[TailCase]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    cases = []
    for row in rows:
        candidates = tuple(
            int(row[f"expected_candidate_{index}"])
            for index in range(1, N_CHANNELS + 1)
        )
        case = TailCase(
            group=row["group"],
            threshold=float(row["threshold"]),
            name=row["case"],
            channels=tuple(
                float(row[f"channel_{index}"]) for index in range(1, N_CHANNELS + 1)
            ),
            expected_label=int(row["expected_label"]),
            expected_candidates=candidates,
            expected_winner_count=int(row["expected_winner_count"]),
            expected_unique_winner=int(row["expected_unique_winner"]),
        )
        if sum(candidates) != case.expected_winner_count:
            raise ValueError(f"{case.name}: invalid expected candidate count")
        if int(case.expected_winner_count == 1) != case.expected_unique_winner:
            raise ValueError(f"{case.name}: invalid unique-winner expectation")
        encoded = (
            sum((index + 1) * value for index, value in enumerate(candidates))
            if case.expected_unique_winner
            else 0
        )
        if encoded != case.expected_label:
            raise ValueError(f"{case.name}: invalid expected tail label")
        cases.append(case)
    if not cases:
        raise ValueError(f"no winning-tail cases found in {path}")
    return cases


def _write_inputs(workdir: Path, cases: Sequence[TailCase]) -> list[Path]:
    raw = np.asarray([case.channels for case in cases], dtype=np.float32).T
    paths = []
    for index, channel in enumerate(raw, start=1):
        path = workdir / f"channel_{index}.nii.gz"
        nib.save(
            nib.Nifti1Image(channel.reshape((-1, 1, 1)), np.eye(4)),
            path,
        )
        paths.append(path)
    seed = np.ones((len(cases), 1, 1), dtype=np.float32)
    nib.save(nib.Nifti1Image(seed, np.eye(4)), workdir / "seed.nii.gz")
    return paths


def _read_stack(paths: Sequence[Path]) -> np.ndarray:
    return np.stack([_read_nifti(path) for path in paths], axis=0)


def _run_fsl(
    workdir: Path,
    raw: Sequence[Path],
    threshold: float,
    runner: ContainerRunner,
) -> TailResult:
    out = workdir / "fsl"
    out.mkdir()
    total = out / "total.nii.gz"
    positive = out / "positive.nii.gz"
    maximum = out / "maximum_ratio.nii.gz"
    count = out / "winner_count.nii.gz"
    unique = out / "unique.nii.gz"
    indexed = out / "indexed.nii.gz"
    sum_arguments = []
    for path in raw[1:]:
        sum_arguments.extend(("-add", path))
    runner("fslmaths", raw[0], *sum_arguments, total)
    runner("fslmaths", total, "-thr", 0, "-bin", positive)

    ratios = []
    for index, path in enumerate(raw, start=1):
        ratio = out / f"ratio_{index}.nii.gz"
        runner("fslmaths", path, "-div", total, "-mas", positive, ratio)
        ratios.append(ratio)
    max_arguments = []
    for path in ratios[1:]:
        max_arguments.extend(("-max", path))
    runner("fslmaths", ratios[0], *max_arguments, maximum)
    runner("fslmaths", raw[0], "-mul", 0, count)
    runner("fslmaths", raw[0], "-mul", 0, indexed)

    candidates = []
    for index, ratio in enumerate(ratios, start=1):
        passing = out / f"passing_{index}.nii.gz"
        is_max = out / f"is_max_{index}.nii.gz"
        candidate = out / f"candidate_{index}.nii.gz"
        runner("fslmaths", ratio, "-thr", threshold, "-bin", passing)
        runner(
            "fslmaths",
            ratio,
            "-sub",
            maximum,
            "-abs",
            "-thr",
            TIE_TOLERANCE,
            "-binv",
            is_max,
        )
        runner("fslmaths", passing, "-mul", is_max, candidate)
        runner("fslmaths", count, "-add", candidate, count)
        candidates.append(candidate)
    runner("fslmaths", count, "-uthr", 1, "-bin", unique)
    for index, candidate in enumerate(candidates, start=1):
        runner(
            "fslmaths",
            candidate,
            "-mul",
            unique,
            "-mul",
            index,
            "-add",
            indexed,
            indexed,
        )

    return TailResult(
        labels=_as_integer(_read_nifti(indexed), "FSL tail labels"),
        positive_total=_as_integer(_read_nifti(positive), "FSL tail support"),
        ratios=_read_stack(ratios),
        candidates=_as_integer(_read_stack(candidates), "FSL tail candidates"),
        winner_count=_as_integer(_read_nifti(count), "FSL tail winner count"),
        unique_winner=_as_integer(_read_nifti(unique), "FSL tail unique winner"),
    )


def _run_mrtrix(
    workdir: Path,
    raw_nifti: Sequence[Path],
    threshold: float,
    runner: ContainerRunner,
) -> TailResult:
    out = workdir / "mrtrix"
    readback = out / "readback"
    out.mkdir()
    readback.mkdir()
    raw = []
    for index, source in enumerate(raw_nifti, start=1):
        path = out / f"channel_{index}.mif"
        runner("mrconvert", source, path, "-force", "-quiet")
        raw.append(path)
    seed = out / "seed.mif"
    runner("mrconvert", workdir / "seed.nii.gz", seed, "-force", "-quiet")

    total = out / "total.mif"
    positive = out / "positive.mif"
    maximum = out / "maximum_ratio.mif"
    count = out / "winner_count.mif"
    unique = out / "unique.mif"
    indexed = out / "indexed.mif"
    runner("mrconvert", raw[0], total, "-force", "-quiet")
    for path in raw[1:]:
        runner("mrcalc", total, path, "-add", total, "-force", "-quiet")
    runner("mrcalc", total, 0, "-gt", seed, "-mult", positive, "-force", "-quiet")
    ratios = []
    for index, path in enumerate(raw, start=1):
        ratio = out / f"ratio_{index}.mif"
        runner(
            "mrcalc",
            positive,
            path,
            total,
            "-divide",
            0,
            "-if",
            ratio,
            "-force",
            "-quiet",
        )
        ratios.append(ratio)
    runner("mrconvert", ratios[0], maximum, "-force", "-quiet")
    for path in ratios[1:]:
        runner(
            "mrcalc", maximum, path, "-max", maximum, "-force", "-quiet"
        )
    runner("mrcalc", seed, 0, "-mult", count, "-force", "-quiet")
    runner("mrcalc", seed, 0, "-mult", indexed, "-force", "-quiet")

    candidates = []
    for index, ratio in enumerate(ratios, start=1):
        candidate = out / f"candidate_{index}.mif"
        runner(
            "mrcalc",
            ratio,
            threshold,
            "-ge",
            ratio,
            maximum,
            "-sub",
            "-abs",
            TIE_TOLERANCE,
            "-lt",
            "-mult",
            positive,
            "-mult",
            candidate,
            "-force",
            "-quiet",
        )
        runner("mrcalc", count, candidate, "-add", count, "-force", "-quiet")
        candidates.append(candidate)
    runner("mrcalc", count, 1, "-eq", unique, "-force", "-quiet")
    for index, candidate in enumerate(candidates, start=1):
        runner(
            "mrcalc",
            candidate,
            unique,
            "-mult",
            index,
            "-mult",
            indexed,
            "-add",
            indexed,
            "-force",
            "-quiet",
        )

    read_index = 0

    def read(path: Path) -> np.ndarray:
        nonlocal read_index
        read_index += 1
        destination = readback / f"{read_index:02d}_{path.stem}.nii.gz"
        runner("mrconvert", path, destination, "-force", "-quiet")
        return _read_nifti(destination)

    return TailResult(
        labels=_as_integer(read(indexed), "MRtrix tail labels"),
        positive_total=_as_integer(read(positive), "MRtrix tail support"),
        ratios=np.stack([read(path) for path in ratios]),
        candidates=_as_integer(
            np.stack([read(path) for path in candidates]),
            "MRtrix tail candidates",
        ),
        winner_count=_as_integer(read(count), "MRtrix tail winner count"),
        unique_winner=_as_integer(read(unique), "MRtrix tail unique winner"),
    )


def _expected(cases: Sequence[TailCase], threshold: float) -> TailResult:
    raw = np.asarray([case.channels for case in cases], dtype=np.float32).T
    total = raw.sum(axis=0)
    positive = total > 0
    ratios = np.divide(raw, total, out=np.zeros_like(raw), where=positive)
    maximum = ratios.max(axis=0)
    candidates = (
        (ratios >= threshold) & (np.abs(ratios - maximum) < TIE_TOLERANCE) & positive
    )
    count = candidates.sum(axis=0)
    unique = count == 1
    labels = sum(
        (index + 1) * (candidates[index] & unique) for index in range(N_CHANNELS)
    )
    return TailResult(
        labels=np.asarray(labels, dtype=np.int16),
        positive_total=positive.astype(np.int16),
        ratios=ratios,
        candidates=candidates.astype(np.int16),
        winner_count=count.astype(np.int16),
        unique_winner=unique.astype(np.int16),
    )


def _assert_result(
    name: str,
    actual: TailResult,
    expected: TailResult,
    cases: Sequence[TailCase],
) -> None:
    table_labels = np.asarray([case.expected_label for case in cases])
    table_candidates = np.asarray(
        [case.expected_candidates for case in cases], dtype=np.int16
    ).T
    table_count = np.asarray([case.expected_winner_count for case in cases])
    table_unique = np.asarray([case.expected_unique_winner for case in cases])
    checks = {
        "table labels": (actual.labels, table_labels),
        "table candidates": (actual.candidates, table_candidates),
        "table counts": (actual.winner_count, table_count),
        "table unique": (actual.unique_winner, table_unique),
        "reference labels": (actual.labels, expected.labels),
        "reference support": (actual.positive_total, expected.positive_total),
        "reference candidates": (actual.candidates, expected.candidates),
        "reference counts": (actual.winner_count, expected.winner_count),
        "reference unique": (actual.unique_winner, expected.unique_winner),
    }
    for description, (observed, wanted) in checks.items():
        if not np.array_equal(observed, wanted):
            raise AssertionError(
                f"{name} {description} mismatch: observed={observed.tolist()} "
                f"expected={wanted.tolist()}"
            )
    if not np.allclose(actual.ratios, expected.ratios, rtol=1e-6, atol=1e-7):
        raise AssertionError(f"{name} ratio maps disagree with reference arithmetic")
    if not set(np.unique(actual.labels)).issubset(set(range(N_CHANNELS + 1))):
        raise AssertionError(f"{name} emitted an undeclared tail label")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", default="apptainer")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--fsl-container", type=Path, default=DEFAULT_FSL_CONTAINER)
    parser.add_argument(
        "--mrtrix-container", type=Path, default=DEFAULT_MRTRIX_CONTAINER
    )
    args = parser.parse_args(argv)
    _validate_paths(
        args.runtime,
        args.cases,
        (args.fsl_container, args.mrtrix_container),
    )
    cases = _load_cases(args.cases)
    groups = []
    for group in dict.fromkeys(case.group for case in cases):
        grouped = [case for case in cases if case.group == group]
        thresholds = {case.threshold for case in grouped}
        if len(thresholds) != 1:
            raise ValueError(f"group {group!r} must have exactly one threshold")
        groups.append((group, grouped, thresholds.pop()))

    fsl_runner = ContainerRunner(args.runtime, args.fsl_container)
    mrtrix_runner = ContainerRunner(args.runtime, args.mrtrix_container)
    with tempfile.TemporaryDirectory(prefix="neurosnake-tail-numerical-") as tmp:
        root = Path(tmp)
        for group, grouped, threshold in groups:
            group_dir = root / group
            group_dir.mkdir()
            raw = _write_inputs(group_dir, grouped)
            expected = _expected(grouped, threshold)
            fsl = _run_fsl(group_dir, raw, threshold, fsl_runner)
            mrtrix = _run_mrtrix(group_dir, raw, threshold, mrtrix_runner)
            _assert_result(f"FSL/{group}", fsl, expected, grouped)
            _assert_result(f"MRtrix/{group}", mrtrix, expected, grouped)
            _assert_result(f"parity/{group}", fsl, mrtrix, grouped)

    print(
        json.dumps(
            {
                "status": "pass",
                "groups": {
                    group: {
                        "threshold": threshold,
                        "cases": [case.name for case in grouped],
                        "expected_labels": [case.expected_label for case in grouped],
                    }
                    for group, grouped, threshold in groups
                },
                "threshold_comparison": "inclusive",
                "tie_tolerance": TIE_TOLERANCE,
                "tie_comparison": "exclusive",
                "positive_total_comparison": ">0",
                "declared_labels": list(range(N_CHANNELS + 1)),
                "fsl_commands": fsl_runner.command_count,
                "mrtrix_commands": mrtrix_runner.command_count,
                "fsl_container": str(args.fsl_container.resolve()),
                "fsl_container_sha256": _sha256(args.fsl_container),
                "mrtrix_container": str(args.mrtrix_container.resolve()),
                "mrtrix_container_sha256": _sha256(args.mrtrix_container),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
