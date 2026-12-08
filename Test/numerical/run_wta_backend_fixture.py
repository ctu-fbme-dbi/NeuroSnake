#!/usr/bin/env python3
"""Execute compartment WTA arithmetic in configured local FSL/MRtrix images.

This is an explicit numerical integration fixture, not a source-text test.  It
uses the same operations and boundary conventions as the competitive CT/ST
rules:

* FSL positive support: total > 0 (``-thr 0 -bin``)
* MRtrix positive support: total > 0
* candidate equality: abs(raw - maximum) < tie tolerance (exclusive)
* ratio threshold: ratio >= minimum ratio (inclusive)
* final assignment: exactly one candidate; otherwise label 0

Run from the repository root with the environment declared by environment.yaml:

    conda run -n neurosnake python Test/numerical/run_wta_backend_fixture.py

The fixture deliberately includes a real label-3 winner as well as 1+2 and
1+2+3 ties.  This distinguishes a declared label 3 from the historical bug in
which summed tie candidates accidentally produced an undeclared label.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = Path(__file__).with_name("wta_three_channel_cases.tsv")
DEFAULT_FSL_CONTAINER = ROOT / "profiles/containers/fsl.sif"
DEFAULT_MRTRIX_CONTAINER = ROOT / "profiles/containers/mrtrix_with_fsl.sif"

TIE_TOLERANCE = 0.25
FSL_POSITIVE_TOTAL_THRESHOLD = 0.0
N_CHANNELS = 3


@dataclass(frozen=True)
class Case:
    group: str
    minimum_ratio: float
    name: str
    channels: tuple[float, float, float]
    expected_label: int
    expected_candidates: tuple[int, int, int]
    expected_winner_count: int
    expected_unique_winner: int


@dataclass
class BackendResult:
    labels: np.ndarray
    positive_total: np.ndarray
    winner_count: np.ndarray
    unique_winner: np.ndarray
    ratios: np.ndarray
    equality_masks: np.ndarray
    threshold_masks: np.ndarray
    candidates: np.ndarray
    final_masks: np.ndarray


class ContainerRunner:
    def __init__(self, runtime: str, container: Path) -> None:
        self.runtime = runtime
        self.container = container.resolve()
        self.command_count = 0

    def __call__(self, *command: object) -> None:
        argv = [
            self.runtime,
            "exec",
            str(self.container),
            *(str(part) for part in command),
        ]
        self.command_count += 1
        completed = subprocess.run(
            argv,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.returncode:
            message = [
                f"container command failed with exit code {completed.returncode}",
                f"command: {shlex.join(argv)}",
            ]
            if completed.stdout.strip():
                message.append(f"stdout:\n{completed.stdout.rstrip()}")
            if completed.stderr.strip():
                message.append(f"stderr:\n{completed.stderr.rstrip()}")
            raise RuntimeError("\n".join(message))


def _load_cases(path: Path) -> list[Case]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError(f"no fixture rows found in {path}")

    cases: list[Case] = []
    for row in rows:
        candidates = tuple(
            int(row[f"expected_candidate_{index}"])
            for index in range(1, N_CHANNELS + 1)
        )
        case = Case(
            group=row["group"],
            minimum_ratio=float(row["minimum_ratio"]),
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
            raise ValueError(f"{case.name}: candidate count disagrees with fixture")
        if int(case.expected_winner_count == 1) != case.expected_unique_winner:
            raise ValueError(f"{case.name}: unique-winner flag disagrees with fixture")
        encoded = (
            sum((index + 1) * value for index, value in enumerate(candidates))
            if case.expected_unique_winner
            else 0
        )
        if encoded != case.expected_label:
            raise ValueError(f"{case.name}: expected label disagrees with candidates")
        cases.append(case)
    return cases


def _write_inputs(workdir: Path, cases: Sequence[Case]) -> list[Path]:
    affine = np.eye(4, dtype=np.float64)
    raw = np.asarray([case.channels for case in cases], dtype=np.float32).T
    raw_paths: list[Path] = []
    for channel_index in range(N_CHANNELS):
        path = workdir / f"channel_{channel_index + 1}.nii.gz"
        image = nib.Nifti1Image(raw[channel_index].reshape((-1, 1, 1)), affine)
        image.set_data_dtype(np.float32)
        nib.save(image, path)
        raw_paths.append(path)

    seed = np.ones((len(cases), 1, 1), dtype=np.float32)
    seed_image = nib.Nifti1Image(seed, affine)
    seed_image.set_data_dtype(np.float32)
    nib.save(seed_image, workdir / "seed.nii.gz")
    return raw_paths


def _read_nifti(path: Path) -> np.ndarray:
    values = np.asarray(nib.load(path).get_fdata(dtype=np.float32)).reshape(-1)
    if not np.isfinite(values).all():
        raise AssertionError(f"non-finite values in {path}: {values!r}")
    return values


def _as_integer(values: np.ndarray, description: str) -> np.ndarray:
    rounded = np.rint(values)
    if not np.allclose(values, rounded, rtol=0.0, atol=1e-6):
        raise AssertionError(f"{description} is not integer-valued: {values!r}")
    return rounded.astype(np.int16)


def _stack(paths: Iterable[Path]) -> np.ndarray:
    return np.stack([_read_nifti(path) for path in paths], axis=0)


def _run_fsl(
    workdir: Path,
    raw_paths: Sequence[Path],
    minimum_ratio: float,
    runner: ContainerRunner,
) -> BackendResult:
    out = workdir / "fsl"
    out.mkdir()
    total = out / "total.nii.gz"
    maximum = out / "maximum.nii.gz"
    positive = out / "positive_total.nii.gz"
    winner_count = out / "winner_count.nii.gz"
    unique = out / "unique_winner.nii.gz"
    indexed = out / "indexed.nii.gz"

    runner("fslmaths", raw_paths[0], "-add", raw_paths[1], "-add", raw_paths[2], total)
    runner(
        "fslmaths", raw_paths[0], "-max", raw_paths[1], "-max", raw_paths[2], maximum
    )
    runner("fslmaths", total, "-thr", FSL_POSITIVE_TOTAL_THRESHOLD, "-bin", positive)
    runner("fslmaths", raw_paths[0], "-mul", 0, winner_count)
    runner("fslmaths", raw_paths[0], "-mul", 0, indexed)

    ratios: list[Path] = []
    equality_masks: list[Path] = []
    threshold_masks: list[Path] = []
    candidates: list[Path] = []
    for index, raw in enumerate(raw_paths, start=1):
        ratio = out / f"channel_{index}_ratio.nii.gz"
        equality = out / f"channel_{index}_eq.nii.gz"
        threshold = out / f"channel_{index}_thr.nii.gz"
        candidate = out / f"channel_{index}_candidate.nii.gz"
        runner("fslmaths", raw, "-div", total, "-mas", positive, ratio)
        runner(
            "fslmaths",
            raw,
            "-sub",
            maximum,
            "-abs",
            "-thr",
            TIE_TOLERANCE,
            "-binv",
            equality,
        )
        runner("fslmaths", ratio, "-thr", minimum_ratio, "-bin", threshold)
        runner("fslmaths", equality, "-mul", threshold, "-mul", positive, candidate)
        runner("fslmaths", winner_count, "-add", candidate, winner_count)
        ratios.append(ratio)
        equality_masks.append(equality)
        threshold_masks.append(threshold)
        candidates.append(candidate)

    runner("fslmaths", winner_count, "-uthr", 1, "-bin", unique)
    final_masks: list[Path] = []
    for index, candidate in enumerate(candidates, start=1):
        final = out / f"channel_{index}_final.nii.gz"
        runner("fslmaths", candidate, "-mul", unique, final)
        runner("fslmaths", final, "-mul", index, "-add", indexed, indexed)
        final_masks.append(final)

    return BackendResult(
        labels=_as_integer(_read_nifti(indexed), "FSL indexed labels"),
        positive_total=_as_integer(_read_nifti(positive), "FSL positive-total mask"),
        winner_count=_as_integer(_read_nifti(winner_count), "FSL winner count"),
        unique_winner=_as_integer(_read_nifti(unique), "FSL unique-winner mask"),
        ratios=_stack(ratios),
        equality_masks=_as_integer(_stack(equality_masks), "FSL equality masks"),
        threshold_masks=_as_integer(_stack(threshold_masks), "FSL threshold masks"),
        candidates=_as_integer(_stack(candidates), "FSL candidates"),
        final_masks=_as_integer(_stack(final_masks), "FSL final masks"),
    )


def _mrconvert_readback(path: Path, out: Path, runner: ContainerRunner) -> np.ndarray:
    runner("mrconvert", path, out, "-force", "-quiet")
    return _read_nifti(out)


def _run_mrtrix(
    workdir: Path,
    raw_niftis: Sequence[Path],
    minimum_ratio: float,
    runner: ContainerRunner,
) -> BackendResult:
    out = workdir / "mrtrix"
    readback = out / "readback"
    out.mkdir()
    readback.mkdir()

    raw_paths: list[Path] = []
    for index, raw_nifti in enumerate(raw_niftis, start=1):
        raw = out / f"channel_{index}.mif"
        runner("mrconvert", raw_nifti, raw, "-force", "-quiet")
        raw_paths.append(raw)
    seed = out / "seed.mif"
    runner("mrconvert", workdir / "seed.nii.gz", seed, "-force", "-quiet")

    total = out / "total.mif"
    maximum = out / "maximum.mif"
    positive = out / "positive_total.mif"
    winner_count = out / "winner_count.mif"
    unique = out / "unique_winner.mif"
    indexed = out / "indexed.mif"

    runner("mrconvert", raw_paths[0], total, "-force", "-quiet")
    runner("mrconvert", raw_paths[0], maximum, "-force", "-quiet")
    for raw in raw_paths[1:]:
        runner("mrcalc", total, raw, "-add", total, "-force", "-quiet")
        runner("mrcalc", maximum, raw, "-max", maximum, "-force", "-quiet")
    runner("mrcalc", total, 0, "-gt", seed, "-mult", positive, "-force", "-quiet")
    runner("mrcalc", seed, 0, "-mult", winner_count, "-force", "-quiet")
    runner("mrcalc", seed, 0, "-mult", indexed, "-force", "-quiet")

    ratios: list[Path] = []
    equality_masks: list[Path] = []
    threshold_masks: list[Path] = []
    candidates: list[Path] = []
    for index, raw in enumerate(raw_paths, start=1):
        ratio = out / f"channel_{index}_ratio.mif"
        equality = out / f"channel_{index}_eq.mif"
        threshold = out / f"channel_{index}_thr.mif"
        candidate = out / f"channel_{index}_candidate.mif"
        runner(
            "mrcalc",
            positive,
            raw,
            total,
            "-divide",
            0,
            "-if",
            ratio,
            "-force",
            "-quiet",
        )
        runner(
            "mrcalc",
            raw,
            maximum,
            "-subtract",
            "-abs",
            TIE_TOLERANCE,
            "-lt",
            equality,
            "-force",
            "-quiet",
        )
        runner(
            "mrcalc", ratio, minimum_ratio, "-ge", threshold, "-force", "-quiet"
        )
        runner(
            "mrcalc",
            equality,
            threshold,
            "-mult",
            positive,
            "-mult",
            candidate,
            "-force",
            "-quiet",
        )
        runner(
            "mrcalc", winner_count, candidate, "-add", winner_count, "-force", "-quiet"
        )
        ratios.append(ratio)
        equality_masks.append(equality)
        threshold_masks.append(threshold)
        candidates.append(candidate)

    runner("mrcalc", winner_count, 1, "-eq", unique, "-force", "-quiet")
    final_masks: list[Path] = []
    for index, candidate in enumerate(candidates, start=1):
        final = out / f"channel_{index}_final.mif"
        runner("mrcalc", candidate, unique, "-mult", final, "-force", "-quiet")
        runner(
            "mrcalc",
            final,
            index,
            "-mult",
            indexed,
            "-add",
            indexed,
            "-force",
            "-quiet",
        )
        final_masks.append(final)

    counter = 0

    def read(path: Path) -> np.ndarray:
        nonlocal counter
        counter += 1
        return _mrconvert_readback(
            path,
            readback / f"{counter:02d}_{path.stem}.nii.gz",
            runner,
        )

    return BackendResult(
        labels=_as_integer(read(indexed), "MRtrix indexed labels"),
        positive_total=_as_integer(read(positive), "MRtrix positive-total mask"),
        winner_count=_as_integer(read(winner_count), "MRtrix winner count"),
        unique_winner=_as_integer(read(unique), "MRtrix unique-winner mask"),
        ratios=np.stack([read(path) for path in ratios], axis=0),
        equality_masks=_as_integer(
            np.stack([read(path) for path in equality_masks], axis=0),
            "MRtrix equality masks",
        ),
        threshold_masks=_as_integer(
            np.stack([read(path) for path in threshold_masks], axis=0),
            "MRtrix threshold masks",
        ),
        candidates=_as_integer(
            np.stack([read(path) for path in candidates], axis=0),
            "MRtrix candidates",
        ),
        final_masks=_as_integer(
            np.stack([read(path) for path in final_masks], axis=0),
            "MRtrix final masks",
        ),
    )


def _assert_equal(
    description: str,
    actual: np.ndarray,
    expected: np.ndarray,
    cases: Sequence[Case],
) -> None:
    if np.array_equal(actual, expected):
        return
    if actual.ndim == 1:
        bad_voxels = np.flatnonzero(actual != expected)
    else:
        bad_voxels = np.unique(np.argwhere(actual != expected)[:, -1])
    details = ", ".join(
        f"{cases[index].name}: actual={np.asarray(actual)[..., index].tolist()} "
        f"expected={np.asarray(expected)[..., index].tolist()}"
        for index in bad_voxels
    )
    raise AssertionError(f"{description} mismatch ({details})")


def _expected_arrays(
    cases: Sequence[Case], minimum_ratio: float
) -> dict[str, np.ndarray]:
    raw = np.asarray([case.channels for case in cases], dtype=np.float32).T
    total = raw.sum(axis=0)
    positive = total > 0
    ratios = np.divide(raw, total, out=np.zeros_like(raw), where=positive)
    maximum = raw.max(axis=0)
    equality = np.abs(raw - maximum) < TIE_TOLERANCE
    threshold = ratios >= minimum_ratio
    candidates = equality & threshold & positive
    winner_count = candidates.sum(axis=0)
    unique = winner_count == 1
    final_masks = candidates & unique
    labels = sum(
        (index + 1) * final_masks[index].astype(np.int16) for index in range(N_CHANNELS)
    )
    return {
        "positive": positive.astype(np.int16),
        "ratios": ratios,
        "equality": equality.astype(np.int16),
        "threshold": threshold.astype(np.int16),
        "candidates": candidates.astype(np.int16),
        "winner_count": winner_count.astype(np.int16),
        "unique": unique.astype(np.int16),
        "final_masks": final_masks.astype(np.int16),
        "labels": labels,
    }


def _validate_result(
    backend: str,
    result: BackendResult,
    expected: dict[str, np.ndarray],
    cases: Sequence[Case],
) -> None:
    table_labels = np.asarray([case.expected_label for case in cases], dtype=np.int16)
    table_candidates = np.asarray(
        [case.expected_candidates for case in cases], dtype=np.int16
    ).T
    table_counts = np.asarray(
        [case.expected_winner_count for case in cases], dtype=np.int16
    )
    table_unique = np.asarray(
        [case.expected_unique_winner for case in cases], dtype=np.int16
    )

    _assert_equal(f"{backend} table labels", result.labels, table_labels, cases)
    _assert_equal(
        f"{backend} table candidates", result.candidates, table_candidates, cases
    )
    _assert_equal(
        f"{backend} table winner counts", result.winner_count, table_counts, cases
    )
    _assert_equal(
        f"{backend} table unique winners", result.unique_winner, table_unique, cases
    )
    _assert_equal(
        f"{backend} positive support",
        result.positive_total,
        expected["positive"],
        cases,
    )
    _assert_equal(
        f"{backend} equality masks", result.equality_masks, expected["equality"], cases
    )
    _assert_equal(
        f"{backend} threshold masks",
        result.threshold_masks,
        expected["threshold"],
        cases,
    )
    _assert_equal(
        f"{backend} candidates", result.candidates, expected["candidates"], cases
    )
    _assert_equal(
        f"{backend} winner counts", result.winner_count, expected["winner_count"], cases
    )
    _assert_equal(
        f"{backend} unique winners", result.unique_winner, expected["unique"], cases
    )
    _assert_equal(
        f"{backend} final masks", result.final_masks, expected["final_masks"], cases
    )
    _assert_equal(f"{backend} labels", result.labels, expected["labels"], cases)
    if not np.allclose(result.ratios, expected["ratios"], rtol=1e-6, atol=1e-7):
        raise AssertionError(f"{backend} ratios disagree with the reference arithmetic")

    allowed_labels = set(range(N_CHANNELS + 1))
    observed_labels = set(int(value) for value in np.unique(result.labels))
    undeclared = observed_labels.difference(allowed_labels)
    if undeclared:
        raise AssertionError(
            f"{backend} emitted undeclared labels: {sorted(undeclared)}"
        )


def _assert_backend_parity(
    fsl: BackendResult,
    mrtrix: BackendResult,
    cases: Sequence[Case],
) -> None:
    for field in (
        "labels",
        "positive_total",
        "winner_count",
        "unique_winner",
        "equality_masks",
        "threshold_masks",
        "candidates",
        "final_masks",
    ):
        _assert_equal(
            f"backend parity for {field}",
            getattr(fsl, field),
            getattr(mrtrix, field),
            cases,
        )
    if not np.allclose(fsl.ratios, mrtrix.ratios, rtol=1e-6, atol=1e-7):
        raise AssertionError("backend parity mismatch for ratio maps")


def _validate_paths(runtime: str, cases: Path, containers: Sequence[Path]) -> None:
    if shutil.which(runtime) is None:
        raise FileNotFoundError(f"container runtime not found on PATH: {runtime}")
    if not cases.is_file():
        raise FileNotFoundError(f"fixture table not found: {cases}")
    for container in containers:
        if not container.is_file():
            raise FileNotFoundError(f"container image not found: {container}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        ratios = {case.minimum_ratio for case in grouped}
        if len(ratios) != 1:
            raise ValueError(f"group {group!r} must have exactly one minimum ratio")
        groups.append((group, grouped, ratios.pop()))

    fsl_runner = ContainerRunner(args.runtime, args.fsl_container)
    mrtrix_runner = ContainerRunner(args.runtime, args.mrtrix_container)
    with tempfile.TemporaryDirectory(prefix="neurosnake-wta-numerical-") as tmp:
        root = Path(tmp)
        for group, grouped, minimum_ratio in groups:
            workdir = root / group
            workdir.mkdir()
            expected = _expected_arrays(grouped, minimum_ratio)
            table_candidates = np.asarray(
                [case.expected_candidates for case in grouped], dtype=np.int16
            ).T
            _assert_equal(
                f"{group} fixture candidate contract",
                table_candidates,
                expected["candidates"],
                grouped,
            )
            raw_paths = _write_inputs(workdir, grouped)
            fsl_result = _run_fsl(
                workdir, raw_paths, minimum_ratio, fsl_runner
            )
            mrtrix_result = _run_mrtrix(
                workdir, raw_paths, minimum_ratio, mrtrix_runner
            )

            _validate_result(f"FSL/{group}", fsl_result, expected, grouped)
            _validate_result(f"MRtrix/{group}", mrtrix_result, expected, grouped)
            _assert_backend_parity(fsl_result, mrtrix_result, grouped)

    summary = {
        "status": "pass",
        "groups": {
            group: {
                "minimum_ratio": minimum_ratio,
                "cases": [case.name for case in grouped],
                "expected_labels": [case.expected_label for case in grouped],
            }
            for group, grouped, minimum_ratio in groups
        },
        "tie_tolerance": TIE_TOLERANCE,
        "tie_comparison": "exclusive",
        "ratio_comparison": "inclusive",
        "fsl_positive_total_threshold": FSL_POSITIVE_TOTAL_THRESHOLD,
        "fsl_positive_total_comparison": ">0",
        "mrtrix_positive_total_comparison": ">0",
        "fsl_container": str(args.fsl_container.resolve()),
        "fsl_container_sha256": _sha256(args.fsl_container),
        "mrtrix_container": str(args.mrtrix_container.resolve()),
        "mrtrix_container_sha256": _sha256(args.mrtrix_container),
        "fsl_commands": fsl_runner.command_count,
        "mrtrix_commands": mrtrix_runner.command_count,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
