#!/usr/bin/env python3
"""
export_results_nifti.py — Convert interesting tractography .mif results to .nii.gz.

Many downstream consumers (ITK-SNAP viewing, montage rendering, overlap metrics)
prefer a single NIfTI format.  This is a thin wrapper around MRtrix's `mrconvert`
that picks out the "interesting" result maps in a results directory and exports
each one to `<results-dir>/<out-subdir>/<stem>.nii.gz`.

Usage
-----
    python export_results_nifti.py --results-dir <dir>
    python export_results_nifti.py --results-dir <dir> --patterns "*parcellation*.mif,wta_max_final.mif"
    python export_results_nifti.py --results-dir <dir> --out-subdir nifti

Behaviour
---------
  * Matches .mif files against any of the comma-separated --patterns globs.
  * Converts each match with `mrconvert <in> <out> -force -quiet`.
  * Skips conversion when the output already exists and is newer than the input.
  * Prints a summary table (input → output, status converted/skipped/error).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_PATTERNS = (
    "*parcellation*.mif,"
    "wta_max_final.mif,"
    "density_*_seeded.mif,"
    "*_compartments_indexed_voxels.mif"
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--results-dir",
        required=True,
        metavar="DIR",
        help="Directory containing the .mif result files to convert.",
    )
    p.add_argument(
        "--patterns",
        default=DEFAULT_PATTERNS,
        metavar="GLOBS",
        help="Comma-separated glob patterns selecting which .mif files to convert.",
    )
    p.add_argument(
        "--out-subdir",
        default="nifti",
        metavar="NAME",
        help="Sub-directory (under --results-dir) to write the .nii.gz files into.",
    )
    return p.parse_args()


def _discover(results_dir: Path, patterns: list[str]) -> list[Path]:
    """Return a sorted, de-duplicated list of .mif files matching any pattern."""
    matched: set[Path] = set()
    for pat in patterns:
        for path in results_dir.glob(pat):
            if path.is_file() and path.suffix == ".mif":
                matched.add(path)
    return sorted(matched)


def _needs_conversion(in_path: Path, out_path: Path) -> bool:
    """True if the output is missing or older than the input."""
    if not out_path.exists():
        return True
    return out_path.stat().st_mtime < in_path.stat().st_mtime


def main() -> None:
    args = _parse_args()

    if shutil.which("mrconvert") is None:
        sys.exit(
            "[ERROR] `mrconvert` not found on PATH. "
            "MRtrix must be installed/loaded to run this exporter."
        )

    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        sys.exit(f"[ERROR] results-dir is not a directory: {results_dir}")

    patterns = [p.strip() for p in args.patterns.split(",") if p.strip()]
    if not patterns:
        sys.exit("[ERROR] no patterns provided.")

    out_dir = results_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = _discover(results_dir, patterns)
    if not inputs:
        print(f"No .mif files matched patterns {patterns} in {results_dir}")
        return

    results: list[tuple[str, str, str]] = []
    for in_path in inputs:
        out_path = out_dir / (in_path.stem + ".nii.gz")
        if not _needs_conversion(in_path, out_path):
            results.append((in_path.name, out_path.name, "skipped (up-to-date)"))
            continue
        proc = subprocess.run(
            ["mrconvert", str(in_path), str(out_path), "-force", "-quiet"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            results.append((in_path.name, out_path.name, "converted"))
        else:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            msg = err[-1] if err else f"exit {proc.returncode}"
            results.append((in_path.name, out_path.name, f"ERROR: {msg}"))

    # ── Summary table ───────────────────────────────────────────────────────
    in_w = max(len("INPUT"), max(len(r[0]) for r in results))
    out_w = max(len("OUTPUT"), max(len(r[1]) for r in results))

    print(f"\nResults dir : {results_dir}")
    print(f"Output dir  : {out_dir}\n")
    print(f"  {'INPUT':<{in_w}}  →  {'OUTPUT':<{out_w}}  STATUS")
    print(f"  {'-' * in_w}     {'-' * out_w}  {'-' * 6}")
    n_conv = n_skip = n_err = 0
    for src, dst, status in results:
        print(f"  {src:<{in_w}}  →  {dst:<{out_w}}  {status}")
        if status.startswith("converted"):
            n_conv += 1
        elif status.startswith("skipped"):
            n_skip += 1
        else:
            n_err += 1
    print(
        f"\n{len(results)} file(s): "
        f"{n_conv} converted, {n_skip} skipped, {n_err} error(s)."
    )

    if n_err:
        sys.exit(1)


if __name__ == "__main__":
    main()
