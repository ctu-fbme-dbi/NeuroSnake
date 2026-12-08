#!/usr/bin/env python3
"""
Concatenate HCP multi-run DWI acquisitions into a single NeuroSnake input series.

HCP "unprocessed" diffusion data ships as several acquisitions per phase-encoding
direction (e.g. LR_dir95, LR_dir96, LR_dir97 and the matching RL_dir9*). NeuroSnake's
custom input layout expects ONE file per direction named after the configured stem
(e.g. LR.nii.gz / RL.nii.gz plus .bval / .bvec). This script merges the per-run
files into that single series.

It is deliberately standalone: it shells out to `fslmerge` for the NIfTI volumes
and concatenates the .bval / .bvec text files itself. It does not import or depend
on Snakemake or the pipeline in any way — run it once before launching NeuroSnake.

For each phase it writes (into the same base directory by default):
    <base>/<phase>.nii.gz      (fslmerge -t of the per-run volumes, in run order)
    <base>/<phase>.bval        (single row, runs concatenated left-to-right)
    <base>/<phase>.bvec        (3 rows, runs concatenated left-to-right)

Example:
    python3 scripts/concat_hcp_dwi.py /data/study/input/sub-01/base
    python3 scripts/concat_hcp_dwi.py /data/study/input/sub-01/base --phases LR RL --force
    python3 scripts/concat_hcp_dwi.py /data/study/input/sub-01/base --dry-run

Requires `fslmerge` on PATH (FSL install or the fsl.sif container's bin).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def natural_run_key(path: Path) -> tuple:
    """Sort per-run files by the trailing integer (dir95 < dir96 < dir97)."""
    nums = re.findall(r"(\d+)", path.name)
    return (int(nums[-1]) if nums else 0, path.name)


def find_runs(base: Path, phase: str) -> list[Path]:
    """All <phase>_*.nii.gz runs, excluding an already-merged <phase>.nii.gz."""
    runs = [
        p
        for p in base.glob(f"{phase}_*.nii.gz")
        if p.name != f"{phase}.nii.gz"
    ]
    return sorted(runs, key=natural_run_key)


def read_columns(path: Path) -> list[list[str]]:
    """Read a whitespace-delimited bval/bvec file as a list of row-token-lists."""
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(line.split())
    return rows


def concat_bval(run_stems: list[Path], out_path: Path) -> int:
    """Concatenate single-row .bval files; return total volume count."""
    merged: list[str] = []
    for stem in run_stems:
        rows = read_columns(stem.with_suffix(".bval"))
        if len(rows) != 1:
            raise ValueError(f"{stem.with_suffix('.bval')}: expected 1 row, got {len(rows)}")
        merged.extend(rows[0])
    out_path.write_text(" ".join(merged) + "\n")
    return len(merged)


def concat_bvec(run_stems: list[Path], out_path: Path) -> int:
    """Concatenate 3-row .bvec files left-to-right; return total volume count."""
    merged: list[list[str]] = [[], [], []]
    for stem in run_stems:
        rows = read_columns(stem.with_suffix(".bvec"))
        if len(rows) != 3:
            raise ValueError(f"{stem.with_suffix('.bvec')}: expected 3 rows, got {len(rows)}")
        for i in range(3):
            merged[i].extend(rows[i])
    widths = {len(r) for r in merged}
    if len(widths) != 1:
        raise ValueError(f"{out_path}: inconsistent bvec row lengths {widths}")
    out_path.write_text("\n".join(" ".join(r) for r in merged) + "\n")
    return widths.pop()


def fslmerge(out_nii: Path, runs: list[Path], dry_run: bool) -> None:
    # fslmerge derives the .nii.gz extension from FSLOUTPUTTYPE; pass the stem.
    cmd = ["fslmerge", "-t", str(out_nii.with_suffix("").with_suffix(""))] + [str(r) for r in runs]
    print("  $ " + " ".join(cmd))
    if dry_run:
        return
    env = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ")
    subprocess.run(cmd, check=True, env=env)


def process_phase(base: Path, phase: str, force: bool, dry_run: bool) -> None:
    runs = find_runs(base, phase)
    if not runs:
        print(f"[{phase}] no runs found ({phase}_*.nii.gz) in {base} — skipping")
        return

    out_nii = base / f"{phase}.nii.gz"
    out_bval = base / f"{phase}.bval"
    out_bvec = base / f"{phase}.bvec"
    run_stems = [r.with_suffix("").with_suffix("") for r in runs]

    print(f"[{phase}] {len(runs)} runs: {', '.join(r.name for r in runs)}")
    existing = [p for p in (out_nii, out_bval, out_bvec) if p.exists()]
    if existing and not force:
        print(f"[{phase}] outputs already exist ({', '.join(p.name for p in existing)}); "
              f"use --force to overwrite — skipping")
        return

    fslmerge(out_nii, runs, dry_run)
    if dry_run:
        n_bval = sum(len(read_columns(s.with_suffix(".bval"))[0]) for s in run_stems)
        print(f"[{phase}] would write {out_bval.name} / {out_bvec.name} ({n_bval} volumes)")
        return

    n_bval = concat_bval(run_stems, out_bval)
    n_bvec = concat_bvec(run_stems, out_bvec)
    if n_bval != n_bvec:
        raise ValueError(f"[{phase}] bval ({n_bval}) and bvec ({n_bvec}) volume counts differ")
    print(f"[{phase}] wrote {out_nii.name}, {out_bval.name}, {out_bvec.name} "
          f"({n_bval} volumes total)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path,
                        help="Base directory holding the per-run files "
                             "(e.g. /data/study/input/sub-01/base).")
    parser.add_argument("--phases", nargs="+", default=["LR", "RL"],
                        help="Phase stems to merge (default: LR RL).")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing merged outputs.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would happen without writing.")
    args = parser.parse_args()

    base = args.base.resolve()
    if not base.is_dir():
        print(f"ERROR: base directory not found: {base}", file=sys.stderr)
        return 1

    for phase in args.phases:
        process_phase(base, phase, args.force, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
