#!/usr/bin/env python3
"""Select the shells a diffusion-tensor fit may use, and validate the result.

The tensor model assumes mono-exponential signal decay, which only holds at low
b. Fitting it to high-b data (e.g. b=3000) biases the diffusivities and makes
FSL `dtifit` and MRtrix `dwi2tensor` disagree, because they weight the high-b
measurements differently. This script decides which shells survive
`tensor_fit.max_bval` and refuses to proceed when what is left cannot support a
tensor fit.

Shell clustering is not reimplemented here: MRtrix already groups nearby
b-values, so `--shell-bvalues` / `--shell-sizes` are fed straight from
`mrinfo -shell_bvalues` / `-shell_sizes` and the selected values are handed back
to `dwiextract -shells`, which does its own matching.

Runs inside the mrtrix container, which has no numpy, so this is stdlib-only.
"""

from __future__ import annotations

import argparse
import sys

# MRtrix's default bzero_threshold: shells at or below this are b=0.
BZERO_THRESHOLD = 10.0

# Minimum non-b0 directions for the 6 unknowns of a symmetric tensor.
MIN_DIRECTIONS = 6


class ShellSelectionError(Exception):
    """A tensor fit cannot legitimately proceed with the selected volumes."""


def _read_floats(path):
    with open(path) as fh:
        return [float(tok) for tok in fh.read().split()]


def read_gradients(path):
    """Read an `mrinfo -dwgrad` table into a list of (x, y, z, b) rows."""
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 4:
                continue
            rows.append(tuple(float(p) for p in parts[:4]))
    return rows


def select_shells(shell_bvalues, max_bval):
    """Shells to keep: every b0 shell, plus non-b0 shells at or below max_bval.

    `max_bval is None` reproduces the legacy all-shell fit.
    """
    if max_bval is None:
        return list(shell_bvalues)
    return [b for b in shell_bvalues if b <= BZERO_THRESHOLD or b <= max_bval]


def matrix_rank(rows, tol=1e-8):
    """Rank via Gaussian elimination with partial pivoting (no numpy here)."""
    m = [list(r) for r in rows]
    if not m:
        return 0
    ncols = len(m[0])
    rank = 0
    for col in range(ncols):
        pivot = None
        best = tol
        for r in range(rank, len(m)):
            if abs(m[r][col]) > best:
                best = abs(m[r][col])
                pivot = r
        if pivot is None:
            continue
        m[rank], m[pivot] = m[pivot], m[rank]
        pv = m[rank][col]
        for r in range(rank + 1, len(m)):
            if m[r][col]:
                f = m[r][col] / pv
                for c in range(col, ncols):
                    m[r][c] -= f * m[rank][c]
        rank += 1
        if rank == len(m):
            break
    return rank


def design_matrix(gradients):
    """DTI design rows [gx^2, gy^2, gz^2, 2gxgy, 2gxgz, 2gygz] for non-b0, unit-normed."""
    rows = []
    for x, y, z, b in gradients:
        if b <= BZERO_THRESHOLD:
            continue
        norm = (x * x + y * y + z * z) ** 0.5
        if norm <= 0:
            continue
        x, y, z = x / norm, y / norm, z / norm
        rows.append([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z])
    return rows


def validate(selected, gradients, max_bval, available):
    """Fail loudly rather than silently fitting a tensor to unusable data."""
    hint = (
        f"Available shells: {_fmt(available)}. Selected: {_fmt(selected)} "
        f"(tensor_fit.max_bval = {max_bval}). To override, raise "
        f"tensor_fit.max_bval or set it to null for the legacy all-shell fit."
    )

    kept = [g for g in gradients if any(_same_shell(g[3], s) for s in selected)]
    n_b0 = sum(1 for g in kept if g[3] <= BZERO_THRESHOLD)
    dirs = design_matrix(kept)

    if n_b0 < 1:
        raise ShellSelectionError(
            f"Tensor fit needs at least one b=0 volume; selected shells contain none. {hint}"
        )
    if len(dirs) < MIN_DIRECTIONS:
        raise ShellSelectionError(
            f"Tensor fit needs at least {MIN_DIRECTIONS} diffusion-weighted directions; "
            f"selected shells provide {len(dirs)}. {hint}"
        )
    rank = matrix_rank(dirs)
    if rank < 6:
        raise ShellSelectionError(
            f"Selected directions are geometrically degenerate: the tensor design matrix "
            f"has rank {rank}, need 6. Duplicated or collinear directions cannot resolve "
            f"the six tensor elements. {hint}"
        )
    return n_b0, len(dirs), rank


def _same_shell(b, shell):
    # mrinfo reports per-volume b close to, not exactly, its clustered shell value.
    return abs(b - shell) <= max(BZERO_THRESHOLD, 0.1 * max(shell, 1.0))


def _fmt(values):
    return ",".join(f"{v:g}" for v in values) if values else "(none)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shell-bvalues", required=True, help="mrinfo -shell_bvalues output")
    ap.add_argument("--shell-sizes", required=True, help="mrinfo -shell_sizes output")
    ap.add_argument("--grad", required=True, help="mrinfo -dwgrad output")
    ap.add_argument("--max-bval", required=True, help="ceiling, or 'null' for all shells")
    ap.add_argument("--shells-out", required=True, help="comma list for dwiextract -shells")
    ap.add_argument("--manifest", required=True, help="durable provenance TSV")
    args = ap.parse_args(argv)

    raw = str(args.max_bval).strip().lower()
    max_bval = None if raw in ("null", "none", "") else float(raw)

    available = _read_floats(args.shell_bvalues)
    sizes = _read_floats(args.shell_sizes)
    gradients = read_gradients(args.grad)
    selected = select_shells(available, max_bval)

    if not selected:
        raise ShellSelectionError(
            f"tensor_fit.max_bval = {max_bval} excludes every shell. "
            f"Available shells: {_fmt(available)}."
        )

    n_b0, n_dirs, rank = validate(selected, gradients, max_bval, available)

    with open(args.shells_out, "w") as fh:
        fh.write(_fmt(selected) + "\n")

    size_by_shell = dict(zip(available, sizes)) if len(sizes) == len(available) else {}
    with open(args.manifest, "w") as fh:
        fh.write("shell_bvalue\tvolumes\tselected\n")
        for b in available:
            fh.write(f"{b:g}\t{size_by_shell.get(b, ''):g}\t"
                     f"{'yes' if b in selected else 'no'}\n"
                     if b in size_by_shell else
                     f"{b:g}\t\t{'yes' if b in selected else 'no'}\n")
        fh.write(f"# max_bval\t{'null' if max_bval is None else f'{max_bval:g}'}\n")
        fh.write(f"# b0_volumes\t{n_b0}\n")
        fh.write(f"# directions\t{n_dirs}\n")
        fh.write(f"# design_rank\t{rank}\n")

    print(f"tensor shells: available {_fmt(available)} -> selected {_fmt(selected)} "
          f"(max_bval={'null' if max_bval is None else f'{max_bval:g}'}; "
          f"{n_b0} b0, {n_dirs} directions, design rank {rank})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ShellSelectionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
