#!/usr/bin/env python3
"""
run_overlap.py — Batch overlap analysis for binary mask pairs.

Usage
-----
    python run_overlap.py --config configs/overlap_example.yaml
    python run_overlap.py --config configs/overlap_example.yaml --output custom.csv
    python run_overlap.py --config configs/overlap_example.yaml --subjects sub-01 sub-02
    python run_overlap.py --config configs/overlap_example.yaml --dry-run

Config file format (YAML)
-------------------------
See configs/overlap_example.yaml for a full annotated example.

The two key concepts:

  subjects:
    base_dir : root directory that contains subject sub-folders
    pattern  : glob pattern matched against sub-folder names  (e.g. "sub-*")
    list     : explicit list of sub-folder names (overrides pattern)

  comparisons:
    Each comparison defines two file templates and optional wildcards.
    Templates may contain:
      {subject}     →  absolute path to the current subject directory
      {subject_id}  →  name of the current subject folder  (e.g. "sub-01")
      {<key>}       →  value of a wildcard named <key>

    wildcards values can be:
      - a plain list:            ["left", "right"]
      - a glob-discovery dict:   {glob: "/path/*.nii.gz", stem: true}
        (stem:true strips .nii.gz/.nii/.mif from discovered filenames)
"""

from __future__ import annotations

import argparse
import csv
import glob as _glob
import itertools
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml  # pyyaml — already in the neurosnake conda environment

# Local library — must be in the same directory or on PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent))
from overlap_metrics import compute_overlap_metrics


# ── Subject discovery ──────────────────────────────────────────────────────────

def discover_subjects(
    base_dir: str,
    pattern: str = "*",
    subject_list: list[str] | None = None,
) -> list[tuple[str, str]]:
    """
    Return a sorted list of (subject_id, absolute_subject_dir) tuples.

    If *subject_list* is provided it overrides the glob *pattern*.
    Missing directories produce a warning but are silently skipped.
    """
    if subject_list:
        results = []
        for name in subject_list:
            p = Path(base_dir) / name
            if p.is_dir():
                results.append((name, str(p)))
            else:
                _warn(f"Subject directory not found, skipping: {p}")
        return results

    matches = sorted(_glob.glob(str(Path(base_dir) / pattern)))
    return [(Path(m).name, m) for m in matches if Path(m).is_dir()]


# ── Wildcard expansion ─────────────────────────────────────────────────────────

def _expand_wildcard_values(cfg: Any) -> list[str]:
    """
    Expand a single wildcard definition into a concrete list of strings.

    Accepts:
        "single_value"
        ["a", "b", "c"]
        {"glob": "/path/*.nii.gz", "stem": true}
    """
    if isinstance(cfg, (list, tuple)):
        return [str(v) for v in cfg]
    if isinstance(cfg, dict) and "glob" in cfg:
        paths = sorted(_glob.glob(cfg["glob"]))
        if cfg.get("stem", False):
            return [
                Path(p).name.replace(".nii.gz", "").replace(".nii", "").replace(".mif", "")
                for p in paths
            ]
        return paths
    return [str(cfg)]


# ── Path resolution ────────────────────────────────────────────────────────────

def _resolve(template: str, subject_id: str, subject_dir: str, **wc) -> str:
    """Fill {subject}, {subject_id}, and wildcard placeholders."""
    try:
        return template.format(
            subject=subject_dir,
            subject_id=subject_id,
            **wc,
        )
    except KeyError as exc:
        raise KeyError(
            f"Unresolved placeholder {exc} in template:\n  {template}\n"
            f"  subject_id={subject_id!r}, wildcards={wc}"
        ) from exc


# ── Core comparison loop ───────────────────────────────────────────────────────

def run_comparison(
    comp: dict,
    subjects: list[tuple[str, str]],
    auto_resample: bool,
    threshold: float,
    dry_run: bool,
    *,
    resample_reference: str | None = None,
    resample_reason: str | None = None,
) -> list[dict[str, Any]]:
    """Iterate subjects × wildcard combos and compute overlap metrics."""
    name = comp["name"]
    file_a_tpl = comp["file_a"]
    file_b_tpl = comp["file_b"]
    wc_cfg = comp.get("wildcards", {})

    wc_keys = list(wc_cfg.keys())
    wc_value_lists = [_expand_wildcard_values(wc_cfg[k]) for k in wc_keys]
    wc_combos = list(itertools.product(*wc_value_lists)) if wc_keys else [()]

    rows: list[dict[str, Any]] = []
    total = len(subjects) * len(wc_combos)
    done = 0

    for subject_id, subject_dir in subjects:
        for combo in wc_combos:
            wc_map = dict(zip(wc_keys, combo))
            done += 1

            try:
                path_a = _resolve(file_a_tpl, subject_id, subject_dir, **wc_map)
                path_b = _resolve(file_b_tpl, subject_id, subject_dir, **wc_map)
            except KeyError as exc:
                _warn(str(exc))
                continue

            a_exists = Path(path_a).exists()
            b_exists = Path(path_b).exists()

            row: dict[str, Any] = {
                "comparison": name,
                "subject_id": subject_id,
                "subject_dir": subject_dir,
                **{f"wc_{k}": v for k, v in wc_map.items()},
                "file_a": path_a,
                "file_b": path_b,
                "file_a_exists": a_exists,
                "file_b_exists": b_exists,
            }

            status = f"[{done:>{len(str(total))}}/{total}]  {name}  {subject_id}"
            if wc_map:
                status += "  " + "  ".join(f"{k}={v}" for k, v in wc_map.items())

            if dry_run:
                row.update(
                    dice=None, jaccard=None, sensitivity=None, precision=None,
                    vol_a_vox=None, vol_b_vox=None,
                    intersection_vox=None, union_vox=None,
                    resampled=None, shape_a=None, shape_b=None,
                    error="DRY_RUN",
                )
                print(f"  {status}  a_exists={a_exists}  b_exists={b_exists}")
                rows.append(row)
                continue

            if a_exists and b_exists:
                print(f"  {status} …", end="", flush=True)
                metrics = compute_overlap_metrics(
                    path_a,
                    path_b,
                    auto_resample,
                    threshold,
                    resample_reference=resample_reference,
                    resample_reason=resample_reason,
                )
                if metrics["error"]:
                    print(f"  ERROR: {metrics['error']}")
                else:
                    print(
                        f"  dice={metrics['dice']:.4f}  "
                        f"jaccard={metrics['jaccard']:.4f}"
                        + ("  [resampled]" if metrics["resampled"] else "")
                    )
            else:
                missing = []
                if not a_exists:
                    missing.append(f"A={path_a}")
                if not b_exists:
                    missing.append(f"B={path_b}")
                metrics = {
                    "dice": float("nan"), "jaccard": float("nan"),
                    "sensitivity": float("nan"), "precision": float("nan"),
                    "vol_a_vox": None, "vol_b_vox": None,
                    "intersection_vox": None, "union_vox": None,
                    "resampled": False,
                    "shape_a": None, "shape_b": None,
                    "error": "MISSING: " + "; ".join(missing),
                }
                print(f"  {status}  SKIP (missing files)")

            row.update(metrics)
            rows.append(row)

    return rows


# ── Output ─────────────────────────────────────────────────────────────────────

def _save_csv(rows: list[dict], path: str) -> None:
    if not rows:
        _warn("No results to write.")
        return

    Path(path).parent.mkdir(parents=True, exist_ok=True)

    try:
        import pandas as pd  # noqa: PLC0415
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False, float_format="%.6f")
    except ImportError:
        fieldnames = list(rows[0].keys())
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nResults saved → {path}  ({len(rows)} rows)")


def _print_summary(rows: list[dict]) -> None:
    """Print per-comparison mean ± std for Dice and Jaccard."""
    import math

    comps: dict[str, list] = {}
    for r in rows:
        comps.setdefault(r["comparison"], []).append(r)

    print("\n── Summary ─────────────────────────────────────────────────────")
    for comp_name, comp_rows in comps.items():
        dice_vals = [r["dice"] for r in comp_rows
                     if isinstance(r.get("dice"), float) and not math.isnan(r["dice"])]
        jacc_vals = [r["jaccard"] for r in comp_rows
                     if isinstance(r.get("jaccard"), float) and not math.isnan(r["jaccard"])]
        n_total = len(comp_rows)
        n_ok = len(dice_vals)

        if dice_vals:
            d_mean = sum(dice_vals) / len(dice_vals)
            d_std = (sum((x - d_mean) ** 2 for x in dice_vals) / len(dice_vals)) ** 0.5
            j_mean = sum(jacc_vals) / len(jacc_vals)
            j_std = (sum((x - j_mean) ** 2 for x in jacc_vals) / len(jacc_vals)) ** 0.5
            print(
                f"  {comp_name}\n"
                f"    n={n_ok}/{n_total}  "
                f"dice={d_mean:.4f}±{d_std:.4f}  "
                f"jaccard={j_mean:.4f}±{j_std:.4f}"
            )
        else:
            print(f"  {comp_name}  n=0/{n_total}  (no valid results)")
    print("────────────────────────────────────────────────────────────────")


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr)


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config", "-c",
        required=True,
        metavar="CONFIG.YAML",
        help="Path to the YAML analysis config file.",
    )
    p.add_argument(
        "--output", "-o",
        metavar="FILE.CSV",
        help="Override the output CSV path defined in the config.",
    )
    p.add_argument(
        "--subjects",
        nargs="+",
        metavar="ID",
        help="Override the subjects list (space-separated subject folder names).",
    )
    p.add_argument(
        "--comparisons",
        nargs="+",
        metavar="NAME",
        help="Run only these named comparisons (by default all are run).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all planned file pairs without loading or computing anything.",
    )
    p.add_argument(
        "--no-resample",
        action="store_true",
        help="Fail instead of auto-resampling when mask grids differ.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = args.output or cfg.get("output_csv", f"results/overlap_{ts}.csv")
    auto_resample = (not args.no_resample) and bool(
        cfg.get("auto_resample", False)
    )
    resample_reference = cfg.get("resample_reference")
    resample_reason = cfg.get("resample_reason")
    if auto_resample and (
        resample_reference != "a" or not str(resample_reason or "").strip()
    ):
        sys.exit(
            "[ERROR] auto_resample requires resample_reference: a and a "
            "non-empty resample_reason."
        )
    threshold = cfg.get("threshold", 0.5)

    # ── Discover subjects ────────────────────────────────────────────────────
    subj_cfg = cfg.get("subjects", {})
    subjects = discover_subjects(
        base_dir=subj_cfg.get("base_dir", "."),
        pattern=subj_cfg.get("pattern", "*"),
        subject_list=args.subjects or subj_cfg.get("list"),
    )

    if not subjects:
        sys.exit("[ERROR] No subject directories found.  Check subjects.base_dir / pattern in config.")

    print(f"Subjects discovered: {len(subjects)}")
    for sid, sdir in subjects[:5]:
        print(f"  {sid}  →  {sdir}")
    if len(subjects) > 5:
        print(f"  … and {len(subjects) - 5} more")

    # ── Run comparisons ──────────────────────────────────────────────────────
    all_rows: list[dict] = []
    comparisons = cfg.get("comparisons", [])

    if args.comparisons:
        comparisons = [c for c in comparisons if c["name"] in args.comparisons]
        if not comparisons:
            sys.exit(f"[ERROR] None of the requested comparisons found: {args.comparisons}")

    for comp in comparisons:
        print(f"\n── Comparison: {comp['name']} ──")
        if "description" in comp:
            print(f"   {comp['description']}")
        rows = run_comparison(
            comp,
            subjects,
            auto_resample,
            threshold,
            args.dry_run,
            resample_reference=resample_reference,
            resample_reason=resample_reason,
        )
        all_rows.extend(rows)

    # ── Save and summarise ───────────────────────────────────────────────────
    _save_csv(all_rows, output_csv)
    if not args.dry_run and all_rows:
        _print_summary(all_rows)


if __name__ == "__main__":
    main()
