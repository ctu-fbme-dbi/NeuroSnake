#!/usr/bin/env python3
"""
run_silhouette.py — Batch Silhouette analysis for tractography parcellations.

Usage
-----
    python run_silhouette.py --config configs/silhouette_example.yaml
    python run_silhouette.py --config configs/silhouette_example.yaml --output custom.csv
    python run_silhouette.py --config configs/silhouette_example.yaml --subjects sub-01 sub-02
    python run_silhouette.py --config configs/silhouette_example.yaml --dry-run

Config file format (YAML)
-------------------------
See configs/silhouette_example.yaml for a full annotated example.

Key concepts:

  subjects:
    base_dir : root directory that contains subject sub-folders
    pattern  : glob pattern matched against sub-folder names  (e.g. "sub-*")
    list     : explicit list of sub-folder names (overrides pattern)

  analyses:
    Each analysis defines path templates for the connectivity directory,
    seed mask, and an optional parcellation map.
    Templates may contain:
      {subject}     →  absolute path to the current subject directory
      {subject_id}  →  name of the current subject folder  (e.g. "sub-01")
      {<key>}       →  value of a wildcard named <key>

    wildcards values can be:
      - a plain list:            ["left", "right"]
      - a glob-discovery dict:   {glob: "/path/*.nii.gz", stem: true}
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

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from parcellation_metrics import compute_silhouette_metrics


# ── Subject discovery ──────────────────────────────────────────────────────────

def discover_subjects(
    base_dir: str,
    pattern: str = "*",
    subject_list: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return sorted list of (subject_id, absolute_subject_dir) tuples."""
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
        return template.format(subject=subject_dir, subject_id=subject_id, **wc)
    except KeyError as exc:
        raise KeyError(
            f"Unresolved placeholder {exc} in template:\n  {template}\n"
            f"  subject_id={subject_id!r}, wildcards={wc}"
        ) from exc


def _resolve_optional(
    template: str | None,
    subject_id: str,
    subject_dir: str,
    **wc,
) -> str | None:
    if template is None:
        return None
    return _resolve(template, subject_id, subject_dir, **wc)


# ── Core analysis loop ─────────────────────────────────────────────────────────

def run_analysis(
    analysis: dict,
    subjects: list[tuple[str, str]],
    dry_run: bool,
) -> list[dict[str, Any]]:
    """Iterate subjects × wildcard combos and compute silhouette metrics."""
    name = analysis["name"]
    conn_dir_tpl = analysis["connectivity_dir"]
    seed_tpl = analysis["seed_mask"]
    parc_tpl = analysis.get("parcellation")
    conn_pattern = analysis.get("connectivity_pattern", "seeds_to_*.nii.gz")
    normalize = analysis.get("normalize", True)
    metric = analysis.get("metric", "cosine")
    subsample = analysis.get("subsample")
    random_state = analysis.get("random_state", 42)

    wc_cfg = analysis.get("wildcards", {})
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
                conn_dir = _resolve(conn_dir_tpl, subject_id, subject_dir, **wc_map)
                seed_path = _resolve(seed_tpl, subject_id, subject_dir, **wc_map)
                parc_path = _resolve_optional(parc_tpl, subject_id, subject_dir, **wc_map)
            except KeyError as exc:
                _warn(str(exc))
                continue

            conn_exists = Path(conn_dir).is_dir()
            seed_exists = Path(seed_path).exists()
            parc_exists = (Path(parc_path).exists() if parc_path else None)

            row: dict[str, Any] = {
                "analysis": name,
                "subject_id": subject_id,
                "subject_dir": subject_dir,
                **{f"wc_{k}": v for k, v in wc_map.items()},
                "connectivity_dir": conn_dir,
                "seed_mask": seed_path,
                "parcellation": parc_path or "wta",
                "connectivity_dir_exists": conn_exists,
                "seed_mask_exists": seed_exists,
                "parcellation_exists": parc_exists,
                "metric": metric,
            }

            status = f"[{done:>{len(str(total))}}/{total}]  {name}  {subject_id}"
            if wc_map:
                status += "  " + "  ".join(f"{k}={v}" for k, v in wc_map.items())

            if dry_run:
                row.update(
                    silhouette_mean=None, silhouette_std=None, silhouette_median=None,
                    n_voxels=None, n_clusters=None,
                    per_cluster_silhouette=None, parcellation_source=None,
                    error="DRY_RUN",
                )
                print(
                    f"  {status}  "
                    f"conn={conn_exists}  seed={seed_exists}"
                    + (f"  parc={parc_exists}" if parc_path else "  parc=wta")
                )
                rows.append(row)
                continue

            if conn_exists and seed_exists:
                print(f"  {status} …", end="", flush=True)
                result = compute_silhouette_metrics(
                    connectivity_dir=conn_dir,
                    seed_mask_path=seed_path,
                    parcellation_path=parc_path,
                    connectivity_pattern=conn_pattern,
                    normalize=normalize,
                    metric=metric,
                    subsample=subsample,
                    random_state=random_state,
                )
                if result["error"]:
                    print(f"  ERROR: {result['error']}")
                else:
                    print(
                        f"  sil={result['silhouette_mean']:.4f}±{result['silhouette_std']:.4f}"
                        f"  n_clusters={result['n_clusters']}"
                        f"  n_voxels={result['n_voxels']}"
                    )
                row.update(result)
            else:
                missing = []
                if not conn_exists:
                    missing.append(f"conn_dir={conn_dir}")
                if not seed_exists:
                    missing.append(f"seed={seed_path}")
                row.update(
                    silhouette_mean=float("nan"),
                    silhouette_std=float("nan"),
                    silhouette_median=float("nan"),
                    n_voxels=None,
                    n_clusters=None,
                    per_cluster_silhouette=None,
                    parcellation_source=None,
                    error="MISSING: " + "; ".join(missing),
                )
                print(f"  {status}  SKIP (missing files)")

            rows.append(row)

    return rows


# ── Output ─────────────────────────────────────────────────────────────────────

def _save_csv(rows: list[dict], path: str) -> None:
    if not rows:
        _warn("No results to write.")
        return

    Path(path).parent.mkdir(parents=True, exist_ok=True)

    try:
        import pandas as pd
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
    import math

    analyses: dict[str, list] = {}
    for r in rows:
        analyses.setdefault(r["analysis"], []).append(r)

    print("\n── Summary ─────────────────────────────────────────────────────")
    for analysis_name, analysis_rows in analyses.items():
        sil_vals = [
            r["silhouette_mean"] for r in analysis_rows
            if isinstance(r.get("silhouette_mean"), float) and not math.isnan(r["silhouette_mean"])
        ]
        n_total = len(analysis_rows)
        n_ok = len(sil_vals)

        if sil_vals:
            s_mean = sum(sil_vals) / len(sil_vals)
            s_std = (sum((x - s_mean) ** 2 for x in sil_vals) / len(sil_vals)) ** 0.5
            print(
                f"  {analysis_name}\n"
                f"    n={n_ok}/{n_total}  "
                f"silhouette_mean={s_mean:.4f}±{s_std:.4f}"
            )
        else:
            print(f"  {analysis_name}  n=0/{n_total}  (no valid results)")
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
        "--analyses",
        nargs="+",
        metavar="NAME",
        help="Run only these named analyses (by default all are run).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all planned paths without loading or computing anything.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = args.output or cfg.get("output_csv", f"results/silhouette_{ts}.csv")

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

    all_rows: list[dict] = []
    analyses = cfg.get("analyses", [])

    if args.analyses:
        analyses = [a for a in analyses if a["name"] in args.analyses]
        if not analyses:
            sys.exit(f"[ERROR] None of the requested analyses found: {args.analyses}")

    for analysis in analyses:
        print(f"\n── Analysis: {analysis['name']} ──")
        if "description" in analysis:
            print(f"   {analysis['description']}")
        rows = run_analysis(analysis, subjects, args.dry_run)
        all_rows.extend(rows)

    _save_csv(all_rows, output_csv)
    if not args.dry_run and all_rows:
        _print_summary(all_rows)


if __name__ == "__main__":
    main()
