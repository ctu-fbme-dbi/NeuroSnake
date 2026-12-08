#!/usr/bin/env python3
"""
aggregate_stats.py — Cross-subject aggregation of parcellation overlap metrics.

Reads a tidy overlap CSV (schema produced by the overlap driver):

    subject, hemisphere, object_type, label, mask_name,
    engine_a, method_a, engine_b, method_b, metric, value, unit,
    metric_version

and produces:

  * a per-comparison summary (n / mean / sd / 95% CI), and
  * one pairwise mean matrix per metric (rows = engine_a:method_a,
    cols = engine_b:method_b).

Usage
-----
    python aggregate_stats.py --input results/parcellation_overlap.csv \\
                              --outdir results/stats
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re

import pandas as pd
from scipy import stats

# Columns that identify a single comparison (aggregated over subjects).
KEY_COLS = [
    "hemisphere",
    "label",
    "engine_a",
    "method_a",
    "engine_b",
    "method_b",
    "metric",
    "unit",
    "metric_version",
    "spatial_contract_version",
    "resampled",
    "resample_reference",
    "resample_interpolation",
    "resample_reason",
]

CONTRACT_COLS = [
    "metric",
    "unit",
    "metric_version",
    "spatial_contract_version",
    "resampled",
    "resample_reference",
    "resample_interpolation",
    "resample_reason",
]


def _with_metric_contract(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    defaults = {
        "unit": "legacy_unspecified",
        "metric_version": "legacy_unversioned",
        "spatial_contract_version": "legacy_unspecified",
        "resampled": "legacy_unspecified",
        "resample_reference": "not_applicable",
        "resample_interpolation": "not_applicable",
        "resample_reason": "not_applicable",
    }
    for column, default in defaults.items():
        if column not in df:
            df[column] = default
        else:
            df[column] = df[column].fillna(default)
    df["resampled"] = df["resampled"].map(
        lambda value: str(value).strip().lower()
        if str(value).strip().lower() in {"true", "false"}
        else str(value)
    )
    return df


def _safe_filename_part(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "unknown"


def _contract_filename_suffix(values: tuple[object, ...]) -> str:
    serialized = "\x1f".join(str(value) for value in values)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]
    unit, metric_version, spatial_version, resampled, *_ = values
    return "__".join(
        (
            _safe_filename_part(unit),
            _safe_filename_part(metric_version),
            _safe_filename_part(spatial_version),
            f"resampled-{_safe_filename_part(resampled)}",
            digest,
        )
    )


def summarise(csv_path: str) -> dict:
    """Aggregate overlap values over subjects.

    Returns a dict keyed by
        (hemisphere, label, engine_a, method_a, engine_b, method_b, metric,
         unit, metric_version, spatial_contract_version, resampled,
         resample_reference, resample_interpolation, resample_reason)
    with value {"n_total", "n", "n_missing", "missing_fraction", "mean",
    "sd", "ci_low", "ci_high"}. ``n`` remains the number of finite observed
    values for backward compatibility; all-missing comparison groups are
    retained with ``n=0`` instead of disappearing.
    """
    df = _with_metric_contract(pd.read_csv(csv_path))
    for column in KEY_COLS:
        df[column] = df[column].astype(str)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    out: dict = {}
    for key, group in df.groupby(KEY_COLS, dropna=False):
        vals = group["value"].astype(float)
        n_total = int(len(vals))
        n = int(vals.count())
        n_missing = n_total - n
        mean = float(vals.mean()) if n else float("nan")
        if n < 2:
            sd = float("nan")
            ci_low = float("nan")
            ci_high = float("nan")
        else:
            sd = float(vals.std(ddof=1))
            sem = sd / math.sqrt(n)
            ci_low, ci_high = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)
            ci_low = float(ci_low)
            ci_high = float(ci_high)
        out[key] = {
            "n_total": n_total,
            "n": n,
            "n_missing": n_missing,
            "missing_fraction": n_missing / n_total,
            "mean": mean,
            "sd": sd,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }
    return out


def _summary_to_frame(summary: dict) -> pd.DataFrame:
    rows = []
    for key, rec in summary.items():
        row = dict(zip(KEY_COLS, key))
        row.update(rec)
        rows.append(row)
    cols = KEY_COLS + [
        "n_total",
        "n",
        "n_missing",
        "missing_fraction",
        "mean",
        "sd",
        "ci_low",
        "ci_high",
    ]
    return pd.DataFrame(rows, columns=cols)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="tidy overlap CSV")
    parser.add_argument("--outdir", required=True, help="output directory")
    args = parser.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)

    summary = summarise(args.input)
    summary_df = _summary_to_frame(summary)
    summary_df.to_csv(os.path.join(args.outdir, "summary.csv"), index=False)

    df = _with_metric_contract(pd.read_csv(args.input))
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["row_method"] = df["engine_a"].astype(str) + ":" + df["method_a"].astype(str)
    df["col_method"] = df["engine_b"].astype(str) + ":" + df["method_b"].astype(str)

    contract_counts = df[CONTRACT_COLS].drop_duplicates().groupby("metric").size()
    for contract, sub in df.groupby(CONTRACT_COLS, dropna=False):
        metric, *contract_values = contract
        matrix = pd.pivot_table(
            sub,
            index="row_method",
            columns="col_method",
            values="value",
            aggfunc="mean",
        )
        if int(contract_counts.loc[metric]) == 1:
            filename = f"pairwise_{_safe_filename_part(metric)}.csv"
        else:
            filename = (
                f"pairwise_{_safe_filename_part(metric)}"
                f"__{_contract_filename_suffix(tuple(contract_values))}.csv"
            )
        matrix.to_csv(os.path.join(args.outdir, filename))


if __name__ == "__main__":
    main()
