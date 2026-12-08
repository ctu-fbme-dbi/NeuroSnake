#!/usr/bin/env python3
"""Aggregate thalamic convergence metrics with subject-clustered bootstrap intervals."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


GROUP_FIELDS = [
    "hemisphere",
    "engine",
    "registration_backend",
    "mode",
    "connectivity_weighting",
    "analysis_level",
    "nucleus",
    "group",
    "target",
    "metric",
    "unit",
    "mapping_id",
    "metric_version",
]
SUMMARY_FIELDS = GROUP_FIELDS + [
    "n_subjects",
    "mean",
    "sd_between_subjects",
    "ci95_low",
    "ci95_high",
]


def _read_metrics(paths):
    rows = []
    expected_header = None
    for path in paths:
        with Path(path).open() as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if expected_header is None:
                expected_header = reader.fieldnames
            elif reader.fieldnames != expected_header:
                raise ValueError(f"Metric schema mismatch: {path}")
            rows.extend(reader)
    return rows, expected_header or []


def aggregate_rows(rows, *, bootstrap_iterations=2000, seed=42):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        try:
            value = float(row["value"])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or row.get("qc_status") != "pass":
            continue
        key = tuple(row.get(field, "") for field in GROUP_FIELDS)
        grouped[key][row["subject"]].append(value)

    rng = np.random.default_rng(seed)
    summary = []
    for key, subject_values in sorted(grouped.items()):
        values = np.asarray(
            [np.mean(items) for _, items in sorted(subject_values.items())],
            dtype=np.float64,
        )
        if not values.size:
            continue
        if values.size == 1 or bootstrap_iterations <= 0:
            low = high = float(values.mean())
        else:
            indices = rng.integers(
                0, values.size, size=(int(bootstrap_iterations), values.size)
            )
            bootstrap_means = values[indices].mean(axis=1)
            low, high = np.percentile(bootstrap_means, [2.5, 97.5])
        record = dict(zip(GROUP_FIELDS, key))
        record.update(
            {
                "n_subjects": int(values.size),
                "mean": f"{float(values.mean()):.10g}",
                "sd_between_subjects": (
                    "nan" if values.size < 2 else f"{float(values.std(ddof=1)):.10g}"
                ),
                "ci95_low": f"{float(low):.10g}",
                "ci95_high": f"{float(high):.10g}",
            }
        )
        summary.append(record)
    return summary


def aggregate_tree(input_root, out_dir, *, bootstrap_iterations=2000, seed=42):
    paths = sorted(
        Path(input_root).glob(
            "*/validation/thalamic_nuclei/convergence/*/*/metrics.tsv"
        )
    )
    if not paths:
        raise ValueError(f"No thalamic convergence metrics found under {input_root}")
    rows, header = _read_metrics(paths)
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "metrics.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    summary = aggregate_rows(rows, bootstrap_iterations=bootstrap_iterations, seed=seed)
    with (destination / "subject_clustered_summary.tsv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary)
    (destination / "inputs.txt").write_text(
        "\n".join(str(path) for path in paths) + "\n"
    )
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows, summary = aggregate_tree(
        args.input_root,
        args.out_dir,
        bootstrap_iterations=args.bootstrap,
        seed=args.seed,
    )
    print(f"Wrote {len(rows)} metric rows and {len(summary)} summaries.")


if __name__ == "__main__":
    main()
