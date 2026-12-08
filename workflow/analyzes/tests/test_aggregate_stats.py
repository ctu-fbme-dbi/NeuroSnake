import sys
import csv
import math
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregate_stats as ag

FIELDS = [
    "subject",
    "hemisphere",
    "object_type",
    "label",
    "mask_name",
    "engine_a",
    "method_a",
    "engine_b",
    "method_b",
    "metric",
    "value",
    "unit",
    "metric_version",
    "spatial_contract_version",
    "resampled",
    "resample_reference",
    "resample_interpolation",
    "resample_reason",
]


def _row(subj, val):
    return {
        "subject": subj,
        "hemisphere": "left",
        "object_type": "parcellation",
        "label": "motor",
        "mask_name": "",
        "engine_a": "mrtrix",
        "method_a": "left_ants_competitive",
        "engine_b": "fsl",
        "method_b": "left_ants_independent",
        "metric": "dice",
        "value": val,
        "unit": "fraction",
        "metric_version": "neurosnake-label-overlap-v2",
        "spatial_contract_version": "neurosnake-spatial-v2",
        "resampled": False,
        "resample_reference": "",
        "resample_interpolation": "",
        "resample_reason": "",
    }


def test_summary(tmp_path):
    src = tmp_path / "in.csv"
    with open(src, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerow(_row("S1", "0.8"))
        w.writerow(_row("S2", "0.6"))
    out = ag.summarise(str(src))
    key = (
        "left",
        "motor",
        "mrtrix",
        "left_ants_competitive",
        "fsl",
        "left_ants_independent",
        "dice",
        "fraction",
        "neurosnake-label-overlap-v2",
        "neurosnake-spatial-v2",
        "false",
        "not_applicable",
        "not_applicable",
        "not_applicable",
    )
    rec = out[key]
    assert rec["n_total"] == 2
    assert rec["n"] == 2
    assert rec["n_missing"] == 0
    assert abs(rec["mean"] - 0.7) < 1e-9


def test_summary_preserves_missing_and_all_missing_groups(tmp_path):
    src = tmp_path / "missing.csv"
    observed = _row("S1", "0.8")
    missing = _row("S2", "nan")
    empty_label = {**_row("S1", "nan"), "label": "premotor"}
    pd.DataFrame([observed, missing, empty_label]).to_csv(src, index=False)

    summary = ag.summarise(str(src))
    by_label = {key[1]: record for key, record in summary.items()}
    motor = by_label["motor"]
    assert motor["n_total"] == 2
    assert motor["n"] == 1
    assert motor["n_missing"] == 1
    assert motor["missing_fraction"] == 0.5
    assert motor["mean"] == 0.8

    premotor = by_label["premotor"]
    assert premotor["n_total"] == 1
    assert premotor["n"] == 0
    assert premotor["n_missing"] == 1
    assert premotor["missing_fraction"] == 1.0
    assert math.isnan(premotor["mean"])


def test_pairwise_matrices_do_not_pool_metric_contract_versions(tmp_path):
    source = tmp_path / "mixed.csv"
    corrected = _row("S1", "0.2")
    legacy = {
        **_row("S2", "0.8"),
        "unit": "legacy_unspecified",
        "metric_version": "legacy_unversioned",
    }
    pd.DataFrame([corrected, legacy]).to_csv(source, index=False)

    output = tmp_path / "out"
    ag.main(["--input", str(source), "--outdir", str(output)])

    matrices = sorted(output.glob("pairwise_dice__*.csv"))
    assert len(matrices) == 2
    observed = []
    for path in matrices:
        frame = pd.read_csv(path, index_col=0)
        observed.extend(frame.stack().tolist())
    assert sorted(observed) == [0.2, 0.8]
    assert not (output / "pairwise_dice.csv").exists()


def test_aggregation_does_not_pool_resampled_and_native_rows(tmp_path):
    source = tmp_path / "mixed_spatial_policy.csv"
    native = _row("S1", "0.2")
    resampled = {
        **_row("S2", "0.8"),
        "resampled": True,
        "resample_reference": "a",
        "resample_interpolation": "nearest",
        "resample_reason": "declared test reconciliation",
    }
    pd.DataFrame([native, resampled]).to_csv(source, index=False)

    summary = ag.summarise(str(source))
    assert len(summary) == 2
    assert sorted(record["mean"] for record in summary.values()) == [0.2, 0.8]

    output = tmp_path / "out"
    ag.main(["--input", str(source), "--outdir", str(output)])
    matrices = sorted(output.glob("pairwise_dice__*.csv"))
    assert len(matrices) == 2
    observed = []
    for path in matrices:
        frame = pd.read_csv(path, index_col=0)
        observed.extend(frame.stack().tolist())
    assert sorted(observed) == [0.2, 0.8]
