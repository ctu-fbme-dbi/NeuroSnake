import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aggregate_thalamic_convergence import aggregate_rows  # noqa: E402


def _row(subject, value, qc="pass", weighting="unit"):
    return {
        "subject": subject,
        "hemisphere": "left",
        "engine": "mrtrix",
        "registration_backend": "ants",
        "mode": "competitive",
        "connectivity_weighting": weighting,
        "analysis_level": "primary_group_overlap",
        "nucleus": "",
        "group": "motor",
        "target": "mask_motor",
        "metric": "dice",
        "value": str(value),
        "unit": "fraction",
        "qc_status": qc,
        "mapping_id": "v1",
        "metric_version": "neurosnake-thalamic-convergence-v3",
    }


def test_aggregate_uses_subject_as_repeated_unit_and_excludes_failed_qc():
    rows = [
        _row("s1", 0.2),
        _row("s1", 0.4),
        _row("s2", 0.8),
        _row("s3", 1.0, qc="insufficient_overlap"),
    ]
    summary = aggregate_rows(rows, bootstrap_iterations=100, seed=7)
    assert len(summary) == 1
    assert summary[0]["n_subjects"] == 2
    assert float(summary[0]["mean"]) == pytest.approx(0.55)
    assert float(summary[0]["ci95_low"]) <= 0.55
    assert float(summary[0]["ci95_high"]) >= 0.55


def test_aggregate_never_pools_different_connectivity_weightings():
    rows = [
        _row("s1", 0.2, weighting="unit"),
        _row("s1", 0.8, weighting="path_length"),
    ]
    summary = aggregate_rows(rows, bootstrap_iterations=0, seed=7)
    assert len(summary) == 2
    assert {row["connectivity_weighting"] for row in summary} == {
        "unit",
        "path_length",
    }
