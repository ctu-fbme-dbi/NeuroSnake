import sys
from pathlib import Path

import pytest


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.weighting import (  # noqa: E402
    mode_suffix,
    normalize_connectivity_weighting,
    parse_mode_suffix,
    probtrackx_path_distribution_flag,
    raw_unit_id,
    validate_weighted_minimum_total_connectivity,
)


def test_weighted_suffixes_are_distinct_and_round_trip():
    unit = mode_suffix("competitive", "unit")
    path_length = mode_suffix("competitive", "path_length")

    assert unit == "_competitive_weight-unit"
    assert path_length == "_competitive_weight-path_length"
    assert unit != path_length
    assert parse_mode_suffix(unit) == ("competitive", "unit")
    assert parse_mode_suffix(path_length) == ("competitive", "path_length")


def test_legacy_suffix_remains_readable_without_inventing_a_weighting():
    assert mode_suffix("independent") == "_independent"
    assert parse_mode_suffix("_independent") == ("independent", None)
    assert parse_mode_suffix("", default_mode="competitive") == (
        "competitive",
        None,
    )


def test_weighting_has_no_implicit_default_and_invalid_values_fail():
    assert normalize_connectivity_weighting(None) is None
    with pytest.raises(ValueError, match="required"):
        normalize_connectivity_weighting(None, required=True)
    with pytest.raises(ValueError, match="Invalid connectivity_weighting"):
        normalize_connectivity_weighting("sift2")
    with pytest.raises(ValueError, match="Invalid tractography mode suffix"):
        parse_mode_suffix("_competitive_weight-sift2")


def test_engine_mapping_uses_frozen_raw_unit_ids_and_probtrackx_flag():
    assert probtrackx_path_distribution_flag("unit") == ""
    assert probtrackx_path_distribution_flag("path_length") == "--pd"
    assert raw_unit_id("fsl", "unit") == (
        "probtrackx_unit_sample_contribution"
    )
    assert raw_unit_id("fsl", "path_length") == (
        "probtrackx_path_distance_weighted_contribution"
    )
    assert raw_unit_id("mrtrix", "unit") == (
        "mrtrix_first_union_unit_hit_per_attempt"
    )
    assert raw_unit_id("mrtrix", "path_length") == (
        "mrtrix_first_union_arc_length_mm_per_attempt"
    )


@pytest.mark.parametrize("weighting", ["unit", "path_length"])
def test_weighted_config_rejects_nonzero_raw_connectivity_threshold(weighting):
    with pytest.raises(ValueError, match="raw FSL and MRtrix engine units"):
        validate_weighted_minimum_total_connectivity(weighting, 1)


@pytest.mark.parametrize("weighting", ["unit", "path_length"])
@pytest.mark.parametrize("minimum_total", [0, 0.0, "0"])
def test_weighted_config_allows_exactly_zero_raw_connectivity_threshold(
    weighting,
    minimum_total,
):
    validate_weighted_minimum_total_connectivity(weighting, minimum_total)


def test_legacy_unweighted_config_preserves_nonzero_connectivity_threshold():
    validate_weighted_minimum_total_connectivity(None, 99)
