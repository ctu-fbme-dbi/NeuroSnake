import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compartment_quant_config import (  # noqa: E402
    CompartmentQuantConfigError,
    STABLE_REASON_CODES,
    validate_and_resolve_compartment_quant,
)


CANONICAL = ["striosome", "matrix"]


def wta_spec(engine, *, target_type="composite", tr_type="ct", mode="competitive"):
    return {
        "engine": engine,
        "mask_alg": "ants",
        "target_type": target_type,
        "tr_type": tr_type,
        "mode": mode,
        "mode_suffix": f"_{mode}",
    }


BOTH_WTA_SPECS = [wta_spec("fsl"), wta_spec("mrtrix")]

STABLE_FAILURE_CASES = [
    ("CQ_CONFIG_TYPE", "enabled", {}),
    ("CQ_UNKNOWN_FEATURE", {"not_a_feature": {}}, {}),
    (
        "CQ_UNKNOWN_FIELD",
        {"reverse_tract": {"gm_intensity": [3500, 7100]}},
        {},
    ),
    ("CQ_FEATURE_TYPE", {"classification": True}, {}),
    (
        "CQ_BOOLEAN_INVALID",
        {"classification": {"enabled": "yes"}},
        {},
    ),
    (
        "CQ_ENGINE_INVALID",
        {"ratio_qc": {"enabled": True, "engines": ["camino"]}},
        {},
    ),
    (
        "CQ_THRESHOLD_MODE_INVALID",
        {"classification": {"threshold_mode": "percentile"}},
        {},
    ),
    (
        "CQ_VOLUME_MODE_UNSUPPORTED",
        {"equal_volume_masks": {"volume": {"mode": "template_sd"}}},
        {},
    ),
    (
        "CQ_SOURCE_INVALID",
        {"ratio_qc": {"source": "classified"}},
        {},
    ),
    (
        "CQ_TENSOR_BACKEND_INVALID",
        {"microstructure": {"tensor_backend": "dipy"}},
        {},
    ),
    (
        "CQ_NUMERIC_INVALID",
        {"classification": {"absolute_threshold": 1.01}},
        {},
    ),
    (
        "CQ_COMPARTMENT_IDENTITY",
        {"ratio_qc": {"enabled": True, "engines": ["fsl"]}},
        {"compartments": ["matrix", "striosome"]},
    ),
    (
        "CQ_WTA_SPEC_MISSING",
        {"ratio_qc": {"enabled": True, "engines": ["fsl"]}},
        {"wta_specs": []},
    ),
]


def resolve(
    raw_config,
    *,
    compartments=CANONICAL,
    wta_specs=BOTH_WTA_SPECS,
    connectivity_weighting=None,
):
    return validate_and_resolve_compartment_quant(
        raw_config,
        compartments=compartments,
        wta_specs=wta_specs,
        connectivity_weighting=connectivity_weighting,
    )


def assert_reason_code(reason_code, raw_config, **kwargs):
    with pytest.raises(CompartmentQuantConfigError) as exc_info:
        resolve(raw_config, **kwargs)
    error = exc_info.value
    assert error.reason_code == reason_code
    assert str(error) == f"[{reason_code}] {error.message}"


def test_absent_and_empty_blocks_are_true_noops():
    for raw_config in (None, {}):
        resolved = resolve(
            raw_config,
            compartments=["unrelated"],
            wta_specs=[],
        )
        assert resolved == {
            "active": False,
            "requested_features": [],
            "resolved_features": [],
            "implicit_features": [],
            "feature_engines": {},
            "implicit_dependencies": [],
        }


def test_all_features_explicitly_disabled_are_a_noop():
    raw_config = {
        feature: {"enabled": False}
        for feature in (
            "classification",
            "equal_volume_masks",
            "ratio_qc",
            "microstructure",
            "reverse_tract",
        )
    }
    assert resolve(raw_config, compartments=["unrelated"], wta_specs=[])["active"] is False


@pytest.mark.parametrize(
    ("reason_code", "raw_config", "kwargs"),
    STABLE_FAILURE_CASES,
)
def test_every_stable_failure_code_is_directly_exercised(
    reason_code, raw_config, kwargs
):
    assert_reason_code(reason_code, raw_config, **kwargs)


def test_every_declared_stable_reason_code_has_a_direct_failure_case():
    tested_codes = {reason_code for reason_code, _, _ in STABLE_FAILURE_CASES}
    assert tested_codes == set(STABLE_REASON_CODES)


def test_stable_error_message_identifies_exact_compartment_contract():
    with pytest.raises(CompartmentQuantConfigError) as exc_info:
        resolve(
            {"ratio_qc": {"enabled": True, "engines": ["fsl"]}},
            compartments=["matrix", "striosome"],
        )
    assert str(exc_info.value) == (
        "[CQ_COMPARTMENT_IDENTITY] legacy compartment_quant requires "
        "pipeline_settings.compartments to be exactly ['striosome', 'matrix'] "
        "in that order (got ['matrix', 'striosome'])."
    )


@pytest.mark.parametrize(
    "field_patch",
    [
        {"classification": {"sd_above_mean": -0.1}},
        {"classification": {"min_probability_floor": float("nan")}},
        {
            "equal_volume_masks": {
                "volume": {"target_voxels": 0, "tie_tolerance": 2}
            }
        },
        {
            "equal_volume_masks": {
                "volume": {"target_voxels": 76, "tie_tolerance": 1.5}
            }
        },
        {"ratio_qc": {"matrix_fraction": 0.7, "striosome_fraction": 0.2}},
        {"ratio_qc": {"tolerance": -0.01}},
    ],
)
def test_numeric_contract_rejects_nonfinite_out_of_range_or_inconsistent_values(
    field_patch,
):
    assert_reason_code("CQ_NUMERIC_INVALID", field_patch)


def test_unknown_nested_volume_field_is_rejected():
    assert_reason_code(
        "CQ_UNKNOWN_FIELD",
        {"equal_volume_masks": {"volume": {"mode": "fixed", "template_sd": 2}}},
    )


@pytest.mark.parametrize(
    "wta_specs",
    [
        [wta_spec("fsl", mode="independent")],
        [wta_spec("fsl", target_type="single", tr_type="st")],
        [wta_spec("fsl", target_type="single", tr_type="ct")],
        [wta_spec("fsl", target_type="composite", tr_type="st")],
    ],
)
def test_only_matching_competitive_composite_wta_specs_are_eligible(wta_specs):
    assert_reason_code(
        "CQ_WTA_SPEC_MISSING",
        {"ratio_qc": {"enabled": True, "engines": ["fsl"]}},
        wta_specs=wta_specs,
    )


def test_default_on_ratio_qc_is_reported_explicitly():
    resolved = resolve(
        {
            "classification": {"enabled": False},
            "ratio_qc": {"engines": ["FSL"]},
        }
    )
    assert resolved["requested_features"] == ["ratio_qc"]
    assert resolved["resolved_features"] == ["ratio_qc"]
    assert resolved["feature_engines"] == {"ratio_qc": ["fsl"]}


def test_dependency_closure_expands_features_and_consumer_engines():
    resolved = resolve(
        {
            "classification": {"enabled": False, "engines": ["mrtrix"]},
            "equal_volume_masks": {"enabled": False, "engines": ["fsl"]},
            "ratio_qc": {
                "enabled": True,
                "engines": ["fsl"],
                "source": "tail",
            },
            "microstructure": {"enabled": True, "engines": ["mrtrix"]},
            "reverse_tract": {"enabled": True, "engines": ["fsl"]},
        }
    )

    assert resolved["requested_features"] == [
        "ratio_qc",
        "microstructure",
        "reverse_tract",
    ]
    assert resolved["resolved_features"] == [
        "classification",
        "equal_volume_masks",
        "ratio_qc",
        "microstructure",
        "reverse_tract",
    ]
    assert resolved["implicit_features"] == [
        "classification",
        "equal_volume_masks",
    ]
    assert resolved["feature_engines"] == {
        "classification": ["fsl"],
        "equal_volume_masks": ["mrtrix", "fsl"],
        "ratio_qc": ["fsl"],
        "microstructure": ["mrtrix"],
        "reverse_tract": ["fsl"],
    }
    assert resolved["implicit_dependencies"] == [
        {"feature": "classification", "required_by": "ratio_qc", "engines": ["fsl"]},
        {
            "feature": "equal_volume_masks",
            "required_by": "microstructure",
            "engines": ["mrtrix"],
        },
        {
            "feature": "equal_volume_masks",
            "required_by": "reverse_tract",
            "engines": ["fsl"],
        },
    ]
    json.dumps(resolved)


def test_explicit_weighting_rejects_legacy_mrtrix_reverse_tract():
    with pytest.raises(CompartmentQuantConfigError) as exc_info:
        resolve(
            {
                "reverse_tract": {
                    "enabled": True,
                    "engines": ["mrtrix"],
                }
            },
            connectivity_weighting="path_length",
        )

    assert exc_info.value.reason_code == "CQ_WEIGHTING_UNSUPPORTED"
    assert "legacy ACT/SIFT2 estimand" in str(exc_info.value)


def test_explicit_weighting_allows_fsl_only_reverse_tract():
    resolved = resolve(
        {"reverse_tract": {"enabled": True, "engines": ["fsl"]}},
        connectivity_weighting="path_length",
    )

    assert resolved["feature_engines"]["reverse_tract"] == ["fsl"]


def test_explicit_dependency_engine_set_is_union_of_own_and_consumers():
    resolved = resolve(
        {
            "equal_volume_masks": {"enabled": True, "engines": ["fsl"]},
            "ratio_qc": {"enabled": False},
            "microstructure": {"enabled": True, "engines": ["mrtrix"]},
        }
    )
    assert resolved["feature_engines"]["equal_volume_masks"] == ["fsl", "mrtrix"]
