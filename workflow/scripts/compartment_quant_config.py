"""Validate and resolve the legacy ``compartment_quant`` configuration.

This module is deliberately independent of Snakemake so the compatibility
contract can be tested without constructing a workflow DAG.  It validates only
configuration and eligibility; numerical rule implementations remain in
``rules_singularity/functions.smk``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


FEATURES = (
    "classification",
    "equal_volume_masks",
    "ratio_qc",
    "microstructure",
    "reverse_tract",
)
DEFAULT_ON = frozenset({"ratio_qc"})
VALID_ENGINES = ("fsl", "mrtrix")
CANONICAL_COMPARTMENTS = ("striosome", "matrix")
STABLE_REASON_CODES = (
    "CQ_BOOLEAN_INVALID",
    "CQ_COMPARTMENT_IDENTITY",
    "CQ_CONFIG_TYPE",
    "CQ_ENGINE_INVALID",
    "CQ_FEATURE_TYPE",
    "CQ_NUMERIC_INVALID",
    "CQ_SOURCE_INVALID",
    "CQ_TENSOR_BACKEND_INVALID",
    "CQ_THRESHOLD_MODE_INVALID",
    "CQ_UNKNOWN_FEATURE",
    "CQ_UNKNOWN_FIELD",
    "CQ_VOLUME_MODE_UNSUPPORTED",
    "CQ_WTA_SPEC_MISSING",
)

FEATURE_FIELDS = {
    "classification": {
        "enabled",
        "engines",
        "threshold_mode",
        "absolute_threshold",
        "sd_above_mean",
        "min_probability_floor",
    },
    "equal_volume_masks": {
        "enabled",
        "engines",
        "min_probability_floor",
        "volume",
    },
    "ratio_qc": {
        "enabled",
        "engines",
        "source",
        "matrix_fraction",
        "striosome_fraction",
        "tolerance",
    },
    "microstructure": {"enabled", "engines", "tensor_backend"},
    "reverse_tract": {"enabled", "engines", "bait_subtract"},
}
VOLUME_FIELDS = {"mode", "target_voxels", "tie_tolerance"}


class CompartmentQuantConfigError(ValueError):
    """A stable, machine-identifiable legacy quant configuration failure."""

    def __init__(self, reason_code: str, message: str) -> None:
        self.reason_code = reason_code
        self.message = message
        super().__init__(f"[{reason_code}] {message}")


def _fail(reason_code: str, message: str) -> None:
    raise CompartmentQuantConfigError(reason_code, message)


def _feature_path(feature: str, field: str | None = None) -> str:
    path = f"compartment_quant.{feature}"
    return f"{path}.{field}" if field else path


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(
            "CQ_FEATURE_TYPE",
            f"{path} must be a mapping (got {type(value).__name__}).",
        )
    return value


def _enabled(feature: str, block: Mapping[str, Any], config_nonempty: bool) -> bool:
    default = feature in DEFAULT_ON and config_nonempty
    value = block.get("enabled", default)
    if not isinstance(value, bool):
        _fail(
            "CQ_BOOLEAN_INVALID",
            f"{_feature_path(feature, 'enabled')} must be true or false "
            f"(got {value!r}).",
        )
    return value


def _engines(feature: str, block: Mapping[str, Any]) -> list[str]:
    value = block.get("engines", list(VALID_ENGINES))
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
    ):
        _fail(
            "CQ_ENGINE_INVALID",
            f"{_feature_path(feature, 'engines')} must be a non-empty list "
            f"containing only {list(VALID_ENGINES)}.",
        )

    normalized: list[str] = []
    for raw_engine in value:
        engine = str(raw_engine).strip().lower()
        if engine not in VALID_ENGINES:
            _fail(
                "CQ_ENGINE_INVALID",
                f"{_feature_path(feature, 'engines')} contains unsupported engine "
                f"{raw_engine!r}; expected only {list(VALID_ENGINES)}.",
            )
        if engine not in normalized:
            normalized.append(engine)
    return normalized


def _enum(
    block: Mapping[str, Any],
    feature: str,
    field: str,
    default: str,
    allowed: tuple[str, ...],
    reason_code: str,
) -> str:
    value = str(block.get(field, default)).strip().lower()
    if value not in allowed:
        _fail(
            reason_code,
            f"{_feature_path(feature, field)} must be one of {list(allowed)} "
            f"(got {value!r}).",
        )
    return value


def _number(
    block: Mapping[str, Any],
    feature: str,
    field: str,
    default: float,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    raw_value = block.get(field, default)
    if isinstance(raw_value, bool):
        _fail(
            "CQ_NUMERIC_INVALID",
            f"{_feature_path(feature, field)} must be a finite number, not a boolean.",
        )
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        _fail(
            "CQ_NUMERIC_INVALID",
            f"{_feature_path(feature, field)} must be a finite number "
            f"(got {raw_value!r}).",
        )
    if not math.isfinite(value):
        _fail(
            "CQ_NUMERIC_INVALID",
            f"{_feature_path(feature, field)} must be finite (got {raw_value!r}).",
        )
    if value < minimum or (maximum is not None and value > maximum):
        interval = f"[{minimum:g}, {maximum:g}]" if maximum is not None else f">= {minimum:g}"
        _fail(
            "CQ_NUMERIC_INVALID",
            f"{_feature_path(feature, field)} must be in {interval} (got {value:g}).",
        )
    return value


def _integer(
    block: Mapping[str, Any],
    feature: str,
    field: str,
    default: int,
    *,
    minimum: int,
    display_field: str | None = None,
) -> int:
    raw_value = block.get(field, default)
    path = _feature_path(feature, display_field or field)
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        _fail(
            "CQ_NUMERIC_INVALID",
            f"{path} must be an integer >= {minimum} "
            f"(got {raw_value!r}).",
        )
    if raw_value < minimum:
        _fail(
            "CQ_NUMERIC_INVALID",
            f"{path} must be >= {minimum} "
            f"(got {raw_value}).",
        )
    return raw_value


def _validate_feature_parameters(
    feature: str, block: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate fields consumed by current rules and return dependency inputs."""

    unknown_fields = sorted(set(block).difference(FEATURE_FIELDS[feature]))
    if unknown_fields:
        _fail(
            "CQ_UNKNOWN_FIELD",
            f"{_feature_path(feature)} contains unsupported field(s) "
            f"{unknown_fields}; accepted fields are "
            f"{sorted(FEATURE_FIELDS[feature])}.",
        )

    details: dict[str, Any] = {}
    if feature == "classification":
        details["threshold_mode"] = _enum(
            block,
            feature,
            "threshold_mode",
            "absolute",
            ("absolute", "sd"),
            "CQ_THRESHOLD_MODE_INVALID",
        )
        _number(
            block,
            feature,
            "absolute_threshold",
            0.87,
            minimum=0.0,
            maximum=1.0,
        )
        _number(
            block,
            feature,
            "sd_above_mean",
            1.5,
            minimum=0.0,
        )
        _number(
            block,
            feature,
            "min_probability_floor",
            0.55,
            minimum=0.0,
            maximum=1.0,
        )

    elif feature == "equal_volume_masks":
        _number(
            block,
            feature,
            "min_probability_floor",
            0.55,
            minimum=0.0,
            maximum=1.0,
        )
        volume = _require_mapping(
            block.get("volume", {}),
            _feature_path(feature, "volume"),
        )
        unknown_volume_fields = sorted(set(volume).difference(VOLUME_FIELDS))
        if unknown_volume_fields:
            _fail(
                "CQ_UNKNOWN_FIELD",
                f"{_feature_path(feature, 'volume')} contains unsupported "
                f"field(s) {unknown_volume_fields}; accepted fields are "
                f"{sorted(VOLUME_FIELDS)}.",
            )
        mode = str(volume.get("mode", "fixed")).strip().lower()
        if mode != "fixed":
            _fail(
                "CQ_VOLUME_MODE_UNSUPPORTED",
                f"{_feature_path(feature, 'volume.mode')} supports only 'fixed'; "
                f"{mode!r} is not implemented by the legacy numerical rules.",
            )
        _integer(
            volume,
            feature,
            "target_voxels",
            76,
            minimum=1,
            display_field="volume.target_voxels",
        )
        _integer(
            volume,
            feature,
            "tie_tolerance",
            2,
            minimum=0,
            display_field="volume.tie_tolerance",
        )

    elif feature == "ratio_qc":
        details["source"] = _enum(
            block,
            feature,
            "source",
            "wta",
            ("wta", "tail"),
            "CQ_SOURCE_INVALID",
        )
        matrix_fraction = _number(
            block,
            feature,
            "matrix_fraction",
            0.85,
            minimum=0.0,
            maximum=1.0,
        )
        striosome_fraction = _number(
            block,
            feature,
            "striosome_fraction",
            0.15,
            minimum=0.0,
            maximum=1.0,
        )
        _number(
            block,
            feature,
            "tolerance",
            0.10,
            minimum=0.0,
            maximum=1.0,
        )
        if not math.isclose(
            matrix_fraction + striosome_fraction,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            _fail(
                "CQ_NUMERIC_INVALID",
                "compartment_quant.ratio_qc matrix_fraction and "
                "striosome_fraction must sum to 1.",
            )

    elif feature == "microstructure":
        details["tensor_backend"] = _enum(
            block,
            feature,
            "tensor_backend",
            "mrtrix",
            ("mrtrix", "fsl"),
            "CQ_TENSOR_BACKEND_INVALID",
        )

    elif feature == "reverse_tract":
        bait_subtract = block.get("bait_subtract", True)
        if not isinstance(bait_subtract, bool):
            _fail(
                "CQ_BOOLEAN_INVALID",
                f"{_feature_path(feature, 'bait_subtract')} must be true or false "
                f"(got {bait_subtract!r}).",
            )
    return details


def _eligible_wta_engines(wta_specs: Sequence[Mapping[str, Any]]) -> set[str]:
    eligible: set[str] = set()
    for spec in wta_specs:
        if not isinstance(spec, Mapping):
            continue
        target_type = str(spec.get("target_type", "")).strip().lower()
        tr_type = str(spec.get("tr_type", "")).strip().lower()
        mode = str(spec.get("mode", "")).strip().lower()
        engine = str(spec.get("engine", "")).strip().lower()
        if (
            mode == "competitive"
            and target_type == "composite"
            and tr_type == "ct"
            and engine in VALID_ENGINES
        ):
            eligible.add(engine)
    return eligible


def validate_and_resolve_compartment_quant(
    raw_config: Any,
    *,
    compartments: Sequence[Any],
    wta_specs: Sequence[Mapping[str, Any]],
    connectivity_weighting: str | None = None,
) -> dict[str, Any]:
    """Validate the legacy config and return its explicit dependency closure.

    The returned mapping is JSON/YAML-friendly so callers may record it in an
    effective configuration or provenance payload.
    """

    if raw_config is None:
        return {
            "active": False,
            "requested_features": [],
            "resolved_features": [],
            "implicit_features": [],
            "feature_engines": {},
            "implicit_dependencies": [],
        }
    if not isinstance(raw_config, Mapping):
        _fail(
            "CQ_CONFIG_TYPE",
            "compartment_quant must be a mapping or null "
            f"(got {type(raw_config).__name__}).",
        )

    unknown = sorted(str(key) for key in raw_config if key not in FEATURES)
    if unknown:
        _fail(
            "CQ_UNKNOWN_FEATURE",
            f"compartment_quant contains unknown feature(s) {unknown}; "
            f"expected only {list(FEATURES)}.",
        )

    details: dict[str, dict[str, Any]] = {}
    configured_engines: dict[str, list[str]] = {}
    requested: list[str] = []
    config_nonempty = bool(raw_config)

    for feature in FEATURES:
        if feature in raw_config:
            block = _require_mapping(raw_config[feature], _feature_path(feature))
        else:
            block = {}
        details[feature] = _validate_feature_parameters(feature, block)
        engines = _engines(feature, block)
        configured_engines[feature] = engines
        if _enabled(feature, block, config_nonempty):
            if not engines:
                _fail(
                    "CQ_ENGINE_INVALID",
                    f"{_feature_path(feature, 'engines')} must not be empty when "
                    "the feature is enabled.",
                )
            requested.append(feature)

    resolved_engines: dict[str, list[str]] = {
        feature: list(configured_engines[feature]) for feature in requested
    }
    dependencies: list[dict[str, Any]] = []

    def require(dependency: str, consumer: str) -> None:
        needed_engines = resolved_engines[consumer]
        dependency_engines = resolved_engines.setdefault(dependency, [])
        added = [engine for engine in needed_engines if engine not in dependency_engines]
        dependency_engines.extend(added)
        dependencies.append(
            {
                "feature": dependency,
                "required_by": consumer,
                "engines": list(needed_engines),
            }
        )

    if "ratio_qc" in requested and details["ratio_qc"].get("source") == "tail":
        require("classification", "ratio_qc")
    if "microstructure" in requested:
        require("equal_volume_masks", "microstructure")
    if "reverse_tract" in requested:
        require("equal_volume_masks", "reverse_tract")

    resolved = [feature for feature in FEATURES if feature in resolved_engines]
    implicit = [feature for feature in resolved if feature not in requested]
    active = bool(resolved)

    if (
        connectivity_weighting in {"unit", "path_length"}
        and "mrtrix" in resolved_engines.get("reverse_tract", [])
    ):
        _fail(
            "CQ_WEIGHTING_UNSUPPORTED",
            "Explicit connectivity_weighting cannot be combined with MRtrix "
            "compartment_quant.reverse_tract: that optional rule is a legacy "
            "ACT/SIFT2 estimand. Use FSL-only reverse tractography or omit the "
            "explicit weighting for a historical run.",
        )

    if active and tuple(compartments) != CANONICAL_COMPARTMENTS:
        _fail(
            "CQ_COMPARTMENT_IDENTITY",
            "legacy compartment_quant requires pipeline_settings.compartments "
            f"to be exactly {list(CANONICAL_COMPARTMENTS)} in that order "
            f"(got {list(compartments)!r}).",
        )

    eligible_engines = _eligible_wta_engines(wta_specs)
    for feature in resolved:
        for engine in resolved_engines[feature]:
            if engine not in eligible_engines:
                _fail(
                    "CQ_WTA_SPEC_MISSING",
                    f"{_feature_path(feature)} requests engine {engine!r}, but "
                    "WTA_tractography has no enabled competitive composite-target "
                    f"specification for {engine!r}.",
                )

    return {
        "active": active,
        "requested_features": requested,
        "resolved_features": resolved,
        "implicit_features": implicit,
        "feature_engines": {
            feature: resolved_engines[feature] for feature in resolved
        },
        "implicit_dependencies": dependencies,
    }


__all__ = [
    "CANONICAL_COMPARTMENTS",
    "CompartmentQuantConfigError",
    "FEATURES",
    "STABLE_REASON_CODES",
    "validate_and_resolve_compartment_quant",
]
