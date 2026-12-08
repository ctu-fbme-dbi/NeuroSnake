"""Connectivity-weighting identity shared by FSL and MRtrix routes.

The public contract deliberately has no implicit weighting default.  Legacy
workflows may omit the setting and keep their historical output suffixes, but
new weighted workflows must carry the mode in both configuration and paths.
"""

from __future__ import annotations

import math
import re


VALID_TRACTOGRAPHY_MODES = ("competitive", "independent")
VALID_CONNECTIVITY_WEIGHTINGS = ("unit", "path_length")

RAW_UNIT_IDS = {
    "fsl": {
        "unit": "probtrackx_unit_sample_contribution",
        "path_length": "probtrackx_path_distance_weighted_contribution",
    },
    "mrtrix": {
        "unit": "mrtrix_first_union_unit_hit_per_attempt",
        "path_length": "mrtrix_first_union_arc_length_mm_per_attempt",
    },
}

_WEIGHTED_SUFFIX_RE = re.compile(
    r"^(competitive|independent)_weight-(unit|path_length)$"
)


def normalize_connectivity_weighting(value, *, required: bool = False):
    """Return a canonical weighting token, or ``None`` for legacy omission."""

    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise ValueError(
                "connectivity_weighting is required and must be one of "
                f"{list(VALID_CONNECTIVITY_WEIGHTINGS)}."
            )
        return None
    token = str(value).strip().lower()
    if token not in VALID_CONNECTIVITY_WEIGHTINGS:
        raise ValueError(
            f"Invalid connectivity_weighting={value!r}. Expected one of "
            f"{list(VALID_CONNECTIVITY_WEIGHTINGS)}."
        )
    return token


def normalize_tractography_mode(value):
    token = str(value).strip().lower()
    if token not in VALID_TRACTOGRAPHY_MODES:
        raise ValueError(
            f"Invalid tractography mode={value!r}. Expected one of "
            f"{list(VALID_TRACTOGRAPHY_MODES)}."
        )
    return token


def mode_suffix(mode, weighting=None) -> str:
    """Build a legacy or collision-safe weighted tractography suffix."""

    mode_token = normalize_tractography_mode(mode)
    weighting_token = normalize_connectivity_weighting(weighting)
    suffix = f"_{mode_token}"
    if weighting_token is not None:
        suffix += f"_weight-{weighting_token}"
    return suffix


def parse_mode_suffix(value, *, default_mode=None):
    """Return ``(mode, weighting)`` from an output suffix.

    ``_competitive`` and ``_independent`` remain readable legacy identities.
    New identities append ``_weight-unit`` or ``_weight-path_length``.
    """

    suffix = str(value or "").strip().lower()
    if not suffix:
        if default_mode is None:
            raise ValueError("Missing mode suffix and no default_mode provided.")
        return normalize_tractography_mode(default_mode), None
    token = suffix[1:] if suffix.startswith("_") else suffix
    if token in VALID_TRACTOGRAPHY_MODES:
        return token, None
    match = _WEIGHTED_SUFFIX_RE.fullmatch(token)
    if match is None:
        raise ValueError(
            f"Invalid tractography mode suffix {value!r}. Expected a legacy "
            "mode suffix or a suffix ending in _weight-unit or "
            "_weight-path_length."
        )
    return match.group(1), match.group(2)


def raw_unit_id(engine, weighting) -> str:
    engine_token = str(engine).strip().lower()
    weighting_token = normalize_connectivity_weighting(weighting, required=True)
    if engine_token not in RAW_UNIT_IDS:
        raise ValueError(
            f"Unsupported connectivity engine {engine!r}; expected fsl or mrtrix."
        )
    return RAW_UNIT_IDS[engine_token][weighting_token]


def validate_weighted_minimum_total_connectivity(
    weighting,
    minimum_total_connectivity,
    *,
    field: str = "minimum_total_connectivity",
) -> None:
    """Require a zero raw-connectivity threshold for explicit weighting.

    Legacy unweighted callers return unchanged. FSL and MRtrix raw totals use
    different units, so a shared nonzero cutoff is not scientifically portable.
    """

    if normalize_connectivity_weighting(weighting) is None:
        return
    try:
        minimum_total = float(minimum_total_connectivity)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Explicit connectivity_weighting requires {field}=0; "
            f"got {minimum_total_connectivity!r}."
        ) from exc
    if (
        isinstance(minimum_total_connectivity, bool)
        or not math.isfinite(minimum_total)
        or minimum_total != 0.0
    ):
        raise ValueError(
            f"Explicit connectivity_weighting requires {field}=0 because raw "
            "FSL and MRtrix engine units are incomparable before within-voxel "
            f"normalization; got {minimum_total_connectivity!r}."
        )


def probtrackx_path_distribution_flag(weighting) -> str:
    """Map the public weighting mode to ProbtrackX's ``--pd`` switch."""

    token = normalize_connectivity_weighting(weighting, required=True)
    return "--pd" if token == "path_length" else ""
