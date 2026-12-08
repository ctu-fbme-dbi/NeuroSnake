#!/usr/bin/env python3
"""Validate and normalize NeuroSnake's non-tractography stage selector.

``enabled_stages`` is the canonical key. ``enabled_rules`` is accepted only as
a compatibility alias in a selector layer or standalone config where the
canonical key is absent. Composition must normalize each layer before merging
so a later legacy overlay retains normal overlay precedence.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


CANONICAL_STAGE_KEY = "enabled_stages"
LEGACY_STAGE_KEY = "enabled_rules"

STAGE_SELECTOR_CONFLICT = (
    "[CONFIG_STAGE_KEY_CONFLICT] stage-selector-conflict: 'enabled_stages' "
    "and deprecated 'enabled_rules' "
    "cannot be combined in the same configuration mapping."
)
STAGE_SELECTOR_NULL = (
    "stage-selector-null: 'enabled_stages' must be a YAML list; explicit null "
    "is not allowed."
)
STAGE_SELECTOR_MISSING = (
    "stage-selector-missing: pipeline stages are not set; define "
    "'enabled_stages' as a YAML list (an empty list is valid)."
)
STAGE_SELECTOR_DEPRECATED = (
    "stage-selector-deprecated: config key 'enabled_rules' is deprecated; "
    "rename it to 'enabled_stages'. The alias remains accepted only in a "
    "mapping where 'enabled_stages' is absent."
)


class StageSelectorError(ValueError):
    """Raised when the stage-selector contract is invalid."""


def _with_source(message: str, source: str | Path | None) -> str:
    return f"{message} Source: {source}" if source else message


def resolve_enabled_stages(
    cfg: Mapping[str, Any],
    *,
    source: str | Path | None = None,
    require: bool = True,
    warn: Callable[[str], None] | None = None,
) -> tuple[list[Any] | None, str | None]:
    """Return ``(stages, source_key)`` after enforcing selector identity.

    The returned list is a shallow copy, so callers can safely place it under
    the canonical key without modifying the input layer.
    """
    if not isinstance(cfg, Mapping):
        raise StageSelectorError(
            _with_source(
                "stage-selector-config-type: configuration root must be a YAML mapping.",
                source,
            )
        )

    has_canonical = CANONICAL_STAGE_KEY in cfg
    has_legacy = LEGACY_STAGE_KEY in cfg
    if has_canonical and has_legacy:
        raise StageSelectorError(_with_source(STAGE_SELECTOR_CONFLICT, source))

    if has_canonical:
        stages = cfg[CANONICAL_STAGE_KEY]
        if stages is None:
            raise StageSelectorError(_with_source(STAGE_SELECTOR_NULL, source))
        key = CANONICAL_STAGE_KEY
    elif has_legacy:
        stages = cfg[LEGACY_STAGE_KEY]
        if stages is None:
            raise StageSelectorError(
                _with_source(
                    "stage-selector-null: deprecated 'enabled_rules' must be a "
                    "YAML list; explicit null is not allowed.",
                    source,
                )
            )
        key = LEGACY_STAGE_KEY
        if warn is not None:
            warn(_with_source(STAGE_SELECTOR_DEPRECATED, source))
    elif require:
        raise StageSelectorError(_with_source(STAGE_SELECTOR_MISSING, source))
    else:
        return None, None

    if not isinstance(stages, list):
        raise StageSelectorError(
            _with_source(
                f"stage-selector-type: '{key}' must be a YAML list "
                f"(got {type(stages).__name__}).",
                source,
            )
        )
    return list(stages), key


def canonicalize_stage_selector(
    cfg: Mapping[str, Any],
    *,
    source: str | Path | None = None,
    require: bool = True,
    warn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Return a copy using only ``enabled_stages`` for the selector."""
    stages, key = resolve_enabled_stages(
        cfg,
        source=source,
        require=require,
        warn=warn,
    )
    normalized = dict(cfg)
    if key is None:
        return normalized
    normalized[CANONICAL_STAGE_KEY] = stages
    normalized.pop(LEGACY_STAGE_KEY, None)
    return normalized


def _stage_value_uses_fs(value: Any) -> bool:
    if isinstance(value, Mapping):
        return _stage_value_uses_fs(
            value.get("algorithms", value.get("backends", []))
        )
    if isinstance(value, str):
        return value.strip().lower() == "fs"
    if isinstance(value, (list, tuple, set)):
        return any(str(item).strip().lower() == "fs" for item in value)
    return False


def enabled_stages_use_freesurfer(stages: Sequence[Any]) -> bool:
    """Return whether a canonical stage list selects the ``fs`` backend."""
    for item in stages:
        if isinstance(item, str):
            if item.strip().lower().endswith("_fs"):
                return True
            continue
        if not isinstance(item, Mapping):
            continue
        for stage, backends in item.items():
            if str(stage).strip().lower().endswith("_fs"):
                return True
            if _stage_value_uses_fs(backends):
                return True
    return False


def config_uses_freesurfer(cfg: Mapping[str, Any]) -> bool:
    """Return whether an enabled pipeline feature requires a FreeSurfer licence."""
    stages, _ = resolve_enabled_stages(cfg, require=True)
    if enabled_stages_use_freesurfer(stages or []):
        return True
    thalamic_reference = cfg.get("thalamic_nuclei_reference") or {}
    if isinstance(thalamic_reference, Mapping) and bool(
        thalamic_reference.get("enabled", False)
    ):
        return True
    wta_cfg = cfg.get("WTA_tractography") or {}
    if not isinstance(wta_cfg, Mapping):
        return False
    engines = wta_cfg.get("engines", wta_cfg)
    if not isinstance(engines, Mapping):
        return False
    for engine in engines.values():
        # The runtime parser accepts booleans as enable/disable shorthands, but
        # an enabled engine still needs a mapping to declare mask_algs.
        if isinstance(engine, bool) or not isinstance(engine, Mapping):
            continue
        if engine.get("enabled", True) and _stage_value_uses_fs(
            engine.get("mask_algs", [])
        ):
            return True
    return False


def _load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise StageSelectorError(
            _with_source(
                "stage-selector-config-type: configuration root must be a YAML mapping.",
                path,
            )
        )
    return loaded


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("config")
    fs_parser = subparsers.add_parser("inspect-freesurfer")
    fs_parser.add_argument("config")
    args = parser.parse_args(argv)

    try:
        cfg = _load_config(args.config)
        normalized = canonicalize_stage_selector(
            cfg,
            source=args.config,
            require=True,
            warn=(
                (lambda message: print(f"WARNING: {message}", file=sys.stderr))
                if args.command == "validate"
                else None
            ),
        )
        if args.command == "inspect-freesurfer":
            licence = str((normalized.get("singularity") or {}).get("fs_license") or "").strip()
            used = "true" if config_uses_freesurfer(normalized) else "false"
            print(f"{used}\t{licence}")
    except (OSError, yaml.YAMLError, StageSelectorError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
