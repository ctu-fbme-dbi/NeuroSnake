#!/usr/bin/env python3
"""Inspect brain-mask configuration requirements before workflow execution."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


WORKFLOW_LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.brain_masks import resolve_dwi_brain_mask_providers  # noqa: E402
from config_stage_selector import resolve_enabled_stages  # noqa: E402


DEFAULT_SYNTHSTRIP_CONTAINER = "docker://freesurfer/synthstrip:latest"


def _stage_selects_synthstrip_validation(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "synthstrip_validation"
    if isinstance(value, Mapping):
        return any(
            _stage_selects_synthstrip_validation(key)
            or _stage_selects_synthstrip_validation(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set)):
        return any(_stage_selects_synthstrip_validation(item) for item in value)
    return False


def synthstrip_requirement(config: Mapping[str, Any]) -> tuple[str, tuple[str, ...]] | None:
    """Return the configured SynthStrip container and the reasons it is needed."""

    pipeline_settings = config.get("pipeline_settings", {})
    if not isinstance(pipeline_settings, Mapping):
        raise ValueError("pipeline_settings must be a mapping.")

    reasons: list[str] = []
    t1_provider = str(
        pipeline_settings.get("t1_brain_extraction", "ants")
    ).strip().lower()
    if t1_provider == "synthstrip":
        reasons.append("pipeline_settings.t1_brain_extraction")

    dwi_providers = resolve_dwi_brain_mask_providers(config)
    synthstrip_consumers = sorted(
        consumer
        for consumer, provider in dwi_providers.items()
        if provider == "synthstrip"
    )
    if synthstrip_consumers:
        reasons.append(
            "pipeline_settings.dwi_brain_mask["
            + ",".join(synthstrip_consumers)
            + "]"
        )

    enabled_stages, _ = resolve_enabled_stages(config, require=False)
    if _stage_selects_synthstrip_validation(enabled_stages):
        reasons.append("enabled_stages[synthstrip_validation]")

    if not reasons:
        return None

    singularity = config.get("singularity", {})
    if not isinstance(singularity, Mapping):
        raise ValueError("singularity must be a mapping.")
    container = str(
        singularity.get("synthstrip") or DEFAULT_SYNTHSTRIP_CONTAINER
    ).strip()
    if not container:
        raise ValueError("singularity.synthstrip cannot be blank when SynthStrip is selected.")
    return container, tuple(reasons)


def _load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError("configuration root must be a YAML mapping.")
    return loaded


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("synthstrip-container",),
        help="Print the selected SynthStrip container, or nothing when unused.",
    )
    parser.add_argument("config")
    args = parser.parse_args(argv)

    try:
        requirement = synthstrip_requirement(_load_config(args.config))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if requirement is not None:
        container, reasons = requirement
        print(
            "[BRAIN_MASK_CONTAINER] SynthStrip selected by " + ", ".join(reasons),
            file=sys.stderr,
        )
        print(container)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
