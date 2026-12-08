"""Configuration contract for diffusion-space brain-mask providers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


DWI_BRAIN_MASK_CONTRACT_VERSION = "1"

DWI_BRAIN_MASK_CONSUMERS = (
    "bedpostx",
    "fsl_tractography",
    "quant",
)

DWI_BRAIN_MASK_PROVIDERS = (
    "fsl",
    "ants",
    "synthstrip",
)

# Preserve the historical pipeline until a study explicitly freezes one common
# provider. BedpostX used the T1 mask projected with ANTs, whereas ProbTrackX
# and quantitative rules used the legacy ``*_fsl`` mask.
LEGACY_DWI_BRAIN_MASK_PROVIDERS = {
    "bedpostx": "ants",
    "fsl_tractography": "fsl",
    "quant": "fsl",
}

_PROVIDER_ALIASES = {
    "bet": "fsl",
    "freesurfer": "synthstrip",
    "fs": "synthstrip",
}


def _normalize_provider(value: Any, context: str) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError(
            f"{context} must be one of: {', '.join(DWI_BRAIN_MASK_PROVIDERS)}."
        )
    provider = str(value).strip().lower()
    provider = _PROVIDER_ALIASES.get(provider, provider)
    if provider not in DWI_BRAIN_MASK_PROVIDERS:
        raise ValueError(
            f"Invalid {context}={value!r}. Expected one of: "
            f"{', '.join(DWI_BRAIN_MASK_PROVIDERS)}."
        )
    return provider


def resolve_dwi_brain_mask_providers(config: Mapping[str, Any]) -> dict[str, str]:
    """Resolve the selected provider for every downstream mask consumer.

    ``pipeline_settings.dwi_brain_mask`` accepts either a scalar provider,
    which applies to every consumer, or a mapping with ``default`` and/or the
    consumer keys in :data:`DWI_BRAIN_MASK_CONSUMERS`. When omitted, the exact
    historical mixed-provider behavior is retained.
    """

    pipeline_settings = config.get("pipeline_settings", {})
    if not isinstance(pipeline_settings, Mapping):
        raise ValueError("pipeline_settings must be a mapping.")

    raw = pipeline_settings.get("dwi_brain_mask")
    resolved = dict(LEGACY_DWI_BRAIN_MASK_PROVIDERS)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return resolved

    if not isinstance(raw, Mapping):
        provider = _normalize_provider(raw, "pipeline_settings.dwi_brain_mask")
        return {consumer: provider for consumer in DWI_BRAIN_MASK_CONSUMERS}

    allowed = {"default", *DWI_BRAIN_MASK_CONSUMERS}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ValueError(
            "pipeline_settings.dwi_brain_mask contains unsupported keys: "
            + ", ".join(unknown)
            + ". Allowed keys: "
            + ", ".join(sorted(allowed))
            + "."
        )

    if "default" in raw:
        default = _normalize_provider(
            raw["default"], "pipeline_settings.dwi_brain_mask.default"
        )
        resolved = {consumer: default for consumer in DWI_BRAIN_MASK_CONSUMERS}

    for consumer in DWI_BRAIN_MASK_CONSUMERS:
        if consumer in raw:
            resolved[consumer] = _normalize_provider(
                raw[consumer], f"pipeline_settings.dwi_brain_mask.{consumer}"
            )
    return resolved


def get_dwi_brain_mask_provider(config: Mapping[str, Any], consumer: str) -> str:
    """Return one canonical provider for a named downstream consumer."""

    if consumer not in DWI_BRAIN_MASK_CONSUMERS:
        raise ValueError(
            f"Unknown diffusion brain-mask consumer {consumer!r}. Expected one of: "
            f"{', '.join(DWI_BRAIN_MASK_CONSUMERS)}."
        )
    return resolve_dwi_brain_mask_providers(config)[consumer]


def dwi_brain_mask_filename(provider: str) -> str:
    """Return the provider-specific mask filename after validation."""

    canonical = _normalize_provider(provider, "diffusion brain-mask provider")
    return f"mean_b0_brain_mask_{canonical}.nii.gz"
