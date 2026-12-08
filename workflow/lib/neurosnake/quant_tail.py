"""Shared threshold resolution for the legacy quant winning-tail classifier."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any


ShellRunner = Callable[..., str]


def _finite(value: Any, description: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{description} is not finite.")
    return result


def resolve_tail_threshold(
    shell: ShellRunner,
    max_map: str | Path,
    parameters: dict[str, Any],
    engine: str,
) -> tuple[float, str]:
    """Resolve the inclusive probability threshold used by tail assignment.

    ``shell`` follows Snakemake's callable contract: it accepts a command string
    and ``read=True`` and returns captured stdout. In SD mode the support maximum
    is queried first so MRtrix never invokes ``mrstats -ignorezero`` on an empty
    image.
    """

    floor = _finite(parameters["min_probability_floor"], "minimum probability floor")
    mode = str(parameters["threshold_mode"])
    path = str(max_map)

    if mode == "absolute":
        threshold = _finite(
            parameters["absolute_threshold"], "absolute probability threshold"
        )
        state = "configured_absolute"
    elif mode == "sd":
        if engine == "fsl":
            bounds = shell(f'fslstats "{path}" -R', read=True).strip().split()
            if len(bounds) < 2:
                raise ValueError("fslstats -R did not return a minimum and maximum.")
            maximum = _finite(bounds[1], "FSL winning-ratio maximum")
            if maximum <= 0:
                return floor, "no_positive_support"
            stats = shell(f'fslstats "{path}" -M -S', read=True).strip().split()
            if len(stats) < 2:
                raise ValueError("fslstats -M -S did not return a mean and SD.")
            mean_value = _finite(stats[0], "FSL winning-ratio mean")
            sd_value = _finite(stats[1], "FSL winning-ratio SD")
        elif engine == "mrtrix":
            maximum_output = shell(
                f'mrstats "{path}" -output max', read=True
            ).strip().split()
            if not maximum_output:
                raise ValueError("mrstats -output max did not return a maximum.")
            maximum = _finite(maximum_output[0], "MRtrix winning-ratio maximum")
            if maximum <= 0:
                return floor, "no_positive_support"
            mean_output = shell(
                f'mrstats "{path}" -output mean -ignorezero', read=True
            ).strip().split()
            sd_output = shell(
                f'mrstats "{path}" -output std -ignorezero', read=True
            ).strip().split()
            if not mean_output or not sd_output:
                raise ValueError("mrstats did not return a positive-support mean and SD.")
            mean_value = _finite(mean_output[0], "MRtrix winning-ratio mean")
            sd_value = _finite(sd_output[0], "MRtrix winning-ratio SD")
        else:
            raise ValueError(f"Unsupported tail-threshold engine: {engine!r}.")

        multiplier = _finite(parameters["sd_above_mean"], "SD multiplier")
        threshold = _finite(
            mean_value + multiplier * sd_value,
            "estimated probability-tail threshold",
        )
        state = "estimated_from_positive_support"
    else:
        raise ValueError(f"Unsupported probability-tail threshold mode: {mode!r}.")

    return max(threshold, floor), state
