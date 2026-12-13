"""The ``-eddy_options`` value that the eddy rules pass to ``dwifslpreproc``.

Without ``--initrand`` eddy selects the voxels for its hyperparameter estimation with
an unseeded random generator, so two runs on the same input give different corrected
images. ``--initrand`` seeds that generator (eddy's default seed for the bare flag), and
repeated runs on one machine are then identical. ``dwi_preprocessing.eddy_initrand:
false`` restores the unseeded selection and the rule's options exactly as given.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def eddy_options_argument(base_options: str, preprocessing: Mapping[str, Any] | None) -> str:
    """Return ``base_options`` plus ``--initrand`` unless the config disables it.

    The value keeps its leading space so that dwifslpreproc does not read it as one of
    its own options.
    """
    if any(token.startswith("--initrand") for token in base_options.split()):
        raise ValueError(
            "The eddy base options already contain --initrand; "
            "set dwi_preprocessing.eddy_initrand instead."
        )
    enabled = (preprocessing or {}).get("eddy_initrand", True)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"dwi_preprocessing.eddy_initrand must be true or false, not {enabled!r}."
        )
    if not enabled:
        return base_options
    return f"{base_options.rstrip()} --initrand "
