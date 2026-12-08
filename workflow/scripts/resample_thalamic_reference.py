#!/usr/bin/env python3
"""Resample FreeSurfer thalamic labels onto the pipeline T1 grid safely."""

from pathlib import Path

import nibabel as nib
import numpy as np

from neurosnake_bootstrap import add_workflow_lib

add_workflow_lib(__file__, globals().get("snakemake"))

from neurosnake.spatial import GridSpec, resample_to_grid  # noqa: E402


def resample_labels(source_path, reference_path, output_path):
    source = nib.load(str(source_path))
    reference = nib.load(str(reference_path))
    source_data = np.asarray(source.dataobj)
    if source_data.ndim != 3 or reference.ndim != 3:
        raise ValueError("Thalamic reference and T1 reference must both be 3-D.")
    if not np.isfinite(source_data).all():
        raise ValueError("Thalamic reference contains non-finite values.")
    if not np.allclose(source_data, np.rint(source_data), atol=1e-5):
        raise ValueError("Thalamic reference must contain integer labels.")

    labels = resample_to_grid(
        np.rint(source_data).astype(np.int32),
        GridSpec.from_image(source),
        GridSpec.from_image(reference),
        kind="label",
        interpolation="nearest",
        fill_value=0,
    ).data.astype(np.int16)
    if np.count_nonzero(labels) == 0:
        raise ValueError(
            "FreeSurfer labels do not overlap the pipeline T1 grid in world space."
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.int16)
    nib.save(nib.Nifti1Image(labels, reference.affine, header), str(output))
    return output


def _run_from_snakemake(snakemake):
    resample_labels(
        snakemake.input.labels,
        snakemake.input.reference,
        snakemake.output.labels,
    )


if "snakemake" in globals():
    _run_from_snakemake(globals()["snakemake"])
