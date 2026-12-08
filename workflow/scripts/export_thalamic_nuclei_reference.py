#!/usr/bin/env python3
"""Export FreeSurfer thalamic nuclei as validation-ready reference artifacts."""

import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np


def read_compression_lut(path):
    """Read ``original_id compressed_id name r g b a`` atlas rows."""
    rows = []
    with open(path) as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 3 or not fields[0].lstrip("-").isdigit():
                continue
            rows.append(
                {
                    "original_id": int(fields[0]),
                    "compressed_id": int(fields[1]),
                    "name": fields[2],
                }
            )
    if not rows:
        raise ValueError(f"No label rows found in FreeSurfer LUT: {path}")
    return rows


def _thalamic_hemisphere(row):
    original_id = row["original_id"]
    if 8100 <= original_id < 8200 and row["name"].startswith("Left-"):
        return "left"
    if 8200 <= original_id < 8300 and row["name"].startswith("Right-"):
        return "right"
    return None


def identify_label_encoding(segmentation, lut_rows):
    """Detect whether an output uses original or compressed atlas IDs."""
    observed = set(int(value) for value in np.unique(segmentation) if value != 0)
    thalamic = [row for row in lut_rows if _thalamic_hemisphere(row)]
    original_hits = len(observed.intersection(row["original_id"] for row in thalamic))
    compressed_hits = len(observed.intersection(row["compressed_id"] for row in thalamic))
    if original_hits == compressed_hits == 0:
        raise ValueError("Segmentation contains no thalamic labels listed in the atlas LUT.")
    return "original_id" if original_hits >= compressed_hits else "compressed_id"


def split_thalamic_labels(segmentation, lut_rows, encoding):
    left_ids = [row[encoding] for row in lut_rows if _thalamic_hemisphere(row) == "left"]
    right_ids = [row[encoding] for row in lut_rows if _thalamic_hemisphere(row) == "right"]
    left = np.where(np.isin(segmentation, left_ids), segmentation, 0)
    right = np.where(np.isin(segmentation, right_ids), segmentation, 0)
    return left.astype(np.int16), right.astype(np.int16)


def export_reference(
    *,
    segmentation_path,
    fsvoxel_segmentation_path,
    volumes_path,
    left_stats_path,
    right_stats_path,
    lut_path,
    posterior_dir,
    freesurfer_version_path,
    command_path,
    out_dir,
    subject,
    atlas_version,
    reconstruction_record_path=None,
    reconstruction_mode=None,
    source_subject_dir=None,
    container_image=None,
    comparison_space="t1",
):
    highres_image = nib.load(str(segmentation_path))
    highres = np.asarray(highres_image.dataobj).astype(np.int32)
    fsvoxel_image = nib.load(str(fsvoxel_segmentation_path))
    fsvoxel = np.asarray(fsvoxel_image.dataobj).astype(np.int32)
    lut_rows = read_compression_lut(lut_path)
    encoding = identify_label_encoding(highres, lut_rows)
    left, right = split_thalamic_labels(highres, lut_rows, encoding)
    fs_left, fs_right = split_thalamic_labels(fsvoxel, lut_rows, encoding)

    destination = Path(out_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        def save(data, affine, header, path, dtype):
            local_header = header.copy()
            local_header.set_data_dtype(dtype)
            nib.save(
                nib.Nifti1Image(np.asarray(data, dtype=dtype), affine, local_header),
                str(path),
            )

        shutil.copy2(segmentation_path, temporary / Path(segmentation_path).name)
        shutil.copy2(
            fsvoxel_segmentation_path,
            temporary / Path(fsvoxel_segmentation_path).name,
        )
        shutil.copy2(volumes_path, temporary / "thalamic_nuclei_volumes.txt")
        shutil.copy2(left_stats_path, temporary / "thalamic_nuclei_left.stats")
        shutil.copy2(right_stats_path, temporary / "thalamic_nuclei_right.stats")
        shutil.copy2(lut_path, temporary / "compressionLookupTable.txt")
        shutil.copy2(freesurfer_version_path, temporary / "freesurfer_version.txt")
        shutil.copy2(command_path, temporary / "command.txt")
        if reconstruction_record_path:
            shutil.copy2(
                reconstruction_record_path,
                temporary / "reconstruction.txt",
            )

        save(
            highres,
            highres_image.affine,
            highres_image.header,
            temporary / "thalamic_nuclei_labels_highres.nii.gz",
            np.int16,
        )
        save(
            left,
            highres_image.affine,
            highres_image.header,
            temporary / "thalamic_nuclei_left_labels_highres.nii.gz",
            np.int16,
        )
        save(
            right,
            highres_image.affine,
            highres_image.header,
            temporary / "thalamic_nuclei_right_labels_highres.nii.gz",
            np.int16,
        )
        save(
            left > 0,
            highres_image.affine,
            highres_image.header,
            temporary / "thalamic_nuclei_left_union_highres.nii.gz",
            np.uint8,
        )
        save(
            right > 0,
            highres_image.affine,
            highres_image.header,
            temporary / "thalamic_nuclei_right_union_highres.nii.gz",
            np.uint8,
        )
        save(
            fsvoxel,
            fsvoxel_image.affine,
            fsvoxel_image.header,
            temporary / "thalamic_nuclei_labels_fsvoxel.nii.gz",
            np.int16,
        )
        save(
            fs_left,
            fsvoxel_image.affine,
            fsvoxel_image.header,
            temporary / "thalamic_nuclei_left_labels_fsvoxel.nii.gz",
            np.int16,
        )
        save(
            fs_right,
            fsvoxel_image.affine,
            fsvoxel_image.header,
            temporary / "thalamic_nuclei_right_labels_fsvoxel.nii.gz",
            np.int16,
        )
        save(
            fs_left > 0,
            fsvoxel_image.affine,
            fsvoxel_image.header,
            temporary / "thalamic_nuclei_left_union_fsvoxel.nii.gz",
            np.uint8,
        )
        save(
            fs_right > 0,
            fsvoxel_image.affine,
            fsvoxel_image.header,
            temporary / "thalamic_nuclei_right_union_fsvoxel.nii.gz",
            np.uint8,
        )

        observed = set(int(value) for value in np.unique(highres))
        with (temporary / "thalamic_nuclei_label_manifest.tsv").open(
            "w", newline=""
        ) as handle:
            fields = [
                "name",
                "hemisphere",
                "original_id",
                "compressed_id",
                "observed_id",
                "present",
                "encoding",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for row in lut_rows:
                hemisphere = _thalamic_hemisphere(row)
                if hemisphere is None:
                    continue
                observed_id = row[encoding]
                writer.writerow(
                    {
                        **row,
                        "hemisphere": hemisphere,
                        "observed_id": observed_id,
                        "present": str(observed_id in observed).lower(),
                        "encoding": encoding,
                    }
                )

        posterior_out = temporary / "posteriors"
        posterior_out.mkdir()
        posterior_files = sorted(Path(posterior_dir).glob("posterior_*.mgz"))
        for path in posterior_files:
            shutil.copy2(path, posterior_out / path.name)

        provenance = {
            "subject": str(subject),
            "implementation": "freesurfer_t1",
            "atlas_version": str(atlas_version),
            "label_encoding": encoding,
            "posterior_count": len(posterior_files),
            "reference_space_primary": "freesurfer_t1_highres",
            "comparison_space_requested": str(comparison_space),
            "independent_of_diffusion": True,
            "use_as_seed": False,
            "reconstruction_mode": str(reconstruction_mode or "unknown"),
            "source_subject_directory": str(source_subject_dir or "unknown"),
            "container_image": str(container_image or "unknown"),
            "freesurfer_version": Path(freesurfer_version_path).read_text().strip(),
            "command": Path(command_path).read_text().strip(),
        }
        (temporary / "reference_provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        (temporary / ".complete").write_text("ok\n")

        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def _run_from_snakemake(snakemake):
    export_reference(
        segmentation_path=snakemake.input.segmentation,
        fsvoxel_segmentation_path=snakemake.input.fsvoxel,
        volumes_path=snakemake.input.volumes,
        left_stats_path=snakemake.input.left_stats,
        right_stats_path=snakemake.input.right_stats,
        lut_path=snakemake.input.lut,
        posterior_dir=snakemake.input.posteriors,
        freesurfer_version_path=snakemake.input.version,
        command_path=snakemake.input.command,
        out_dir=snakemake.output.out_dir,
        subject=snakemake.wildcards.subject,
        atlas_version=snakemake.params.atlas_version,
        reconstruction_record_path=snakemake.input.reconstruction,
        reconstruction_mode=snakemake.params.reconstruction_mode,
        source_subject_dir=snakemake.params.source_subject_dir,
        container_image=snakemake.params.container_image,
        comparison_space=snakemake.params.comparison_space,
    )


if "snakemake" in globals():
    _run_from_snakemake(globals()["snakemake"])
