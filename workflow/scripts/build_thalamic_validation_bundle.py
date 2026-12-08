#!/usr/bin/env python3
"""Create a reduced, checksummed thalamic validation download bundle."""

import csv
import hashlib
import os
import shutil
import tarfile
import tempfile
from pathlib import Path


REFERENCE_KEEP = {
    "thalamic_nuclei_labels_fsvoxel.nii.gz",
    "thalamic_nuclei_left_labels_fsvoxel.nii.gz",
    "thalamic_nuclei_right_labels_fsvoxel.nii.gz",
    "thalamic_nuclei_left_union_fsvoxel.nii.gz",
    "thalamic_nuclei_right_union_fsvoxel.nii.gz",
    "thalamic_nuclei_label_manifest.tsv",
    "thalamic_nuclei_volumes.txt",
    "thalamic_nuclei_left.stats",
    "thalamic_nuclei_right.stats",
    "reference_provenance.json",
    "freesurfer_version.txt",
    "command.txt",
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_files(reference_dir, convergence_dirs, target_dirs, underlays):
    selected = []
    reference_dir = Path(reference_dir)
    for name in sorted(REFERENCE_KEEP):
        path = reference_dir / name
        if path.is_file():
            selected.append((path, Path("reference") / name, "structural_reference"))

    for directory in convergence_dirs:
        directory = Path(directory)
        method = directory.relative_to(directory.parents[1])
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.name.startswith(".snakemake"):
                selected.append(
                    (
                        path,
                        Path("convergence") / method / path.relative_to(directory),
                        "convergence_result",
                    )
                )

    for directory in target_dirs:
        directory = Path(directory)
        method = directory.relative_to(directory.parents[1])
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "raw" in path.relative_to(directory).parts:
                continue
            if path.name.startswith(".snakemake"):
                continue
            selected.append(
                (
                    path,
                    Path("target_parcellation") / method / path.relative_to(directory),
                    "target_probability_or_uncertainty",
                )
            )

    for path in underlays:
        path = Path(path)
        selected.append((path, Path("underlays") / path.name, "qc_underlay"))
    return selected


def build_bundle(
    *, reference_dir, convergence_dirs, target_dirs, underlays, out_dir, subject
):
    destination = Path(out_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        selected = _selected_files(
            reference_dir, convergence_dirs, target_dirs, underlays
        )
        archive = temporary / f"{subject}_thalamic_validation_bundle.tar.gz"
        records = [
            {
                "relative_path": str(Path(subject) / relative),
                "role": role,
                "size_bytes": source.stat().st_size,
                "sha256": _sha256(source),
            }
            for source, relative, role in selected
        ]
        manifest = temporary / "download_manifest.tsv"
        with manifest.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["relative_path", "role", "size_bytes", "sha256"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(records)
        with tarfile.open(archive, "w:gz") as handle:
            for source, relative, _role in selected:
                handle.add(
                    source, arcname=str(Path(subject) / relative), recursive=False
                )
            handle.add(
                manifest,
                arcname=str(Path(subject) / "download_manifest.tsv"),
                recursive=False,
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
    build_bundle(
        reference_dir=snakemake.input.reference,
        convergence_dirs=list(snakemake.input.convergence),
        target_dirs=list(snakemake.input.target_parcellations),
        underlays=list(snakemake.input.underlays),
        out_dir=snakemake.output.out_dir,
        subject=snakemake.wildcards.subject,
    )


if "snakemake" in globals():
    _run_from_snakemake(globals()["snakemake"])
