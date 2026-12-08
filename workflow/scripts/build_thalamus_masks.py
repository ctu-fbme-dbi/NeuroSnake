#!/usr/bin/env python3
"""Build the thalamus preset seeds and cortical targets from FSL's Harvard-Oxford atlas.

The recipe names the atlas files, the seed label of each hemisphere and the cortical
labels of each target. Nothing is written unless every mask is non-empty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

import nibabel as nib
import numpy as np


RECIPE_SCHEMA = "neurosnake.thalamus-mask-recipe.v1"
RECEIPT_SCHEMA = "neurosnake.thalamus-mask-receipt.v1"
RECEIPT_NAME = "mask_recipe_receipt.json"
DEFAULT_RECIPE = (
    Path(__file__).resolve().parents[1] / "configs" / "masks" / "thalamus_harvard_oxford_recipe.json"
)
HEMISPHERES = (("left", "L"), ("right", "R"))
MIDLINE_CHOICES = ("left", "right", "exclude")
TARGET_NAME = re.compile(r"[A-Za-z0-9_]+")
# Voxels whose world x lies within this distance of 0 are on the midline plane.
MIDLINE_TOLERANCE_MM = 1e-6


class ThalamusMaskError(Exception):
    """A recipe, atlas or output problem that stops the build."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ThalamusMaskError(message)


def _validate_recipe(recipe: Any) -> None:
    _require(isinstance(recipe, dict), "recipe must be a JSON object")
    _require(recipe.get("schema_version") == RECIPE_SCHEMA, "recipe schema_version is not supported")
    _require(
        isinstance(recipe.get("atlas_folder"), str) and recipe["atlas_folder"],
        "recipe atlas_folder must be a folder name",
    )
    for kind in ("cortical", "subcortical"):
        spec = recipe.get(kind)
        _require(
            isinstance(spec, dict)
            and all(isinstance(spec.get(key), str) and spec.get(key) for key in ("image", "xml")),
            f"recipe {kind} needs image and xml file names",
        )
    threshold = recipe.get("probability_threshold")
    _require(
        threshold is None
        or (isinstance(threshold, int) and not isinstance(threshold, bool) and 0 <= threshold <= 100),
        "recipe probability_threshold must be null or an integer from 0 to 100",
    )
    _require(
        recipe.get("midline_voxels") in MIDLINE_CHOICES,
        "recipe midline_voxels must be left, right or exclude",
    )
    seeds = recipe.get("seeds")
    _require(
        isinstance(seeds, dict)
        and set(seeds) == {"left", "right"}
        and all(isinstance(name, str) and name for name in seeds.values()),
        "recipe seeds must name a left and a right label",
    )
    targets = recipe.get("targets")
    _require(isinstance(targets, dict) and targets, "recipe targets must be a non-empty object")
    for target, labels in targets.items():
        _require(TARGET_NAME.fullmatch(target) is not None, f"target name {target!r} is not valid")
        _require(
            isinstance(labels, list)
            and labels
            and all(isinstance(label, str) and label for label in labels),
            f"target {target} must list label names",
        )
        if len(set(labels)) != len(labels):
            repeated = sorted({label for label in labels if labels.count(label) > 1})
            raise ThalamusMaskError(f"target {target} lists {repeated[0]!r} twice")


def load_recipe(path: Path) -> dict[str, Any]:
    try:
        recipe = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ThalamusMaskError(f"cannot read recipe {path.name}") from exc
    _validate_recipe(recipe)
    return recipe


def _load_image(path: Path) -> nib.Nifti1Image:
    try:
        return nib.load(path)
    except Exception as exc:
        raise ThalamusMaskError(f"cannot read atlas image {path.name}") from exc


def _load_labels(path: Path) -> dict[str, int]:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ThalamusMaskError(f"cannot read atlas label file {path.name}") from exc
    labels: dict[str, int] = {}
    for node in root.iter("label"):
        if node.text is None or node.get("index") is None:
            continue
        name = node.text.strip()
        try:
            index = int(node.get("index"))
        except ValueError as exc:
            raise ThalamusMaskError(f"cannot read atlas label file {path.name}") from exc
        _require(name not in labels, f"label {name!r} appears twice in {path.name}")
        labels[name] = index
    return labels


def _label_index(labels: dict[str, int], name: str, xml_name: str) -> int:
    _require(name in labels, f"label {name!r} is not in {xml_name}")
    return labels[name]


def _label_selector(
    image: nib.Nifti1Image, threshold: int | None, kind: str
) -> Callable[[int], np.ndarray]:
    """Return a function giving the voxels of a label index in one atlas image.

    A 3-D maxprob image stores label index + 1 as the voxel value. A 4-D probability
    image stores one volume per label index, and a voxel belongs to the label when its
    value is at least the threshold.
    """
    if image.ndim == 3:
        _require(threshold is None, f"{kind} image is 3-D; probability_threshold must be null")
        data = np.asanyarray(image.dataobj)
        return lambda index: data == index + 1
    _require(image.ndim == 4, f"{kind} image must be 3-D or 4-D")
    _require(threshold is not None, f"{kind} image is 4-D; probability_threshold is required")
    volumes = image.shape[3]

    def select(index: int) -> np.ndarray:
        _require(index < volumes, f"{kind} image has no volume for label index {index}")
        return np.asanyarray(image.dataobj[..., index]) >= threshold

    return select


def _side_masks(union: np.ndarray, affine: np.ndarray, midline: str) -> dict[str, np.ndarray]:
    shape = union.shape
    x = (
        affine[0, 0] * np.arange(shape[0], dtype=np.float64)[:, None, None]
        + affine[0, 1] * np.arange(shape[1], dtype=np.float64)[None, :, None]
        + affine[0, 2] * np.arange(shape[2], dtype=np.float64)[None, None, :]
        + affine[0, 3]
    )
    on_midline = np.abs(x) < MIDLINE_TOLERANCE_MM
    left = (x < 0) | (on_midline & (midline == "left"))
    right = (x > 0) | (on_midline & (midline == "right"))
    return {"left": union & left, "right": union & right}


def _to_image(mask: np.ndarray, reference: nib.Nifti1Image) -> nib.Nifti1Image:
    image = nib.Nifti1Image(mask.astype(np.float32), reference.affine)
    image.set_qform(reference.affine, code=int(reference.header["qform_code"]))
    image.set_sform(reference.affine, code=int(reference.header["sform_code"]))
    return image


def _add_mask(
    images: dict[str, nib.Nifti1Image],
    summary: dict[str, Any],
    key: tuple[str, ...],
    relative: str,
    mask: np.ndarray,
    reference: nib.Nifti1Image,
) -> None:
    _require(bool(mask.any()), f"empty mask {relative}")
    images[relative] = _to_image(mask, reference)
    node = summary
    for part in key[:-1]:
        node = node.setdefault(part, {})
    node[key[-1]] = {"file": relative, "voxels": int(np.count_nonzero(mask))}


def _build_masks(
    atlas_dir: Path, recipe: dict[str, Any]
) -> tuple[dict[str, nib.Nifti1Image], dict[str, Any], dict[str, Path]]:
    folder = atlas_dir / recipe["atlas_folder"]
    files = {
        "cortical_image": folder / recipe["cortical"]["image"],
        "cortical_xml": atlas_dir / recipe["cortical"]["xml"],
        "subcortical_image": folder / recipe["subcortical"]["image"],
        "subcortical_xml": atlas_dir / recipe["subcortical"]["xml"],
    }
    for role, path in files.items():
        _require(path.is_file(), f"atlas file {path.name} ({role}) not found")

    threshold = recipe["probability_threshold"]
    cortical = _load_image(files["cortical_image"])
    subcortical = _load_image(files["subcortical_image"])
    _require(
        cortical.shape[:3] == subcortical.shape[:3] and np.allclose(cortical.affine, subcortical.affine),
        "cortical and subcortical atlas images are on different grids",
    )
    cortical_labels = _load_labels(files["cortical_xml"])
    subcortical_labels = _load_labels(files["subcortical_xml"])
    select_cortical = _label_selector(cortical, threshold, "cortical")
    select_subcortical = _label_selector(subcortical, threshold, "subcortical")

    images: dict[str, nib.Nifti1Image] = {}
    summary: dict[str, Any] = {}
    for hemisphere, suffix in HEMISPHERES:
        label = recipe["seeds"][hemisphere]
        index = _label_index(subcortical_labels, label, recipe["subcortical"]["xml"])
        relative = f"seeds/{suffix}_thalamus_seed.nii.gz"
        _add_mask(
            images, summary, ("seeds", hemisphere), relative,
            select_subcortical(index), cortical,
        )

    for target, labels in recipe["targets"].items():
        union = np.zeros(cortical.shape[:3], dtype=bool)
        for label in labels:
            union |= select_cortical(_label_index(cortical_labels, label, recipe["cortical"]["xml"]))
        sides = _side_masks(union, cortical.affine, recipe["midline_voxels"])
        for hemisphere, suffix in HEMISPHERES:
            relative = f"targets/{hemisphere}/mask_{target}_{suffix}.nii.gz"
            _add_mask(
                images, summary, ("targets", hemisphere, target), relative,
                sides[hemisphere], cortical,
            )

    return images, summary, files


def build(atlas_dir: Path, recipe_path: Path, output: Path) -> None:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ThalamusMaskError(f"output {output.name} exists and is not an empty folder")
    recipe = load_recipe(recipe_path)
    images, summary, files = _build_masks(atlas_dir, recipe)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "recipe": {
            "file": recipe_path.name,
            "sha256": _sha256(recipe_path),
            "content": recipe,
        },
        "atlas_folder": recipe["atlas_folder"],
        "atlas_files": {
            role: {"file": path.name, "sha256": _sha256(path)} for role, path in files.items()
        },
        "masks": summary,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    try:
        for relative, image in images.items():
            (staging / relative).parent.mkdir(parents=True, exist_ok=True)
            nib.save(image, staging / relative)
        (staging / RECEIPT_NAME).write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if output.exists():
            output.rmdir()
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _default_atlas_dir() -> Path:
    fsldir = os.environ.get("FSLDIR")
    if not fsldir:
        raise ThalamusMaskError("FSLDIR is not set; pass --atlas-dir")
    return Path(fsldir) / "data" / "atlases"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build thalamus seed and target masks from the Harvard-Oxford atlas."
    )
    parser.add_argument("--atlas-dir", type=Path, help="atlas root (default: $FSLDIR/data/atlases)")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE, help="recipe JSON")
    parser.add_argument("--output", type=Path, required=True, help="new folder for the masks")
    args = parser.parse_args(argv)
    try:
        build(args.atlas_dir or _default_atlas_dir(), args.recipe, args.output)
    except (ThalamusMaskError, OSError) as exc:
        message = str(exc) if isinstance(exc, ThalamusMaskError) else (exc.strerror or "write failed")
        print(f"error: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
