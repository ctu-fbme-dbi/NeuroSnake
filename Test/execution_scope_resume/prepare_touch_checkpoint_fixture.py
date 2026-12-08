#!/usr/bin/env python3
"""Seed exact synthetic ProbtrackX checkpoint outputs for an offline touch test."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


def _target_source_dir(config: dict, hemisphere: str, compartment: str) -> Path:
    mask_root = Path(config["masks"]["path"])
    configured = Path(
        config["masks"][hemisphere]["target_mask_dir"][compartment]["path"]
    )
    return configured if configured.is_absolute() else mask_root / configured


def _source_targets(
    config: dict,
    hemisphere: str,
    compartments: list[str],
) -> list[tuple[str, Path]]:
    rows: list[tuple[str, Path]] = []
    for compartment in compartments:
        source_dir = _target_source_dir(config, hemisphere, compartment)
        targets = sorted(source_dir.glob("*.nii.gz"), key=lambda path: path.name)
        if not targets:
            raise ValueError(
                f"Touch fixture target directory is empty: {source_dir}"
            )
        for target in targets:
            if target.is_symlink() or not target.is_file():
                raise ValueError(
                    f"Touch fixture target is not a regular file: {target}"
                )
            rows.append((compartment, target))
    basenames = [target.name for _, target in rows]
    if len(set(basenames)) != len(basenames):
        raise ValueError("Touch fixture target basenames are not unique")
    return rows


def prepare_touch_checkpoint_fixture(config_path: Path) -> list[Path]:
    config = yaml.safe_load(config_path.read_text()) or {}
    fsl = config.get("WTA_tractography", {}).get("engines", {}).get("fsl", {})
    weighting = str(config.get("connectivity_weighting", "")).strip()
    if not fsl.get("enabled") or "single" not in fsl.get("target_types", []):
        raise ValueError("Touch fixture requires enabled FSL single-target tractography")
    if fsl.get("modes") != ["competitive"]:
        raise ValueError("Touch fixture requires only competitive FSL mode")
    if weighting not in {"unit", "path_length"}:
        raise ValueError("Touch fixture requires explicit unit or path_length weighting")

    pipeline = config.get("pipeline_settings", {})
    subjects = [str(value) for value in pipeline.get("subjects", [])]
    hemispheres = [str(value) for value in pipeline.get("hemispheres", [])]
    compartments = [str(value) for value in pipeline.get("compartments", [])]
    algorithms = [str(value) for value in fsl.get("mask_algs", [])]
    if not all((subjects, hemispheres, compartments, algorithms)):
        raise ValueError("Touch fixture lacks subjects, hemispheres, compartments, or algorithms")

    output_root = Path(config["output_path"])
    written: list[Path] = []
    for subject in subjects:
        subject_root = output_root / subject
        for hemisphere in hemispheres:
            source_rows = _source_targets(config, hemisphere, compartments)
            for algorithm in algorithms:
                registered_rows: list[tuple[str, Path]] = []
                for compartment, source in source_rows:
                    stem = source.name.removesuffix(".nii.gz")
                    registered = (
                        subject_root
                        / "masks_dwi"
                        / f"target_{hemisphere}"
                        / compartment
                        / f"{stem}_from_mni_in_DWI_{algorithm}_thr.nii.gz"
                    )
                    registered.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, registered)
                    registered_rows.append((compartment, registered))
                    written.append(registered)

                targets_dir = subject_root / "fsl_tract" / "targets"
                targets_dir.mkdir(parents=True, exist_ok=True)
                target_list = (
                    targets_dir
                    / f"{hemisphere}_{algorithm}_st_competitive_targets.txt"
                )
                target_map = (
                    targets_dir
                    / f"{hemisphere}_{algorithm}_st_competitive_target_map.tsv"
                )
                target_list.write_text(
                    "".join(f"{path}\n" for _, path in registered_rows)
                )
                target_map.write_text(
                    "seed_basename\tcompartment\ttarget_path\n"
                    + "".join(
                        f"seeds_to_{path.name}\t{compartment}\t{path}\n"
                        for compartment, path in registered_rows
                    )
                )
                written.extend((target_list, target_map))

                run_dir = (
                    subject_root
                    / "fsl_tract"
                    / (
                        f"tractography_st_{hemisphere}_{algorithm}_competitive_"
                        f"weight-{weighting}"
                    )
                )
                run_dir.mkdir(parents=True, exist_ok=True)
                maps = []
                for _, target in registered_rows:
                    output_map = run_dir / f"seeds_to_{target.name}"
                    shutil.copyfile(target, output_map)
                    maps.append(output_map)
                output_seeds = run_dir / "output_seeds.txt"
                output_seeds.write_text("".join(f"{path}\n" for path in maps))
                fdt_paths = run_dir / "fdt_paths.nii.gz"
                shutil.copyfile(registered_rows[0][1], fdt_paths)
                waytotal = run_dir / "waytotal"
                waytotal.write_text("1\n")
                written.extend((*maps, output_seeds, fdt_paths, waytotal))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    written = prepare_touch_checkpoint_fixture(args.config.resolve())
    print(f"prepared {len(written)} regular touch-checkpoint files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
