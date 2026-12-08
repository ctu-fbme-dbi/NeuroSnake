#!/usr/bin/env python3
"""Create tiny, valid, deidentified inputs for NeuroSnake dry-run scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


AFFINE = np.array(
    [
        [2.0, 0.0, 0.0, -2.0],
        [0.0, 2.0, 0.0, -2.0],
        [0.0, 0.0, 2.0, -2.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

# One b=0 volume and six distinct directions: the smallest series the input audit accepts
# (fewer than six directions cannot define a diffusion tensor).
MULTI_BVALS = [0, 1000, 2000, 1000, 2000, 1000, 2000]
SINGLE_BVALS = [0, 1000, 1000, 1000, 1000, 1000, 1000]
_DIAGONAL = float(np.sqrt(0.5))
BVECS = np.array(
    [
        [0.0, 1.0, 0.0, 0.0, _DIAGONAL, _DIAGONAL, 0.0],
        [0.0, 0.0, 1.0, 0.0, _DIAGONAL, 0.0, _DIAGONAL],
        [0.0, 0.0, 0.0, 1.0, 0.0, _DIAGONAL, _DIAGONAL],
    ]
)

PHASE_ENCODING = {
    "AP": "j-",
    "PA": "j",
    "LR": "i",
    "RL": "i-",
}


def _save_nifti(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data), AFFINE), str(path))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_gradients(base: Path, stem: str, bvals: list[int]) -> None:
    (base / f"{stem}.bval").write_text(" ".join(map(str, bvals)) + "\n")
    (base / f"{stem}.bvec").write_text(
        "\n".join(" ".join(f"{value:g}" for value in row) for row in BVECS) + "\n"
    )


def _dwi_data() -> np.ndarray:
    data = np.zeros((3, 3, 3, len(MULTI_BVALS)), dtype=np.float32)
    data[1, 1, 1, :] = [100.0, 80.0, 60.0, 70.0, 55.0, 75.0, 50.0]
    return data


def _t1_data() -> np.ndarray:
    data = np.zeros((3, 3, 3), dtype=np.float32)
    data[1, 1, 1] = 100.0
    return data


def _mask_data(offset: int = 0) -> np.ndarray:
    data = np.zeros((3, 3, 3), dtype=np.uint8)
    data[1, 1, 1 + offset] = 1
    return data


def _write_custom(root: Path, bvals: list[int]) -> None:
    base = root / "merged" / "base"
    base.mkdir(parents=True, exist_ok=True)
    for stem in PHASE_ENCODING:
        _save_nifti(base / f"{stem}.nii.gz", _dwi_data())
        _write_gradients(base, stem, bvals)
        _write_json(
            base / f"{stem}.json",
            {
                "PhaseEncodingDirection": PHASE_ENCODING[stem],
                "TotalReadoutTime": 0.052 if stem in {"AP", "PA"} else 0.066,
            },
        )
    _save_nifti(base / "T1.nii.gz", _t1_data())
    _write_json(base / "T1.json", {"Modality": "MR"})


def _write_bids(root: Path) -> None:
    _write_json(
        root / "dataset_description.json",
        {
            "Name": "NeuroSnake synthetic dry-run fixture",
            "BIDSVersion": "1.10.0",
        },
    )
    dwi = root / "sub-merged" / "dwi"
    anat = root / "sub-merged" / "anat"
    for phase in ("LR", "RL"):
        stem = f"sub-merged_dir-{phase}_dwi"
        _save_nifti(dwi / f"{stem}.nii.gz", _dwi_data())
        _write_gradients(dwi, stem, MULTI_BVALS)
        _write_json(
            dwi / f"{stem}.json",
            {
                "PhaseEncodingDirection": PHASE_ENCODING[phase],
                "TotalReadoutTime": 0.066,
            },
        )
    _save_nifti(anat / "sub-merged_T1w.nii.gz", _t1_data())
    _write_json(anat / "sub-merged_T1w.json", {"Modality": "MR"})


def _write_hcp_preprocessed(root: Path) -> None:
    base = root / "merged" / "base"
    source = base / "hcp_preprocessed"
    source.mkdir(parents=True, exist_ok=True)
    _save_nifti(base / "T1.nii.gz", _t1_data())
    _write_json(base / "T1.json", {"Modality": "MR"})
    _save_nifti(source / "data.nii.gz", _dwi_data())
    _write_gradients(source, "gradient", MULTI_BVALS)
    (source / "gradient.bval").replace(source / "bvals")
    (source / "gradient.bvec").replace(source / "bvecs")
    _save_nifti(source / "nodif_brain_mask.nii.gz", _mask_data())
    _write_json(
        source / "import_manifest.json",
        {
            "dataset": "synthetic_hcp_preprocessed",
            "processing_level": "minimally_preprocessed",
            "schema_version": 1,
        },
    )

    bedpostx = source / "hcp_bedpostx"
    for name in (
        "merged_th1samples.nii.gz",
        "merged_ph1samples.nii.gz",
        "merged_f1samples.nii.gz",
        "merged_th2samples.nii.gz",
        "merged_ph2samples.nii.gz",
        "merged_f2samples.nii.gz",
        "merged_th3samples.nii.gz",
        "merged_ph3samples.nii.gz",
        "merged_f3samples.nii.gz",
        "mean_f1samples.nii.gz",
        "dyads1.nii.gz",
        "nodif_brain_mask.nii.gz",
    ):
        _save_nifti(bedpostx / name, _mask_data())


def _write_masks(root: Path) -> None:
    paths = [
        "thalamic_new/seeds/L_thalamus_seed.nii.gz",
        "thalamic_new/seeds/R_thalamus_seed.nii.gz",
        "thalamic_new/targets/left/left_target_01.nii.gz",
        "thalamic_new/targets/left/left_target_02.nii.gz",
        "thalamic_new/targets/right/right_target_01.nii.gz",
        "thalamic_new/targets/right/right_target_02.nii.gz",
        "thalamic_p3/targets/left/mask_motor_L.nii.gz",
        "thalamic_p3/targets/left/mask_occipital_L.nii.gz",
        "thalamic_p3/targets/left/mask_parietal_L.nii.gz",
        "thalamic_p3/targets/left/mask_prefrontal_L.nii.gz",
        "thalamic_p3/targets/left/mask_premotor_L.nii.gz",
        "thalamic_p3/targets/left/mask_somatosensory_L.nii.gz",
        "thalamic_p3/targets/left/mask_temporal_L.nii.gz",
        "thalamic_p3/targets/right/mask_motor_R.nii.gz",
        "thalamic_p3/targets/right/mask_occipital_R.nii.gz",
        "thalamic_p3/targets/right/mask_parietal_R.nii.gz",
        "thalamic_p3/targets/right/mask_prefrontal_R.nii.gz",
        "thalamic_p3/targets/right/mask_premotor_R.nii.gz",
        "thalamic_p3/targets/right/mask_somatosensory_R.nii.gz",
        "thalamic_p3/targets/right/mask_temporal_R.nii.gz",
        "Avoid_masks/avoid_example_01.nii.gz",
        "striatum/seeds/L_striatum_seed.nii.gz",
        "striatum/seeds/R_striatum_seed.nii.gz",
    ]
    for hemisphere in ("left", "right"):
        for compartment in ("striosome", "matrix"):
            for index in (1, 2):
                paths.append(
                    f"striatum/targets/{hemisphere}/{compartment}/"
                    f"{compartment}_target_{index:02d}.nii.gz"
                )
    for index, relative in enumerate(paths):
        _save_nifti(root / relative, _mask_data(index % 2))
    (root / "thalamic_new/targets/empty").mkdir(parents=True, exist_ok=True)


def _write_templates(root: Path) -> None:
    for relative in (
        "fsl_templates/MNI152_T1_1mm.nii.gz",
        "fsl_templates/MNI152_T1_1mm_brain.nii.gz",
        "fsl_templates/MNI152_T1_1mm_brain_mask_dil.nii.gz",
        "oasis/T_template0.nii.gz",
        "oasis/T_template0_BrainCerebellumProbabilityMask.nii.gz",
    ):
        _save_nifti(root / relative, _mask_data())


def build_fixtures(root: Path) -> Path:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    _write_custom(root / "custom_multi", MULTI_BVALS)
    _write_custom(root / "custom_single", SINGLE_BVALS)
    _write_bids(root / "bids_multi")
    _write_hcp_preprocessed(root / "hcp_preprocessed")
    _write_masks(root / "masks")
    _write_templates(root)
    (root / "output").mkdir(exist_ok=True)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(build_fixtures(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
