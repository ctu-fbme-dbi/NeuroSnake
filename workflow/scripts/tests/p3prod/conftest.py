from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pytest


WORKFLOW_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKFLOW_ROOT / "lib"))

from p3prod.constants import TARGET_IDS  # noqa: E402


def save_mask(path: Path, data: np.ndarray) -> str:
    nib.save(
        nib.Nifti1Image(data.astype(np.uint8), np.eye(4)),
        str(path),
    )
    return str(path)


@pytest.fixture
def synthetic_inputs(tmp_path):
    shape = (7, 3, 3)
    seed = np.zeros(shape, dtype=bool)
    seed[0, 0, 0] = True
    seed[0, 0, 1] = True
    seed[0, 1, 1] = True
    seed[0, 2, 1] = True
    midline = np.zeros(shape, dtype=bool)
    midline[1, 2, 1] = True

    target_data = {target: np.zeros(shape, dtype=bool) for target in TARGET_IDS}
    target_data["motor"][3, 1, 1] = True
    target_data["motor"][3, 0, 1] = True
    target_data["occipital"][3, 1, 1] = True
    target_data["occipital"][3, 2, 1] = True
    target_data["parietal"][5, 0, 0] = True
    target_data["prefrontal"][5, 0, 1] = True
    target_data["premotor"][5, 0, 2] = True
    target_data["somatosensory"][5, 2, 0] = True
    target_data["temporal"][5, 2, 2] = True

    seed_path = save_mask(tmp_path / "seed.nii.gz", seed)
    midline_path = save_mask(tmp_path / "midline.nii.gz", midline)
    target_paths = {
        target: save_mask(tmp_path / f"{target}.nii.gz", target_data[target])
        for target in TARGET_IDS
    }
    streamlines = [
        np.asarray([[0.0, 1.0, 1.0], [2.6, 1.0, 1.0]], dtype=np.float32),
        np.asarray([[0.0, 0.0, 1.0], [2.6, 0.0, 1.0]], dtype=np.float32),
        np.asarray([[0.0, 2.0, 1.0], [2.6, 2.0, 1.0]], dtype=np.float32),
    ]
    tck_path = tmp_path / "tracks.tck"
    tractogram = nib.streamlines.Tractogram(
        streamlines, affine_to_rasmm=np.eye(4)
    )
    nib.streamlines.save(tractogram, str(tck_path))
    seeds_path = tmp_path / "successful_seeds.txt"
    seeds_path.write_text(
        "\n".join(
            [
                "# Track_index, Seed_index, Pos_x, Pos_y, Pos_z",
                "0,0,0,1.1,1",
                "0,0,0,1,1",
                "1,0,0,0,1",
                "2,0,0,2,1",
                "3,0,6,2,2",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "tck": str(tck_path),
        "seeds": str(seeds_path),
        "seed_mask": seed_path,
        "midline_mask": midline_path,
        "targets": target_paths,
        "tmp_path": tmp_path,
    }
