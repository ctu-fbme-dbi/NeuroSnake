import json

import nibabel as nib
import numpy as np
import pytest

from p3prod.analysis import analyze_p3
from p3prod.constants import AnalysisError, TARGET_IDS
from p3prod.output import write_outputs


def test_output_bundle_contains_npz_maps_and_no_track_json(synthetic_inputs):
    result = analyze_p3(
        tck_path=synthetic_inputs["tck"],
        seeds_path=synthetic_inputs["seeds"],
        seed_mask_path=synthetic_inputs["seed_mask"],
        midline_mask_path=synthetic_inputs["midline_mask"],
        target_paths=synthetic_inputs["targets"],
        length_histogram_edges_mm=[0, 1, 3, 5],
    )
    output = synthetic_inputs["tmp_path"] / "analysis"
    write_outputs(result, output)
    assert (output / "seed_maps.npz").is_file()
    assert (output / "summary.json").is_file()
    assert (output / "motor.unit_hit_over_attempts.nii.gz").is_file()
    assert (output / "motor.conditional_proportion.nii.gz").is_file()
    assert (output / "accepted_counts.nii.gz").is_file()
    assert (output / "wta_labels.nii.gz").is_file()

    with np.load(output / "seed_maps.npz", allow_pickle=False) as archive:
        assert tuple(archive["target_ids"]) == TARGET_IDS
        assert archive["target_counts"].shape == (4, 7)
        assert archive["attempts"].tolist() == [5000, 5000, 5000, 5000]

    motor_map = np.asanyarray(
        nib.load(output / "motor.unit_hit_over_attempts.nii.gz").dataobj
    )
    assert motor_map[0, 0, 1] == pytest.approx(1.0 / 5000.0)
    assert motor_map[0, 1, 1] == pytest.approx(0.5 / 5000.0)
    wta = np.asanyarray(nib.load(output / "wta_labels.nii.gz").dataobj)
    assert wta[0, 0, 1] == 1
    assert wta[0, 1, 1] == -1
    assert wta[0, 2, 1] == 0

    summary = json.loads((output / "summary.json").read_text())
    assert "output_manifest" in summary
    assert "accepted_seed_records" not in summary
    with pytest.raises(AnalysisError, match="already exists"):
        write_outputs(result, output)
