import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import overlap_metrics as om


def test_compute_label_overlap_rows():
    a = np.zeros((4, 4, 4), np.int16)
    a[0:2] = 1
    a[2:4] = 2
    b = np.zeros((4, 4, 4), np.int16)
    b[0:2] = 1
    b[2:4] = 2
    names = {1: "motor", 2: "occipital"}
    rows = om.compute_label_overlap(a, b, names)
    dice = {(r["label"], r["metric"]): r["value"] for r in rows}
    assert dice[("motor", "dice")] == 1.0
    assert dice[("occipital", "dice")] == 1.0
    assert any(
        r["label"] == "__all__" and r["metric"] == "adjusted_rand_index" for r in rows
    )
    voxel_geometry = [r for r in rows if r["metric"] == "centroid_shift_vox"]
    assert voxel_geometry
    assert {
        (r["unit"], r["metric_version"]) for r in voxel_geometry
    } == {("voxel_index", "neurosnake-label-overlap-voxel-v1")}
