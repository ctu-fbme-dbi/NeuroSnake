"""Image I/O and figure rendering used by the visual subject QC report."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qc_fixture import AFFINE, nii, write_mif  # noqa: E402
from neurosnake import qc_render as qr  # noqa: E402


def _volume(shape=(5, 6, 7)):
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape)


@pytest.mark.parametrize(
    "layout",
    ["+0,+1,+2", "-0,-1,+2", "+2,+0,+1", "-1,+0,-2", "+1,-2,+0"],
)
def test_mif_reader_honours_every_stride_layout(tmp_path, layout):
    data = _volume()
    path = write_mif(tmp_path / "x.mif", data, layout=layout)
    header = qr.read_mif_header(path)
    assert header.dims == [5, 6, 7]
    np.testing.assert_array_equal(np.asarray(qr._mif_array(header)), data)


def test_mif_reader_4d_volume_selection_scaling_and_gradients(tmp_path):
    data = np.stack([_volume() * (k + 1) for k in range(3)], axis=3)
    scheme = [[0, 0, 1, 0], [1, 0, 0, 1000], [0, 1, 0, 2000]]
    path = write_mif(tmp_path / "dwi.mif", data, layout="-0,-1,+2,+3", dw_scheme=scheme)
    table = qr.gradient_table(path)
    assert table.shape == (3, 4)
    assert list(table[:, 3]) == [0, 1000, 2000]
    vol = qr.load_volume(path, volume=2)
    np.testing.assert_allclose(vol.data, data[..., 2])


def test_mif_reader_bit_masks(tmp_path):
    mask = (_volume() % 3 == 0).astype(np.uint8)
    path = write_mif(tmp_path / "mask.mif", mask, datatype="Bit", layout="+0,+1,+2")
    vol = qr.load_volume(path)
    np.testing.assert_array_equal(vol.data > 0, mask.astype(bool))


def test_mif_affine_matches_nifti_convention(tmp_path):
    data = _volume()
    mif = qr.load_volume(write_mif(tmp_path / "a.mif", data))
    nifti = qr.load_volume(nii(tmp_path / "a.nii.gz", data))
    np.testing.assert_allclose(mif.affine, nifti.affine, atol=1e-5)
    np.testing.assert_allclose(mif.data, nifti.data)


def test_canonical_reorients_flipped_and_permuted_axes(tmp_path):
    data = _volume()
    flipped = np.array([[0, -2.0, 0, 10], [2.0, 0, 0, -5], [0, 0, 2.0, 0], [0, 0, 0, 1]])
    vol = qr.load_volume(nii(tmp_path / "f.nii.gz", data, flipped))
    np.testing.assert_allclose(np.diag(vol.affine)[:3], [2.0, 2.0, 2.0])
    reference = qr.load_volume(nii(tmp_path / "r.nii.gz", data))
    resampled = qr.to_grid(vol, reference)
    assert resampled.shape3 == reference.shape3


def test_to_grid_nearest_neighbour_is_identity_on_same_grid(tmp_path):
    vol = qr.load_volume(nii(tmp_path / "a.nii.gz", _volume()))
    assert qr.to_grid(vol, vol) is vol
    shifted = qr.Vol(vol.data, vol.affine @ np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
    moved = qr.to_grid(shifted, vol)
    np.testing.assert_allclose(moved.data[1:], vol.data[:-1])


def test_figures_render_png_files(tmp_path):
    shape = (16, 18, 12)
    data = np.random.default_rng(1).random(shape).astype(np.float32) + 1
    mask = np.zeros(shape)
    mask[5:9, 6:10, 4:8] = 1
    background = qr.Vol(data, AFFINE)
    overlay = qr.Overlay(qr.Vol(mask, AFFINE), "fill", "#ff0000", "seed")
    labels = qr.Overlay(qr.Vol(mask * 2, AFFINE), "labels")
    outputs = [
        qr.fig_ortho(tmp_path / "o.png", background, [overlay, labels], title="t"),
        qr.fig_mosaic(tmp_path / "m.png", background, [overlay]),
        qr.fig_compare(tmp_path / "c.png", [("a", background, {}), ("b", background, {"cmap": "magma"})]),
        qr.fig_mip(tmp_path / "p.png", background, qr.Vol(mask * 5, AFFINE)),
        qr.fig_lines(tmp_path / "l.png", {"x": [0, 1, 2]}, xlabel="v", ylabel="mm"),
        qr.fig_heatmap(tmp_path / "h.png", np.eye(4), xlabel="a", ylabel="b"),
        qr.fig_sphere(tmp_path / "s.png", np.array([[1, 0, 0, 1000], [0, 1, 0, 1000], [0, 0, 0, 0]], float)),
        qr.fig_rgb(tmp_path / "r.png", qr.Vol(np.random.default_rng(2).random(shape + (3,)), AFFINE)),
    ]
    for output in outputs:
        assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_edges_and_color_fa_shapes():
    shape = (10, 10, 10)
    vol = qr.Vol(np.indices(shape).sum(0).astype(np.float32) + 1, AFFINE)
    edges = qr.edges(vol)
    assert edges.data.shape == shape and set(np.unique(edges.data)) <= {0.0, 1.0}
    rgb = qr.color_fa(qr.Vol(np.full(shape, 0.5), AFFINE), qr.Vol(np.ones(shape + (3,)), AFFINE))
    assert rgb.data.shape == shape + (3,)
    np.testing.assert_allclose(rgb.data, 0.5)


def test_missing_image_is_a_render_error(tmp_path):
    with pytest.raises(qr.QcRenderError):
        qr.load_volume(tmp_path / "absent.nii.gz")


def _png_width(path):
    return int.from_bytes(path.read_bytes()[16:20], "big")


def test_panel_images_are_at_least_1200_pixels_wide(tmp_path):
    shape = (16, 18, 12)
    background = qr.Vol(np.random.default_rng(1).random(shape).astype(np.float32) + 1, AFFINE)
    mask = np.zeros(shape)
    mask[5:9, 6:10, 4:8] = 1
    outputs = {
        "ortho": qr.fig_ortho(tmp_path / "o.png", background, [qr.Overlay(qr.Vol(mask, AFFINE), "fill", "#ff0000", "seed")]),
        "compare": qr.fig_compare(
            tmp_path / "c.png",
            [(name, background, {}) for name in "abcd"],
            planes=("axial", "coronal", "sagittal"),
        ),
        "mosaic": qr.fig_mosaic(tmp_path / "m.png", background),
        "mip": qr.fig_mip(tmp_path / "p.png", background, qr.Vol(mask * 5, AFFINE)),
        "lines": qr.fig_lines(tmp_path / "l.png", {"x": [0, 1, 2]}, xlabel="v", ylabel="mm"),
        "heatmap": qr.fig_heatmap(tmp_path / "h.png", np.eye(4), xlabel="a", ylabel="b"),
    }
    for name, path in outputs.items():
        assert _png_width(path) >= 1200, name


def test_palette_has_sixteen_distinct_colours_and_cycles_only_beyond_them():
    assert len(qr.QUALITATIVE_COLORS) >= 16
    assert len(set(qr.QUALITATIVE_COLORS)) == len(qr.QUALITATIVE_COLORS)
    assert len(set(qr.palette(9))) == 9
    assert qr.palette(len(qr.QUALITATIVE_COLORS) + 1)[-1] == qr.QUALITATIVE_COLORS[0]


def test_label_map_legend_names_every_target_with_its_colour(tmp_path):
    shape = (16, 18, 12)
    background = qr.Vol(np.random.default_rng(3).random(shape).astype(np.float32) + 1, AFFINE)
    labels = np.zeros(shape, dtype=np.float32)
    labels[5:9, 6:10, 4:6] = 1
    labels[5:9, 6:10, 6:8] = 2
    overlay = qr.Overlay(qr.Vol(labels, AFFINE), "labels", alpha=0.6, names={1: "T01", 2: "T02"})
    entries = qr.legend_entries([overlay])
    assert entries == [("T01", qr.QUALITATIVE_COLORS[0]), ("T02", qr.QUALITATIVE_COLORS[1])]
    assert qr.fig_ortho(tmp_path / "l.png", background, [overlay]).is_file()


def test_path_projection_colour_window_ignores_a_single_outlier():
    heat = np.zeros((20, 20, 20), dtype=np.float32)
    heat[2:12, 2:12, 2:12] = np.random.default_rng(4).uniform(1, 100, (10, 10, 10))
    heat[15, 15, 15] = 1e6
    _, low, high = qr.heat_window(heat)
    assert np.expm1(high) < 1000
    assert low > 0


def test_path_projection_has_a_colour_bar(tmp_path, monkeypatch):
    shape = (16, 18, 12)
    background = qr.Vol(np.random.default_rng(1).random(shape).astype(np.float32) + 1, AFFINE)
    heat = qr.Vol(np.random.default_rng(5).uniform(0, 50, shape).astype(np.float32), AFFINE)
    captured = {}
    original = qr._save

    def spy(figure, output, title):
        captured["axes"] = len(figure.axes)
        return original(figure, output, title)

    monkeypatch.setattr(qr, "_save", spy)
    qr.fig_mip(tmp_path / "p.png", background, heat, unit="samples")
    assert captured["axes"] == 4  # three projections and the colour bar


def test_sphere_figure_keeps_a_natural_six_by_five_aspect(tmp_path, monkeypatch):
    captured = {}
    original = qr._save

    def spy(figure, output, title):
        captured["size"] = tuple(figure.get_size_inches())
        return original(figure, output, title)

    monkeypatch.setattr(qr, "_save", spy)
    qr.fig_sphere(tmp_path / "s.png", np.array([[1, 0, 0, 1000], [0, 1, 0, 1000], [0, 0, 0, 0]], float))
    assert captured["size"] == pytest.approx((6.0, 5.0))


def test_path_window_draws_low_nonzero_voxels_and_keeps_zero_transparent():
    projection = np.array([[0.0, 1e-3, 0.5, 4.0]])
    layer = qr.mip_layer(projection, 0.2, 3.0)
    assert layer.mask.tolist() == [[True, False, False, False]]
    assert layer.data[0, 1] == pytest.approx(0.2)
    assert layer.data[0, 3] == pytest.approx(3.0)


def test_path_projection_uses_the_window_layer(tmp_path, monkeypatch):
    shape = (16, 18, 12)
    background = qr.Vol(np.random.default_rng(1).random(shape).astype(np.float32) + 1, AFFINE)
    heat = qr.Vol(np.random.default_rng(6).uniform(0, 50, shape).astype(np.float32), AFFINE)
    seen = []
    original = qr.mip_layer

    def spy(projection, low, high):
        seen.append((low, high))
        return original(projection, low, high)

    monkeypatch.setattr(qr, "mip_layer", spy)
    qr.fig_mip(tmp_path / "p.png", background, heat, unit="samples")
    assert len(seen) == 3 and all(low < high for low, high in seen)
