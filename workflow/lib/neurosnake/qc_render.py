"""Image I/O and headless figure rendering for the subject QC report.

Only NumPy, nibabel and matplotlib are used, so every function runs on the
host Python of the ``neurosnake`` environment without containers.  MRtrix
``.mif`` images are read by a small built-in reader (uncompressed or ``.mif.gz``
with the data in the same file, every MRtrix scalar data type including
``Bit``), so denoising, Gibbs and FOD products can be shown without extra
conversion jobs.

All volumes are re-oriented to the closest canonical RAS+ orientation before
display; axial panels are shown in neurological convention (patient left on
the image left), which every figure labels explicitly.
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


class QcRenderError(ValueError):
    """An image cannot be read or rendered for QC."""


_MIF_TYPES = {
    "Int8": "i1",
    "UInt8": "u1",
    "Int16LE": "<i2",
    "UInt16LE": "<u2",
    "Int16BE": ">i2",
    "UInt16BE": ">u2",
    "Int32LE": "<i4",
    "UInt32LE": "<u4",
    "Int32BE": ">i4",
    "UInt32BE": ">u4",
    "Int64LE": "<i8",
    "UInt64LE": "<u8",
    "Int64BE": ">i8",
    "UInt64BE": ">u8",
    "Float32LE": "<f4",
    "Float32BE": ">f4",
    "Float64LE": "<f8",
    "Float64BE": ">f8",
    # Native-endian aliases written by some MRtrix versions.
    "Int16": "=i2",
    "UInt16": "=u2",
    "Int32": "=i4",
    "UInt32": "=u4",
    "Float32": "=f4",
    "Float64": "=f8",
}


@dataclass
class MifHeader:
    dims: list[int]
    vox: list[float]
    layout: list[tuple[int, int]]  # (sign, stride rank) per axis
    datatype: str
    affine: np.ndarray
    offset: int
    data_file: Path
    gzipped: bool
    scaling: tuple[float, float]
    dw_scheme: list[list[float]]
    fields: dict[str, list[str]]


def read_mif_header(path: str | Path) -> MifHeader:
    """Parse an MRtrix ``.mif``/``.mif.gz`` header."""

    source = Path(path)
    gzipped = source.name.endswith(".gz")
    opener = gzip.open if gzipped else open
    try:
        with opener(source, "rb") as handle:
            raw = handle.read(1 << 20)
    except OSError as exc:
        raise QcRenderError(f"Cannot read MRtrix image {source.name}: {exc}") from exc
    text = raw.decode("latin-1", errors="replace")
    if not text.startswith("mrtrix image") or "\nEND\n" not in text:
        raise QcRenderError(f"Invalid MRtrix image header: {source.name}")
    fields: dict[str, list[str]] = {}
    for line in text.split("\nEND\n", 1)[0].split("\n")[1:]:
        key, separator, value = line.partition(":")
        if separator:
            fields.setdefault(key.strip(), []).append(value.strip())
    try:
        dims = [int(item) for item in fields["dim"][0].split(",")]
        vox_raw = fields.get("vox", ["1," * len(dims)])[0].split(",")
        vox = [
            float(item) if item.strip() not in {"", "nan", "NaN"} else 1.0
            for item in vox_raw
            if item.strip() != ""
        ]
        vox += [1.0] * (len(dims) - len(vox))
        layout = []
        for item in fields["layout"][0].split(","):
            item = item.strip()
            sign = -1 if item.startswith("-") else 1
            layout.append((sign, int(item.lstrip("+-"))))
        datatype = fields["datatype"][0]
        file_entry = fields["file"][0].split()
    except (KeyError, IndexError, ValueError) as exc:
        raise QcRenderError(f"Incomplete MRtrix header: {source.name}") from exc
    if len(layout) != len(dims):
        raise QcRenderError(f"MRtrix layout/dim mismatch: {source.name}")
    if datatype not in _MIF_TYPES and datatype != "Bit":
        raise QcRenderError(f"Unsupported MRtrix datatype {datatype}: {source.name}")
    if file_entry[0] == ".":
        data_file = source
        offset = int(file_entry[1]) if len(file_entry) > 1 else 0
    else:
        data_file = source.parent / file_entry[0]
        offset = int(file_entry[1]) if len(file_entry) > 1 else 0
        gzipped = data_file.name.endswith(".gz")
    transform = np.eye(4)
    rows = fields.get("transform", [])
    if len(rows) >= 3:
        for index in range(3):
            transform[index, :] = [float(item) for item in rows[index].split(",")][:4]
    affine = transform.copy()
    affine[:3, :3] = transform[:3, :3] * np.asarray(vox[:3], dtype=float)
    scaling = (0.0, 1.0)
    if "scaling" in fields:
        parts = [float(item) for item in fields["scaling"][0].split(",")]
        if len(parts) == 2:
            scaling = (parts[0], parts[1])
    dw_scheme = []
    for row in fields.get("dw_scheme", []):
        try:
            dw_scheme.append([float(item) for item in row.split(",")])
        except ValueError:
            continue
    return MifHeader(
        dims=dims,
        vox=vox,
        layout=layout,
        datatype=datatype,
        affine=affine,
        offset=offset,
        data_file=data_file,
        gzipped=gzipped,
        scaling=scaling,
        dw_scheme=dw_scheme,
        fields=fields,
    )


def _mif_array(header: MifHeader) -> np.ndarray:
    """Return the full image as an array indexed in header axis order."""

    count = int(np.prod(header.dims))
    ndim = len(header.dims)
    ranks = [rank for _, rank in header.layout]
    order = sorted(range(ndim), key=lambda axis: ranks[axis])  # fastest first
    storage_shape = tuple(header.dims[axis] for axis in reversed(order))
    if header.datatype == "Bit":
        nbytes = (count + 7) // 8
        raw = _read_bytes(header, nbytes)
        flat = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")[:count]
        stored = flat.reshape(storage_shape).astype(np.uint8)
    else:
        dtype = np.dtype(_MIF_TYPES[header.datatype])
        if header.gzipped:
            raw = _read_bytes(header, count * dtype.itemsize)
            stored = np.frombuffer(raw, dtype=dtype).reshape(storage_shape)
        else:
            stored = np.memmap(
                header.data_file,
                dtype=dtype,
                mode="r",
                offset=header.offset,
                shape=storage_shape,
            )
    # storage axis k corresponds to header axis order[ndim-1-k]
    position = {axis: ndim - 1 - order.index(axis) for axis in range(ndim)}
    array = stored.transpose([position[axis] for axis in range(ndim)])
    flips = tuple(axis for axis, (sign, _) in enumerate(header.layout) if sign < 0)
    if flips:
        array = np.flip(array, axis=flips)
    return array


def _read_bytes(header: MifHeader, nbytes: int) -> bytes:
    opener = gzip.open if header.gzipped else open
    with opener(header.data_file, "rb") as handle:
        handle.seek(header.offset)
        data = handle.read(nbytes)
    if len(data) < nbytes:
        raise QcRenderError(f"MRtrix image data is truncated: {header.data_file.name}")
    return data


@dataclass
class Vol:
    """A 3D (or 3D+channel) volume in canonical RAS+ voxel orientation."""

    data: np.ndarray
    affine: np.ndarray
    source: str = ""

    @property
    def shape3(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.data.shape[:3])  # type: ignore[return-value]

    @property
    def zooms(self) -> np.ndarray:
        return np.sqrt((self.affine[:3, :3] ** 2).sum(axis=0))


def gradient_table(path: str | Path) -> np.ndarray | None:
    """Return an N×4 [x, y, z, b] table from a .mif header or FSL sidecars."""

    path = Path(path)
    if _is_mif(path):
        scheme = read_mif_header(path).dw_scheme
        return np.asarray(scheme, dtype=float) if scheme else None
    stem = str(path)
    for suffix in (".nii.gz", ".nii"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    bval = _first_existing([Path(stem + ".bval"), Path(stem + ".bvals")])
    bvec = _first_existing([Path(stem + ".bvec"), Path(stem + ".bvecs")])
    if bval is None:
        return None
    return read_fsl_gradients(bval, bvec)


def read_fsl_gradients(bval: Path, bvec: Path | None) -> np.ndarray:
    values = np.loadtxt(bval, ndmin=1).astype(float).ravel()
    if bvec is not None and bvec.is_file():
        vectors = np.loadtxt(bvec, ndmin=2).astype(float)
        if vectors.shape[0] != 3 and vectors.shape[1] == 3:
            vectors = vectors.T
        if vectors.shape[1] != values.size:
            vectors = np.zeros((3, values.size))
    else:
        vectors = np.zeros((3, values.size))
    return np.column_stack([vectors.T, values])


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for candidate in paths:
        if candidate.is_file():
            return candidate
    return None


def _is_mif(path: Path) -> bool:
    return path.name.endswith((".mif", ".mif.gz"))


def load_volume(
    path: str | Path,
    *,
    volume: int | None = 0,
    channels: bool = False,
) -> Vol:
    """Load one 3D volume (or all channels when ``channels``) in RAS+ order."""

    path = Path(path)
    if not path.is_file():
        raise QcRenderError(f"Image is missing: {path.name}")
    if _is_mif(path):
        header = read_mif_header(path)
        array = _mif_array(header)
        affine = header.affine
        intercept, slope = header.scaling
    else:
        import nibabel as nib

        try:
            image = nib.load(str(path))
        except Exception as exc:  # nibabel raises several types
            raise QcRenderError(f"Cannot read image {path.name}: {exc}") from exc
        array = image.dataobj
        affine = np.asarray(image.affine, dtype=float)
        intercept, slope = 0.0, 1.0
    shape = tuple(array.shape)
    if len(shape) < 3:
        raise QcRenderError(f"Image is not 3D: {path.name}")
    if len(shape) == 3 or channels:
        data = np.asarray(array[...], dtype=np.float32)
        if len(shape) > 4:
            data = data.reshape(shape[:3] + (-1,))
    else:
        index = 0 if volume is None else int(volume)
        extra = int(np.prod(shape[3:]))
        if index < 0 or index >= extra:
            raise QcRenderError(f"Volume {index} outside image {path.name}")
        if len(shape) == 4:
            data = np.asarray(array[..., index], dtype=np.float32)
        else:
            data = np.asarray(array[...], dtype=np.float32).reshape(shape[:3] + (-1,))[
                ..., index
            ]
    if (intercept, slope) != (0.0, 1.0):
        data = data * float(slope) + float(intercept)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return canonical(Vol(data=data, affine=affine, source=path.name))


def canonical(vol: Vol) -> Vol:
    """Reorder voxel axes to the closest RAS+ orientation."""

    from nibabel.orientations import (
        apply_orientation,
        inv_ornt_aff,
        io_orientation,
    )

    ornt = io_orientation(vol.affine)
    if np.array_equal(ornt, [[0, 1], [1, 1], [2, 1]]):
        return vol
    data = apply_orientation(vol.data, ornt)
    affine = vol.affine @ inv_ornt_aff(ornt, vol.data.shape[:3])
    return Vol(data=np.ascontiguousarray(data), affine=affine, source=vol.source)


def same_grid(a: Vol, b: Vol, tolerance: float = 1e-3) -> bool:
    return a.shape3 == b.shape3 and np.allclose(a.affine, b.affine, atol=tolerance)


def to_grid(vol: Vol, reference: Vol) -> Vol:
    """Nearest-neighbour resample ``vol`` onto ``reference`` (display only)."""

    if same_grid(vol, reference):
        return vol
    mapping = np.linalg.inv(vol.affine) @ reference.affine
    shape = reference.shape3
    out_shape = shape + vol.data.shape[3:]
    out = np.zeros(out_shape, dtype=vol.data.dtype)
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    for k in range(shape[2]):
        coords = np.stack(
            [ii.ravel(), jj.ravel(), np.full(ii.size, k), np.ones(ii.size)]
        )
        source = np.rint(mapping @ coords)[:3].astype(int)
        keep = np.all(
            (source >= 0) & (source < np.asarray(vol.shape3)[:, None]), axis=0
        )
        plane = out[:, :, k].reshape((ii.size,) + vol.data.shape[3:])
        plane[keep] = vol.data[source[0, keep], source[1, keep], source[2, keep]]
        out[:, :, k] = plane.reshape((shape[0], shape[1]) + vol.data.shape[3:])
    return Vol(data=out, affine=reference.affine.copy(), source=vol.source)


def robust_range(data: np.ndarray, low: float = 1, high: float = 99) -> tuple[float, float]:
    values = data[np.isfinite(data) & (data != 0)]
    if values.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(values, [low, high])
    if not math.isfinite(float(lo)) or not math.isfinite(float(hi)) or hi <= lo:
        lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            hi = lo + 1.0
    return float(lo), float(hi)


def head_mask(background: np.ndarray) -> np.ndarray:
    """A crude foreground mask (above 10 % of the robust maximum)."""

    lo, hi = robust_range(background, 2, 98)
    return background > (lo + 0.10 * (hi - lo))


def centroid(mask: np.ndarray) -> tuple[int, int, int]:
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        shape = mask.shape[:3]
        return (shape[0] // 2, shape[1] // 2, shape[2] // 2)
    return tuple(int(round(v)) for v in coordinates.mean(axis=0)[:3])  # type: ignore[return-value]


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    total = int(np.count_nonzero(a)) + int(np.count_nonzero(b))
    if total == 0:
        return None
    return 2.0 * int(np.count_nonzero(a & b)) / total


_PLANES = {"axial": 2, "coronal": 1, "sagittal": 0}
PANEL_DPI = 180
QUALITATIVE_COLORS = [
    "#e6194b",
    "#3cb44b",
    "#4363d8",
    "#ffe119",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6",
    "#bfef45",
    "#fabed4",
    "#469990",
    "#dcbeff",
    "#9a6324",
    "#fffac8",
    "#800000",
    "#aaffc3",
    "#808000",
    "#ffd8b1",
]


def palette(count: int) -> list[str]:
    return [QUALITATIVE_COLORS[index % len(QUALITATIVE_COLORS)] for index in range(count)]


def label_color(value: int) -> str:
    """Colour of label ``value`` (1-based); label 0 is never drawn."""

    return QUALITATIVE_COLORS[(int(value) - 1) % len(QUALITATIVE_COLORS)]


@dataclass
class Overlay:
    vol: Vol
    kind: str = "contour"  # contour | fill | labels | heat
    color: str = "#ff3b30"
    label: str = ""
    alpha: float = 0.45
    names: Mapping[int, str] | None = None  # labels: value -> legend name


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _slice(data: np.ndarray, plane: str, index: int) -> np.ndarray:
    axis = _PLANES[plane]
    index = int(np.clip(index, 0, data.shape[axis] - 1))
    taken = np.take(data, index, axis=axis)
    return np.rot90(taken)


def _draw_background(axis, plane_data, lo, hi, cmap="gray"):
    axis.imshow(plane_data, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _draw_overlay(axis, overlay: Overlay, plane: str, index: int) -> None:
    data = _slice(overlay.vol.data, plane, index)
    if overlay.kind == "contour":
        if np.any(data > 0):
            axis.contour(
                (data > 0).astype(float),
                levels=[0.5],
                colors=[overlay.color],
                linewidths=1.0,
            )
    elif overlay.kind == "fill":
        from matplotlib.colors import to_rgba

        rgba = np.zeros(data.shape + (4,))
        rgba[data > 0] = to_rgba(overlay.color, overlay.alpha)
        axis.imshow(rgba, interpolation="nearest")
    elif overlay.kind == "labels":
        from matplotlib.colors import to_rgba

        rgba = np.zeros(data.shape + (4,))
        for value in np.unique(data[data > 0]).astype(int):
            rgba[np.rint(data) == value] = to_rgba(label_color(value), overlay.alpha)
        axis.imshow(rgba, interpolation="nearest")
    elif overlay.kind == "heat":
        masked = np.ma.masked_where(data <= 0, data)
        lo, hi = robust_range(overlay.vol.data, 1, 99.5)
        axis.imshow(
            masked, cmap="hot", vmin=lo, vmax=hi, alpha=0.8, interpolation="nearest"
        )


def _orientation_note(axis, plane: str) -> None:
    if plane in {"axial", "coronal"}:
        axis.text(0.02, 0.02, "L", color="#ffd60a", fontsize=7, transform=axis.transAxes)
        axis.text(0.94, 0.02, "R", color="#ffd60a", fontsize=7, transform=axis.transAxes)


def legend_entries(overlays: Sequence[Overlay]) -> list[tuple[str, str]]:
    """(name, colour) for every drawn contour, fill and label-map name."""

    entries: list[tuple[str, str]] = []
    for overlay in overlays:
        if overlay.kind == "labels":
            entries.extend(
                (name, label_color(value)) for value, name in sorted((overlay.names or {}).items())
            )
        elif overlay.label and overlay.kind in {"contour", "fill"}:
            entries.append((overlay.label, overlay.color))
    return entries


def _legend(figure, overlays: Sequence[Overlay]) -> None:
    from matplotlib.patches import Patch

    handles = [Patch(color=colour, label=name) for name, colour in legend_entries(overlays)]
    if handles:
        figure.legend(
            handles=handles,
            loc="lower center",
            ncol=min(4, len(handles)),
            fontsize=7,
            frameon=False,
            labelcolor="white",
        )


def _save(figure, output: Path, title: str) -> Path:
    plt = _plt()
    if title:
        figure.suptitle(title, fontsize=9, color="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=PANEL_DPI, bbox_inches="tight", facecolor="black")
    plt.close(figure)
    return output


def fig_ortho(
    output: Path,
    background: Vol,
    overlays: Sequence[Overlay] = (),
    *,
    center: tuple[int, int, int] | None = None,
    title: str = "",
    bg_range: tuple[float, float] | None = None,
) -> Path:
    """Axial, coronal and sagittal planes through ``center``."""

    plt = _plt()
    overlays = [replace(item, vol=to_grid(item.vol, background)) for item in overlays]
    if center is None:
        mask = np.zeros(background.shape3, dtype=bool)
        for overlay in overlays:
            mask |= overlay.vol.data[..., 0] > 0 if overlay.vol.data.ndim > 3 else overlay.vol.data > 0
        center = centroid(mask if mask.any() else head_mask(background.data))
    lo, hi = bg_range or robust_range(background.data)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.4), facecolor="black")
    for axis, plane in zip(axes, ("axial", "coronal", "sagittal")):
        index = center[_PLANES[plane]]
        _draw_background(axis, _slice(background.data, plane, index), lo, hi)
        for overlay in overlays:
            _draw_overlay(axis, overlay, plane, index)
        axis.set_title(f"{plane} {index}", color="white", fontsize=8)
        _orientation_note(axis, plane)
    _legend(figure, overlays)
    return _save(figure, output, title)


def fig_mosaic(
    output: Path,
    background: Vol,
    overlays: Sequence[Overlay] = (),
    *,
    count: int = 6,
    plane: str = "axial",
    title: str = "",
    cmap: str = "gray",
    bg_range: tuple[float, float] | None = None,
) -> Path:
    """Evenly spaced slices across the foreground extent."""

    plt = _plt()
    overlays = [replace(item, vol=to_grid(item.vol, background)) for item in overlays]
    axis_index = _PLANES[plane]
    foreground = head_mask(background.data)
    present = np.where(
        np.any(foreground, axis=tuple(a for a in range(3) if a != axis_index))
    )[0]
    if present.size == 0:
        present = np.arange(background.shape3[axis_index])
    first, last = int(present.min()), int(present.max())
    span = max(1, last - first)
    indices = [first + int(round(span * (k + 1) / (count + 1))) for k in range(count)]
    lo, hi = bg_range or robust_range(background.data)
    figure, axes = plt.subplots(1, count, figsize=(1.7 * count, 2.1), facecolor="black")
    for axis, index in zip(np.atleast_1d(axes), indices):
        _draw_background(axis, _slice(background.data, plane, index), lo, hi, cmap=cmap)
        for overlay in overlays:
            _draw_overlay(axis, overlay, plane, index)
        axis.set_title(str(index), color="white", fontsize=7)
    _legend(figure, overlays)
    return _save(figure, output, title)


def fig_compare(
    output: Path,
    panels: Sequence[tuple[str, Vol, Mapping[str, Any]]],
    *,
    center: tuple[int, int, int] | None = None,
    planes: Sequence[str] = ("axial", "coronal"),
    title: str = "",
) -> Path:
    """Rows of planes × columns of images on the same slices."""

    plt = _plt()
    if not panels:
        raise QcRenderError("Nothing to compare")
    reference = panels[0][1]
    grid = [(label, to_grid(vol, reference), options) for label, vol, options in panels]
    if center is None:
        center = centroid(head_mask(reference.data))
    figure, axes = plt.subplots(
        len(planes),
        len(grid),
        figsize=(2.3 * len(grid), 2.4 * len(planes)),
        facecolor="black",
        squeeze=False,
    )
    for column, (label, vol, options) in enumerate(grid):
        rng = options.get("range") or robust_range(vol.data)
        cmap = options.get("cmap", "gray")
        for row, plane in enumerate(planes):
            axis = axes[row][column]
            index = center[_PLANES[plane]]
            _draw_background(axis, _slice(vol.data, plane, index), rng[0], rng[1], cmap=cmap)
            if row == 0:
                axis.set_title(label, color="white", fontsize=8)
            _orientation_note(axis, plane)
    return _save(figure, output, title)


def fig_rgb(
    output: Path,
    rgb: Vol,
    *,
    center: tuple[int, int, int] | None = None,
    title: str = "",
) -> Path:
    """Three planes of an RGB (x, y, z, 3) volume such as colour-FA."""

    plt = _plt()
    data = np.clip(rgb.data, 0, 1)
    if center is None:
        center = centroid(data.sum(axis=3) > 0.05)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.4), facecolor="black")
    for axis, plane in zip(axes, ("axial", "coronal", "sagittal")):
        index = center[_PLANES[plane]]
        axis.imshow(_slice(data, plane, index), interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f"{plane} {index}", color="white", fontsize=8)
        _orientation_note(axis, plane)
    return _save(figure, output, title)


def heat_window(data: np.ndarray, *, log: bool = True) -> tuple[np.ndarray, float, float]:
    """Scaled values and colour window: 1st to 99.5th percentile of the non-zero voxels."""

    raw = np.clip(np.asarray(data, dtype=np.float64), 0, None)
    scaled = np.log1p(raw) if log else raw
    low, high = robust_range(scaled, 1, 99.5)
    return scaled, low, high


def mip_layer(projection: np.ndarray, low: float, high: float) -> np.ma.MaskedArray:
    """Projection clipped to the colour window; zero stays transparent."""

    return np.ma.masked_where(projection <= 0, np.clip(projection, low, high))


def fig_mip(
    output: Path,
    background: Vol,
    heat: Vol,
    *,
    title: str = "",
    unit: str = "count",
    log: bool = True,
) -> Path:
    """Maximum-intensity projections of ``heat`` over mean background projections.

    Colours follow a log scale over the 1st to 99.5th percentile of the non-zero
    voxels; the colour bar gives the window in ``unit``.
    """

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    plt = _plt()
    heat = to_grid(heat, background)
    scaled, hlo, hhi = heat_window(heat.data, log=log)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.4), facecolor="black")
    lo, hi = robust_range(background.data)
    for axis, plane in zip(axes, ("axial", "coronal", "sagittal")):
        index = _PLANES[plane]
        base = np.rot90(np.clip(background.data, lo, hi).mean(axis=index))
        projection = np.rot90(scaled.max(axis=index))
        _draw_background(axis, base, *robust_range(base))
        axis.imshow(
            mip_layer(projection, hlo, hhi),
            cmap="hot",
            vmin=hlo,
            vmax=hhi,
            alpha=0.85,
            interpolation="nearest",
        )
        axis.set_title(f"{plane} MIP", color="white", fontsize=8)
        _orientation_note(axis, plane)
    bar = figure.colorbar(
        ScalarMappable(norm=Normalize(hlo, hhi), cmap="hot"),
        ax=list(axes),
        fraction=0.025,
        pad=0.02,
    )
    ticks = np.linspace(hlo, hhi, 5)
    bar.set_ticks(ticks)
    bar.set_ticklabels([f"{value:.3g}" for value in (np.expm1(ticks) if log else ticks)])
    bar.set_label(
        f"{unit}{' (log scale)' if log else ''}; window 1st–99.5th percentile of non-zero voxels",
        color="white",
        fontsize=7,
    )
    bar.ax.tick_params(colors="white", labelsize=7)
    bar.outline.set_edgecolor("white")
    return _save(figure, output, title)


def _light_axes(axis) -> None:
    axis.set_facecolor("#101010")
    axis.tick_params(colors="white", labelsize=7)
    for spine in axis.spines.values():
        spine.set_color("#888888")
    axis.xaxis.label.set_color("white")
    axis.yaxis.label.set_color("white")


def fig_lines(
    output: Path,
    series: Mapping[str, Sequence[float]],
    *,
    xlabel: str,
    ylabel: str,
    title: str = "",
) -> Path:
    plt = _plt()
    figure, axis = plt.subplots(figsize=(9, 2.6), facecolor="black")
    _light_axes(axis)
    for (name, values), color in zip(series.items(), QUALITATIVE_COLORS):
        axis.plot(np.arange(len(values)), values, label=name, color=color, linewidth=1)
    axis.set_xlabel(xlabel, fontsize=8)
    axis.set_ylabel(ylabel, fontsize=8)
    axis.legend(fontsize=7, facecolor="#202020", labelcolor="white", frameon=False)
    return _save(figure, output, title)


def fig_heatmap(
    output: Path,
    matrix: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    title: str = "",
) -> Path:
    plt = _plt()
    figure, axis = plt.subplots(figsize=(9, 2.6), facecolor="black")
    _light_axes(axis)
    axis.imshow(np.asarray(matrix).T, aspect="auto", cmap="magma", interpolation="nearest")
    axis.set_xlabel(xlabel, fontsize=8)
    axis.set_ylabel(ylabel, fontsize=8)
    return _save(figure, output, title)


def fig_sphere(output: Path, table: np.ndarray, *, title: str = "") -> Path:
    """Gradient directions per shell on the unit sphere (both hemispheres)."""

    plt = _plt()
    figure = plt.figure(figsize=(6.0, 5.0), facecolor="black")
    axis = figure.add_subplot(111, projection="3d")
    axis.set_facecolor("black")
    bvals = np.rint(table[:, 3] / 100.0) * 100.0
    for shell, color in zip(sorted(set(bvals) - {0.0}), QUALITATIVE_COLORS):
        vectors = table[bvals == shell, :3]
        norms = np.linalg.norm(vectors, axis=1)
        vectors = vectors[norms > 0] / norms[norms > 0, None]
        axis.scatter(*vectors.T, s=6, color=color, label=f"b={int(shell)} ({len(vectors)})")
        axis.scatter(*(-vectors).T, s=6, color=color, alpha=0.25)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_zticks([])
    axis.legend(fontsize=7, facecolor="#202020", labelcolor="white", frameon=False)
    return _save(figure, output, title)


def edges(vol: Vol, quantile: float = 88.0) -> Vol:
    """Binary edge map from the gradient magnitude of ``vol`` (display only)."""

    data = vol.data.astype(np.float32)
    gx, gy, gz = np.gradient(data)
    magnitude = np.sqrt(gx * gx + gy * gy + gz * gz)
    foreground = head_mask(data)
    values = magnitude[foreground]
    threshold = float(np.percentile(values, quantile)) if values.size else 0.0
    return Vol(
        data=((magnitude > threshold) & foreground).astype(np.float32),
        affine=vol.affine,
        source=vol.source,
    )


def color_fa(fa: Vol, v1: Vol) -> Vol:
    """|V1|·FA as RGB (red = left-right, green = anterior-posterior, blue = S-I).

    ``v1`` must have been loaded with ``channels=True``.  Vector components are
    permuted with the same axis reordering as the spatial canonicalisation,
    which is exact for voxel-frame vectors (FSL) and identity for near-RAS
    scanner-frame vectors (MRtrix); the image is a visual check only.
    """

    vectors = to_grid(v1, fa).data
    if vectors.ndim != 4 or vectors.shape[3] < 3:
        raise QcRenderError("Principal eigenvector image must have three components")
    rgb = np.abs(vectors[..., :3]) * np.clip(fa.data, 0, 1)[..., None]
    return Vol(data=rgb.astype(np.float32), affine=fa.affine, source="colour-FA")
