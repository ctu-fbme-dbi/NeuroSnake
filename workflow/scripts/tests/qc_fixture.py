"""Synthetic NeuroSnake subject tree for visual-QC tests (small, deterministic)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

SHAPE = (24, 28, 20)
AFFINE = np.array(
    [[2.0, 0, 0, -24.0], [0, 2.0, 0, -28.0], [0, 0, 2.0, -20.0], [0, 0, 0, 1]]
)
BVALS = [0, 1000, 1000, 1000, 0, 2000, 2000, 2000]


def write_mif(
    path: Path,
    data: np.ndarray,
    affine: np.ndarray = AFFINE,
    *,
    layout: str | None = None,
    datatype: str = "Float32LE",
    dw_scheme: list[list[float]] | None = None,
) -> Path:
    """Write an uncompressed MRtrix image with an arbitrary on-disk layout."""

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(data)
    ndim = data.ndim
    if layout is None:
        layout = ",".join(["-0", "-1"] + [f"+{i}" for i in range(2, ndim)])
    items = [item.strip() for item in layout.split(",")]
    signs = [-1 if item.startswith("-") else 1 for item in items]
    ranks = [int(item.lstrip("+-")) for item in items]
    stored = data
    flips = tuple(axis for axis, sign in enumerate(signs) if sign < 0)
    if flips:
        stored = np.flip(stored, axis=flips)
    order = sorted(range(ndim), key=lambda axis: ranks[axis])  # fastest first
    stored = np.transpose(stored, list(reversed(order)))  # slowest first, C order
    vox = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    transform = affine[:3, :].copy()
    transform[:3, :3] = affine[:3, :3] / vox
    lines = [
        "mrtrix image",
        "dim: " + ",".join(str(v) for v in data.shape),
        "vox: " + ",".join([f"{v:g}" for v in vox] + ["1"] * (ndim - 3)),
        "layout: " + layout,
        f"datatype: {datatype}",
    ]
    for row in transform:
        lines.append("transform: " + ",".join(f"{v:.6g}" for v in row))
    for row in dw_scheme or []:
        lines.append("dw_scheme: " + ",".join(f"{v:g}" for v in row))
    header = "\n".join(lines) + "\nfile: . {offset}\nEND\n"
    offset = len(header.format(offset=0)) + 16
    offset += (-offset) % 16
    text = header.format(offset=offset).encode("latin-1")
    if datatype == "Bit":
        payload = np.packbits(stored.astype(bool).ravel(), bitorder="big").tobytes()
    else:
        dtype = {
            "Float32LE": "<f4",
            "Float32BE": ">f4",
            "UInt8": "u1",
            "Int16LE": "<i2",
            "UInt16LE": "<u2",
        }[datatype]
        payload = np.ascontiguousarray(stored, dtype=dtype).tobytes()
    with path.open("wb") as handle:
        handle.write(text)
        handle.write(b"\0" * (offset - len(text)))
        handle.write(payload)
    return path


def nii(path: Path, data: np.ndarray, affine: np.ndarray = AFFINE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), str(path))
    return path


def _phantom(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    grid = np.indices(SHAPE).astype(float)
    centre = np.array(SHAPE, dtype=float)[:, None, None, None] / 2
    radius = np.sqrt((((grid - centre) / (np.array(SHAPE)[:, None, None, None] / 2.4)) ** 2).sum(0))
    brain = radius < 1.0
    anatomy = np.where(brain, 800 + 300 * np.cos(radius * 6), 20.0)
    return anatomy.astype(np.float32), brain


TARGET_NAMES = [f"T{index:02d}" for index in range(1, 8)]
_MANIFEST_FIELDS = [
    "manifest_schema_version",
    "source_target_id",
    "comparison_target_id",
    "index",
    "hemisphere",
    "compartment",
    "engine",
    "label_level",
]


def add_target_parcellation(root: Path) -> None:
    """Target-level label maps and manifests for both engines and hemispheres (seven targets)."""

    for engine in ("fsl", "mrtrix"):
        for hemi, xs in (("left", slice(6, 10)), ("right", slice(14, 18))):
            directory = root / f"target_parcellation/{engine}/{hemi}_ants_competitive"
            directory.mkdir(parents=True, exist_ok=True)
            labels = np.zeros(SHAPE, dtype=np.int16)
            codes = (np.arange(4 * 4 * 4) % len(TARGET_NAMES)) + 1
            labels[xs, 12:16, 8:12] = codes.reshape(4, 4, 4)
            nii(directory / f"{hemi}_targets_indexed_voxels.nii.gz", labels)
            with (directory / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=_MANIFEST_FIELDS, delimiter="\t")
                writer.writeheader()
                for index, name in enumerate(TARGET_NAMES, start=1):
                    writer.writerow(
                        {
                            "manifest_schema_version": "neurosnake-target-manifest-v3",
                            "source_target_id": f"{name}_from_mni_in_DWI_fs",
                            "comparison_target_id": name,
                            "index": index,
                            "hemisphere": hemi,
                            "compartment": "thalamus",
                            "engine": engine,
                            "label_level": "target",
                        }
                    )


def build_subject(
    root: Path,
    *,
    seed: int = 7,
    phases: tuple[tuple[str, int], ...] = (("AP", 1), ("PA", -1)),
) -> dict:
    """Create a full synthetic subject output tree; returns the QC plan pieces."""

    rng = np.random.default_rng(seed)
    anatomy, brain = _phantom(rng)
    scheme = [[0.0, 0.0, 1.0, float(b)] for b in BVALS]
    for index, row in enumerate(scheme):
        angle = index * 0.7
        row[:3] = [float(np.cos(angle)), float(np.sin(angle)), 0.3]
    signal = np.stack(
        [anatomy * (np.exp(-b / 1500.0) if b else 1.0) for b in BVALS], axis=3
    )
    for phase, shift in phases:
        raw = np.roll(signal, shift, axis=1) + rng.normal(0, 25, signal.shape)
        den = np.roll(signal, shift, axis=1) + rng.normal(0, 5, signal.shape)
        write_mif(root / f"mifs/{phase}.mif", raw, dw_scheme=scheme)
        write_mif(root / f"denoising/{phase}_denoised.mif", den, dw_scheme=scheme)
        write_mif(root / f"denoising/{phase}_noise.mif", np.full(SHAPE, 25.0) * brain + 1)
        write_mif(root / f"degibbs/{phase}_degibbs.mif", den * 0.99, dw_scheme=scheme)
        write_mif(root / f"topup/mean_b0_{phase}.mif", np.roll(anatomy, shift * 2, axis=1))
    bias = np.linspace(0.8, 1.2, SHAPE[0])[:, None, None, None]
    write_mif(root / "eddy/dwi_corrected.mif", signal * bias, dw_scheme=scheme)
    write_mif(root / "eddy/dwi_unbiased.mif", signal, dw_scheme=scheme, layout="+0,+1,+2,+3")
    nii(root / "masks/mean_b0.nii.gz", anatomy)
    nii(root / "masks/T1_debiased.nii.gz", anatomy * 1.1)
    nii(root / "masks/T1_BE_BrainExtractionMask.nii.gz", brain)
    nii(root / "masks/mean_b0_brain_mask_fsl.nii.gz", brain)
    nii(root / "masks/mean_b0_brain_mask_ants.nii.gz", brain)
    nii(root / "masks/MNI_in_T1_fs.nii.gz", np.roll(anatomy, 1, axis=0))
    nii(root / "masks_dwi/T1_in_DWI_fs.nii.gz", anatomy * 0.9)
    for name in ("masks/MNI2T1_fs.lta", "masks_dwi/T12DWI_fs.lta"):
        (root / name).write_text("lta\n")
    qc = root / "qc/eddy"
    qc.mkdir(parents=True, exist_ok=True)
    (qc / "qc.json").write_text(
        json.dumps({"qc_mot_abs": 0.6, "qc_mot_rel": 0.2, "qc_outliers_tot": 0.4, "qc_cnr_avg": [12.0, 2.1, 1.4]})
    )
    np.savetxt(qc / "eddy_movement_rms", np.column_stack([np.linspace(0, 1, 8), np.abs(np.sin(np.arange(8)))]))
    (qc / "eddy_outlier_map").write_text(
        "One row per scan\n" + "\n".join(" ".join("1" if (i + j) % 7 == 0 else "0" for j in range(SHAPE[2])) for i in range(8)) + "\n"
    )
    seeds, targets = [], []
    for hemi, xs in (("left", slice(6, 10)), ("right", slice(14, 18))):
        thr = np.zeros(SHAPE)
        thr[xs, 12:16, 8:12] = 1
        corrected = thr.copy()
        corrected[xs.start, 12, 8] = 0
        nii(root / f"masks_dwi/seed_masks/seed_{hemi}_from_mni_in_DWI_fs_thr.nii.gz", thr)
        seeds.append(str(nii(root / f"masks_dwi/seed_masks/seed_{hemi}_from_mni_in_DWI_fs_corrected.nii.gz", corrected)))
        target = np.zeros(SHAPE)
        target[xs, 17:21, 9:13] = 1
        targets.append(str(nii(root / f"masks_dwi/target_{hemi}/whole_striatum/whole_striatum_from_mni_in_DWI_fs_thr.nii.gz", target)))
        labels = np.zeros(SHAPE)
        labels[xs, 12:16, 8:12] = 1
        labels[xs.start, 12:14, 8] = 0
        fsl_results = root / f"fsl_tract/tractography_ct_{hemi}_fs_competitive_weight-unit_results"
        nii(fsl_results / f"{hemi}_compartments_indexed_voxels.nii.gz", labels)
        (fsl_results / "compartment_voxels_manifest.tsv").write_text("index\tname\n1\twhole_striatum\n")
        run = root / f"fsl_tract/tractography_ct_{hemi}_fs_competitive_weight-unit"
        paths = np.zeros(SHAPE)
        paths[xs, 12:21, 8:13] = rng.uniform(1, 100, (4, 9, 5))
        nii(run / "fdt_paths.nii.gz", paths)
        (run / "waytotal").write_text("12345\n")
        mr_results = root / f"mrtrix_tract_ct/{hemi}_fs_competitive_weight-unit_results"
        write_mif(mr_results / f"{hemi}_compartments_indexed_voxels.mif", labels, layout="+0,+1,+2")
        write_mif(mr_results / "density_total.mif", paths)
        (mr_results / "compartment_voxels_manifest.tsv").write_text("index\tname\n1\twhole_striatum\n")
        tdi = root / f"qc/stages/tdi/mrtrix_tract_ct/{hemi}_fs_competitive_weight-unit/{hemi}_all_tdi.nii.gz"
        nii(tdi, paths * 2)
        stats = root / f"mrtrix_tract_ct/{hemi}_fs_competitive_weight-unit/{hemi}_all_stats.txt"
        stats.parent.mkdir(parents=True, exist_ok=True)
        stats.write_text("    count:            54321\n")
    exclusion = np.zeros(SHAPE)
    exclusion[11:13] = 1
    exclusions = [str(nii(root / "masks_dwi/exclusion_masks/exclusion_in_DWI_fs.nii.gz", exclusion))]
    nii(root / "masks_dwi/ventriculars_in_DWI_fsl_thr.nii.gz", np.zeros(SHAPE))
    fa = np.clip(brain * (0.3 + 0.4 * rng.random(SHAPE)), 0, 1)
    v1 = rng.normal(size=SHAPE + (3,))
    v1 /= np.linalg.norm(v1, axis=3, keepdims=True)
    for backend, offset in (("fsl", 0.0), ("mrtrix", 0.01)):
        nii(root / f"dti/{backend}/FA.nii.gz", np.clip(fa + offset * brain, 0, 1))
        nii(root / f"dti/{backend}/MD.nii.gz", brain * 0.0008)
        nii(root / f"dti/{backend}/V1.nii.gz", v1)
    tt5 = np.zeros(SHAPE + (5,))
    tt5[..., 2] = brain * 0.7
    tt5[..., 0] = brain * 0.3
    tt5[..., 3] = ~brain * 1.0
    nii(root / "fod/5TT_dwi.nii.gz", tt5)
    write_mif(root / "fod/gmwmSeed.mif", (brain & (anatomy > 900)).astype(np.uint8), datatype="Bit", layout="+0,+1,+2")
    write_mif(root / "fod/wm_fod_norm.mif", np.stack([anatomy / 1000.0] * 6, axis=3))
    np.savetxt(root / "fod/rf_wm.txt", np.array([[900.0, -300.0, 80.0, -10.0]]))
    bpx = root / "bedpostx_gpu"
    nii(bpx / "nodif_brain_mask.nii.gz", brain)
    nii(bpx / "mean_f1samples.nii.gz", brain * 0.4)
    nii(bpx / "mean_f2samples.nii.gz", brain * 0.08)
    nii(bpx / "dyads1.nii.gz", v1)
    for prefix in ("th", "ph", "f"):
        nii(bpx / f"merged_{prefix}1samples.nii.gz", np.stack([brain * 0.4] * 2, axis=3))
    return {
        "roles": {
            "registered_seed_masks": seeds,
            "registered_target_masks": targets,
            "registered_exclusion_masks": exclusions,
            "fsl_tractography_model": [str(bpx)],
            "tractography_runs": [],
            "wta_parcellations": [],
        },
    }


def full_plan(root: Path, roles: dict, *, config: dict | None = None) -> dict:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
    from neurosnake.subject_qc import discover_qc_plan

    config = config or {
        "output_path": str(root.parent),
        "dwi_preprocessing": {"phase_pair": ["AP", "PA"]},
        "pipeline_settings": {"compartments": ["whole_striatum"], "hemispheres": ["left", "right"]},
        "quality_control": {"thresholds": {}},
        "enabled_stages": ["preprocess"],
        "connectivity_weighting": "unit",
        "mask_registration_fs": {"model": "affine", "t1_to_dwi_backend": "fs"},
    }
    plan = discover_qc_plan(subject=root.name, subject_root=root, config=config)
    plan["roles"].update({key: value for key, value in roles.items() if value})
    return plan
