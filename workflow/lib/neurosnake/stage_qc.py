"""Per-stage visual and numeric QC evidence.

Each stage builder reads the products of one processing stage, measures a few
informative values and renders figures.  Results are written to

``<subject>/qc/stages/<stage>.json`` and
``<subject>/qc/subject-report/assets/<stage>/*.png``

and later merged into the subject report by
:func:`neurosnake.subject_qc.build_subject_qc_report`.

Builders run as soon as a stage's products exist (one Snakemake job per
stage), and again in-process from ``neurosnake run``/``neurosnake report
--rebuild-qc`` for stages whose evidence is missing, so a run that fails
part-way still shows every finished stage.

Values are informative.  A stage reports ``FAIL`` only for hard integrity
problems (for example an expected product that cannot be read); a figure that
cannot be rendered is recorded as a presentation error and downgrades the
stage to ``WARNING`` without hiding the measurements.
"""

from __future__ import annotations

import csv
import json
import math
import re
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import qc_render as qr

STAGE_SCHEMA = "neurosnake.qc-stage.v1"

# Stage id -> (label, report section id it decorates)
STAGES: dict[str, tuple[str, str]] = {
    "input_gradients": ("Input and gradients", "input_gradients"),
    "denoise_gibbs": ("Denoising and Gibbs removal", "denoise_gibbs"),
    "topup_eddy": ("Topup and Eddy", "topup_eddy"),
    "bias_correction": ("Bias-field correction", "bias_correction"),
    "brain_extraction": ("Brain extraction", "brain_extraction"),
    "registration": ("T1→DWI and MNI→T1 registration", "registration"),
    "registered_masks": ("Registered seeds and targets", "registered_masks"),
    "ventricle_correction": ("Ventricle correction", "ventricle_correction"),
    "tensor_fit": ("Diffusion tensor fit (FSL / MRtrix)", "tensor_fit"),
    "fod_5tt": ("FOD, 5TT and ACT", "fod_5tt_act"),
    "bedpostx": ("BedpostX", "bedpostx"),
    "tractography": ("Tractography paths", "tractography"),
    "wta_segmentation": ("Winner-takes-all segmentation", "wta_segmentation"),
    "dwi_shell_summary": ("DWI shell table", "dwi_shell_summary"),
}
STAGE_ORDER = list(STAGES)

TISSUE_LABELS = ["cortical GM", "subcortical GM", "WM", "CSF", "pathological"]


def has_run_configuration(config: Mapping[str, Any]) -> bool:
    """True when the report knows the configuration of the run (not only its output path)."""

    return any(key != "output_path" and value for key, value in config.items())


def phases_on_disk(root: Path) -> list[str]:
    """Phase-encoding names of the preprocessed images that exist under ``root``."""

    names = {path.name[: -len("_denoised.mif")] for path in (root / "denoising").glob("*_denoised.mif")}
    if not names:
        names = {path.stem for path in (root / "mifs").glob("*.mif")}
    return sorted(names)


def phase_pair_for(config: Mapping[str, Any], root: Path) -> list[str]:
    """Phase-encoding pair of the run; without a run configuration, the files decide."""

    pair = (config.get("dwi_preprocessing") or {}).get("phase_pair")
    if pair:
        return [str(item).upper() for item in pair]
    if has_run_configuration(config):
        return ["AP", "PA"]
    return phases_on_disk(root)


class StageContext:
    """Paths and helpers shared by one stage build."""

    def __init__(
        self,
        stage: str,
        subject_root: Path,
        plan: Mapping[str, Any],
    ) -> None:
        self.stage = stage
        self.root = Path(subject_root)
        self.plan = plan
        self.config = plan.get("config") or {}
        self.report_dir = self.root / "qc/subject-report"
        self.asset_dir = self.report_dir / "assets" / stage
        self.figures: list[dict[str, str]] = []
        self.values: list[dict[str, Any]] = []
        self.checks: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.links: list[dict[str, str]] = []
        self.headline: list[str] = []
        self._cache: dict[str, qr.Vol] = {}

    def p(self, relative: str) -> Path:
        return self.root / relative

    def rel(self, path: str | Path) -> str:
        try:
            return Path(path).resolve().relative_to(self.root.resolve()).as_posix()
        except (OSError, ValueError):
            return Path(path).name

    def role(self, name: str) -> list[Path]:
        return [Path(item) for item in (self.plan.get("roles") or {}).get(name, [])]

    def stage_inputs(self) -> list[Path]:
        return [
            Path(item) for item in (self.plan.get("stage_inputs") or {}).get(self.stage, [])
        ]

    def phases(self) -> list[str]:
        return phase_pair_for(self.config, self.root)

    def vol(self, path: str | Path, **kwargs: Any) -> qr.Vol:
        key = f"{path}|{sorted(kwargs.items())}"
        if key not in self._cache:
            self._cache[key] = qr.load_volume(path, **kwargs)
        return self._cache[key]

    def mean_b0(self) -> qr.Vol | None:
        for candidate in ("masks/mean_b0.nii.gz", "topup/mean_b0_pair.nii.gz"):
            if self.p(candidate).is_file():
                return self.vol(self.p(candidate))
        return None

    def brain_mask(self, reference: qr.Vol | None = None) -> np.ndarray | None:
        candidates = sorted(self.root.glob("masks/mean_b0_brain_mask_*.nii.gz"))
        for candidate in candidates:
            try:
                mask = self.vol(candidate)
                if reference is not None:
                    mask = qr.to_grid(mask, reference)
                return mask.data > 0
            except qr.QcRenderError:
                continue
        return None

    def figure(self, name: str, caption: str, render: Callable[[Path], Any]) -> None:
        output = self.asset_dir / f"{name}.png"
        try:
            render(output)
            self.figures.append(
                {"path": f"assets/{self.stage}/{output.name}", "caption": caption}
            )
        except Exception as exc:  # presentation failure must not hide evidence
            self.errors.append(f"{caption}: {exc}")

    def value(self, label: str, value: Any, unit: str = "", note: str = "") -> None:
        if isinstance(value, float):
            value = _round(value)
        self.values.append({"label": label, "value": value, "unit": unit, "note": note})

    def check(self, check_id: str, status: str, summary: str, artifacts: Sequence[str] = ()) -> None:
        self.checks.append(
            {
                "id": f"{self.stage}.{check_id}",
                "status": status,
                "summary": summary,
                "metrics": {},
                "thresholds": {},
                "artifacts": list(artifacts),
                "remediation": "",
            }
        )

    def link(self, label: str, path: Path) -> None:
        try:
            relative = Path(
                _relpath(path.resolve(), self.report_dir.resolve())
            ).as_posix()
        except (OSError, ValueError):
            return
        self.links.append({"label": label, "path": relative})


def _relpath(path: Path, start: Path) -> str:
    import os

    return os.path.relpath(path, start)


def _round(value: float) -> float:
    if not math.isfinite(value):
        return value
    if value == 0:
        return 0.0
    digits = max(0, 3 - int(math.floor(math.log10(abs(value)))))
    return round(value, min(digits, 8))


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 3 or a.size != b.size:
        return None
    da, db = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float(np.dot(da, da)) * float(np.dot(db, db)))
    scale = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-30)
    if denominator <= 1e-9 * scale * scale * a.size:
        return None
    return float(np.dot(da, db) / denominator)


def _median(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def _b0_and_dw_indices(table: np.ndarray | None) -> tuple[int, int | None]:
    if table is None or table.size == 0:
        return 0, None
    bvals = table[:, 3]
    b0 = np.where(bvals < 50)[0]
    dw = np.where(bvals >= 50)[0]
    b0_index = int(b0[0]) if b0.size else 0
    if dw.size == 0:
        return b0_index, None
    top = np.max(np.rint(bvals[dw] / 100) * 100)
    best = dw[np.rint(bvals[dw] / 100) * 100 == top]
    return b0_index, int(best[0])


def _shell_summary(table: np.ndarray) -> dict[str, int]:
    shells: dict[str, int] = {}
    for value in np.rint(table[:, 3] / 100.0) * 100:
        key = "b0" if value < 50 else f"b{int(value)}"
        shells[key] = shells.get(key, 0) + 1
    return shells


def _stage_input(ctx: StageContext) -> None:
    manifest = ctx.plan.get("input_manifest") or {}
    metadata = manifest.get("metadata") or {}
    ctx.value("Input provider", str(manifest.get("provider", "unknown")))
    ctx.value("Shell classification", str(manifest.get("shell_classification", "unknown")))
    for name, acquisition in sorted((metadata.get("dwi_acquisitions") or {}).items()):
        if isinstance(acquisition, Mapping):
            ctx.value(
                f"Volumes ({name.split('.')[-1]})",
                acquisition.get("volume_count"),
            )
    for key in ("total_readout_time", "readout_time", "phase_encoding_direction"):
        if key in metadata:
            ctx.value(key.replace("_", " ").capitalize(), metadata[key])

    table = None
    artifacts = manifest.get("artifacts") or {}
    bval = next(
        (
            Path(item["path"])
            for item in artifacts.values()
            if isinstance(item, Mapping) and str(item.get("path", "")).endswith(".bval")
        ),
        None,
    )
    if bval is not None and bval.is_file():
        bvec = next(
            (
                Path(item["path"])
                for item in artifacts.values()
                if isinstance(item, Mapping)
                and str(item.get("path", "")).endswith(".bvec")
                and Path(item["path"]).stem == bval.stem
            ),
            None,
        )
        table = qr.read_fsl_gradients(bval, bvec)
    if table is None and ctx.p("eddy/dwi_unbiased.bval").is_file():
        table = qr.read_fsl_gradients(
            ctx.p("eddy/dwi_unbiased.bval"), ctx.p("eddy/dwi_unbiased.bvecs")
        )
    phase_images = [ctx.p(f"mifs/{phase}.mif") for phase in ctx.phases()]
    if table is None and phase_images and phase_images[0].is_file():
        table = qr.gradient_table(phase_images[0])
    if table is not None:
        shells = _shell_summary(table)
        ctx.value("Volumes per shell (first phase)", ", ".join(f"{k}: {v}" for k, v in shells.items()))
        ctx.headline.append(", ".join(shells))
        ctx.figure(
            "gradients",
            "Gradient directions per shell (faint points: antipodal copies)",
            lambda out: qr.fig_sphere(out, table, title="Gradient scheme"),
        )

    existing = [path for path in phase_images if path.is_file()]
    if existing:
        header = qr.read_mif_header(existing[0])
        ctx.value("DWI matrix", " × ".join(str(v) for v in header.dims))
        ctx.value("DWI voxel size", " × ".join(f"{v:g}" for v in header.vox[:3]), "mm")
        panels = []
        for path in existing:
            b0_index, _ = _b0_and_dw_indices(qr.gradient_table(path))
            panels.append((f"{path.stem} b0", ctx.vol(path, volume=b0_index), {}))
        ctx.figure(
            "b0_phases",
            "First b=0 volume of each phase-encoding direction (raw, before any correction)",
            lambda out: qr.fig_compare(out, panels, title="Raw b0 per phase encoding"),
        )
    elif ctx.p("eddy/dwi_unbiased.nii.gz").is_file():
        image = ctx.p("eddy/dwi_unbiased.nii.gz")
        b0_index, _ = _b0_and_dw_indices(table)
        vol = ctx.vol(image, volume=b0_index)
        ctx.figure(
            "b0",
            "Preprocessed b=0 volume",
            lambda out: qr.fig_ortho(out, vol, title="Preprocessed b0"),
        )


def _stage_denoise(ctx: StageContext) -> None:
    phases = ctx.phases()
    if not phases:
        ctx.check("phases", "NOT_APPLICABLE", "No run configuration and no phase-encoded DWI: nothing to check")
        return
    for phase in phases:
        raw_path = ctx.p(f"mifs/{phase}.mif")
        den_path = ctx.p(f"denoising/{phase}_denoised.mif")
        noise_path = ctx.p(f"denoising/{phase}_noise.mif")
        gib_path = ctx.p(f"degibbs/{phase}_degibbs.mif")
        missing = [ctx.rel(p) for p in (den_path, noise_path, gib_path) if not p.is_file()]
        if missing:
            ctx.check(f"{phase}.products", "FAIL", f"Missing products: {', '.join(missing)}")
            continue
        table = qr.gradient_table(den_path)
        if table is None and raw_path.is_file():
            table = qr.gradient_table(raw_path)
        b0_index, dw_index = _b0_and_dw_indices(table)
        noise = ctx.vol(noise_path)
        den_b0 = ctx.vol(den_path, volume=b0_index)
        head = qr.head_mask(den_b0.data)
        sigma = _median(noise.data[head])
        ctx.value(f"{phase}: noise σ (median in head)", sigma)
        if sigma:
            snr = _median(den_b0.data[head])
            if snr is not None:
                ctx.value(f"{phase}: b0 SNR (median signal / σ)", snr / sigma)
                ctx.headline.append(f"{phase} SNR {snr / sigma:.0f}")
        for label, index in (("b0", b0_index), ("DW", dw_index)):
            if index is None:
                continue
            den = ctx.vol(den_path, volume=index)
            gib = ctx.vol(gib_path, volume=index)
            panels: list[tuple[str, qr.Vol, dict]] = []
            if raw_path.is_file():
                raw = ctx.vol(raw_path, volume=index)
                residual = qr.Vol(raw.data - den.data, raw.affine)
                if sigma:
                    ctx.value(
                        f"{phase} {label}: residual SD / σ",
                        float(np.std(residual.data[head]) / sigma),
                        note="≈1 when only noise was removed",
                    )
                rr = float(np.percentile(np.abs(residual.data[head]), 99)) if head.any() else 1.0
                rng = qr.robust_range(raw.data)
                panels += [
                    ("raw", raw, {"range": rng}),
                    ("denoised", den, {"range": rng}),
                    ("residual (raw − denoised)", residual, {"range": (-rr, rr), "cmap": "coolwarm"}),
                ]
            else:
                rng = qr.robust_range(den.data)
                panels.append(("denoised", den, {"range": rng}))
            gibbs = qr.Vol(den.data - gib.data, den.affine)
            gr = float(np.percentile(np.abs(gibbs.data[head]), 99)) if head.any() else 1.0
            gr = gr or 1.0
            panels += [
                ("Gibbs-corrected", gib, {"range": rng}),
                ("removed ringing", gibbs, {"range": (-gr, gr), "cmap": "coolwarm"}),
            ]
            ctx.figure(
                f"{phase}_{label}",
                f"{phase} {label} volume {index}: raw, denoised, residual, Gibbs-corrected and removed ringing on identical slices",
                lambda out, panels=panels: qr.fig_compare(out, panels, title=f"{phase} {label}"),
            )
        ctx.figure(
            f"{phase}_noise",
            f"{phase} estimated noise level map (dwidenoise)",
            lambda out, noise=noise: qr.fig_mosaic(out, noise, cmap="magma", title=f"{phase} noise σ map"),
        )


def _read_numeric_table(path: Path) -> np.ndarray | None:
    try:
        return np.loadtxt(path, ndmin=2)
    except (OSError, ValueError):
        return None


def _stage_topup_eddy(ctx: StageContext) -> None:
    qc_root = ctx.p("qc/eddy")
    from .subject_qc import _eddy_metrics, _find_exact_qc_json

    qc_json, _ = _find_exact_qc_json(qc_root)
    if qc_json is not None:
        try:
            metrics = _eddy_metrics(qc_json)
            for key, unit in (
                ("absolute_motion_mm", "mm"),
                ("relative_motion_mm", "mm"),
                ("outlier_slice_fraction", ""),
            ):
                if key in metrics:
                    ctx.value(key.replace("_", " ").capitalize(), metrics[key], unit)
            if "relative_motion_mm" in metrics:
                ctx.headline.append(f"rel. motion {metrics['relative_motion_mm']:.2f} mm")
            raw = json.loads(qc_json.read_text(encoding="utf-8"))
            cnr = raw.get("qc_cnr_avg")
            if isinstance(cnr, list) and cnr:
                ctx.value("CNR per shell (b0 = tSNR)", ", ".join(f"{float(v):.2f}" for v in cnr))
        except Exception as exc:
            ctx.errors.append(f"EddyQC JSON: {exc}")
    for pdf in sorted(qc_root.rglob("qc.pdf")) if qc_root.is_dir() else []:
        ctx.link("EddyQC (eddy_quad) PDF", pdf)
        break
    series: dict[str, Sequence[float]] = {}
    for name, label in (
        ("eddy_movement_rms", "total"),
        ("eddy_restricted_movement_rms", "restricted"),
    ):
        candidates = sorted(qc_root.rglob(name)) if qc_root.is_dir() else []
        table = _read_numeric_table(candidates[0]) if candidates else None
        if table is not None and table.shape[1] >= 2:
            series[f"{label}: abs"] = table[:, 0]
            series[f"{label}: rel"] = table[:, 1]
    if series:
        ctx.figure(
            "motion",
            "Eddy movement RMS per volume (abs = to first volume, rel = to previous)",
            lambda out: qr.fig_lines(out, series, xlabel="volume", ylabel="mm", title="Motion"),
        )
    outliers = sorted(qc_root.rglob("eddy_outlier_map")) if qc_root.is_dir() else []
    if outliers:
        try:
            lines = outliers[0].read_text(encoding="utf-8").splitlines()[1:]
            matrix = np.array([[float(v) for v in line.split()] for line in lines if line.strip()])
            if matrix.size:
                ctx.value("Outlier slices", int(matrix.sum()), note=f"of {matrix.size} slice-volumes")
                ctx.figure(
                    "outliers",
                    "Eddy outlier map (bright = slice replaced)",
                    lambda out: qr.fig_heatmap(out, matrix, xlabel="volume", ylabel="slice", title="Outlier slices"),
                )
        except (OSError, ValueError) as exc:
            ctx.errors.append(f"Outlier map: {exc}")
    panels = []
    for phase in ctx.phases():
        path = ctx.p(f"topup/mean_b0_{phase}.mif")
        if path.is_file():
            panels.append((f"{phase} mean b0 (before)", ctx.vol(path), {}))
    corrected = ctx.mean_b0()
    if corrected is not None:
        panels.append(("corrected mean b0", corrected, {}))
    if len(panels) >= 2:
        ctx.figure(
            "before_after",
            "Mean b0 per phase-encoding direction before topup/eddy and the corrected mean b0 (same slices)",
            lambda out: qr.fig_compare(out, panels, planes=("axial", "coronal", "sagittal"), title="Distortion correction"),
        )


def _stage_bias(ctx: StageContext) -> None:
    before_path = ctx.p("eddy/dwi_corrected.mif")
    after_path = ctx.p("eddy/dwi_unbiased.mif")
    if not after_path.is_file():
        ctx.check("products", "FAIL", "Bias-corrected DWI is missing")
        return
    b0_index, _ = _b0_and_dw_indices(qr.gradient_table(after_path))
    after = ctx.vol(after_path, volume=b0_index)
    if not before_path.is_file():
        ctx.figure("after", "Bias-corrected b0", lambda out: qr.fig_ortho(out, after, title="Bias-corrected b0"))
        return
    before = ctx.vol(before_path, volume=b0_index)
    head = qr.head_mask(after.data)
    field = np.zeros_like(after.data)
    keep = head & (np.abs(after.data) > 1e-6)
    field[keep] = before.data[keep] / after.data[keep]
    if keep.any():
        p5, p95 = np.percentile(field[keep], [5, 95])
        ctx.value("Bias field p5–p95", f"{p5:.3f} – {p95:.3f}", note="before / after, inside head")
        ctx.headline.append(f"field {p5:.2f}–{p95:.2f}")
    rng = qr.robust_range(before.data)
    frng = qr.robust_range(field, 2, 98)
    panels = [
        ("before", before, {"range": rng}),
        ("after", after, {"range": rng}),
        ("estimated field", qr.Vol(field, after.affine), {"range": frng, "cmap": "viridis"}),
    ]
    ctx.figure(
        "bias",
        "b0 before and after dwibiascorrect, and the implied multiplicative field",
        lambda out: qr.fig_compare(out, panels, planes=("axial", "coronal", "sagittal"), title="Bias correction"),
    )


def _stage_brain(ctx: StageContext) -> None:
    t1_path = next(
        (ctx.p(c) for c in ("masks/T1_debiased.nii.gz", "masks/T1_deb.nii.gz", "masks/T1.nii.gz") if ctx.p(c).is_file()),
        None,
    )
    t1_masks = [
        (label, ctx.p(rel))
        for label, rel in (
            ("ANTs", "masks/T1_BE_BrainExtractionMask.nii.gz"),
            ("FSL BET", "masks/T1_brain_fsl_mask.nii.gz"),
        )
        if ctx.p(rel).is_file()
    ]
    if t1_path is not None and t1_masks:
        t1 = ctx.vol(t1_path)
        overlays = []
        for (label, path), color in zip(t1_masks, qr.palette(len(t1_masks))):
            mask = ctx.vol(path)
            volume = float(np.count_nonzero(mask.data > 0) * np.prod(mask.zooms)) / 1000.0
            ctx.value(f"T1 brain volume ({label})", volume, "mL")
            overlays.append(qr.Overlay(mask, "contour", color, f"T1 mask {label}"))
        ctx.figure("t1", "T1 brain-extraction masks on the bias-corrected T1",
                   lambda out: qr.fig_ortho(out, t1, overlays, title="T1 brain extraction"))
        ctx.figure("t1_mosaic", "T1 brain-extraction masks, axial slices",
                   lambda out: qr.fig_mosaic(out, t1, overlays, title="T1 brain extraction"))
    b0 = ctx.mean_b0()
    b0_masks = sorted(ctx.root.glob("masks/mean_b0_brain_mask_*.nii.gz")) + sorted(
        ctx.root.glob("synthstrip/**/*_mask.nii.gz")
    )
    if b0 is not None and b0_masks:
        overlays = []
        for path, color in zip(b0_masks, qr.palette(len(b0_masks))):
            label = path.name.replace("mean_b0_brain_mask_", "").replace(".nii.gz", "")
            mask = ctx.vol(path)
            volume = float(np.count_nonzero(mask.data > 0) * np.prod(mask.zooms)) / 1000.0
            ctx.value(f"DWI brain volume ({label})", volume, "mL")
            overlays.append(qr.Overlay(mask, "contour", color, label))
        ctx.headline.append(f"{len(b0_masks)} DWI mask(s)")
        ctx.figure("b0", "DWI brain masks on the mean b0",
                   lambda out: qr.fig_ortho(out, b0, overlays, title="DWI brain masks"))
        ctx.figure("b0_mosaic", "DWI brain masks, axial slices",
                   lambda out: qr.fig_mosaic(out, b0, overlays, title="DWI brain masks"))


_REGISTRATION_PAIRS = (
    ("ANTs T1→DWI", "masks_dwi/T12DWI_ants_Warped.nii.gz", "masks/mean_b0.nii.gz"),
    ("FSL DWI→T1", "masks_dwi/DWI2T1_fsl.nii.gz", "masks/T1_debiased.nii.gz"),
    ("FreeSurfer MNI→T1", "masks/MNI_in_T1_fs.nii.gz", "masks/T1_debiased.nii.gz"),
    ("FreeSurfer T1→DWI", "masks_dwi/T1_in_DWI_fs.nii.gz", "masks/mean_b0.nii.gz"),
)


def _stage_registration(ctx: StageContext) -> None:
    from .subject_qc import _normalized_mutual_information

    scheduled = {str(path) for path in ctx.stage_inputs()}
    for label, moving_rel, fixed_rel in _REGISTRATION_PAIRS:
        moving_path, fixed_path = ctx.p(moving_rel), ctx.p(fixed_rel)
        if scheduled and str(moving_path) not in scheduled:
            continue
        if not (moving_path.is_file() and fixed_path.is_file()):
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        try:
            nmi = _normalized_mutual_information(moving_path, fixed_path)
            ctx.value(f"{label}: normalized mutual information", nmi)
            ctx.headline.append(f"{label} NMI {nmi:.2f}")
        except Exception as exc:
            ctx.errors.append(f"{label} NMI: {exc}")
        fixed = ctx.vol(fixed_path)
        moving = qr.to_grid(ctx.vol(moving_path), fixed)
        edge = qr.Overlay(qr.edges(moving), "contour", "#ff3b30", f"edges of {label.split()[-1].split('→')[0]} (registered)")
        ctx.figure(f"{slug}_ortho", f"{label}: edges of the registered image over the fixed image",
                   lambda out, fixed=fixed, edge=edge, label=label: qr.fig_ortho(out, fixed, [edge], title=label))
        ctx.figure(f"{slug}_mosaic", f"{label}: edge overlay, axial slices",
                   lambda out, fixed=fixed, edge=edge, label=label: qr.fig_mosaic(out, fixed, [edge], title=label))
        ctx.figure(f"{slug}_pair", f"{label}: registered and fixed image side by side",
                   lambda out, fixed=fixed, moving=moving, label=label: qr.fig_compare(
                       out, [("registered", moving, {}), ("fixed", fixed, {})],
                       planes=("axial", "coronal", "sagittal"), title=label))


def _mask_groups(paths: Sequence[Path]) -> dict[tuple[str, str], list[Path]]:
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in paths:
        alg = re.search(r"_DWI_(ants|fsl|fs)(?:_|\.)", path.name)
        hemi = re.search(r"(?:seed|target)_(left|right)", str(path))
        key = (alg.group(1) if alg else "?", hemi.group(1) if hemi else "both")
        groups.setdefault(key, []).append(path)
    return groups


def _stage_masks(ctx: StageContext) -> None:
    b0 = ctx.mean_b0()
    if b0 is None:
        ctx.check("reference", "FAIL", "Mean b0 reference is missing")
        return
    brain = ctx.brain_mask(b0)
    brain_x = qr.centroid(brain)[0] if brain is not None else b0.shape3[0] / 2
    seeds = _mask_groups(ctx.role("registered_seed_masks"))
    targets = _mask_groups(ctx.role("registered_target_masks"))
    exclusions = ctx.role("registered_exclusion_masks")
    seed_volumes: dict[tuple[str, str], float] = {}
    for key in sorted(set(seeds) | set(targets)):
        alg, hemi = key
        overlays: list[qr.Overlay] = []
        seed_paths = seeds.get(key, [])
        target_paths = targets.get(key, [])
        exclusion_paths = [
            path
            for path in exclusions
            if f"_DWI_{alg}" in path.name and path.name.startswith("exclusion_in_DWI")
        ]
        colors = qr.palette(1 + len(target_paths) + len(exclusion_paths))
        for path in seed_paths:
            try:
                mask = ctx.vol(path)
            except qr.QcRenderError as exc:
                ctx.check(f"{alg}.{hemi}.seed", "FAIL", str(exc), [ctx.rel(path)])
                continue
            overlays.append(qr.Overlay(mask, "fill", colors[0], f"seed {hemi}", 0.55))
            seed_volumes[key] = _record_mask(ctx, f"seed {hemi} ({alg})", mask, hemi, brain_x)
        for index, path in enumerate(target_paths):
            try:
                mask = ctx.vol(path)
            except qr.QcRenderError as exc:
                ctx.check(f"{alg}.{hemi}.target{index}", "FAIL", str(exc), [ctx.rel(path)])
                continue
            name = path.name.split("_from_")[0]
            overlays.append(qr.Overlay(mask, "contour", colors[1 + index], f"target {name}"))
            _record_mask(ctx, f"target {hemi}/{name} ({alg})", mask, hemi, brain_x)
        for index, path in enumerate(exclusion_paths):
            try:
                overlays.append(
                    qr.Overlay(ctx.vol(path), "fill", colors[1 + len(target_paths) + index], "exclusion", 0.18)
                )
            except qr.QcRenderError:
                pass
        if overlays:
            seed_overlay = [o for o in overlays if o.label.startswith("seed")]
            center = qr.centroid(qr.to_grid(seed_overlay[0].vol, b0).data > 0) if seed_overlay else None
            ctx.figure(f"{alg}_{hemi}", f"{alg.upper()} {hemi}: seed (fill), targets (contours), exclusion (fill) on mean b0, through the seed centre; one colour per mask, named in the legend",
                       lambda out, overlays=overlays, center=center, alg=alg, hemi=hemi: qr.fig_ortho(
                           out, b0, overlays, center=center, title=f"{alg.upper()} {hemi} masks"))
    for alg in sorted({key[0] for key in seed_volumes}):
        left, right = seed_volumes.get((alg, "left")), seed_volumes.get((alg, "right"))
        if left and right:
            ctx.value(f"Seed L/R volume ratio ({alg})", left / right)
    if seed_volumes:
        ctx.headline.append(f"{len(seed_volumes)} seed(s), {sum(len(v) for v in targets.values())} target(s)")


def _record_mask(ctx: StageContext, label: str, mask: qr.Vol, hemi: str, brain_x: float) -> float:
    positive = mask.data > 0
    count = int(np.count_nonzero(positive))
    volume = float(count * np.prod(mask.zooms))
    centre = qr.centroid(positive)
    side = "left" if centre[0] < brain_x else "right"
    note = ""
    if hemi in {"left", "right"} and count and side != hemi:
        note = f"centroid lies on the {side} side of the brain centre"
        ctx.check(f"side.{re.sub(r'[^a-z0-9]+', '_', label.lower())}", "WARNING",
                  f"{label}: {note}; check orientation/registration")
    ctx.value(f"{label}: volume", volume, "mm³", note)
    if count == 0:
        ctx.check(f"empty.{re.sub(r'[^a-z0-9]+', '_', label.lower())}", "FAIL", f"{label} is empty")
    return volume


def _stage_ventricle(ctx: StageContext) -> None:
    b0 = ctx.mean_b0()
    if b0 is None:
        return
    ventricles = sorted(ctx.root.glob("masks_dwi/ventriculars_in_DWI_*_thr.nii.gz"))
    for path in ctx.role("registered_seed_masks"):
        thr = Path(str(path).replace("_corrected.nii.gz", "_thr.nii.gz"))
        if not (path.is_file() and thr.is_file()):
            continue
        corrected, before = ctx.vol(path), ctx.vol(thr)
        removed = qr.Vol(((before.data > 0) & ~(qr.to_grid(corrected, before).data > 0)).astype(np.float32), before.affine)
        count_removed = int(np.count_nonzero(removed.data))
        total = int(np.count_nonzero(before.data > 0))
        label = path.name.replace("_from_mni_in_DWI", "").replace("_corrected.nii.gz", "")
        ctx.value(f"{label}: removed voxels", count_removed, note=f"of {total}")
        overlays = [
            qr.Overlay(corrected, "fill", "#ff3b30", "kept seed", 0.5),
            qr.Overlay(removed, "fill", "#64d2ff", "removed (ventricle)", 0.8),
        ]
        for vent in ventricles[:1]:
            overlays.append(qr.Overlay(ctx.vol(vent), "contour", "#ffd60a", "ventricle mask"))
        center = qr.centroid(before.data > 0)
        ctx.figure(label, f"{label}: seed before (union) and after ventricle correction",
                   lambda out, overlays=overlays, center=center, label=label: qr.fig_ortho(
                       out, b0, overlays, center=center, title=f"{label} ventricle correction"))


def _stage_tensor(ctx: StageContext) -> None:
    backends = [name for name in ("fsl", "mrtrix") if ctx.p(f"dti/{name}/FA.nii.gz").is_file()]
    if not backends:
        ctx.check("products", "FAIL", "No tensor-fit FA map found")
        return
    reference = ctx.vol(ctx.p(f"dti/{backends[0]}/FA.nii.gz"))
    brain = ctx.brain_mask(reference)
    fa_maps: dict[str, np.ndarray] = {}
    md_maps: dict[str, np.ndarray] = {}
    for backend in backends:
        fa = ctx.vol(ctx.p(f"dti/{backend}/FA.nii.gz"))
        support = (fa.data > 0) if brain is None else (brain & (fa.data > 0))
        fa_maps[backend] = qr.to_grid(fa, reference).data
        ctx.value(f"{backend.upper()} median FA (brain)", _median(fa.data[support]))
        md_path = ctx.p(f"dti/{backend}/MD.nii.gz")
        if md_path.is_file():
            md = ctx.vol(md_path)
            md_maps[backend] = qr.to_grid(md, reference).data
            ctx.value(f"{backend.upper()} median MD (brain)", _median(md.data[support]), "mm²/s")
            ctx.figure(f"{backend}_md", f"{backend.upper()} mean diffusivity",
                       lambda out, md=md, backend=backend: qr.fig_mosaic(out, md, title=f"{backend.upper()} MD"))
        ctx.figure(f"{backend}_fa", f"{backend.upper()} fractional anisotropy",
                   lambda out, fa=fa, backend=backend: qr.fig_mosaic(out, fa, bg_range=(0.0, 1.0), title=f"{backend.upper()} FA"))
        v1_path = ctx.p(f"dti/{backend}/V1.nii.gz")
        if v1_path.is_file():
            ctx.figure(f"{backend}_cfa", f"{backend.upper()} colour-FA (red L-R, green A-P, blue S-I)",
                       lambda out, fa=fa, v1_path=v1_path, backend=backend: qr.fig_rgb(
                           out, qr.color_fa(fa, ctx.vol(v1_path, channels=True)), title=f"{backend.upper()} colour-FA"))
        for role in ("registered_seed_masks", "registered_target_masks"):
            for path in ctx.role(role):
                if path.is_file():
                    mask = qr.to_grid(ctx.vol(path), fa).data > 0
                    if mask.any():
                        name = path.name.split("_from_")[0]
                        ctx.value(f"{backend.upper()} median FA in {name}", _median(fa.data[mask]))
    if len(fa_maps) == 2:
        a, b = fa_maps["fsl"], fa_maps["mrtrix"]
        support = (a > 0) & (b > 0)
        if brain is not None:
            support &= brain
        r = _pearson(a[support], b[support]) if np.count_nonzero(support) > 10 else None
        if r is not None:
            ctx.value("FA agreement FSL vs MRtrix: Pearson r", r)
            ctx.value("FA agreement: median |ΔFA|", float(np.median(np.abs(a[support] - b[support]))))
            ctx.headline.append(f"FA r={r:.3f}")
            if "fsl" in md_maps and "mrtrix" in md_maps:
                md_r = _pearson(md_maps["fsl"][support], md_maps["mrtrix"][support])
                if md_r is not None:
                    ctx.value("MD agreement FSL vs MRtrix: Pearson r", md_r)
            diff = qr.Vol(np.where(support, a - b, 0.0), reference.affine)
            ctx.figure("fa_difference", "FA difference FSL − MRtrix (inside brain)",
                       lambda out: qr.fig_compare(out, [
                           ("FSL FA", qr.Vol(a, reference.affine), {"range": (0, 1)}),
                           ("MRtrix FA", qr.Vol(b, reference.affine), {"range": (0, 1)}),
                           ("FSL − MRtrix", diff, {"range": (-0.1, 0.1), "cmap": "coolwarm"}),
                       ], planes=("axial", "coronal"), title="Tensor-fit agreement"))


def _stage_fod(ctx: StageContext) -> None:
    b0 = ctx.mean_b0()
    tt5_path = ctx.p("fod/5TT_dwi.nii.gz")
    if tt5_path.is_file() and b0 is not None:
        tt5 = ctx.vol(tt5_path, channels=True)
        data = tt5.data
        if data.ndim == 4 and data.shape[3] >= 4:
            support = data.sum(axis=3) > 0.5
            labels = np.where(support, np.argmax(data, axis=3) + 1, 0).astype(np.float32)
            for index, name in enumerate(TISSUE_LABELS[: data.shape[3]]):
                ctx.value(f"5TT {name} volume", float(data[..., index].sum() * np.prod(tt5.zooms)) / 1000.0, "mL")
            label_vol = qr.Vol(labels, tt5.affine)
            ctx.figure("5tt", "5TT dominant tissue (1 cGM, 2 sGM, 3 WM, 4 CSF, 5 pathological) on mean b0",
                       lambda out: qr.fig_ortho(out, b0, [qr.Overlay(label_vol, "labels", alpha=0.5)], title="5TT tissues"))
    gmwm = ctx.p("fod/gmwmSeed.mif")
    if gmwm.is_file() and b0 is not None:
        seed = ctx.vol(gmwm)
        ctx.figure("gmwmi", "Grey/white-matter interface seed mask",
                   lambda out: qr.fig_mosaic(out, b0, [qr.Overlay(seed, "contour", "#34c759", "GM-WM interface")], title="GM-WM interface"))
    wm = ctx.p("fod/wm_fod_norm.mif")
    if wm.is_file():
        amplitude = ctx.vol(wm, volume=0)
        ctx.figure("wm_fod", "Normalised WM FOD, l=0 coefficient", lambda out: qr.fig_mosaic(out, amplitude, cmap="magma", title="WM FOD (l=0)"))
    for tissue in ("wm", "gm", "csf"):
        path = ctx.p(f"fod/rf_{tissue}.txt")
        table = _read_numeric_table(path) if path.is_file() else None
        if table is not None and table.size:
            ctx.value(f"Response {tissue.upper()} (first shell, l=0…)", ", ".join(f"{v:.1f}" for v in table[0][:4]))


def _stage_bedpostx(ctx: StageContext) -> None:
    directory = next((ctx.p(name) for name in ("bedpostx_gpu", "bedpostx_cpu") if ctx.p(name).is_dir()), None)
    if directory is None:
        receipt = ctx.p("provenance/hcp_bedpostx_reuse.json")
        if receipt.is_file():
            ctx.value("Model source", "imported HCP BedpostX")
        return
    f1_path = directory / "mean_f1samples.nii.gz"
    if not f1_path.is_file():
        ctx.check("products", "FAIL", "mean_f1samples.nii.gz is missing")
        return
    f1 = ctx.vol(f1_path)
    mask_path = directory / "nodif_brain_mask.nii.gz"
    mask = (qr.to_grid(ctx.vol(mask_path), f1).data > 0) if mask_path.is_file() else f1.data > 0
    ctx.value("Median f1 (brain)", _median(f1.data[mask]))
    f2_path = directory / "mean_f2samples.nii.gz"
    if f2_path.is_file():
        f2 = qr.to_grid(ctx.vol(f2_path), f1)
        fraction = float(np.count_nonzero(f2.data[mask] > 0.05) / max(1, np.count_nonzero(mask)))
        ctx.value("Voxels with a second fibre (f2 > 0.05)", fraction * 100, "%")
        ctx.headline.append(f"2nd fibre {fraction * 100:.0f}%")
        ctx.figure("f2", "Mean f2 (second-fibre volume fraction)",
                   lambda out: qr.fig_mosaic(out, f2, bg_range=(0, 0.5), cmap="magma", title="mean f2"))
    ctx.figure("f1", "Mean f1 (first-fibre volume fraction)",
               lambda out: qr.fig_mosaic(out, f1, bg_range=(0, 0.8), cmap="magma", title="mean f1"))
    dyads = directory / "dyads1.nii.gz"
    if dyads.is_file():
        ctx.figure("dyads1", "Principal fibre direction × f1 (red L-R, green A-P, blue S-I)",
                   lambda out: qr.fig_rgb(out, qr.color_fa(qr.Vol(np.clip(f1.data * 2, 0, 1), f1.affine), ctx.vol(dyads, channels=True)), title="dyads1 × f1"))


def _run_key(path: Path) -> str:
    name = path.name.replace("_results", "")
    return name.replace("tractography_", "")


def _stage_tractography(ctx: StageContext) -> None:
    b0 = ctx.mean_b0()
    if b0 is None:
        ctx.check("reference", "FAIL", "Mean b0 reference is missing")
        return
    fsl_runs = sorted(
        path for path in ctx.root.glob("fsl_tract/tractography_*")
        if path.is_dir() and not path.name.endswith("_results")
    )
    for run in fsl_runs:
        paths = run / "fdt_paths.nii.gz"
        key = _run_key(run)
        waytotal = run / "waytotal"
        if waytotal.is_file():
            try:
                total = float(waytotal.read_text().split()[0])
                ctx.value(f"FSL {key}: waytotal", total)
            except (OSError, ValueError, IndexError):
                pass
        if paths.is_file():
            ctx.figure(f"fsl_{key}", f"FSL {key}: fdt_paths path density (samples), maximum-intensity projections; "
                       "log colour scale, window 1st–99.5th percentile of non-zero voxels",
                       lambda out, paths=paths, key=key: qr.fig_mip(
                           out, b0, ctx.vol(paths), title=f"FSL paths {key}", unit="samples"))
    tdi_root = ctx.p("qc/stages/tdi")
    for tdi in sorted(tdi_root.rglob("*_tdi.nii.gz")) if tdi_root.is_dir() else []:
        key = f"{tdi.parent.name}/{tdi.name.replace('_tdi.nii.gz', '')}"
        ctx.figure(f"mrtrix_{tdi.parent.name}_{tdi.name.replace('.nii.gz', '')}",
                   f"MRtrix {key}: streamline track-density image (tckmap), maximum-intensity projections; "
                   "log colour scale, window 1st–99.5th percentile of non-zero voxels",
                   lambda out, tdi=tdi, key=key: qr.fig_mip(
                       out, b0, ctx.vol(tdi), title=f"MRtrix paths {key}", unit="streamlines"))
    for stats in sorted(ctx.root.glob("mrtrix_tract_*/*/*_all_stats.txt")):
        try:
            text = stats.read_text(encoding="utf-8", errors="replace")
            match = re.search(r"count:\s*([0-9]+)", text)
            if match:
                ctx.value(f"MRtrix {stats.parent.name}: streamlines", int(match.group(1)))
        except OSError:
            pass
    expected_tck = [p for p in ctx.stage_inputs() if p.name.endswith("_tdi.nii.gz")]
    for path in expected_tck:
        if not path.is_file():
            ctx.check(f"tdi.{path.parent.name}", "NOT_RUN", f"Track-density image not yet available: {ctx.rel(path)}")
    for results in sorted(ctx.root.glob("mrtrix_tract_*/*_results/density_total.mif")):
        key = results.parent.name.replace("_results", "")
        ctx.figure(f"mrtrix_seed_density_{key}", f"MRtrix {key}: seed-space connectivity density (density_total)",
                   lambda out, results=results, key=key: qr.fig_ortho(
                       out, b0, [qr.Overlay(ctx.vol(results), "heat")], title=f"MRtrix seed density {key}"))
    count = len(ctx.figures)
    if count:
        ctx.headline.append(f"{count} path figure(s)")


def _wta_entries(ctx: StageContext) -> dict[str, dict[str, Path]]:
    entries: dict[str, dict[str, Path]] = {}
    for path in sorted(ctx.root.glob("fsl_tract/*_results/*_compartments_indexed_voxels.nii.gz")):
        key = _run_key(path.parent)
        entries.setdefault(key, {})["FSL"] = path
    for path in sorted(ctx.root.glob("mrtrix_tract_*/*_results/*_compartments_indexed_voxels.mif")):
        tr_type = path.parent.parent.name.replace("mrtrix_tract_", "")
        key = f"{tr_type}_{_run_key(path.parent)}"
        entries.setdefault(key, {})["MRtrix"] = path
    return entries


_ENGINE_NAMES = {"fsl": "FSL", "mrtrix": "MRtrix"}


def _target_label_maps(root: Path) -> list[tuple[str, str, str, Path, list[dict[str, str]]]]:
    """(engine, hemisphere, directory name, label map, manifest rows) per target-parcellation output."""

    found = []
    for manifest in sorted(root.glob("target_parcellation/*/*/target_manifest.tsv")):
        with manifest.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        if not rows:
            continue
        hemisphere = rows[0].get("hemisphere", "")
        engine = rows[0].get("engine") or manifest.parents[1].name
        labels = manifest.parent / f"{hemisphere}_targets_indexed_voxels.nii.gz"
        if hemisphere and labels.is_file():
            found.append((engine, hemisphere, manifest.parent.name, labels, rows))
    return found


def _target_label_panels(ctx: StageContext, b0: qr.Vol) -> None:
    for engine, hemisphere, directory, labels_path, rows in _target_label_maps(ctx.root):
        names = {int(row["index"]): row["comparison_target_id"] for row in rows}
        labels = qr.to_grid(ctx.vol(labels_path), b0)
        overlay = qr.Overlay(
            qr.Vol(np.rint(labels.data).astype(np.float32), b0.affine),
            "labels",
            alpha=0.6,
            names=names,
        )
        engine_name = _ENGINE_NAMES.get(engine, engine)
        slug = re.sub(r"[^a-z0-9]+", "_", f"target_{engine}_{directory}".lower()).strip("_")
        ctx.figure(
            slug,
            f"{engine_name} {hemisphere}: target-level label map (one colour per target, legend gives the "
            "target names, label 0 transparent) on the mean b0",
            lambda out, overlay=overlay, engine_name=engine_name, hemisphere=hemisphere: qr.fig_ortho(
                out, b0, [overlay], title=f"{engine_name} {hemisphere} target labels"),
        )


def _stage_wta(ctx: StageContext) -> None:
    b0 = ctx.mean_b0()
    if b0 is None:
        ctx.check("reference", "FAIL", "Mean b0 reference is missing")
        return
    _target_label_panels(ctx, b0)
    compartments = list((ctx.config.get("pipeline_settings") or {}).get("compartments") or [])
    entries = _wta_entries(ctx)
    if not entries:
        ctx.check("products", "NOT_RUN", "No winner-takes-all label maps are available yet")
        return
    for key, engines in sorted(entries.items()):
        hemi_match = re.search(r"(left|right)", key)
        alg_match = re.search(r"_(ants|fsl|fs)_", key)
        seed = None
        if hemi_match and alg_match:
            seed_path = ctx.p(
                f"masks_dwi/seed_masks/seed_{hemi_match.group(1)}_from_mni_in_DWI_{alg_match.group(1)}_corrected.nii.gz"
            )
            if seed_path.is_file():
                seed = ctx.vol(seed_path)
        labels: dict[str, np.ndarray] = {}
        for engine, path in engines.items():
            try:
                vol = qr.to_grid(ctx.vol(path), b0)
            except qr.QcRenderError as exc:
                ctx.check(f"{key}.{engine}", "FAIL", str(exc), [ctx.rel(path)])
                continue
            data = np.rint(vol.data).astype(int)
            labels[engine] = data
            seed_mask = qr.to_grid(seed, b0).data > 0 if seed is not None else None
            for value in sorted(set(np.unique(data)) - {0}):
                name = compartments[value - 1] if 0 < value <= len(compartments) else f"label {value}"
                ctx.value(f"{engine} {key}: {name} voxels", int(np.count_nonzero(data == value)))
            if seed_mask is not None and seed_mask.any():
                unassigned = 1.0 - np.count_nonzero((data > 0) & seed_mask) / np.count_nonzero(seed_mask)
                ctx.value(f"{engine} {key}: unassigned seed fraction", unassigned * 100, "%")
            overlays = [qr.Overlay(qr.Vol(data.astype(np.float32), b0.affine), "labels", alpha=0.65)]
            if seed is not None:
                overlays.append(qr.Overlay(seed, "contour", "#ffffff", "seed outline"))
            center = qr.centroid(seed_mask) if seed_mask is not None and seed_mask.any() else qr.centroid(data > 0)
            ctx.figure(f"{engine.lower()}_{key}", f"{engine} {key}: winner-takes-all labels in the seed (colours = target compartments)",
                       lambda out, overlays=overlays, center=center, engine=engine, key=key: qr.fig_ortho(
                           out, b0, overlays, center=center, title=f"{engine} WTA {key}"))
        if len(labels) == 2:
            fsl, mrtrix = labels["FSL"], labels["MRtrix"]
            values = sorted((set(np.unique(fsl)) | set(np.unique(mrtrix))) - {0})
            scores = []
            for value in values:
                score = qr.dice(fsl == value, mrtrix == value)
                if score is not None:
                    name = compartments[value - 1] if 0 < value <= len(compartments) else f"label {value}"
                    ctx.value(f"{key}: Dice FSL vs MRtrix ({name})", score)
                    scores.append(score)
            if scores:
                ctx.headline.append(f"{key} Dice {np.mean(scores):.2f}")


def _stage_dwi_shell_summary(ctx: StageContext) -> None:
    """Values only: the shell table written by the `dwi_shell_summary` stage."""
    path = ctx.p("dwi_summary/shells.tsv")
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            fields = line.split("\t")
            if len(fields) == 2 and fields[0].isdigit() and fields[1].isdigit():
                rows.append((int(fields[0]), int(fields[1])))
    if not rows:
        ctx.check("shells", "FAIL", "Shell table dwi_summary/shells.tsv is missing or empty", [ctx.rel(path)])
        return
    for b_value, volumes in rows:
        ctx.value(f"b = {b_value} s/mm²", volumes, "volumes")
    ctx.value("Diffusion shells", sum(1 for b_value, _ in rows if b_value > 0))
    ctx.check("shells", "PASS", f"{sum(n for _, n in rows)} volumes in {len(rows)} shell groups", [ctx.rel(path)])


BUILDERS: dict[str, Callable[[StageContext], None]] = {
    "input_gradients": _stage_input,
    "denoise_gibbs": _stage_denoise,
    "topup_eddy": _stage_topup_eddy,
    "bias_correction": _stage_bias,
    "brain_extraction": _stage_brain,
    "registration": _stage_registration,
    "registered_masks": _stage_masks,
    "ventricle_correction": _stage_ventricle,
    "tensor_fit": _stage_tensor,
    "fod_5tt": _stage_fod,
    "bedpostx": _stage_bedpostx,
    "tractography": _stage_tractography,
    "wta_segmentation": _stage_wta,
    "dwi_shell_summary": _stage_dwi_shell_summary,
}


def stage_json_path(subject_root: str | Path, stage: str) -> Path:
    return Path(subject_root) / "qc/stages" / f"{stage}.json"


def build_stage_evidence(
    stage: str,
    *,
    subject_root: str | Path,
    plan: Mapping[str, Any],
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Build, persist and return one stage's evidence record."""

    if stage not in BUILDERS:
        raise ValueError(f"Unknown QC stage {stage!r}")
    ctx = StageContext(stage, Path(subject_root), plan)
    if ctx.asset_dir.is_dir():
        for stale in ctx.asset_dir.glob("*.png"):
            stale.unlink()
    try:
        BUILDERS[stage](ctx)
    except Exception as exc:
        ctx.check(
            "evidence",
            "FAIL",
            f"Stage evidence could not be computed: {type(exc).__name__}: {exc}",
        )
        ctx.errors.append("".join(traceback.format_exception_only(type(exc), exc)).strip())
    statuses = [check["status"] for check in ctx.checks]
    if "FAIL" in statuses:
        status = "FAIL"
    elif "WARNING" in statuses or ctx.errors:
        status = "WARNING"
    elif ctx.figures or ctx.values:
        status = "PASS"
    elif "NOT_RUN" in statuses:
        status = "NOT_RUN"
    else:
        status = "NOT_RUN"
    record = {
        "schema_version": STAGE_SCHEMA,
        "stage": stage,
        "label": STAGES[stage][0],
        "section": STAGES[stage][1],
        "generated_at": datetime.now(UTC).isoformat(),
        "status": status,
        "headline": "; ".join(ctx.headline),
        "figures": ctx.figures,
        "values": ctx.values,
        "checks": ctx.checks,
        "links": ctx.links,
        "presentation_errors": ctx.errors,
    }
    destination = Path(output) if output else stage_json_path(subject_root, stage)
    from .subject_qc import _atomic_json

    _atomic_json(destination, json.loads(json.dumps(record, default=_json_default)))
    return record


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def load_stage_evidence(subject_root: str | Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    directory = Path(subject_root) / "qc/stages"
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if value.get("schema_version") == STAGE_SCHEMA and value.get("stage") in STAGES:
            result[value["stage"]] = value
    return result


def stage_inputs_ready(plan: Mapping[str, Any], stage: str) -> bool:
    """True when every planned input of ``stage`` exists.

    TDI images and target-level parcellations are optional here: they order the
    stage job in the DAG, but a rebuild still draws the panels that exist.
    """

    inputs = [
        Path(item)
        for item in (plan.get("stage_inputs") or {}).get(stage, [])
        if not str(item).endswith("_tdi.nii.gz") and "/target_parcellation/" not in str(item)
    ]
    return bool(inputs) and all(path.exists() for path in inputs)


def enforce_stop_on_fail(record: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    """Raise when ``quality_control.stop_on_stage_fail`` is set and the stage failed."""

    enabled = bool((config.get("quality_control") or {}).get("stop_on_stage_fail", False))
    if enabled and record.get("status") == "FAIL":
        failed = [c["summary"] for c in record.get("checks", []) if c.get("status") == "FAIL"]
        raise RuntimeError(
            f"QC stage {record.get('stage')} failed and quality_control.stop_on_stage_fail is set: "
            + "; ".join(failed)
        )
