#!/usr/bin/env python3
"""Export publication-grade 300-DPI figures and manifest from a NeuroSnake phantom run.

Produces two figure families plus ``figures_manifest.json``:
  1. Subject QC HTML report crops rendered with headless Chromium at 300 DPI:
       - ``fig_qc_overview.png``: tight crop of the Stage Overview Table (``#overview``)
       - ``fig_qc_stage.png``: tight crop of an expanded stage card (default ``wta_segmentation``)
  2. White-background 300-DPI PNG + vector PDF orthographic slice panels:
       - ``fig_phantom_wta_panels.{png,pdf}``: sagittal (``x=12``), coronal (``y=15``),
         and axial (``z=11``) WTA parcellations across all active tracking/attribution
         routes alongside continuous sub-dominant ``Target C`` probability maps (``p_C``)
         in Zone 2 (``S2``).
       - ``fig_phantom_backends_panels.{png,pdf}`` (when >= 2 registration backends are
         present): registered seeds/targets and downstream orthographic WTA parcellations
         across ``ANTs``, ``FSL``, and ``SynthMorph`` (``fs``), plus cross-backend consensus
         and pairwise Dice agreement.

Provenance & evidence honesty:
  By default, requires a verified, container-measured demo run and stamps
  ``"evidence_grade": "measured_demo_run"``.  For unit testing on synthetic fixtures,
  pass ``--allow-synthetic-fixture`` explicitly; all outputs are then stamped with
  ``"evidence_grade": "synthetic_test_fixture_non_evidence"`` so synthetic test renders
  can never be mistaken for empirical run evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.patheffects as patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, PngImagePlugin  # noqa: E402

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
for _p in (WORKFLOW_LIB, DEMO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compute_demo_agreement import (  # noqa: E402
    AgreementError,
    _load_checked_3d,
    _load_route_cell,
    binary_dice,
)
from neurosnake.spatial import GridSpec  # noqa: E402

MANIFEST_SCHEMA = "neurosnake.demo-paper-figures.v1"
EVIDENCE_MEASURED = "measured_demo_run"
EVIDENCE_SYNTHETIC = "synthetic_test_fixture_non_evidence"
TARGET_DPI = 300
MIN_REAL_CONTAINER_BYTES = 1_000_000

SUBJECT_DEFAULT = "demo"
HEMISPHERES = ("left", "right")
TARGETS = ("target_a", "target_b", "target_c")
ZONES = ("S1", "S2", "S3", "pocket")
ALL_BACKENDS = ("ants", "fsl", "fs")
ALL_ROUTES = (
    "fsl_visit_count",
    "fsl_first_entry",
    "mrtrix_traversal",
    "mrtrix_first_entry",
    "mrtrix_p3",
)

# Canonical orthographic cuts through the 40x32x24 phantom:
#   - Sagittal x=12 (left seed column): S1, S2, S3, pocket + anterior Target A & Target B
#   - Coronal y=15 (bilateral seed plane): L/R S1, S2, S3, pocket, ventricles, midline + lateral Target C
#   - Axial z=11 (bilateral Zone 2 64.8-deg crossing plane): L/R S2 + anterior Target B & lateral Target C
DEFAULT_SAGITTAL_X = 12
DEFAULT_CORONAL_Y = 15
DEFAULT_AXIAL_Z = 11

ROUTE_LABELS: dict[str, str] = {
    "fsl_visit_count": "FSL --os2t\n(visit-count)",
    "fsl_first_entry": "FSL --os2t --stop\n(first-entry)",
    "mrtrix_traversal": "MRtrix3\ntraversal",
    "mrtrix_first_entry": "MRtrix3 2-arm\nfirst-entry",
    "mrtrix_p3": "MRtrix3 P3\nunion-stop",
}
ROUTE_SHORT_LABELS: dict[str, str] = {
    "fsl_visit_count": "FSL --os2t",
    "fsl_first_entry": "FSL --stop",
    "mrtrix_traversal": "MRtrix trav.",
    "mrtrix_first_entry": "MRtrix 1st-ent.",
    "mrtrix_p3": "MRtrix P3",
}
BACKEND_LABELS: dict[str, str] = {
    "ants": "ANTs\n(SyN + rigid)",
    "fsl": "FSL\n(FLIRT/FNIRT)",
    "fs": "SynthMorph\n(rigid + ANTs)",
}
BACKEND_SHORT_LABELS: dict[str, str] = {
    "ants": "ANTs",
    "fsl": "FSL",
    "fs": "SynthMorph",
}

# Colorblind-safe Okabe-Ito publication palette on pure white background:
#   0 = Unassigned seed voxel (light slate)
#   1 = Target A (Okabe-Ito blue)
#   2 = Target B (Okabe-Ito orange)
#   3 = Target C (Okabe-Ito bluish green)
WTA_COLORS = {
    0: "#cbd5e1",
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
}
TARGET_CONTOUR_COLORS = {
    "target_a": "#005a8d",
    "target_b": "#c26a00",
    "target_c": "#007a59",
}
BRAIN_FILL_HEX = "#f8fafc"
WM_FILL_HEX = "#eef2f6"
BRAIN_CONTOUR_HEX = "#475467"
EXCLUSION_CONTOUR_HEX = "#667085"
SEED_CONTOUR_HEX = "#1d2939"


class FigureExportError(RuntimeError):
    """Raised when figure export preconditions, provenance gates, or renders fail."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _save_png_with_provenance(
    image: Image.Image,
    destination: Path,
    *,
    evidence_grade: str,
    title: str,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "NeuroSnake demo/export_paper_figures.py")
    meta.add_text("Title", title)
    meta.add_text("NeuroSnakeEvidenceGrade", evidence_grade)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp.png", dir=destination.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        image.save(str(tmp_path), format="PNG", dpi=(TARGET_DPI, TARGET_DPI), pnginfo=meta)
        os.replace(tmp_path, destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return destination


def _restamp_matplotlib_png(
    destination: Path,
    *,
    evidence_grade: str,
    title: str,
) -> tuple[int, int]:
    with Image.open(destination) as src:
        rgb = src.convert("RGB")
        width, height = rgb.size
        _save_png_with_provenance(rgb, destination, evidence_grade=evidence_grade, title=title)
    return width, height


# ---------------------------------------------------------------------------
# Provenance & Evidence Honesty Gate
# ---------------------------------------------------------------------------


def _evaluate_run_evidence(
    run_dir: Path | None,
    *,
    allow_synthetic_fixture: bool,
) -> tuple[str, dict[str, Any]]:
    """Verify run provenance and return ``(evidence_grade, verification_details)``."""
    reasons: list[str] = []
    ver_payload: dict[str, Any] | None = None

    if run_dir is None:
        reasons.append("no --run-dir provided")
    else:
        ver_path = run_dir / "verification.json"
        if not ver_path.is_file():
            reasons.append(f"missing verification.json at {ver_path}")
        else:
            try:
                loaded = json.loads(ver_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                reasons.append(f"invalid verification.json: {exc}")
                loaded = None
            if not isinstance(loaded, dict):
                reasons.append("verification.json must hold a JSON object")
            else:
                ver_payload = loaded
                if loaded.get("overall") != "PASS":
                    reasons.append(f"verification.json overall={loaded.get('overall')!r} (expected 'PASS')")
                if loaded.get("synthetic_fixture") is True or (
                    loaded.get("evidence_grade") == EVIDENCE_SYNTHETIC
                ):
                    reasons.append("verification.json is marked as a synthetic test fixture")

        containers_path = run_dir / "containers.json"
        if not containers_path.is_file():
            reasons.append(f"missing containers.json at {containers_path}")
        else:
            try:
                containers = json.loads(containers_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                reasons.append(f"invalid containers.json: {exc}")
                containers = None
            if not isinstance(containers, list) or not containers:
                reasons.append("containers.json is empty or malformed")
            else:
                tiny = [
                    str(item.get("name", "?"))
                    for item in containers
                    if not isinstance(item, dict) or int(item.get("size_bytes") or 0) < MIN_REAL_CONTAINER_BYTES
                ]
                if tiny:
                    reasons.append(
                        f"containers.json records non-SIF stub image sizes (<1 MB) for: {', '.join(tiny)}"
                    )

        ftb_path = run_dir / "find_the_biggest_parity.json"
        if not ftb_path.is_file():
            reasons.append(f"missing find_the_biggest_parity.json at {ftb_path}")
        else:
            try:
                ftb = json.loads(ftb_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                reasons.append(f"invalid find_the_biggest_parity.json: {exc}")
                ftb = None
            if not isinstance(ftb, dict):
                reasons.append("find_the_biggest_parity.json must hold a JSON object")
            else:
                if ftb.get("overall_status") != "PASS":
                    reasons.append(
                        f"find_the_biggest_parity.json overall_status={ftb.get('overall_status')!r}"
                    )
                if ftb.get("measured_in_container") is not True or (
                    ftb.get("evidence_grade") == "synthetic_host_fake"
                ):
                    reasons.append("find_the_biggest_parity.json was not measured in a real container")

    if reasons and not allow_synthetic_fixture:
        detail = "; ".join(reasons)
        raise FigureExportError(
            f"Refusing to export publication figures from an unverified or synthetic fixture ({detail}). "
            "Run verify_demo.py on a real container demo execution first, or pass --allow-synthetic-fixture "
            "explicitly to mark outputs as non-evidence test fixtures."
        )

    evidence_grade = EVIDENCE_SYNTHETIC if allow_synthetic_fixture else EVIDENCE_MEASURED
    summary = {
        "verified_pass": not reasons,
        "non_measured_reasons": reasons,
        "verification_profile": ver_payload.get("profile") if ver_payload else None,
        "verification_overall": ver_payload.get("overall") if ver_payload else None,
    }
    return evidence_grade, summary


# ---------------------------------------------------------------------------
# Part A: Headless Chromium Subject QC HTML Report Crops
# ---------------------------------------------------------------------------


def discover_chrome_binary(explicit: str | Path | None = None) -> Path | None:
    """Locate a headless Chromium / Chrome binary on PATH or in Playwright's cache."""
    candidates: list[Path] = []
    raw_explicit = explicit or os.environ.get("CHROME_BIN")
    if raw_explicit:
        p = Path(raw_explicit).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
        found = shutil.which(str(raw_explicit))
        if found:
            return Path(found).resolve()
        raise FigureExportError(f"Configured Chromium binary is not executable: {raw_explicit}")

    for cmd in (
        "chrome-headless-shell",
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "chrome",
    ):
        found = shutil.which(cmd)
        if found:
            candidates.append(Path(found).resolve())

    pw_cache = Path.home() / ".cache" / "ms-playwright"
    if pw_cache.is_dir():
        candidates.extend(
            sorted(
                pw_cache.glob("chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell"),
                reverse=True,
            )
        )
        candidates.extend(
            sorted(
                pw_cache.glob("chromium-*/chrome-linux*/chrome"),
                reverse=True,
            )
        )

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    return None


def _prepare_isolated_qc_html(
    source_html_text: str,
    target_section_id: str,
    *,
    expand_details: bool,
    expand_nested_details: bool = False,
) -> str:
    """Return a clean HTML document displaying only ``#<target_section_id>`` on pure white."""
    section_pattern = re.compile(rf'<section\s+id="{re.escape(target_section_id)}"(?=[>\s])')
    if not section_pattern.search(source_html_text):
        available = re.findall(r'<section\s+id="([^"]+)"', source_html_text)
        raise FigureExportError(
            f"QC section #{target_section_id!r} not found in subject QC report HTML "
            f"(available sections: {', '.join(available) or 'none'})"
        )

    eager_html = re.sub(r'\s+loading="lazy"', "", source_html_text)
    if expand_details:
        # Remove empty <pre></pre> blocks so expanded measurement disclosures stay compact.
        eager_html = re.sub(r"<pre>\s*</pre>", "", eager_html)

    override_css = f"""
<style id="neurosnake-export-crop-style">
html, body {{
  background: #ffffff !important;
  margin: 0 !important;
  padding: 0 !important;
}}
main {{
  max-width: 1320px !important;
  width: 1320px !important;
  margin: 0 !important;
  padding: 20px !important;
  box-sizing: border-box !important;
  background: #ffffff !important;
}}
main > header,
main > section:not(#{target_section_id}) {{
  display: none !important;
}}
section#{target_section_id} {{
  display: block !important;
  margin: 0 !important;
  background: #ffffff !important;
  border: 1.5px solid #cbd5e1 !important;
  border-radius: 10px !important;
  padding: 18px 20px !important;
  box-shadow: none !important;
}}
section#{target_section_id} .gallery {{
  grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
  gap: 12px !important;
}}
</style>
"""
    script_block = ""
    if expand_details:
        nested_js = (
            """
  sec.querySelectorAll("td details").forEach(function (d) {
    if (d.querySelector("pre") && d.querySelector("pre").textContent.trim().length > 0) {
      d.setAttribute("open", "");
    }
  });"""
            if expand_nested_details
            else ""
        )
        script_block = f"""
<script>
document.addEventListener("DOMContentLoaded", function () {{
  var sec = document.getElementById({json.dumps(target_section_id)});
  if (!sec) return;
  var topDetails = sec.querySelectorAll(":scope > details");
  topDetails.forEach(function (d) {{ d.setAttribute("open", ""); }});{nested_js}
}});
</script>
"""
    injection = override_css + script_block
    if "</head>" in eager_html:
        return eager_html.replace("</head>", injection + "</head>", 1)
    return injection + eager_html


def _crop_white_canvas(
    raw_png_path: Path,
    *,
    margin_px: int = 24,
    white_threshold: int = 250,
) -> tuple[Image.Image, bool]:
    """Tightly crop around non-white pixels and report whether the bottom edge was clipped."""
    with Image.open(raw_png_path) as raw_img:
        rgb = raw_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    non_white = np.any(arr < white_threshold, axis=-1)
    if not non_white.any():
        raise FigureExportError(f"Rendered HTML screenshot is completely blank: {raw_png_path}")

    ys, xs = np.nonzero(non_white)
    bottom_clipped = int(ys.max()) >= arr.shape[0] - 4
    y0 = max(0, int(ys.min()) - margin_px)
    y1 = min(arr.shape[0], int(ys.max()) + 1 + margin_px)
    x0 = max(0, int(xs.min()) - margin_px)
    x1 = min(arr.shape[1], int(xs.max()) + 1 + margin_px)
    cropped = arr[y0:y1, x0:x1, :]
    return Image.fromarray(cropped, mode="RGB"), bottom_clipped


def _render_html_crop(
    *,
    chrome_bin: Path,
    report_dir: Path,
    source_html: str,
    section_id: str,
    expand_details: bool,
    expand_nested_details: bool = False,
    destination: Path,
    evidence_grade: str,
    title: str,
    viewport_width: int = 1360,
    viewport_height: int = 5200,
    max_viewport_height: int = 16384,
    scale_factor: int = 2,
) -> dict[str, Any]:
    """Render one isolated section of ``qc/subject-report/index.html`` to a 300-DPI PNG."""
    prepared_html = _prepare_isolated_qc_html(
        source_html,
        section_id,
        expand_details=expand_details,
        expand_nested_details=expand_nested_details,
    )
    is_headless_shell = "headless-shell" in chrome_bin.name
    headless_flag = "--headless" if is_headless_shell else "--headless=new"

    with tempfile.TemporaryDirectory(prefix="neurosnake_qc_crop_") as tmp_str:
        tmp_dir = Path(tmp_str)
        render_dir = tmp_dir / "report"
        render_dir.mkdir(parents=True, exist_ok=True)
        udd_dir = tmp_dir / "udd"
        udd_dir.mkdir(parents=True, exist_ok=True)

        assets_src = report_dir / "assets"
        if assets_src.is_dir():
            (render_dir / "assets").symlink_to(assets_src.resolve(), target_is_directory=True)

        html_file = render_dir / "crop.html"
        html_file.write_text(prepared_html, encoding="utf-8")
        raw_shot = tmp_dir / "raw.png"

        env = os.environ.copy()
        env["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/dev/null"

        current_height = max(1, int(viewport_height))
        hard_cap = max(current_height, int(max_viewport_height))
        while True:
            raw_shot.unlink(missing_ok=True)
            argv = [
                str(chrome_bin),
                headless_flag,
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--hide-scrollbars",
                "--no-first-run",
                "--disable-background-networking",
                f"--user-data-dir={udd_dir}",
                f"--force-device-scale-factor={scale_factor}",
                f"--window-size={viewport_width},{current_height}",
                f"--screenshot={raw_shot}",
                html_file.resolve().as_uri(),
            ]
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
                check=False,
            )
            if completed.returncode != 0 or not raw_shot.is_file():
                err_tail = "\n".join((completed.stderr or "").strip().splitlines()[-15:])
                raise FigureExportError(
                    f"Headless Chromium failed rendering #{section_id} (rc={completed.returncode}):\n{err_tail}"
                )

            cropped, bottom_clipped = _crop_white_canvas(raw_shot, margin_px=24)
            if not bottom_clipped:
                break
            if current_height >= hard_cap:
                raise FigureExportError(
                    f"Rendered HTML crop for #{section_id} is clipped at the bottom edge "
                    f"(viewport_height={current_height}px, max_viewport_height={hard_cap}px)"
                )
            current_height = min(hard_cap, current_height * 2)

        _save_png_with_provenance(cropped, destination, evidence_grade=evidence_grade, title=title)
        width, height = cropped.size

    return {
        "filename": destination.name,
        "format": "png",
        "section_id": section_id,
        "expanded_details": expand_details,
        "width_px": width,
        "height_px": height,
        "dpi": TARGET_DPI,
        "size_bytes": destination.stat().st_size,
        "sha256": _sha256_file(destination),
    }


def export_qc_report_crops(
    *,
    subject_dir: Path,
    output_dir: Path,
    qc_stage_id: str = "wta_segmentation",
    chrome_bin: str | Path | None = None,
    evidence_grade: str,
) -> list[dict[str, Any]]:
    """Render ``fig_qc_overview.png`` and ``fig_qc_stage.png`` from ``index.html``."""
    report_dir = subject_dir / "qc" / "subject-report"
    index_path = report_dir / "index.html"
    if not index_path.is_file():
        raise FigureExportError(f"Missing subject QC HTML report: {index_path}")

    resolved_chrome = discover_chrome_binary(chrome_bin)
    if resolved_chrome is None:
        raise FigureExportError(
            "No headless Chromium/Chrome binary found. Install chromium or pass --chrome-bin."
        )

    source_html = index_path.read_text(encoding="utf-8")
    overview_out = output_dir / "fig_qc_overview.png"
    stage_out = output_dir / "fig_qc_stage.png"

    records = [
        _render_html_crop(
            chrome_bin=resolved_chrome,
            report_dir=report_dir,
            source_html=source_html,
            section_id="overview",
            expand_details=False,
            destination=overview_out,
            evidence_grade=evidence_grade,
            title="NeuroSnake Subject QC Stage Overview",
        ),
        _render_html_crop(
            chrome_bin=resolved_chrome,
            report_dir=report_dir,
            source_html=source_html,
            section_id=qc_stage_id,
            expand_details=True,
            destination=stage_out,
            evidence_grade=evidence_grade,
            title=f"NeuroSnake Subject QC Stage Card ({qc_stage_id})",
        ),
    ]
    return records


# ---------------------------------------------------------------------------
# Part B: White-Background Orthographic Multi-Route & Multi-Backend Panels
# ---------------------------------------------------------------------------


def _discover_active_backends(subject_dir: Path) -> list[str]:
    present: list[str] = []
    for backend in ALL_BACKENDS:
        seed_left = (
            subject_dir
            / "masks_dwi"
            / "seed_masks"
            / f"seed_left_from_mni_in_DWI_{backend}_corrected.nii.gz"
        )
        seed_right = (
            subject_dir
            / "masks_dwi"
            / "seed_masks"
            / f"seed_right_from_mni_in_DWI_{backend}_corrected.nii.gz"
        )
        if seed_left.is_file() and seed_right.is_file():
            present.append(backend)
    if not present:
        raise FigureExportError(f"No registered seed masks found under {subject_dir / 'masks_dwi'}")
    return present


def _route_exists(subject_dir: Path, route: str, backend: str) -> bool:
    for h in HEMISPHERES:
        if route == "fsl_visit_count":
            p = (
                subject_dir
                / "target_parcellation"
                / "fsl"
                / f"{h}_{backend}_competitive_weight-unit"
                / f"{h}_targets_indexed_voxels.nii.gz"
            )
        elif route == "fsl_first_entry":
            p = subject_dir / "fsl_first_entry" / f"{h}_{backend}" / "wta_labels.nii.gz"
        elif route in {"mrtrix_traversal", "mrtrix_first_entry"}:
            est = "traversal" if route == "mrtrix_traversal" else "first_entry"
            p = (
                subject_dir
                / "mrtrix_traversal_st"
                / f"{h}_{backend}"
                / "postanalysis"
                / "state"
                / f"{est}_wta_labels.nii.gz"
            )
        elif route == "mrtrix_p3":
            p = (
                subject_dir
                / "mrtrix_tract_ct"
                / f"{h}_{backend}_competitive_weight-unit_results"
                / "nifti"
                / f"{h}_compartments_indexed_voxels.nii.gz"
            )
        else:
            return False
        if not p.is_file():
            return False
    return True


def _discover_active_routes(subject_dir: Path, backends: Sequence[str]) -> list[str]:
    active = [
        route
        for route in ALL_ROUTES
        if all(_route_exists(subject_dir, route, b) for b in backends)
    ]
    if not active:
        raise FigureExportError(
            f"No complete tractography routes found across backends {list(backends)} in {subject_dir}"
        )
    return active


def _load_phantom_context(demo_dir: Path, subject_dir: Path) -> dict[str, Any]:
    manifest_path = demo_dir / "phantom_manifest.json"
    if not manifest_path.is_file():
        raise FigureExportError(f"Missing phantom_manifest.json at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shape = tuple(int(v) for v in manifest["shape"])

    ref_seed_path = demo_dir / "masks" / "seeds" / "seed_left.nii.gz"
    if not ref_seed_path.is_file():
        raise FigureExportError(f"Missing reference phantom seed mask at {ref_seed_path}")
    ref_img = nib.load(str(ref_seed_path))
    ref_grid = GridSpec.from_image(ref_img)

    brain_path = demo_dir / "nodif_brain_mask.nii.gz"
    brain = (
        _load_checked_3d(brain_path, ref_grid, shape, context="brain mask") > 0
        if brain_path.is_file()
        else np.ones(shape, dtype=bool)
    )
    t1_path = demo_dir / "T1.nii.gz"
    t1 = (
        _load_checked_3d(t1_path, ref_grid, shape, context="phantom T1")
        if t1_path.is_file()
        else brain.astype(np.float64) * 600.0
    )

    zones: dict[str, dict[str, np.ndarray]] = {
        h: {z: np.zeros(shape, dtype=bool) for z in ZONES} for h in HEMISPHERES
    }
    for h in HEMISPHERES:
        for z in ZONES:
            vox = manifest["zones"][h][z]
            if vox:
                zones[h][z][tuple(np.asarray(vox).T)] = True

    ventricle = np.zeros(shape, dtype=bool)
    for h in HEMISPHERES:
        box = manifest.get("geometry", {}).get("boxes", {}).get(h, {}).get("ventricle")
        if box:
            (x0, x1), (y0, y1), (z0, z1) = box
            ventricle[x0:x1, y0:y1, z0:z1] = True

    return {
        "manifest": manifest,
        "shape": shape,
        "ref_grid": ref_grid,
        "brain": brain,
        "t1": t1,
        "zones": zones,
        "ventricle": ventricle,
    }


def _load_backend_masks(
    subject_dir: Path,
    backend: str,
    *,
    ref_grid: GridSpec,
    shape: tuple[int, int, int],
) -> dict[str, Any]:
    seeds: dict[str, np.ndarray] = {}
    targets_bilat: dict[str, np.ndarray] = {t: np.zeros(shape, dtype=bool) for t in TARGETS}
    for h in HEMISPHERES:
        s_path = (
            subject_dir
            / "masks_dwi"
            / "seed_masks"
            / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz"
        )
        seeds[h] = _load_checked_3d(s_path, ref_grid, shape, context=f"seed ({h}, {backend})") > 0
        for t in TARGETS:
            t_path = (
                subject_dir
                / "masks_dwi"
                / f"target_{h}"
                / t
                / f"{t}_from_mni_in_DWI_{backend}_thr.nii.gz"
            )
            t_mask = _load_checked_3d(t_path, ref_grid, shape, context=f"target {t} ({h}, {backend})") > 0
            targets_bilat[t] |= t_mask

    excl_path = subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz"
    exclusion = (
        _load_checked_3d(excl_path, ref_grid, shape, context=f"exclusion ({backend})") > 0
        if excl_path.is_file()
        else np.zeros(shape, dtype=bool)
    )
    return {
        "seeds": seeds,
        "seed_bilat": seeds["left"] | seeds["right"],
        "targets_bilat": targets_bilat,
        "exclusion": exclusion,
    }


def _load_bilateral_route_data(
    subject_dir: Path,
    route: str,
    backend: str,
    *,
    backend_masks: Mapping[str, Any],
    ref_grid: GridSpec,
    shape: tuple[int, int, int],
) -> dict[str, np.ndarray]:
    cells = {
        h: _load_route_cell(
            subject_dir,
            h,
            backend,
            route,
            seed_mask=backend_masks["seeds"][h],
            targets=TARGETS,
            ref_grid=ref_grid,
            expected_shape=shape,
        )
        for h in HEMISPHERES
    }
    seed_l = cells["left"].seed_mask
    seed_r = cells["right"].seed_mask
    wta_bilat = np.where(seed_l, cells["left"].wta_labels, np.where(seed_r, cells["right"].wta_labels, 0))
    hits_bilat = np.where(
        seed_l[None, ...],
        cells["left"].hits,
        np.where(seed_r[None, ...], cells["right"].hits, 0.0),
    )
    totals = hits_bilat.sum(axis=0)
    probs = np.zeros_like(hits_bilat, dtype=np.float64)
    np.divide(hits_bilat, totals[None, ...], out=probs, where=totals[None, ...] > 0)
    return {
        "seed_bilat": seed_l | seed_r,
        "wta": wta_bilat.astype(np.int32),
        "hits": hits_bilat,
        "totals": totals,
        "probs": probs,  # (3, X, Y, Z) -> 0:A, 1:B, 2:C
    }


def _slice2d(vol: np.ndarray, plane: str, index: int) -> np.ndarray:
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    clipped = int(np.clip(index, 0, vol.shape[axis] - 1))
    return np.rot90(np.take(vol, clipped, axis=axis))


def _draw_structural_backdrop(
    ax: plt.Axes,
    *,
    plane: str,
    index: int,
    ctx: Mapping[str, Any],
    bmasks: Mapping[str, Any],
    show_target_fills: bool = True,
) -> tuple[int, int]:
    """Render white background, light structural silhouette, exclusion, and target contours."""
    brain_sl = _slice2d(ctx["brain"], plane, index)
    t1_sl = _slice2d(ctx["t1"], plane, index)
    vent_sl = _slice2d(ctx["ventricle"], plane, index)
    excl_sl = _slice2d(bmasks["exclusion"], plane, index)

    h, w = brain_sl.shape
    canvas = np.ones((h, w, 3), dtype=np.float32)
    brain_rgb = np.asarray(mcolors.to_rgb(BRAIN_FILL_HEX), dtype=np.float32)
    wm_rgb = np.asarray(mcolors.to_rgb(WM_FILL_HEX), dtype=np.float32)
    csf_rgb = np.asarray(mcolors.to_rgb("#dde4ec"), dtype=np.float32)

    canvas[brain_sl] = brain_rgb
    wm_sl = brain_sl & (t1_sl > 760.0)
    canvas[wm_sl] = wm_rgb
    canvas[vent_sl & brain_sl] = csf_rgb

    if show_target_fills:
        for t_name in TARGETS:
            t_sl = _slice2d(bmasks["targets_bilat"][t_name], plane, index)
            if t_sl.any():
                t_rgb = np.asarray(mcolors.to_rgb(TARGET_CONTOUR_COLORS[t_name]), dtype=np.float32)
                canvas[t_sl] = 0.84 * canvas[t_sl] + 0.16 * t_rgb

    ax.set_facecolor("white")
    ax.imshow(canvas, interpolation="nearest", aspect="equal")

    # Crisp contours around brain, exclusion/pocket shell, and targets A/B/C
    if brain_sl.any() and not brain_sl.all():
        ax.contour(
            brain_sl.astype(float),
            levels=[0.5],
            colors=[BRAIN_CONTOUR_HEX],
            linewidths=0.85,
        )
    if excl_sl.any():
        ax.contour(
            excl_sl.astype(float),
            levels=[0.5],
            colors=[EXCLUSION_CONTOUR_HEX],
            linewidths=0.75,
            linestyles="--",
        )
    for t_name in TARGETS:
        t_sl = _slice2d(bmasks["targets_bilat"][t_name], plane, index)
        if t_sl.any():
            ax.contour(
                t_sl.astype(float),
                levels=[0.5],
                colors=[TARGET_CONTOUR_COLORS[t_name]],
                linewidths=1.05,
            )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#d0d5dd")
        spine.set_linewidth(0.6)
    return h, w


def _add_orientation_tags(ax: plt.Axes, plane: str) -> None:
    tags = {
        "sagittal": (("P", 0.03, 0.50), ("A", 0.97, 0.50), ("S", 0.50, 0.95)),
        "coronal": (("L", 0.03, 0.50), ("R", 0.97, 0.50), ("S", 0.50, 0.95)),
        "axial": (("L", 0.03, 0.50), ("R", 0.97, 0.50), ("A", 0.50, 0.95)),
    }[plane]
    for txt, x, y in tags:
        ha = "left" if x < 0.2 else ("right" if x > 0.8 else "center")
        va = "top" if y > 0.8 else "center"
        ax.text(
            x,
            y,
            txt,
            transform=ax.transAxes,
            fontsize=6.5,
            fontweight="bold",
            color="#475467",
            ha=ha,
            va=va,
            bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
        )


def _annotate_landmarks_on_first_row(
    ax: plt.Axes,
    *,
    plane: str,
    index: int,
    ctx: Mapping[str, Any],
    bmasks: Mapping[str, Any],
) -> None:
    """Add compact geometric callout labels (A, B, C, S1..S3, P) on the top row."""
    stroke = [patheffects.withStroke(linewidth=1.8, foreground="white")]

    def _label_mask_centroid(mask3d: np.ndarray, text: str, color: str, dx: float = 0.0, dy: float = 0.0) -> None:
        sl = _slice2d(mask3d, plane, index)
        if not sl.any():
            return
        ys, xs = np.nonzero(sl)
        ax.text(
            float(xs.mean()) + dx,
            float(ys.mean()) + dy,
            text,
            fontsize=6.5,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            path_effects=stroke,
        )

    if plane == "sagittal":
        _label_mask_centroid(bmasks["targets_bilat"]["target_a"], "A", TARGET_CONTOUR_COLORS["target_a"])
        _label_mask_centroid(
            bmasks["targets_bilat"]["target_b"],
            "B",
            TARGET_CONTOUR_COLORS["target_b"],
            dy=-3.5,
        )
        for z_name, label_txt in (("S1", "S1"), ("S2", "S2"), ("S3", "S3"), ("pocket", "P")):
            _label_mask_centroid(ctx["zones"]["left"][z_name], label_txt, "#101828", dx=-4.2)
    elif plane == "coronal":
        left_c = bmasks["targets_bilat"]["target_c"].copy()
        left_c[ctx["shape"][0] // 2 :] = False
        right_c = bmasks["targets_bilat"]["target_c"].copy()
        right_c[: ctx["shape"][0] // 2] = False
        _label_mask_centroid(left_c, "C", TARGET_CONTOUR_COLORS["target_c"])
        _label_mask_centroid(right_c, "C", TARGET_CONTOUR_COLORS["target_c"])
    elif plane == "axial":
        left_b = bmasks["targets_bilat"]["target_b"].copy()
        left_b[ctx["shape"][0] // 2 :] = False
        left_c = bmasks["targets_bilat"]["target_c"].copy()
        left_c[ctx["shape"][0] // 2 :] = False
        _label_mask_centroid(left_b, "B", TARGET_CONTOUR_COLORS["target_b"])
        _label_mask_centroid(left_c, "C", TARGET_CONTOUR_COLORS["target_c"])
        _label_mask_centroid(ctx["zones"]["left"]["S2"], "S2", "#101828", dy=3.4)


def _overlay_wta_slice(
    ax: plt.Axes,
    *,
    wta3d: np.ndarray,
    seed3d: np.ndarray,
    plane: str,
    index: int,
) -> None:
    wta_sl = _slice2d(wta3d, plane, index)
    seed_sl = _slice2d(seed3d, plane, index)
    rgba = np.zeros((*wta_sl.shape, 4), dtype=np.float32)
    for code, hex_col in WTA_COLORS.items():
        mask = seed_sl & (wta_sl == code)
        if mask.any():
            rgb = mcolors.to_rgb(hex_col)
            rgba[mask, :3] = rgb
            rgba[mask, 3] = 0.92 if code > 0 else 0.85
    ax.imshow(rgba, interpolation="nearest", aspect="equal")
    if seed_sl.any():
        ax.contour(seed_sl.astype(float), levels=[0.5], colors=[SEED_CONTOUR_HEX], linewidths=0.65)


def _overlay_prob_c_slice(
    ax: plt.Axes,
    *,
    prob_c_3d: np.ndarray,
    totals_3d: np.ndarray,
    seed3d: np.ndarray,
    plane: str,
    index: int,
    cmap: mcolors.Colormap,
) -> None:
    p_sl = _slice2d(prob_c_3d, plane, index)
    tot_sl = _slice2d(totals_3d, plane, index)
    seed_sl = _slice2d(seed3d, plane, index)

    rgba = np.zeros((*p_sl.shape, 4), dtype=np.float32)
    no_sig = seed_sl & (tot_sl <= 0)
    has_sig = seed_sl & (tot_sl > 0)
    if no_sig.any():
        rgba[no_sig, :3] = mcolors.to_rgb("#cbd5e1")
        rgba[no_sig, 3] = 0.80
    if has_sig.any():
        mapped = cmap(np.clip(p_sl[has_sig], 0.0, 1.0))
        rgba[has_sig] = mapped
        rgba[has_sig, 3] = 0.95
    ax.imshow(rgba, interpolation="nearest", aspect="equal")
    if seed_sl.any():
        ax.contour(seed_sl.astype(float), levels=[0.5], colors=[SEED_CONTOUR_HEX], linewidths=0.65)


def export_wta_route_panels(
    *,
    ctx: Mapping[str, Any],
    subject_dir: Path,
    output_dir: Path,
    backend: str,
    routes: Sequence[str],
    evidence_grade: str,
    sagittal_x: int = DEFAULT_SAGITTAL_X,
    coronal_y: int = DEFAULT_CORONAL_Y,
    axial_z: int = DEFAULT_AXIAL_Z,
) -> list[dict[str, Any]]:
    """Render white-background orthographic multi-route WTA + continuous Zone 2 ``p_C`` figure."""
    bmasks = _load_backend_masks(
        subject_dir,
        backend,
        ref_grid=ctx["ref_grid"],
        shape=ctx["shape"],
    )
    route_data = {
        r: _load_bilateral_route_data(
            subject_dir,
            r,
            backend,
            backend_masks=bmasks,
            ref_grid=ctx["ref_grid"],
            shape=ctx["shape"],
        )
        for r in routes
    }

    s2_bilat = (ctx["zones"]["left"]["S2"] | ctx["zones"]["right"]["S2"]) & bmasks["seed_bilat"]
    prob_cmap = plt.get_cmap("YlGnBu")

    n_routes = len(routes)
    n_rows = n_routes + 1  # Bottom row: 3-plane orthographic p_C + Zone 2 (S2) continuous share summary
    fig_h = 2.05 * n_rows + 1.35
    fig = plt.figure(figsize=(11.8, fig_h), dpi=TARGET_DPI, facecolor="white")
    gs = fig.add_gridspec(
        n_rows,
        4,
        left=0.11,
        right=0.98,
        top=0.92,
        bottom=0.10,
        wspace=0.19,
        hspace=0.22,
        width_ratios=[0.95, 1.18, 1.18, 1.18],
    )

    axis_angle = float(
        ctx["manifest"]
        .get("geometry", {})
        .get(
            "axis_angle_deg",
            ctx["manifest"].get("expected", {}).get("zone2", {}).get("axis_angle_deg", 64.8),
        )
    )
    col_titles = (
        f"WTA — Sagittal (x={sagittal_x}, L)\nS1/S2/S3/Pocket + Targets A, B",
        f"WTA — Coronal (y={coronal_y}, L/R)\nBilateral Zones + Lateral Target C",
        f"WTA — Axial (z={axial_z}, L/R S2)\n{axis_angle:g}° Crossing: +y (B) vs Lateral C",
        f"Sub-dominant p_C — Coronal (y={coronal_y})\nContinuous Target C Share [0, 1]",
    )

    s2_means_b: list[float] = []
    s2_means_c: list[float] = []

    for row_idx, route in enumerate(routes):
        rdata = route_data[route]
        p_b_s2 = float(rdata["probs"][1][s2_bilat].mean()) if s2_bilat.any() else 0.0
        p_c_s2 = float(rdata["probs"][2][s2_bilat].mean()) if s2_bilat.any() else 0.0
        s2_means_b.append(p_b_s2)
        s2_means_c.append(p_c_s2)

        planes = (
            ("sagittal", sagittal_x),
            ("coronal", coronal_y),
            ("axial", axial_z),
        )
        for col_idx, (plane, sl_idx) in enumerate(planes):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            _draw_structural_backdrop(ax, plane=plane, index=sl_idx, ctx=ctx, bmasks=bmasks)
            _overlay_wta_slice(
                ax,
                wta3d=rdata["wta"],
                seed3d=rdata["seed_bilat"],
                plane=plane,
                index=sl_idx,
            )
            _add_orientation_tags(ax, plane)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=8.0, fontweight="bold", color="#101828", pad=5)
                _annotate_landmarks_on_first_row(ax, plane=plane, index=sl_idx, ctx=ctx, bmasks=bmasks)
            if col_idx == 0:
                ax.set_ylabel(
                    ROUTE_LABELS.get(route, route),
                    fontsize=8.0,
                    fontweight="bold",
                    color="#101828",
                    rotation=0,
                    labelpad=42,
                    va="center",
                )

        # Column 4: continuous p_C slice for this route
        ax_pc = fig.add_subplot(gs[row_idx, 3])
        _draw_structural_backdrop(ax_pc, plane="coronal", index=coronal_y, ctx=ctx, bmasks=bmasks)
        _overlay_prob_c_slice(
            ax_pc,
            prob_c_3d=rdata["probs"][2],
            totals_3d=rdata["totals"],
            seed3d=rdata["seed_bilat"],
            plane="coronal",
            index=coronal_y,
            cmap=prob_cmap,
        )
        _add_orientation_tags(ax_pc, "coronal")
        ax_pc.text(
            0.50,
            0.05,
            f"S2 mean p_C = {p_c_s2:.2f}",
            transform=ax_pc.transAxes,
            fontsize=6.8,
            fontweight="bold",
            color="#101828",
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.90},
        )
        if row_idx == 0:
            ax_pc.set_title(col_titles[3], fontsize=8.0, fontweight="bold", color="#101828", pad=5)

    # Dedicated bottom row: full 3-plane orthographic continuous p_C (primary MRtrix first-entry route)
    ref_prob_route = "mrtrix_first_entry" if "mrtrix_first_entry" in route_data else routes[0]
    ref_rdata = route_data[ref_prob_route]
    bottom_row = n_routes
    for col_idx, (plane, sl_idx, subtitle) in enumerate(
        (
            ("sagittal", sagittal_x, f"p_C — Sagittal (x={sagittal_x}, L)"),
            ("coronal", coronal_y, f"p_C — Coronal (y={coronal_y}, L/R)"),
            ("axial", axial_z, f"p_C — Axial (z={axial_z}, L/R S2)"),
        )
    ):
        ax = fig.add_subplot(gs[bottom_row, col_idx])
        _draw_structural_backdrop(ax, plane=plane, index=sl_idx, ctx=ctx, bmasks=bmasks)
        _overlay_prob_c_slice(
            ax,
            prob_c_3d=ref_rdata["probs"][2],
            totals_3d=ref_rdata["totals"],
            seed3d=ref_rdata["seed_bilat"],
            plane=plane,
            index=sl_idx,
            cmap=prob_cmap,
        )
        _add_orientation_tags(ax, plane)
        ax.set_title(subtitle, fontsize=7.6, fontweight="bold", color="#1d2939", pad=3)
        if col_idx == 0:
            ax.set_ylabel(
                f"Continuous p_C\n({ROUTE_SHORT_LABELS.get(ref_prob_route, ref_prob_route)})",
                fontsize=7.8,
                fontweight="bold",
                color="#101828",
                rotation=0,
                labelpad=42,
                va="center",
            )

    # Bottom-right panel: Zone 2 (S2) mean continuous probability share (p_B vs p_C) across all routes
    ax_bar = fig.add_subplot(gs[bottom_row, 3])
    bar_pos = ax_bar.get_position()
    ax_bar.set_position([bar_pos.x0 + 0.038, bar_pos.y0, bar_pos.width - 0.038, bar_pos.height])
    ax_bar.set_facecolor("white")
    y_pos = np.arange(n_routes)
    bar_h = 0.36
    ax_bar.barh(
        y_pos - bar_h / 2,
        s2_means_b,
        height=bar_h,
        color=WTA_COLORS[2],
        edgecolor="#101828",
        linewidth=0.5,
        label="Target B (75% main)",
    )
    ax_bar.barh(
        y_pos + bar_h / 2,
        s2_means_c,
        height=bar_h,
        color=WTA_COLORS[3],
        edgecolor="#101828",
        linewidth=0.5,
        label="Target C (25% lateral)",
    )
    ax_bar.axvline(0.75, color=TARGET_CONTOUR_COLORS["target_b"], linestyle=":", linewidth=0.9)
    ax_bar.axvline(0.25, color=TARGET_CONTOUR_COLORS["target_c"], linestyle=":", linewidth=0.9)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([ROUTE_SHORT_LABELS.get(r, r) for r in routes], fontsize=6.8, color="#101828")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_xlabel("Mean Zone 2 (S2) probability", fontsize=7.0, color="#101828")
    ax_bar.set_title("Zone 2 Crossing Share (p_B vs p_C)", fontsize=7.6, fontweight="bold", color="#1d2939", pad=3)
    ax_bar.tick_params(axis="x", labelsize=6.5, colors="#344054")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#d0d5dd")

    fig.suptitle(
        f"Synthetic Phantom Parcellation Across Tracking & Attribution Routes (Registration: {BACKEND_SHORT_LABELS.get(backend, backend)})",
        fontsize=10.5,
        fontweight="bold",
        color="#101828",
        y=0.975,
    )

    # Bottom discrete WTA colorbar/legend + continuous p_C colorbar
    legend_handles = [
        mpatches.Patch(facecolor=WTA_COLORS[0], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="0: Unassigned (pocket / tie)"),
        mpatches.Patch(facecolor=WTA_COLORS[1], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="1: Target A (proximal +y)"),
        mpatches.Patch(facecolor=WTA_COLORS[2], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="2: Target B (distal +y)"),
        mpatches.Patch(facecolor=WTA_COLORS[3], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="3: Target C (lateral ±x)"),
        mpatches.Patch(facecolor="white", edgecolor=EXCLUSION_CONTOUR_HEX, linestyle="--", linewidth=0.8, label="Exclusion / pocket shell"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.015),
        ncol=3,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    cax = fig.add_axes([0.70, 0.028, 0.25, 0.016])
    sm = plt.cm.ScalarMappable(norm=mcolors.Normalize(vmin=0.0, vmax=1.0), cmap=prob_cmap)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Sub-dominant Target C probability p_C", fontsize=7.2, color="#101828")
    cbar.ax.tick_params(labelsize=6.5, colors="#344054")

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "fig_phantom_wta_panels.png"
    pdf_path = output_dir / "fig_phantom_wta_panels.pdf"
    fig.savefig(str(png_path), dpi=TARGET_DPI, facecolor="white")
    fig.savefig(
        str(pdf_path),
        format="pdf",
        facecolor="white",
        metadata={
            "Title": "NeuroSnake Phantom Multi-Route WTA and Continuous Sub-Dominant Panels",
            "Subject": f"NeuroSnakeEvidenceGrade={evidence_grade}",
        },
    )
    plt.close(fig)

    w_px, h_px = _restamp_matplotlib_png(
        png_path,
        evidence_grade=evidence_grade,
        title="NeuroSnake Phantom Multi-Route WTA and Continuous Sub-Dominant Panels",
    )
    return [
        {
            "filename": png_path.name,
            "format": "png",
            "backend": backend,
            "routes": list(routes),
            "width_px": w_px,
            "height_px": h_px,
            "dpi": TARGET_DPI,
            "size_bytes": png_path.stat().st_size,
            "sha256": _sha256_file(png_path),
        },
        {
            "filename": pdf_path.name,
            "format": "pdf",
            "backend": backend,
            "routes": list(routes),
            "size_bytes": pdf_path.stat().st_size,
            "sha256": _sha256_file(pdf_path),
        },
    ]


def _compute_backend_consensus(
    seeds_by_alg: Mapping[str, np.ndarray],
    wta_by_alg: Mapping[str, np.ndarray],
    backends: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(union_seed, unanimous, wta_stack)`` distinguishing unassigned seed-boundary diffs."""
    union_seed = np.logical_or.reduce([np.asarray(seeds_by_alg[b], dtype=bool) for b in backends])
    common_seed = np.logical_and.reduce([np.asarray(seeds_by_alg[b], dtype=bool) for b in backends])
    wta_stack = np.stack([np.asarray(wta_by_alg[b], dtype=np.int32) for b in backends], axis=0)
    unanimous = common_seed & np.all(wta_stack == wta_stack[0:1], axis=0)
    return union_seed, unanimous, wta_stack


def export_backend_comparison_panels(
    *,
    ctx: Mapping[str, Any],
    subject_dir: Path,
    output_dir: Path,
    backends: Sequence[str],
    route: str,
    evidence_grade: str,
    sagittal_x: int = DEFAULT_SAGITTAL_X,
    coronal_y: int = DEFAULT_CORONAL_Y,
    axial_z: int = DEFAULT_AXIAL_Z,
) -> list[dict[str, Any]]:
    """Render white-background multi-backend registration + downstream WTA comparison figure."""
    bmasks_by_alg = {
        b: _load_backend_masks(subject_dir, b, ref_grid=ctx["ref_grid"], shape=ctx["shape"])
        for b in backends
    }
    rdata_by_alg = {
        b: _load_bilateral_route_data(
            subject_dir,
            route,
            b,
            backend_masks=bmasks_by_alg[b],
            ref_grid=ctx["ref_grid"],
            shape=ctx["shape"],
        )
        for b in backends
    }

    n_b = len(backends)
    n_rows = n_b + 1  # Bottom row: consensus map (3 planes) + pairwise Seed/WTA Dice heatmap
    fig_h = 2.10 * n_rows + 1.25
    fig = plt.figure(figsize=(11.8, fig_h), dpi=TARGET_DPI, facecolor="white")
    gs = fig.add_gridspec(
        n_rows,
        4,
        left=0.11,
        right=0.98,
        top=0.91,
        bottom=0.09,
        wspace=0.17,
        hspace=0.23,
        width_ratios=[1.18, 0.95, 1.18, 1.18],
    )

    axis_angle = float(
        ctx["manifest"]
        .get("geometry", {})
        .get(
            "axis_angle_deg",
            ctx["manifest"].get("expected", {}).get("zone2", {}).get("axis_angle_deg", 64.8),
        )
    )
    col_titles = (
        f"Registered Masks — Coronal (y={coronal_y})\nSeed Fill + Target/Exclusion Contours",
        f"WTA — Sagittal (x={sagittal_x}, L)\nS1/S2/S3/Pocket + Targets A, B",
        f"WTA — Coronal (y={coronal_y}, L/R)\nBilateral Seed Parcellation",
        f"WTA — Axial (z={axial_z}, L/R S2)\n{axis_angle:g}° Crossing Plane",
    )

    for row_idx, b in enumerate(backends):
        bmasks = bmasks_by_alg[b]
        rdata = rdata_by_alg[b]
        seed_vox = int(bmasks["seed_bilat"].sum())
        s2_bilat = (ctx["zones"]["left"]["S2"] | ctx["zones"]["right"]["S2"]) & bmasks["seed_bilat"]
        p_c_s2 = float(rdata["probs"][2][s2_bilat].mean()) if s2_bilat.any() else 0.0

        # Col 0: Registered seed + target masks + exclusion
        ax_reg = fig.add_subplot(gs[row_idx, 0])
        _draw_structural_backdrop(
            ax_reg,
            plane="coronal",
            index=coronal_y,
            ctx=ctx,
            bmasks=bmasks,
            show_target_fills=True,
        )
        seed_sl = _slice2d(bmasks["seed_bilat"], "coronal", coronal_y)
        seed_rgba = np.zeros((*seed_sl.shape, 4), dtype=np.float32)
        seed_rgba[seed_sl, :3] = mcolors.to_rgb("#6366f1")
        seed_rgba[seed_sl, 3] = 0.65
        ax_reg.imshow(seed_rgba, interpolation="nearest", aspect="equal")
        if seed_sl.any():
            ax_reg.contour(seed_sl.astype(float), levels=[0.5], colors=["#312e81"], linewidths=0.8)
        _add_orientation_tags(ax_reg, "coronal")
        ax_reg.text(
            0.50,
            0.05,
            f"Seed = {seed_vox} vox",
            transform=ax_reg.transAxes,
            fontsize=6.8,
            fontweight="bold",
            color="#101828",
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.90},
        )
        ax_reg.set_ylabel(
            BACKEND_LABELS.get(b, b),
            fontsize=8.0,
            fontweight="bold",
            color="#101828",
            rotation=0,
            labelpad=42,
            va="center",
        )
        if row_idx == 0:
            ax_reg.set_title(col_titles[0], fontsize=8.0, fontweight="bold", color="#101828", pad=5)

        for col_idx, (plane, sl_idx) in enumerate(
            (("sagittal", sagittal_x), ("coronal", coronal_y), ("axial", axial_z)),
            start=1,
        ):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            _draw_structural_backdrop(ax, plane=plane, index=sl_idx, ctx=ctx, bmasks=bmasks)
            _overlay_wta_slice(
                ax,
                wta3d=rdata["wta"],
                seed3d=rdata["seed_bilat"],
                plane=plane,
                index=sl_idx,
            )
            _add_orientation_tags(ax, plane)
            if col_idx == 3:
                ax.text(
                    0.50,
                    0.05,
                    f"S2 p_C = {p_c_s2:.2f}",
                    transform=ax.transAxes,
                    fontsize=6.8,
                    fontweight="bold",
                    color="#101828",
                    ha="center",
                    va="bottom",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.90},
                )
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=8.0, fontweight="bold", color="#101828", pad=5)

    # Bottom row: cross-backend consensus map (unanimous WTA label vs boundary/label disagreement) + Dice matrix
    union_seed, unanimous, wta_stack = _compute_backend_consensus(
        {b: bmasks_by_alg[b]["seed_bilat"] for b in backends},
        {b: rdata_by_alg[b]["wta"] for b in backends},
        backends,
    )

    ref_bmasks = bmasks_by_alg[backends[0]]
    bottom_row = n_b
    for col_idx, (plane, sl_idx, subtitle) in enumerate(
        (
            ("coronal", coronal_y, f"Consensus — Coronal (y={coronal_y})"),
            ("sagittal", sagittal_x, f"Consensus — Sagittal (x={sagittal_x})"),
            ("axial", axial_z, f"Consensus — Axial (z={axial_z})"),
        )
    ):
        ax = fig.add_subplot(gs[bottom_row, col_idx])
        _draw_structural_backdrop(ax, plane=plane, index=sl_idx, ctx=ctx, bmasks=ref_bmasks)
        u_sl = _slice2d(union_seed, plane, index=sl_idx)
        unan_sl = _slice2d(unanimous, plane, index=sl_idx)
        w0_sl = _slice2d(wta_stack[0], plane, index=sl_idx)

        rgba = np.zeros((*u_sl.shape, 4), dtype=np.float32)
        for code, hex_col in WTA_COLORS.items():
            m = u_sl & unan_sl & (w0_sl == code)
            if m.any():
                rgba[m, :3] = mcolors.to_rgb(hex_col)
                rgba[m, 3] = 0.88
        diff_m = u_sl & ~unan_sl
        if diff_m.any():
            rgba[diff_m, :3] = mcolors.to_rgb("#dc2626")
            rgba[diff_m, 3] = 0.95
        ax.imshow(rgba, interpolation="nearest", aspect="equal")
        if u_sl.any():
            ax.contour(u_sl.astype(float), levels=[0.5], colors=[SEED_CONTOUR_HEX], linewidths=0.65)
        _add_orientation_tags(ax, plane)
        ax.set_title(subtitle, fontsize=7.6, fontweight="bold", color="#1d2939", pad=3)
        if col_idx == 0:
            ax.set_ylabel(
                "Cross-Backend\nConsensus",
                fontsize=7.8,
                fontweight="bold",
                color="#101828",
                rotation=0,
                labelpad=42,
                va="center",
            )

    # Bottom-right: Pairwise Dice matrix (upper triangle = registered seed Dice; lower triangle = macro WTA Dice)
    dice_mat = np.ones((n_b, n_b), dtype=np.float64)
    for i in range(n_b):
        for j in range(i + 1, n_b):
            bi, bj = backends[i], backends[j]
            s_dice = binary_dice(bmasks_by_alg[bi]["seed_bilat"], bmasks_by_alg[bj]["seed_bilat"]) or 0.0
            common = bmasks_by_alg[bi]["seed_bilat"] & bmasks_by_alg[bj]["seed_bilat"]
            t_dices = [
                d
                for idx in (1, 2, 3)
                if (
                    d := binary_dice(
                        (rdata_by_alg[bi]["wta"] == idx) & common,
                        (rdata_by_alg[bj]["wta"] == idx) & common,
                    )
                )
                is not None
            ]
            w_dice = float(np.mean(t_dices)) if t_dices else 1.0
            dice_mat[i, j] = s_dice
            dice_mat[j, i] = w_dice

    ax_dm = fig.add_subplot(gs[bottom_row, 3])
    ax_dm.set_facecolor("white")
    ax_dm.imshow(dice_mat, vmin=0.75, vmax=1.0, cmap="Blues", aspect="equal")
    short_names = [BACKEND_SHORT_LABELS.get(b, b) for b in backends]
    ax_dm.set_xticks(range(n_b))
    ax_dm.set_yticks(range(n_b))
    ax_dm.set_xticklabels(short_names, fontsize=6.8, color="#101828")
    ax_dm.set_yticklabels(short_names, fontsize=6.8, color="#101828")
    for i in range(n_b):
        for j in range(n_b):
            val = dice_mat[i, j]
            txt = "1.00" if i == j else f"{val:.3f}"
            fg = "white" if val > 0.90 else "#101828"
            ax_dm.text(j, i, txt, ha="center", va="center", fontsize=6.8, fontweight="bold", color=fg)
    ax_dm.set_title("Dice (Upper: Seed | Lower: WTA)", fontsize=7.4, fontweight="bold", color="#1d2939", pad=3)

    fig.suptitle(
        f"Registration Backend Comparison Across {', '.join(short_names)} (Route: {ROUTE_SHORT_LABELS.get(route, route)})",
        fontsize=10.5,
        fontweight="bold",
        color="#101828",
        y=0.972,
    )

    legend_handles = [
        mpatches.Patch(facecolor="#6366f1", edgecolor="#312e81", linewidth=0.6, label="Registered seed mask"),
        mpatches.Patch(facecolor=WTA_COLORS[1], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="1: Target A"),
        mpatches.Patch(facecolor=WTA_COLORS[2], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="2: Target B"),
        mpatches.Patch(facecolor=WTA_COLORS[3], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="3: Target C"),
        mpatches.Patch(facecolor=WTA_COLORS[0], edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="0: Unassigned"),
        mpatches.Patch(facecolor="#dc2626", edgecolor=SEED_CONTOUR_HEX, linewidth=0.6, label="Cross-backend boundary diff."),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.015),
        ncol=6,
        fontsize=7.0,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    png_path = output_dir / "fig_phantom_backends_panels.png"
    pdf_path = output_dir / "fig_phantom_backends_panels.pdf"
    fig.savefig(str(png_path), dpi=TARGET_DPI, facecolor="white")
    fig.savefig(
        str(pdf_path),
        format="pdf",
        facecolor="white",
        metadata={
            "Title": "NeuroSnake Phantom Multi-Backend Registration and WTA Comparison",
            "Subject": f"NeuroSnakeEvidenceGrade={evidence_grade}",
        },
    )
    plt.close(fig)

    w_px, h_px = _restamp_matplotlib_png(
        png_path,
        evidence_grade=evidence_grade,
        title="NeuroSnake Phantom Multi-Backend Registration and WTA Comparison",
    )
    return [
        {
            "filename": png_path.name,
            "format": "png",
            "backends": list(backends),
            "route": route,
            "width_px": w_px,
            "height_px": h_px,
            "dpi": TARGET_DPI,
            "size_bytes": png_path.stat().st_size,
            "sha256": _sha256_file(png_path),
        },
        {
            "filename": pdf_path.name,
            "format": "pdf",
            "backends": list(backends),
            "route": route,
            "size_bytes": pdf_path.stat().st_size,
            "sha256": _sha256_file(pdf_path),
        },
    ]


# ---------------------------------------------------------------------------
# Public Entry Point & CLI
# ---------------------------------------------------------------------------


def export_paper_figures(
    *,
    run_dir: str | Path | None = None,
    demo_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    subject: str = SUBJECT_DEFAULT,
    output_dir: str | Path | None = None,
    chrome_bin: str | Path | None = None,
    qc_stage_id: str = "wta_segmentation",
    backend: str = "ants",
    skip_html_crops: bool = False,
    allow_synthetic_fixture: bool = False,
) -> dict[str, Any]:
    """Export all publication figures and ``figures_manifest.json``."""
    resolved_run = Path(run_dir).resolve() if run_dir is not None else None
    resolved_demo = (
        Path(demo_dir).resolve()
        if demo_dir is not None
        else (DEMO_DIR / "phantom").resolve()
    )
    if output_root is not None:
        resolved_out_root = Path(output_root).resolve()
    elif resolved_run is not None:
        resolved_out_root = (resolved_run / "output").resolve()
    else:
        raise FigureExportError("Provide --output-root or --run-dir")

    if output_dir is not None:
        resolved_fig_dir = Path(output_dir).resolve()
    elif resolved_run is not None:
        resolved_fig_dir = (resolved_run / "figures").resolve()
    else:
        raise FigureExportError("Provide --output-dir or --run-dir")

    evidence_grade, verification_info = _evaluate_run_evidence(
        resolved_run,
        allow_synthetic_fixture=allow_synthetic_fixture,
    )

    subject_dir = resolved_out_root / subject
    if not subject_dir.is_dir():
        raise FigureExportError(f"Subject output directory does not exist: {subject_dir}")

    active_backends = _discover_active_backends(subject_dir)
    if backend not in active_backends:
        backend = active_backends[0]
    active_routes = _discover_active_routes(subject_dir, active_backends)

    ctx = _load_phantom_context(resolved_demo, subject_dir)
    resolved_fig_dir.mkdir(parents=True, exist_ok=True)

    figure_records: list[dict[str, Any]] = []
    if not skip_html_crops:
        figure_records.extend(
            export_qc_report_crops(
                subject_dir=subject_dir,
                output_dir=resolved_fig_dir,
                qc_stage_id=qc_stage_id,
                chrome_bin=chrome_bin,
                evidence_grade=evidence_grade,
            )
        )

    figure_records.extend(
        export_wta_route_panels(
            ctx=ctx,
            subject_dir=subject_dir,
            output_dir=resolved_fig_dir,
            backend=backend,
            routes=active_routes,
            evidence_grade=evidence_grade,
        )
    )

    if len(active_backends) >= 2:
        backend_comp_route = (
            "mrtrix_p3"
            if "mrtrix_p3" in active_routes
            else ("mrtrix_first_entry" if "mrtrix_first_entry" in active_routes else active_routes[0])
        )
        figure_records.extend(
            export_backend_comparison_panels(
                ctx=ctx,
                subject_dir=subject_dir,
                output_dir=resolved_fig_dir,
                backends=active_backends,
                route=backend_comp_route,
                evidence_grade=evidence_grade,
            )
        )

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "evidence_grade": evidence_grade,
        "synthetic_fixture": bool(allow_synthetic_fixture),
        "verification": verification_info,
        "subject": subject,
        "primary_backend": backend,
        "active_backends": active_backends,
        "active_routes": active_routes,
        "qc_stage_id": None if skip_html_crops else qc_stage_id,
        "orthographic_slices": {
            "sagittal_x": DEFAULT_SAGITTAL_X,
            "coronal_y": DEFAULT_CORONAL_Y,
            "axial_z": DEFAULT_AXIAL_Z,
        },
        "figures": figure_records,
    }
    _atomic_write_json(resolved_fig_dir / "figures_manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Completed demo run directory holding verification.json and output/.",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=DEMO_DIR / "phantom",
        help="Phantom input directory containing phantom_manifest.json (default: demo/phantom).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Pipeline output_path directory (default: <run-dir>/output).",
    )
    parser.add_argument(
        "--subject",
        default=SUBJECT_DEFAULT,
        help="Subject identifier under output_root (default: demo).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for exported figures and figures_manifest.json (default: <run-dir>/figures).",
    )
    parser.add_argument(
        "--chrome-bin",
        type=Path,
        default=None,
        help="Optional path to headless Chromium/Chrome binary for HTML QC report crops.",
    )
    parser.add_argument(
        "--qc-stage-id",
        default="wta_segmentation",
        help="Subject QC report stage section id to expand for fig_qc_stage.png (default: wta_segmentation).",
    )
    parser.add_argument(
        "--backend",
        default="ants",
        help="Primary registration backend for fig_phantom_wta_panels (default: ants).",
    )
    parser.add_argument(
        "--skip-html-crops",
        action="store_true",
        help="Export only NIfTI orthographic slice panels without rendering HTML QC crops.",
    )
    parser.add_argument(
        "--allow-synthetic-fixture",
        action="store_true",
        help="Allow exporting from an unverified or synthetic test fixture, stamping outputs as non-evidence.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        manifest = export_paper_figures(
            run_dir=args.run_dir,
            demo_dir=args.demo_dir,
            output_root=args.output_root,
            subject=args.subject,
            output_dir=args.output_dir,
            chrome_bin=args.chrome_bin,
            qc_stage_id=args.qc_stage_id,
            backend=args.backend,
            skip_html_crops=args.skip_html_crops,
            allow_synthetic_fixture=args.allow_synthetic_fixture,
        )
    except (FigureExportError, AgreementError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    fig_names = ", ".join(item["filename"] for item in manifest["figures"])
    print(f"[figures] evidence_grade={manifest['evidence_grade']}")
    print(f"[figures] exported {len(manifest['figures'])} files: {fig_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
