"""The WTA QC stage waits for the target-level label maps it renders.

`qc_stage` for `wta_segmentation` draws one panel per target-parcellation
output. If those outputs are not inputs of the stage job, Snakemake may run the
stage while a parcellation job is still writing, and the report silently lacks
that panel (seen on a human run: one MRtrix panel missing). The parcellations
are built anyway when they are in the execution scope, so declaring them never
widens a partial boundary.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "workflow/lib"))

DEMO_CONFIG = REPO / "demo" / "config_demo.yaml"
MAKE_PHANTOM = REPO / "demo" / "make_phantom.py"


@pytest.fixture(scope="module")
def phantom_root(tmp_path_factory):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake not on PATH")
    root = tmp_path_factory.mktemp("qc-target-order")
    subprocess.run(
        [sys.executable, str(MAKE_PHANTOM), "--output", str(root / "phantom")],
        check=True,
        capture_output=True,
    )
    return root


def _effective(root: Path, boundary: str | None) -> Path:
    from neurosnake.config import resolve_run_spec

    phantom = root / "phantom"
    text = (
        DEMO_CONFIG.read_text(encoding="utf-8")
        .replace("DEMO_DIR", str(phantom))
        .replace("DEMO_OUTPUT", f"{phantom}_out")
        .replace("CONTAINER_DIR", str(root / "containers"))
        .replace("CONTAINER_RUNTIME", "singularity")
        .replace("NEUROSNAKE_ROOT", str(REPO))
    )
    data = yaml.safe_load(text)
    data["WTA_tractography"].pop("mrtrix_traversal", None)
    assert data["connectivity_parcellation"]["level"] == "target"
    if boundary:
        data["execution_scope"] = {"boundary": boundary}
    layer = root / f"layer-{boundary or 'default'}.yaml"
    layer.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    resolved = resolve_run_spec([layer])
    effective = root / f"effective-{boundary or 'default'}.yaml"
    effective.write_text(yaml.safe_dump(resolved.runtime_dict(), sort_keys=False), encoding="utf-8")
    return effective


def _dag(root: Path, boundary: str | None) -> str:
    completed = subprocess.run(
        [
            "snakemake",
            "--dag",
            "--snakefile",
            str(REPO / "workflow/NeuroSnake.smk"),
            "--configfile",
            str(_effective(root, boundary)),
            "--directory",
            str(REPO),
            "--cores",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-4000:]
    return completed.stdout


def _nodes(dot: str) -> dict[str, str]:
    nodes = {}
    for match in re.finditer(r'^\s*(\d+)\[label = "([^"]*)"', dot, flags=re.M):
        nodes[match.group(1)] = match.group(2)
    return nodes


def _edges(dot: str) -> set[tuple[str, str]]:
    return {(a, b) for a, b in re.findall(r"^\s*(\d+) -> (\d+)", dot, flags=re.M)}


def _wta_stage_parents(dot: str) -> tuple[set[str], set[str]]:
    nodes = _nodes(dot)
    stage = {n for n, label in nodes.items() if label.startswith("qc_stage") and "wta_segmentation" in label}
    assert stage, "the DAG has a wta_segmentation qc_stage job"
    parcellations = {n for n, label in nodes.items() if label.startswith("build_connectivity_target_parcellation")}
    parents = {a for a, b in _edges(dot) if b in stage}
    return parcellations, parents


def test_wta_qc_stage_depends_on_every_target_parcellation(phantom_root):
    dot = _dag(phantom_root, None)
    parcellations, parents = _wta_stage_parents(dot)

    assert parcellations, "demo config builds target-level parcellations"
    assert parcellations <= parents


def test_partial_boundary_does_not_pull_target_parcellations(phantom_root):
    dot = _dag(phantom_root, "parcellation_outputs")
    parcellations, _ = _wta_stage_parents(dot)

    assert not parcellations


def test_rebuild_readiness_ignores_target_parcellations(tmp_path):
    from neurosnake.stage_qc import stage_inputs_ready

    present = tmp_path / "fsl_tract/x_results/compartment_voxels_manifest.tsv"
    present.parent.mkdir(parents=True)
    present.write_text("x")
    absent = tmp_path / "target_parcellation/mrtrix/left_ants_competitive_weight-unit"
    plan = {"stage_inputs": {"wta_segmentation": [str(present), str(absent)]}}

    assert stage_inputs_ready(plan, "wta_segmentation")
