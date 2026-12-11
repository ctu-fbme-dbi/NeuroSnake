"""The shipped configs use the core image set; per-tool images stay a documented alternative."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_LIB = ROOT / "workflow" / "lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.config import resolve_run_spec  # noqa: E402

CORE_KEYS = ("fsl", "mrtrix", "ants", "mrtrix_ants", "bash_python")
FREESURFER_KEYS = ("freesurfer", "synthstrip", "synthmorph", "freesurfer_fsl_ants")
CONFIGS = (
    ROOT / "workflow" / "configs" / "config.yaml",
    ROOT / "workflow" / "configs" / "environments" / "wsl.yaml",
    ROOT / "examples" / "hcp_thalamus.yaml",
)


def _singularity(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["singularity"]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_default_configs_use_the_core_set(path):
    block = _singularity(path)

    assert {block[key] for key in CORE_KEYS} == {"profiles/containers/neurosnake-core.sif"}
    assert {block[key] for key in FREESURFER_KEYS} == {
        "profiles/containers/freesurfer_fsl_ants.sif"
    }


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_per_tool_alternative_is_documented(path):
    text = path.read_text(encoding="utf-8")

    for line in (
        "#   fsl: profiles/containers/fsl.sif",
        "#   mrtrix: profiles/containers/mrtrix_with_fsl.sif",
        "#   ants: profiles/containers/ants.sif",
        "#   mrtrix_ants: profiles/containers/mrtrix_with_ants.sif",
        "#   bash_python: profiles/containers/bash_python.sif",
    ):
        assert line in text


def test_mixed_set_config_is_accepted(tmp_path):
    overlay = tmp_path / "per_tool_fsl.yaml"
    overlay.write_text("singularity:\n  fsl: profiles/containers/fsl.sif\n", encoding="utf-8")

    singularity = resolve_run_spec([CONFIGS[0], overlay]).config.singularity

    assert singularity.fsl == "profiles/containers/fsl.sif"
    for key in CORE_KEYS[1:]:
        assert getattr(singularity, key) == "profiles/containers/neurosnake-core.sif"


def test_hpc_quick_start_renders_the_demo_with_image_placeholders():
    text = (ROOT / "docs" / "hpc.md").read_text(encoding="utf-8")
    block = text.split("python demo/render_config.py", 1)[1].split("```", 1)[0]

    assert "CONTAINER_DIR=" not in block
    assert "demo/container_set.py" in text
    assert "--placeholders" in text


def test_freesurfer_definition_help_names_the_default_ants_version():
    text = (ROOT / "profiles" / "definitions" / "freesurfer_fsl_ants.def").read_text(encoding="utf-8")

    assert "ANTs 2.6.5 (default)" in text
    assert "2.6.2" not in text


@pytest.mark.parametrize("name", ["masks.md", "troubleshooting.md"])
def test_doc_examples_use_the_default_core_image(name):
    text = (ROOT / "docs" / name).read_text(encoding="utf-8")

    assert "containers/fsl.sif" not in text
    assert "neurosnake-core.sif" in text
