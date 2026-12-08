"""The worked example stage `dwi_shell_summary`: script output and its DAG wiring."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "workflow/scripts"
sys.path.insert(0, str(REPO / "workflow/lib"))
sys.path.insert(0, str(SCRIPTS))

import dwi_shell_summary as summary  # noqa: E402
from neurosnake.inputs import _nonzero_shells  # noqa: E402

BVALS = [0, 0, 5, 1010, 990, 1000, 2003, 1996, 2000]
DEMO_CONFIG = REPO / "demo" / "config_demo.yaml"
MAKE_PHANTOM = REPO / "demo" / "make_phantom.py"
EXAMPLE_OVERLAY = REPO / "docs" / "examples" / "dwi_shell_summary.yaml"


def _write_bval(path: Path, values) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join(str(int(v)) for v in values) + "\n", encoding="utf-8")
    return path


def test_shell_table_groups_b0_and_rounds_to_nearest_100():
    assert summary.shell_table(BVALS) == [(0, 3), (1000, 3), (2000, 3)]


def test_shell_rule_matches_the_pipeline_multishell_rule():
    assert [b for b, _ in summary.shell_table(BVALS) if b] == _nonzero_shells(BVALS)


def test_script_writes_tsv_and_json(tmp_path):
    bval = _write_bval(tmp_path / "eddy/dwi_unbiased.bval", BVALS)
    tsv = tmp_path / "dwi_summary/shells.tsv"
    js = tmp_path / "dwi_summary/shells.json"

    rows = summary.write_shell_summary(bval, tsv, js)

    assert rows == [(0, 3), (1000, 3), (2000, 3)]
    assert tsv.read_text(encoding="utf-8") == "b_value\tvolumes\n0\t3\n1000\t3\n2000\t3\n"
    record = json.loads(js.read_text(encoding="utf-8"))
    assert record["volume_count"] == len(BVALS)
    assert record["shells"] == [
        {"b_value": 0, "volumes": 3},
        {"b_value": 1000, "volumes": 3},
        {"b_value": 2000, "volumes": 3},
    ]
    assert str(tmp_path) not in js.read_text(encoding="utf-8")


def test_script_rejects_an_empty_gradient_table(tmp_path):
    bval = tmp_path / "empty.bval"
    bval.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError):
        summary.write_shell_summary(bval, tmp_path / "s.tsv", tmp_path / "s.json")


def test_example_overlay_names_the_stage_and_keeps_the_demo_stages():
    overlay = yaml.safe_load(EXAMPLE_OVERLAY.read_text(encoding="utf-8"))
    demo = yaml.safe_load(DEMO_CONFIG.read_text(encoding="utf-8"))
    assert overlay["enabled_stages"][-1] == "dwi_shell_summary"
    assert overlay["enabled_stages"][:-1] == demo["enabled_stages"]


# --- DAG wiring (demo phantom, resolved layers, `snakemake -n`) ----------------


@pytest.fixture(scope="module")
def phantom_root(tmp_path_factory):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake not on PATH")
    root = tmp_path_factory.mktemp("dwi-shell-summary")
    subprocess.run(
        [sys.executable, str(MAKE_PHANTOM), "--output", str(root / "phantom")],
        check=True,
        capture_output=True,
    )
    return root


def _demo_layer(root: Path) -> Path:
    """The demo config with placeholders filled and the traversal block removed.

    The traversal block needs a clean git checkout at parse time; these plans
    only need the stage wiring.
    """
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
    path = root / "demo-layer.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _job_counts(root: Path, name: str, overlays: list[Path]) -> dict[str, int]:
    """Resolve the layers the way `neurosnake plan` does, then dry-run the DAG.

    `neurosnake plan` itself always requests apptainer deployment, which this
    host does not have; the DAG is the same without it.
    """
    from neurosnake.config import resolve_run_spec
    from neurosnake.planning import parse_job_counts

    resolved = resolve_run_spec([_demo_layer(root), *overlays])
    effective = root / f"{name}.yaml"
    effective.write_text(yaml.safe_dump(resolved.runtime_dict(), sort_keys=False), encoding="utf-8")
    completed = subprocess.run(
        [
            "snakemake",
            "-n",
            "--snakefile",
            str(REPO / "workflow/NeuroSnake.smk"),
            "--configfile",
            str(effective),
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
    return parse_job_counts(completed.stdout + completed.stderr)


def test_stage_off_adds_no_shell_summary_job(phantom_root):
    off = _job_counts(phantom_root, "off", [])

    assert "dwi_shell_summary" not in off


def test_overlay_adds_one_shell_summary_job_and_one_qc_stage(phantom_root):
    off = _job_counts(phantom_root, "off", [])
    on = _job_counts(phantom_root, "on", [EXAMPLE_OVERLAY])

    assert on["dwi_shell_summary"] == 1
    assert on["qc_stage"] == off["qc_stage"] + 1
