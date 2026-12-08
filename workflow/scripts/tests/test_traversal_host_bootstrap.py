"""Host-side traversal scripts must run without neurosnake being installed.

The Snakemake traversal rules run these scripts on the host with whatever
interpreter the cluster env provides. That env has numpy/nibabel but not an
installed neurosnake package, so each script must locate ``workflow/lib`` itself.
A developer venv with ``pip install -e .`` hides this class of bug, so the test
runs the interpreter with ``-S`` (no site, no .pth editable finders) and only
the third-party site-packages directories on ``PYTHONPATH``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HOST_SCRIPTS = (
    "workflow/scripts/run_traversal_cell.py",
    "workflow/scripts/run_traversal_mrtrix_postanalysis.py",
    "workflow/analyzes/run_traversal_postanalysis.py",
)


def _third_party_path() -> str:
    import nibabel
    import numpy

    dirs = {str(Path(module.__file__).resolve().parents[1]) for module in (numpy, nibabel)}
    return os.pathsep.join(sorted(dirs))


def _env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = _third_party_path()
    return env


def test_neurosnake_is_not_importable_in_the_bare_host_environment(tmp_path):
    probe = subprocess.run(
        [sys.executable, "-S", "-c", "import importlib.util as u; print(u.find_spec('neurosnake'))"],
        cwd=tmp_path,
        env=_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    if probe.stdout.strip() != "None":
        pytest.skip("neurosnake is installed non-editably next to numpy; cannot simulate a bare host")


@pytest.mark.parametrize("script", HOST_SCRIPTS)
def test_host_script_bootstraps_workflow_lib(script, tmp_path):
    result = subprocess.run(
        [sys.executable, "-S", str(ROOT / script), "--help"],
        cwd=tmp_path,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
