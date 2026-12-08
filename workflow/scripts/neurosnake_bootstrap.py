"""Shared import bootstrap for direct and Snakemake ``script:`` execution."""

from __future__ import annotations

import sys
from pathlib import Path


def add_workflow_lib(script_file, snakemake_object=None) -> Path:
    """Add the repository's ``workflow/lib`` to ``sys.path`` and return it.

    Snakemake executes a generated copy of a Python ``script:`` under
    ``.snakemake/scripts``.  ``snakemake.scriptdir`` retains the original
    ``workflow/scripts`` directory and is therefore authoritative in that
    context.  Direct CLI and test imports resolve relative to ``script_file``.
    """
    scriptdir = getattr(snakemake_object, "scriptdir", None)
    scripts_root = (
        Path(str(scriptdir)).resolve()
        if scriptdir
        else Path(script_file).resolve().parent
    )
    workflow_lib = scripts_root.parent / "lib"
    package_root = workflow_lib / "neurosnake"
    if not package_root.is_dir():
        raise RuntimeError(
            "NEUROSNAKE_WORKFLOW_LIB_NOT_FOUND: expected shared package at "
            f"{package_root}."
        )
    path = str(workflow_lib)
    if path not in sys.path:
        sys.path.insert(0, path)
    return workflow_lib
