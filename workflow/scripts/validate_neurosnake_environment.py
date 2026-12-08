#!/usr/bin/env python3
"""Fail fast when the active NeuroSnake conda environment is incomplete.

This file intentionally uses only the Python standard library.  It must remain
able to explain how to repair an environment even when PyYAML, nibabel, or
another runtime dependency cannot be imported.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PythonRequirement:
    distribution: str
    module: str
    reason: str


PIPELINE_REQUIREMENTS = (
    PythonRequirement("snakemake", "snakemake", "workflow execution"),
    PythonRequirement("PyYAML", "yaml", "configuration parsing and composition"),
    PythonRequirement("numpy", "numpy", "numerical operations in Python rules"),
    PythonRequirement(
        "nibabel",
        "nibabel",
        "NIfTI I/O in target parcellation and validation rules",
    ),
    PythonRequirement("scipy", "scipy", "geometry and convergence metrics"),
)

ANALYSIS_REQUIREMENTS = (
    PythonRequirement("pandas", "pandas", "cohort result tables"),
    PythonRequirement("scikit-learn", "sklearn", "parcellation metrics"),
    PythonRequirement("matplotlib", "matplotlib", "headless figures"),
    PythonRequirement("seaborn", "seaborn", "statistical figures"),
    PythonRequirement("nilearn", "nilearn", "neuroimaging QC montages"),
    PythonRequirement("streamlit", "streamlit", "interactive analysis dashboard"),
)


def requirements_for_scope(scope: str) -> tuple[PythonRequirement, ...]:
    """Return the Python contract for a launcher scope."""
    if scope == "pipeline":
        return PIPELINE_REQUIREMENTS
    if scope in {"analysis", "all"}:
        return PIPELINE_REQUIREMENTS + ANALYSIS_REQUIREMENTS
    raise ValueError(f"unknown validation scope: {scope}")


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _inside(path: str | Path, directory: str | Path) -> bool:
    try:
        _resolved(path).relative_to(_resolved(directory))
    except ValueError:
        return False
    return True


def _repair_command(environment_file: Path, prefix: Path | None) -> str:
    target = (
        f"--prefix {shlex.quote(str(prefix))}"
        if prefix is not None
        else "--name neurosnake"
    )
    return (
        f"conda env update {target} --file "
        f"{shlex.quote(str(environment_file))}"
    )


def validate(args: argparse.Namespace) -> int:
    environment_file = _resolved(args.environment_file)
    active_prefix = _resolved(sys.prefix)
    expected_prefix = _resolved(args.expected_prefix) if args.expected_prefix else None
    conda_prefix_raw = os.environ.get("CONDA_PREFIX")
    conda_prefix = _resolved(conda_prefix_raw) if conda_prefix_raw else None
    errors: list[str] = []
    versions: list[tuple[str, str]] = []

    if not environment_file.is_file():
        errors.append(f"environment specification not found: {environment_file}")

    if args.require_conda and conda_prefix is None:
        errors.append(
            "no conda environment is active (CONDA_PREFIX is unset); "
            "run `conda activate neurosnake`"
        )

    if conda_prefix is not None and conda_prefix != active_prefix:
        errors.append(
            f"active Python prefix {active_prefix} does not match CONDA_PREFIX "
            f"{conda_prefix}"
        )

    if expected_prefix is not None and active_prefix != expected_prefix:
        errors.append(
            f"active Python prefix {active_prefix} does not match the required "
            f"NeuroSnake prefix {expected_prefix}"
        )

    for requirement in requirements_for_scope(args.scope):
        try:
            importlib.import_module(requirement.module)
            version = importlib.metadata.version(requirement.distribution)
        except Exception as exc:  # ImportError plus broken binary/link dependencies.
            errors.append(
                f"{requirement.distribution} ({requirement.module}) cannot be imported: "
                f"{exc.__class__.__name__}: {exc} [{requirement.reason}]"
            )
        else:
            versions.append((requirement.distribution, version))

    snakemake_executable = shutil.which("snakemake")
    if snakemake_executable is None:
        errors.append("snakemake executable is not available on PATH")
    elif expected_prefix is not None and not _inside(snakemake_executable, expected_prefix):
        errors.append(
            f"snakemake resolves outside the required environment: {snakemake_executable}"
        )

    if errors:
        repair_prefix = expected_prefix or conda_prefix
        print("ERROR: NeuroSnake environment validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        print("\nRepair the environment with:", file=sys.stderr)
        print(
            f"  {_repair_command(environment_file, repair_prefix)}",
            file=sys.stderr,
        )
        return 2

    print(
        f"NeuroSnake environment validation passed ({args.scope}; "
        f"{len(versions)} Python packages; prefix={active_prefix})."
    )
    if args.verbose:
        for distribution, version in versions:
            print(f"  {distribution}={version}")
        print(f"  snakemake executable={snakemake_executable}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the active conda environment before running NeuroSnake."
    )
    parser.add_argument(
        "--scope",
        choices=("pipeline", "analysis", "all"),
        default="pipeline",
        help="Dependency set to validate (analysis includes pipeline dependencies).",
    )
    parser.add_argument(
        "--environment-file",
        default=Path(__file__).resolve().parents[2] / "environment.yaml",
        type=Path,
        help="Environment specification used in the printed repair command.",
    )
    parser.add_argument(
        "--expected-prefix",
        help="Require sys.prefix and the snakemake executable to belong to this prefix.",
    )
    parser.add_argument(
        "--require-conda",
        action="store_true",
        help="Fail unless CONDA_PREFIX identifies the active Python environment.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return validate(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
