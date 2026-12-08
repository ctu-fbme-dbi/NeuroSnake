from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "workflow" / "scripts"
VALIDATOR = SCRIPTS_DIR / "validate_neurosnake_environment.py"
sys.path.insert(0, str(SCRIPTS_DIR))

import validate_neurosnake_environment as validator  # noqa: E402


def test_pipeline_scope_contains_host_side_rule_dependencies() -> None:
    modules = {item.module for item in validator.requirements_for_scope("pipeline")}
    assert {"snakemake", "yaml", "numpy", "nibabel", "scipy"} <= modules


def test_analysis_scope_extends_pipeline_contract() -> None:
    pipeline = set(validator.requirements_for_scope("pipeline"))
    analysis = set(validator.requirements_for_scope("analysis"))
    assert pipeline < analysis
    assert {"pandas", "sklearn", "matplotlib", "seaborn", "nilearn", "streamlit"} <= {
        item.module for item in analysis
    }


def test_environment_yaml_declares_validated_packages_and_is_portable() -> None:
    environment = yaml.safe_load((REPO_ROOT / "environment.yaml").read_text())
    assert "prefix" not in environment

    conda_specs = [item for item in environment["dependencies"] if isinstance(item, str)]
    names = {
        match.group(1).lower()
        for spec in conda_specs
        if (match := re.match(r"^([A-Za-z0-9_.-]+)", spec))
    }
    assert {
        "snakemake",
        "pyyaml",
        "numpy",
        "nibabel",
        "scipy",
        "scikit-learn",
        "pandas",
        "matplotlib-base",
        "seaborn",
        "nilearn",
        "streamlit",
    } <= names


def test_validator_accepts_the_current_pipeline_environment() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--scope",
            "pipeline",
            "--environment-file",
            str(REPO_ROOT / "environment.yaml"),
            "--expected-prefix",
            sys.prefix,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "validation passed" in result.stdout


def test_validator_rejects_a_different_expected_prefix() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--scope",
            "pipeline",
            "--environment-file",
            str(REPO_ROOT / "environment.yaml"),
            "--expected-prefix",
            "/tmp/not-the-active-neurosnake-environment",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "does not match the required NeuroSnake prefix" in result.stderr
    assert "conda env update --prefix" in result.stderr


def test_validator_reports_missing_nibabel_with_repair_command() -> None:
    # -S suppresses site-packages while retaining the validator's stdlib-only
    # runtime, providing a deterministic missing-dependency simulation.
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(VALIDATOR),
            "--scope",
            "pipeline",
            "--environment-file",
            str(REPO_ROOT / "environment.yaml"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "nibabel (nibabel) cannot be imported" in result.stderr
    assert "conda env update" in result.stderr
    assert "--file" in result.stderr


def test_pipeline_launchers_share_one_preflight_boundary() -> None:
    assert "-m neurosnake" in (SCRIPTS_DIR / "start_neurosnake.sh").read_text()
    assert "full_checks" in (REPO_ROOT / "workflow/lib/neurosnake/cli.py").read_text()
