"""Runtime mode: `local` and `cluster` are the accepted values."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake.config import RuntimeSettings, resolve_run_spec  # noqa: E402
import neurosnake.cli as neurosnake_cli  # noqa: E402


def _resolved_with_mode(tmp_path: Path, mode: str):
    source = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    source["runtime"]["mode"] = mode
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(source, sort_keys=False))
    return resolve_run_spec([path])


def test_default_runtime_mode_is_local():
    assert RuntimeSettings().mode == "local"


def test_cluster_mode_is_accepted():
    assert RuntimeSettings(mode="cluster").mode == "cluster"


def test_unknown_runtime_mode_is_rejected():
    with pytest.raises(ValidationError):
        RuntimeSettings(mode="slurm")


def test_cluster_memory_budget_follows_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAKEMAKE_MEM_MB", "2048")
    resolved = _resolved_with_mode(tmp_path, "cluster")
    assert neurosnake_cli._cluster_memory_budget(resolved, None) == 2048


def test_cluster_memory_budget_is_not_derived_for_local(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAKEMAKE_MEM_MB", "2048")
    resolved = _resolved_with_mode(tmp_path, "local")
    assert neurosnake_cli._cluster_memory_budget(resolved, None) is None


def test_cluster_memory_budget_keeps_explicit_value(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAKEMAKE_MEM_MB", "2048")
    resolved = _resolved_with_mode(tmp_path, "cluster")
    assert neurosnake_cli._cluster_memory_budget(resolved, 4096) == 4096
