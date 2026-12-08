"""Expert Snakemake arguments work through ``neurosnake run`` when no layer sets execution_scope."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

import neurosnake.cli as neurosnake_cli  # noqa: E402
from neurosnake.config import resolve_run_spec  # noqa: E402
from neurosnake.errors import ConfigError  # noqa: E402

EXPERT = ["--rerun-triggers", "params", "--forcerun", "qc_stage", "gate_subject_qc"]


def _config(tmp_path: Path, scope: dict | None) -> Path:
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["output_path"] = str(tmp_path / "output")
    raw.pop("execution_scope", None)
    if scope is not None:
        raw["execution_scope"] = scope
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _args(config: Path, allow: bool = True):
    argv = ["run", "--config", str(config)]
    if allow:
        argv.append("--allow-expert-snakemake-args")
    return neurosnake_cli.build_parser().parse_args(argv)


def _written(tmp_path: Path, config: Path, monkeypatch, allow: bool = True) -> tuple[Path, dict]:
    monkeypatch.setenv("EXTRA_SNAKEMAKE_ARGS_JSON", json.dumps(EXPERT))
    monkeypatch.delenv("EXTRA_SNAKEMAKE_ARGS", raising=False)
    args = _args(config, allow)
    runtime = neurosnake_cli._runtime_config(args, resolve_run_spec([config]))
    effective = tmp_path / "effective.yaml"
    effective.write_text(yaml.safe_dump(runtime), encoding="utf-8")
    return effective, runtime


def test_default_scope_is_omitted_and_expert_args_are_accepted(tmp_path, monkeypatch):
    config = _config(tmp_path, None)
    effective, runtime = _written(tmp_path, config, monkeypatch)
    assert "execution_scope" not in runtime
    assert neurosnake_cli._expert_args(_args(config), ROOT, effective) == EXPERT


def test_without_expert_args_the_default_scope_stays(tmp_path, monkeypatch):
    config = _config(tmp_path, None)
    monkeypatch.delenv("EXTRA_SNAKEMAKE_ARGS_JSON", raising=False)
    monkeypatch.delenv("EXTRA_SNAKEMAKE_ARGS", raising=False)
    runtime = neurosnake_cli._runtime_config(_args(config), resolve_run_spec([config]))
    assert runtime["execution_scope"] == {"mode": "boundary", "boundary": "configured_outputs"}


def test_expert_env_without_allow_flag_keeps_the_scope(tmp_path, monkeypatch):
    config = _config(tmp_path, None)
    _, runtime = _written(tmp_path, config, monkeypatch, allow=False)
    assert "execution_scope" in runtime


def test_scope_set_by_a_layer_still_conflicts(tmp_path, monkeypatch):
    config = _config(tmp_path, {"mode": "boundary", "boundary": "configured_outputs"})
    effective, runtime = _written(tmp_path, config, monkeypatch)
    assert runtime["execution_scope"]["boundary"] == "configured_outputs"
    with pytest.raises(ConfigError, match="EXECUTION_SELECTOR_CONFLICT"):
        neurosnake_cli._expert_args(_args(config), ROOT, effective)
