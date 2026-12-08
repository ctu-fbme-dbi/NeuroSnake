"""``--combo NAME`` looks in configs/defaults first, then configs/combos."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_LIB = ROOT / "workflow/lib"
CONFIGS = ROOT / "workflow/configs"

if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.cli import build_parser, config_paths  # noqa: E402
from neurosnake.errors import ConfigError  # noqa: E402


def _layers(combo: str, root: Path = ROOT) -> list[Path]:
    args = build_parser().parse_args(
        ["validate", "--dataset", "hcp", "--environment", "wsl", "--combo", combo]
    )
    return config_paths(args, root)


def test_combo_found_in_defaults_directory():
    layers = _layers("striosome_matrix_waugh")

    assert layers[-1] == (CONFIGS / "defaults/striosome_matrix_waugh.yaml").resolve()


def test_combo_found_in_combos_directory():
    layers = _layers("thalamus")

    assert layers[-1] == (CONFIGS / "combos/thalamus.yaml").resolve()


def test_defaults_directory_wins_over_combos(tmp_path):
    for category in ("datasets", "environments", "combos", "defaults"):
        (tmp_path / "workflow/configs" / category).mkdir(parents=True)
    (tmp_path / "workflow/configs/base.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "workflow/configs/resources.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "workflow/configs/datasets/hcp.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "workflow/configs/environments/wsl.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "workflow/configs/combos/same.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "workflow/configs/defaults/same.yaml").write_text("{}\n", encoding="utf-8")

    assert _layers("same", tmp_path)[-1] == (tmp_path / "workflow/configs/defaults/same.yaml").resolve()


def test_unknown_combo_is_reported_as_missing():
    with pytest.raises(ConfigError) as caught:
        _layers("no_such_combo")

    assert caught.value.record.code == "CONFIG_FILE_NOT_FOUND"
    assert caught.value.details[0].endswith("workflow/configs/combos/no_such_combo.yaml")
