"""Local ``neurosnake plan|run`` refuses a P3 MRtrix run whose cores cannot fit the frozen tckgen threads."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake.config import ConfigError  # noqa: E402
import neurosnake.cli as neurosnake_cli  # noqa: E402


def _p3_native_config(tmp_path: Path) -> Path:
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["output_path"] = str(tmp_path / "output")
    raw["tckgen"] = {"profile": "p3_native_union_stop", "threads": 18}
    raw["WTA_tractography"] = {
        "engines": {
            "mrtrix": {
                "enabled": True,
                "mask_algs": ["fsl"],
                "target_types": ["single"],
                "modes": ["competitive"],
            }
        }
    }
    path = tmp_path / "p3-native.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("command", ["plan", "run"])
def test_p3_native_tckgen_refuses_too_few_cores_before_any_work(tmp_path: Path, command):
    config = _p3_native_config(tmp_path)
    args = neurosnake_cli.build_parser().parse_args(
        [command, "--config", str(config), "--static-validation", "--cores", "14"]
    )
    handler = neurosnake_cli.command_plan if command == "plan" else neurosnake_cli.command_run
    with pytest.raises(ConfigError, match="P3 tckgen needs exactly 18 threads but Snakemake granted 14"):
        handler(args)
    assert not (tmp_path / "output").exists()
