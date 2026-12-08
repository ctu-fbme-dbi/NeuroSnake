"""The human example study file composes with the CLI and validates without data."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_LIB = ROOT / "workflow/lib"
EXAMPLE = ROOT / "examples/hcp_thalamus.yaml"
CLI_ARGS = [
    "validate",
    "--dataset", "hcp",
    "--environment", "wsl",
    "--combo", "thalamus",
    "--overlay", str(EXAMPLE),
]

if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.cli import build_parser, config_paths  # noqa: E402
from neurosnake.config import resolve_run_spec  # noqa: E402


def stage_names(stages):
    return [stage if isinstance(stage, str) else next(iter(stage)) for stage in stages]


class HumanExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args = build_parser().parse_args(CLI_ARGS)
        cls.resolved = resolve_run_spec(config_paths(args, ROOT))
        cls.config = cls.resolved.config.model_dump(by_alias=True)

    def test_static_validation_passes_without_the_data(self):
        environment = {**os.environ, "PYTHONPATH": str(WORKFLOW_LIB)}
        result = subprocess.run(
            [
                sys.executable, "-m", "neurosnake", *CLI_ARGS,
                "--static", "--format", "json", "--project-root", str(ROOT),
            ],
            cwd=ROOT, env=environment, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["valid"])
        self.assertIn(str(EXAMPLE), json.dumps(payload["layers"]))

    def test_both_tractography_engines_are_enabled(self):
        engines = self.config["WTA_tractography"]["engines"]
        self.assertTrue(engines["fsl"]["enabled"])
        self.assertTrue(engines["mrtrix"]["enabled"])
        self.assertEqual(engines["fsl"]["modes"], ["competitive"])
        self.assertEqual(engines["mrtrix"]["modes"], ["competitive"])

    def test_gpu_bedpostx_and_probtrackx_are_selected(self):
        self.assertEqual(self.config["probtrackx_compute"], "gpu")
        names = stage_names(self.config["enabled_stages"])
        self.assertIn("bedpostx_gpu", names)
        self.assertNotIn("bedpostx_cpu", names)

    def test_thalamus_preset_and_one_hcp_subject(self):
        self.assertEqual(self.config["pipeline_settings"]["compartments"], ["thalamus"])
        self.assertEqual(self.config["pipeline_settings"]["subjects"], ["subject01"])
        self.assertEqual(self.config["input_data"]["processing_level"], "raw")
        self.assertEqual(self.config["connectivity_weighting"], "unit")
        self.assertEqual(self.config["tckgen"]["profile"], "p3_native_union_stop")
        self.assertEqual(
            self.config["masks"]["left"]["target_mask_dir"]["thalamus"]["path"],
            "thalamic_new/targets/left",
        )
        self.assertEqual(
            self.config["masks"]["right"]["seed_mask"]["path"],
            "thalamic_new/seeds/R_thalamus_seed.nii.gz",
        )

    def test_stage_list_is_the_preset_list_plus_gpu_bedpostx(self):
        preset = yaml.safe_load((ROOT / "workflow/configs/combos/thalamus.yaml").read_text())
        study = yaml.safe_load(EXAMPLE.read_text())
        self.assertEqual(study["enabled_stages"], preset["enabled_stages"] + ["bedpostx_gpu"])


if __name__ == "__main__":
    unittest.main()
