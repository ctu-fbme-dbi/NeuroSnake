import json
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "workflow/configs"
TEMPLATES = json.loads((ROOT / "docs/assets/config-builder-templates.json").read_text())


def load(relative_path):
    return yaml.safe_load((CONFIG_ROOT / relative_path).read_text()) or {}


def public_stems(directory):
    return sorted(
        path.stem
        for path in (CONFIG_ROOT / directory).glob("*.yaml")
        if "softwarex" not in path.stem
    )


class ConfigBuilderTemplateTests(unittest.TestCase):
    def test_embedded_templates_match_current_workflow_configs(self):
        self.assertEqual(TEMPLATES["base"], load("base.yaml"))
        self.assertEqual(TEMPLATES["resources"], load("resources.yaml"))
        self.assertEqual(TEMPLATES["environment"], load("environments/wsl.yaml"))

    def test_every_dataset_overlay_is_offered(self):
        self.assertEqual(sorted(TEMPLATES["datasets"]), public_stems("datasets"))
        for name, payload in TEMPLATES["datasets"].items():
            self.assertEqual(payload, load(f"datasets/{name}.yaml"))

    def test_presets_are_public_combos_and_defaults_only(self):
        expected = sorted(public_stems("combos") + public_stems("defaults"))
        self.assertEqual(sorted(TEMPLATES["combos"]), expected)
        self.assertFalse([name for name in TEMPLATES["combos"] if "softwarex" in name])
        for name, payload in TEMPLATES["combos"].items():
            folder = "combos" if (CONFIG_ROOT / "combos" / f"{name}.yaml").exists() else "defaults"
            self.assertEqual(payload, load(f"{folder}/{name}.yaml"))


if __name__ == "__main__":
    unittest.main()
