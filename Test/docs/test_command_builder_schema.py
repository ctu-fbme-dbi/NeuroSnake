import json
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "docs/assets/command-builder-options.json").read_text())
SUBMIT_HELP = subprocess.run(
    ["bash", str(ROOT / "cluster/submit.sh"), "--help"],
    check=True,
    capture_output=True,
    text=True,
).stdout
CLUSTER_FLAGS = {
    "--config", "--subjects", "--batch-size", "--hook", "--plan", "--preview",
    "--boundary", "--resume-from", "--seed-dirs", "--rerun-mrtrix", "--touch-only",
    "--cpus", "--mem-gb", "--scratch-gb", "--gpus", "--walltime", "--output", "--site",
    "--seed-scope", "--incremental-copyback-minutes", "--no-input-audit", "--fail-on-skip",
}


class CommandBuilderSchemaTests(unittest.TestCase):
    def test_targets_are_local_then_cluster(self):
        self.assertEqual([target["id"] for target in SCHEMA["targets"]], ["local", "cluster"])
        local, cluster = SCHEMA["targets"]
        self.assertEqual(local["kind"], "local")
        self.assertIn("profiles/singularity/cpu", local["fixedArgs"])
        self.assertEqual(cluster["kind"], "cluster")
        self.assertEqual(cluster["launcher"], "cluster/submit.sh")

    def test_every_field_targets_known_targets_with_cli_output(self):
        target_ids = {target["id"] for target in SCHEMA["targets"]}
        for field in SCHEMA["fields"]:
            with self.subTest(field=field["id"]):
                self.assertTrue(field["targets"])
                self.assertLessEqual(set(field["targets"]), target_ids)
                self.assertEqual(field["output"]["kind"], "cli")

    def test_cluster_target_exposes_the_submitter_flags(self):
        flags = {
            field["output"]["name"]
            for field in SCHEMA["fields"]
            if "cluster" in field["targets"]
        }
        self.assertEqual(flags, CLUSTER_FLAGS)

    def test_every_cluster_flag_appears_in_submit_help(self):
        for field in SCHEMA["fields"]:
            if "cluster" not in field["targets"]:
                continue
            flag = field["output"]["name"]
            with self.subTest(field=field["id"]):
                self.assertRegex(SUBMIT_HELP, rf"(?m)^\s+{re.escape(flag)}(\s|$)")

    def test_cluster_requires_config_and_subjects(self):
        required = {
            field["id"]
            for field in SCHEMA["fields"]
            if field.get("requiredFor") == ["cluster"]
        }
        self.assertEqual(required, {"config", "cluster_subjects"})

    def test_every_field_has_substantial_help(self):
        for field in SCHEMA["fields"]:
            with self.subTest(field=field["id"]):
                self.assertGreaterEqual(len(field["help"].split()), 12)

    def test_cpu_count_is_a_positive_scheduling_value(self):
        cores = next(field for field in SCHEMA["fields"] if field["id"] == "cores")
        self.assertEqual(cores["default"], 18)
        self.assertEqual(cores["min"], 1)
        self.assertIn("scheduling", cores["help"].lower())
        self.assertIn("p3_native_union_stop", cores["help"])

    def test_cluster_cpu_help_names_the_p3_cpu_count(self):
        cpus = next(field for field in SCHEMA["fields"] if field["id"] == "cluster_cpus")
        self.assertIn("20", cpus["help"])
        self.assertIn("p3_native_union_stop", cpus["help"])


if __name__ == "__main__":
    unittest.main()
