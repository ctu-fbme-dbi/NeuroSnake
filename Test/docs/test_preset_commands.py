"""Documented preset commands pass `neurosnake plan` and `run` as printed."""

from __future__ import annotations

import contextlib
import re
import shlex
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_LIB = ROOT / "workflow/lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake import cli  # noqa: E402
from neurosnake.errors import ConfigError  # noqa: E402
from neurosnake.p3_maps import P3_TCKGEN_PARAMETERS  # noqa: E402

FENCE = re.compile(r"^```[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
COMMAND = re.compile(r"^neurosnake (plan|run)\b")
PRESET_THREADS = P3_TCKGEN_PARAMETERS["threads"]


def documented_files() -> list[Path]:
    paths = [ROOT / "README.md", ROOT / "examples/README.md"]
    paths += sorted((ROOT / "docs").rglob("*.md"))
    return [path for path in paths if "toUpdate" not in path.parts]


def preset_commands():
    """Yield (file, line-number, argv) for each documented `neurosnake plan|run` naming a combo."""
    for path in documented_files():
        text = path.read_text(encoding="utf-8")
        for block in FENCE.finditer(text):
            joined = re.sub(r"\\\n\s*", " ", block.group(1))
            for raw in joined.splitlines():
                line = raw.strip()
                if not COMMAND.match(line):
                    continue
                argv = shlex.split(line)
                if "--combo" not in argv:
                    continue
                line_number = text[: block.start()].count("\n") + 1
                yield path.relative_to(ROOT), line_number, argv[1:]


class PresetCommandTests(unittest.TestCase):
    def test_thalamus_preset_commands_are_documented(self):
        commands = list(preset_commands())
        self.assertGreaterEqual(len(commands), 3)
        self.assertTrue(
            any(argv[argv.index("--combo") + 1] == "thalamus" for _, _, argv in commands)
        )

    def test_cluster_example_requests_the_p3_cpu_count(self):
        text = (ROOT / "examples/README.md").read_text(encoding="utf-8")
        submit_commands = [
            re.sub(r"\\\n\s*", " ", block.group(1))
            for block in FENCE.finditer(text)
            if "cluster/submit.sh" in block.group(1)
        ]
        self.assertTrue(submit_commands)
        for command in submit_commands:
            with self.subTest(command=command):
                self.assertRegex(command, r"cluster/submit\.sh .*--cpus 20\b")

    def test_documented_preset_commands_pass_the_p3_core_requirement(self):
        for path, line_number, argv in preset_commands():
            with self.subTest(command=f"{path}:{line_number}"):
                args = cli.build_parser().parse_args(argv)
                # Study paths such as /data/study are placeholders; the preset layers decide the threads.
                args.overlay = [path for path in args.overlay if not path.startswith("/data/")]
                with contextlib.chdir(ROOT):
                    _, resolved = cli._resolve(args)
                # The check is the one `plan` and `run` apply before Snakemake starts.
                cli._validate_p3_tckgen_cores(args.cores, resolved.runtime_dict())

    def test_core_requirement_is_enforced_below_the_profile_threads(self):
        args = cli.build_parser().parse_args(
            ["plan", "--dataset", "hcp", "--environment", "wsl", "--combo", "thalamus",
             "--cores", str(PRESET_THREADS - 1)]
        )
        with contextlib.chdir(ROOT):
            _, resolved = cli._resolve(args)
        with self.assertRaises(ConfigError) as raised:
            cli._validate_p3_tckgen_cores(args.cores, resolved.runtime_dict())
        self.assertEqual(raised.exception.record.code, "P3_TCKGEN_CORES_INSUFFICIENT")


if __name__ == "__main__":
    unittest.main()
