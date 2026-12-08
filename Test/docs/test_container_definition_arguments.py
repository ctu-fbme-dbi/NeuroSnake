"""Contracts for version-selectable Apptainer definition files."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = ROOT / "profiles" / "definitions"

EXPECTED_ARGUMENTS = {
    "ants.def": {"ANTS_VERSION": "2.6.5"},
    "fsl.def": {"FSL_VERSION": "6.0.7.22"},
    "synthstrip.def": {"SYNTHSTRIP_VERSION": ""},
    "mrtrix_with_ants.def": {
        "ANTS_VERSION": "2.6.5",
        "MRTRIX_VERSION": "3.0.8",
    },
    "mrtrix_with_fsl.def": {
        "FSL_VERSION": "6.0.7.22",
        "MRTRIX_VERSION": "3.0.8",
    },
    "freesurfer.def": {
        "FREESURFER_VERSION": "8.1.0",
        "FREESURFER_DEB": "download",
        "FSL_VERSION": "6.0.7.22",
    },
    "freesurfer_fsl_ants.def": {
        "ANTS_VERSION": "2.6.2",
        "FREESURFER_VERSION": "8.1.0",
        "FREESURFER_DEB": "download",
        "FSL_VERSION": "6.0.7.22",
    },
}

# The build entry point forwards every version argument to the definitions.
# None marks a version with no default: the script must refuse to build without it.
BUILD_SCRIPT = ROOT / "workflow" / "scripts" / "build_containers.sh"
BUILD_SCRIPT_DEFAULTS = {
    "ANTS_VERSION": "2.6.5",
    "FREESURFER_VERSION": "8.1.0",
    "FSL_VERSION": "6.0.7.22",
    "MRTRIX_VERSION": "3.0.8",
    "SYNTHSTRIP_VERSION": None,
}
# Build arguments that the script passes for each stem.
BUILD_SCRIPT_ARGUMENTS = {
    "ants": ["ANTS_VERSION"],
    "mrtrix_with_ants": ["ANTS_VERSION", "MRTRIX_VERSION"],
    "freesurfer": ["FREESURFER_VERSION", "FSL_VERSION"],
    "freesurfer_fsl_ants": ["ANTS_VERSION", "FREESURFER_VERSION", "FSL_VERSION"],
    "synthstrip": ["SYNTHSTRIP_VERSION"],
}


def _argument_defaults(source: str) -> dict[str, str]:
    match = re.search(r"^%arguments\s*$\n(?P<body>.*?)(?=^%|\Z)", source, re.M | re.S)
    assert match is not None, "definition lacks %arguments"
    defaults: dict[str, str] = {}
    for raw_line in match.group("body").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        assert separator, f"invalid %arguments line: {raw_line!r}"
        defaults[name.strip()] = value.strip().strip('"')
    return defaults


def _scriptlet(source: str, name: str) -> str | None:
    match = re.search(
        rf"^%{re.escape(name)}\s*$\n(?P<body>.*?)(?=^%|\Z)",
        source,
        re.M | re.S,
    )
    return None if match is None else match.group("body")


@pytest.mark.parametrize(("name", "expected"), EXPECTED_ARGUMENTS.items())
def test_versioned_definition_declares_pinned_defaults_and_all_placeholders(name, expected):
    source = (DEFINITIONS / name).read_text(encoding="utf-8")
    defaults = _argument_defaults(source)
    placeholders = set(re.findall(r"{{\s*([A-Za-z_][A-Za-z0-9_]*)\s*}}", source))

    assert defaults == expected
    assert placeholders == set(expected)


@pytest.mark.parametrize("name", EXPECTED_ARGUMENTS)
@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_rendered_post_and_test_scriptlets_are_valid_shell(name, shell):
    source = (DEFINITIONS / name).read_text(encoding="utf-8")
    defaults = _argument_defaults(source)
    for key, value in defaults.items():
        source = re.sub(r"{{\s*" + re.escape(key) + r"\s*}}", value, source)

    for section in ("post", "test"):
        scriptlet = _scriptlet(source, section)
        if scriptlet is None:
            continue
        result = subprocess.run(
            [shell, "-n"],
            input=scriptlet,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, f"{name} %{section}: {result.stderr}"


def test_build_script_pins_version_defaults():
    source = BUILD_SCRIPT.read_text(encoding="utf-8")

    assert '"${REPLACE:-0}"' in source
    assert "--fakeroot" in source
    assert 'command -v "$runtime"' in source
    for argument, default in BUILD_SCRIPT_DEFAULTS.items():
        if default is None:
            assert f'"${{{argument}:-}}"' in source
            assert f"{argument} must name a published" in source
        else:
            assert f"${{{argument}:-{default}}}" in source


@pytest.mark.parametrize(("stem", "arguments"), BUILD_SCRIPT_ARGUMENTS.items())
def test_build_script_forwards_version_arguments_to_definition(stem, arguments):
    source = BUILD_SCRIPT.read_text(encoding="utf-8")
    definition = _argument_defaults((DEFINITIONS / f"{stem}.def").read_text(encoding="utf-8"))
    case = source.split("build_args_for() {", 1)[1].split("\n}\n", 1)[0]
    branch = re.search(
        rf"^\s*{re.escape(stem)}\)(?P<body>.*?)(?=^\s*(?:[a-z_]+\)|\*\))|\Z)",
        case,
        re.M | re.S,
    )
    assert branch is not None, f"no build-argument branch for {stem}"
    forwarded = set(re.findall(r'"([A-Z_]+)=', branch.group("body")))
    assert forwarded == set(arguments)
    assert forwarded <= set(definition), "script forwards an argument the definition lacks"
