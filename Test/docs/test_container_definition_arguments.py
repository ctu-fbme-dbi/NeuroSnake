"""Contracts for version-selectable Apptainer definition files."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = ROOT / "profiles" / "definitions"
FSL_IMAGE = "docker.io/vnmd/fsl_6.0.7.22@sha256:7532b5a88e8fd830b1d60b89532bfeb6158e9b1035d79182d944e7966f4abfb5"

EXPECTED_ARGUMENTS = {
    "ants.def": {"ANTS_VERSION": "2.6.5"},
    "fsl.def": {"FSL_IMAGE": FSL_IMAGE, "FSL_VERSION": "6.0.7.22"},
    "synthstrip.def": {"SYNTHSTRIP_VERSION": ""},
    "mrtrix_with_ants.def": {
        "ANTS_VERSION": "2.6.5",
        "MRTRIX_VERSION": "3.0.8",
    },
    "mrtrix_with_fsl.def": {
        "FSL_IMAGE": FSL_IMAGE,
        "FSL_VERSION": "6.0.7.22",
        "MRTRIX_VERSION": "3.0.8",
    },
    "neurosnake-core.def": {
        "ANTS_VERSION": "2.6.5",
        "FSL_IMAGE": FSL_IMAGE,
        "FSL_VERSION": "6.0.7.22",
        "MRTRIX_VERSION": "3.0.8",
    },
    "freesurfer.def": {
        "FREESURFER_VERSION": "8.1.0",
        "FREESURFER_DEB": "download",
        "FSL_IMAGE": FSL_IMAGE,
        "FSL_VERSION": "6.0.7.22",
    },
    "freesurfer_fsl_ants.def": {
        "ANTS_VERSION": "2.6.5",
        "FREESURFER_VERSION": "8.1.0",
        "FREESURFER_DEB": "download",
        "FSL_IMAGE": FSL_IMAGE,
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
    "freesurfer": ["FREESURFER_VERSION", "FSL_IMAGE", "FSL_VERSION"],
    "freesurfer_fsl_ants": ["ANTS_VERSION", "FREESURFER_VERSION", "FSL_IMAGE", "FSL_VERSION"],
    "synthstrip": ["SYNTHSTRIP_VERSION"],
}


def _argument_defaults(source: str) -> dict[str, str]:
    """The %arguments defaults of every build stage; a stage may not contradict another."""
    matches = list(re.finditer(r"^%arguments\s*$\n(?P<body>.*?)(?=^%|^Bootstrap:|\Z)", source, re.M | re.S))
    assert matches, "definition lacks %arguments"
    defaults: dict[str, str] = {}
    for match in matches:
        for raw_line in match.group("body").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, value = line.partition("=")
            assert separator, f"invalid %arguments line: {raw_line!r}"
            value = value.strip().strip('"')
            assert defaults.setdefault(name.strip(), value) == value, f"stages disagree on {name}"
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


CORE = DEFINITIONS / "neurosnake-core.def"


def _section(name: str) -> str:
    body = _scriptlet(CORE.read_text(encoding="utf-8"), name)
    assert body is not None, f"neurosnake-core.def lacks %{name}"
    return body


def test_core_definition_uses_the_split_base_image_and_component_label():
    source = CORE.read_text(encoding="utf-8")

    assert re.search(r"^From: debian:bookworm\s*$", source, re.M)
    assert "org.neurosnake.component neurosnake-core" in source


@pytest.mark.parametrize(
    ("split_definition", "command"),
    [
        ("mrtrix_with_fsl.def", 'ln -s "$fsl_tree" /opt/fsl'),
        ("mrtrix_with_fsl.def", 'git -C /opt/mrtrix3 fetch --depth 1 origin "$resolved_mrtrix_ref"'),
        ("mrtrix_with_fsl.def", "./configure -nogui"),
        ("mrtrix_with_fsl.def", "./build"),
        ("ants.def", "ants-$resolved_ants-centos7-X64-gcc.zip"),
        ("ants.def", 'ln -s "/opt/ants-$resolved_ants" /opt/ants'),
    ],
)
def test_core_definition_keeps_the_split_install_commands(split_definition, command):
    """The core image installs each tool with the command of its per-tool image."""
    split = (DEFINITIONS / split_definition).read_text(encoding="utf-8")
    assert command in split
    assert command in _section("post")


def test_core_definition_environment_keeps_system_python_before_fsl():
    environment = _section("environment")

    assert 'export PATH="/opt/ants:/opt/mrtrix3/bin:$PATH:/opt/fsl/bin"' in environment
    for line in (
        'export FSLDIR="/opt/fsl"',
        'export FSLOUTPUTTYPE="NIFTI_GZ"',
        'export FSLMULTIFILEQUIT="TRUE"',
        'export ANTSPATH="/opt/ants"',
        'export MRTRIX_NTHREADS="8"',
    ):
        assert line in environment
    assert "LD_LIBRARY_PATH" not in environment


def test_core_definition_self_test_resolves_the_tools_of_every_role():
    self_test = _section("test")

    for tool in (
        "bet", "eddy", "topup", "probtrackx2_gpu", "mrconvert", "dwifslpreproc",
        "antsRegistration", "N4BiasFieldCorrection",
    ):
        assert re.search(rf"command -v {re.escape(tool)}\b", self_test), tool
    assert "test -x /opt/fsl/bin/fslpython" in self_test
    assert 'test "$(command -v python3)" = /usr/bin/python3' in self_test


def _array(source: str, name: str) -> list[str]:
    body = source.split(f"{name}=(", 1)[1].split(")", 1)[0]
    return [token for token in body.split() if not token.startswith("#")]


def test_build_profiles_select_the_core_or_the_split_set():
    source = BUILD_SCRIPT.read_text(encoding="utf-8")
    split = ["bash_python", "ants", "fsl", "mrtrix_with_fsl", "mrtrix_with_ants"]

    assert _array(source, "DEMO_STEMS") == ["neurosnake-core"]
    assert _array(source, "DEMO_FULL_STEMS") == ["neurosnake-core", "freesurfer_fsl_ants"]
    assert _array(source, "SPLIT_STEMS") == split
    assert _array(source, "SPLIT_FULL_STEMS") == [*split, "freesurfer_fsl_ants"]
    assert set(_array(source, "ALL_STEMS")) == {path.stem for path in DEFINITIONS.glob("*.def")}
    assert "neurosnake-core" in _array(source, "FSL_DELEGATED")
    for profile in ("demo", "demo-full", "split", "split-full", "all"):
        assert re.search(rf"^\s*{re.escape(profile)}\) stems=", source, re.M), profile


def test_build_script_forwards_versions_to_the_fsl_builder():
    source = BUILD_SCRIPT.read_text(encoding="utf-8")
    delegation = source.split('bash "$script_dir/build_fsl_containers.sh"', 1)[0].rsplit("\n\n", 1)[-1]

    for assignment in (
        'FSL_VERSION="$fsl_version"',
        'FSL_IMAGE="$fsl_image"',
        'ANTS_VERSION="$ants_version"',
    ):
        assert assignment in delegation


@pytest.mark.parametrize("name", ["freesurfer.def", "freesurfer_fsl_ants.def"])
def test_freesurfer_definitions_download_from_the_current_distribution_path(name):
    """FreeSurfer serves releases under /pub/dist/; the /ftp/dist/ tree returns 404."""
    source = (DEFINITIONS / name).read_text(encoding="utf-8")

    assert "surfer.nmr.mgh.harvard.edu/ftp/dist" not in source
    assert (
        "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/$resolved_freesurfer/"
        "freesurfer_ubuntu22-${resolved_freesurfer}_amd64.deb"
    ) in source
    assert "curl -fsSL https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/ \\" in source


@pytest.mark.parametrize("name", ["freesurfer.def", "freesurfer_fsl_ants.def"])
def test_freesurfer_definitions_keep_large_downloads_off_the_host_tmp(name):
    """An unprivileged (proot) build sees the host /tmp, which has a per-user quota.

    The 9 GB FreeSurfer package and the MATLAB Runtime installer go to /opt, which
    lies in the image being built.
    """
    post = _scriptlet((DEFINITIONS / name).read_text(encoding="utf-8"), "post")

    assert "/tmp/freesurfer.deb" not in post
    assert "/tmp/mcr_install" not in post
    assert "-o /opt/freesurfer.deb" in post
    assert "mkdir -p /opt/mcr_install" in post
