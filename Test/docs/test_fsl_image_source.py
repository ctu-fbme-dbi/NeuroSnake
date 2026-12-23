"""FSL is copied from a digest-pinned image, never downloaded from the FSL server.

The FSL download server is slow and drops connections, and the FSL installer does
not retry, so a build that runs the installer fails often. The FSL-bearing
definitions therefore copy the installer's output from a NeuroDesk image that is
pinned by digest, and undo the two changes NeuroDesk makes to it.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = ROOT / "profiles" / "definitions"
SCRIPTS = ROOT / "workflow" / "scripts"

# Definition name -> where the definition links the FSL tree.
FSL_DEFINITIONS = {
    "fsl.def": "/opt/fsl",
    "mrtrix_with_fsl.def": "/opt/fsl",
    "neurosnake-core.def": "/opt/fsl",
    "freesurfer.def": "/usr/local/fsl",
    "freesurfer_fsl_ants.def": "/usr/local/fsl",
}
BUILD_SCRIPTS = ("build_containers.sh", "build_fsl_containers.sh")
PINNED_IMAGE = re.compile(r"^docker\.io/vnmd/fsl_6\.0\.7\.22@sha256:[0-9a-f]{64}$")
NEURODESK_PACKAGES = "cython maskslic oxasl oxasl_mp oxasl_ve pyaml pyfab regtricks"


def _source(name: str) -> str:
    return (DEFINITIONS / name).read_text(encoding="utf-8")


def _stages(source: str) -> list[str]:
    return re.split(r"^(?=Bootstrap:)", source, flags=re.M)[1:]


def _section(stage: str, name: str) -> str | None:
    match = re.search(
        rf"^%{re.escape(name)}\s*$\n(?P<body>.*?)(?=^%|\Z)", stage, re.M | re.S
    )
    return None if match is None else match.group("body")


def _arguments(stage: str) -> dict[str, str]:
    body = _section(stage, "arguments") or ""
    pairs = (line.strip().partition("=") for line in body.splitlines() if line.strip())
    return {name: value for name, _, value in pairs}


def _fsl_block(name: str) -> str:
    """The FSL commands of %post, without indentation and link destination."""
    post = _section(_stages(_source(name))[-1], "post")
    assert post is not None
    match = re.search(
        r"^[ \t]*requested_fsl='\{\{ FSL_VERSION \}\}'\n.*?"
        r"but the image holds \$resolved_fsl\" >&2\n[ \t]*exit 1\n[ \t]*fi\n",
        post,
        re.M | re.S,
    )
    assert match is not None, f"{name}: no FSL block in %post"
    block = "\n".join(line.strip() for line in match.group(0).splitlines())
    return re.sub(rf"{re.escape(FSL_DEFINITIONS[name])}(?![-\w])", "<FSL>", block)


def _default_image() -> str:
    return _arguments(_stages(_source("fsl.def"))[0])["FSL_IMAGE"]


@pytest.mark.parametrize("name", sorted(path.name for path in DEFINITIONS.glob("*.def")))
def test_no_definition_contacts_the_fsl_download_server(name):
    source = _source(name)

    assert "fsl.fmrib.ox.ac.uk" not in source
    assert "fslinstaller" not in source


@pytest.mark.parametrize("name", FSL_DEFINITIONS)
def test_fsl_definitions_copy_fsl_from_the_pinned_image(name):
    stages = _stages(_source(name))
    assert len(stages) == 2, f"{name}: expected an fsl stage and a final stage"
    fsl_stage, final_stage = stages

    assert re.search(r"^From: \{\{ FSL_IMAGE \}\}$", fsl_stage, re.M)
    assert re.search(r"^Stage: fsl$", fsl_stage, re.M)
    assert re.search(r"^Stage: final$", final_stage, re.M)
    assert PINNED_IMAGE.match(_arguments(fsl_stage)["FSL_IMAGE"])
    assert _arguments(final_stage)["FSL_IMAGE"] == _arguments(fsl_stage)["FSL_IMAGE"]
    assert _arguments(final_stage)["FSL_VERSION"] == "6.0.7.22"
    copied = _section(final_stage, "files from fsl")
    assert copied is not None
    assert copied.strip() == "/opt/fsl-{{ FSL_VERSION }} /opt/fsl-{{ FSL_VERSION }}"
    assert "org.neurosnake.fsl.source-image {{ FSL_IMAGE }}" in final_stage


def test_fsl_definitions_share_one_pinned_image_and_one_fsl_block():
    images = {
        _arguments(stage)["FSL_IMAGE"]
        for name in FSL_DEFINITIONS
        for stage in _stages(_source(name))
    }
    blocks = {_fsl_block(name) for name in FSL_DEFINITIONS}

    assert images == {_default_image()}
    assert len(blocks) == 1


@pytest.mark.parametrize("script", BUILD_SCRIPTS)
def test_build_scripts_default_to_the_definition_image_and_forward_it(script):
    source = (SCRIPTS / script).read_text(encoding="utf-8")

    assert f'default_fsl_image="{_default_image()}"' in source
    assert '"${FSL_IMAGE:-}"' in source
    forwarded = re.findall(r'"FSL_VERSION=\$fsl_version"', source)
    assert forwarded
    assert len(re.findall(r'"FSL_IMAGE=\$fsl_image"', source)) == len(forwarded)


@pytest.mark.parametrize("script", BUILD_SCRIPTS)
def test_build_scripts_refuse_another_fsl_version_without_an_image(script, tmp_path):
    environment = {
        **os.environ,
        "FSL_VERSION": "6.0.7.24",
        "OUTPUT_DIR": str(tmp_path / "images"),
        "APPTAINER": "true",
    }
    environment.pop("FSL_IMAGE", None)

    result = subprocess.run(
        ["bash", str(SCRIPTS / script), "neurosnake-core"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "FSL_VERSION=6.0.7.24 needs FSL_IMAGE" in result.stderr
    assert not (tmp_path / "images").exists()


def _fake_fsl_tree(root: Path, *, version: str = "6.0.7.22", eddy_packages: int = 1) -> Path:
    tree = root / f"fsl-{version}"
    (tree / "etc").mkdir(parents=True)
    (tree / "etc" / "fslversion").write_text(f"{version}\n", encoding="utf-8")
    (tree / "bin").mkdir()
    (tree / "bin" / "eddy").write_text("neurodesk dispatcher\n", encoding="utf-8")
    for index in range(eddy_packages):
        package = tree / "pkgs" / f"fsl-eddy-260{index}.0-h0_0" / "bin"
        package.mkdir(parents=True)
        (package / "eddy").write_text("fsl launcher\n", encoding="utf-8")
    cuda = tree / "pkgs" / "fsl-eddy-cuda-2602.0-h0_0" / "bin"
    cuda.mkdir(parents=True)
    (cuda / "eddy_cuda").write_text("cuda\n", encoding="utf-8")
    python = tree / "bin" / "python"
    python.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$*" > "{root}/python-call"\n', encoding="utf-8"
    )
    python.chmod(0o755)
    return tree


def _run_fsl_block(root: Path, version: str = "6.0.7.22") -> subprocess.CompletedProcess:
    block = _fsl_block("fsl.def")
    script = (
        block.replace("{{ FSL_VERSION }}", version)
        .replace("/opt/fsl-", f"{root}/fsl-")
        .replace("<FSL>", f"{root}/fsl")
    )
    return subprocess.run(
        ["sh", "-e"], input=script, capture_output=True, text=True, check=False
    )


def test_fsl_block_restores_fsl_eddy_launcher_and_removes_neurodesk_packages(tmp_path):
    tree = _fake_fsl_tree(tmp_path)

    result = _run_fsl_block(tmp_path)

    assert result.returncode == 0, result.stderr
    launcher = tree / "pkgs" / "fsl-eddy-2600.0-h0_0" / "bin" / "eddy"
    assert (tree / "bin" / "eddy").read_text(encoding="utf-8") == "fsl launcher\n"
    assert (tree / "bin" / "eddy").samefile(launcher)
    assert (tmp_path / "python-call").read_text(encoding="utf-8").split() == [
        "-m", "pip", "uninstall", "--yes", "--quiet", *NEURODESK_PACKAGES.split(),
    ]
    assert (tmp_path / "fsl").resolve() == tree.resolve()


def test_fsl_block_keeps_an_eddy_launcher_that_is_already_fsl_s(tmp_path):
    tree = _fake_fsl_tree(tmp_path)
    launcher = tree / "pkgs" / "fsl-eddy-2600.0-h0_0" / "bin" / "eddy"
    (tree / "bin" / "eddy").unlink()
    os.link(launcher, tree / "bin" / "eddy")

    result = _run_fsl_block(tmp_path)

    assert result.returncode == 0, result.stderr
    assert (tree / "bin" / "eddy").samefile(launcher)


def test_fsl_block_refuses_a_tree_of_another_release(tmp_path):
    _fake_fsl_tree(tmp_path, version="6.0.7.22")
    (tmp_path / "fsl-6.0.7.22" / "etc" / "fslversion").write_text("6.0.7.21\n", encoding="utf-8")

    result = _run_fsl_block(tmp_path)

    assert result.returncode != 0
    assert "requested FSL 6.0.7.22 but the image holds 6.0.7.21" in result.stderr


def test_fsl_block_refuses_an_ambiguous_eddy_package(tmp_path):
    _fake_fsl_tree(tmp_path, eddy_packages=2)

    result = _run_fsl_block(tmp_path)

    assert result.returncode != 0
    assert "expected one FSL eddy launcher" in result.stderr


@pytest.mark.parametrize("version", ["latest", "6.0.7.x", ""])
def test_fsl_block_accepts_only_a_numeric_release(tmp_path, version):
    result = _run_fsl_block(tmp_path, version=version)

    assert result.returncode != 0
    assert "FSL_VERSION must be a numeric release" in result.stderr
