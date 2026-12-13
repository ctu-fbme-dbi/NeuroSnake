"""Pinned tool versions: no build default is latest, every host pin is exact."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = sorted((ROOT / "profiles" / "definitions").glob("*.def"))
BUILD_WRAPPERS = sorted((ROOT / "workflow" / "scripts").glob("build_*.sh"))
ENVIRONMENT = ROOT / "environment.yaml"
EXACT_PIN = re.compile(r"^[A-Za-z0-9_.+-]+==?[A-Za-z0-9_.+-]+(=[A-Za-z0-9_]+)?$")


def _arguments(source: str) -> dict[str, str]:
    match = re.search(r"^%arguments\s*$\n(?P<body>.*?)(?=^%|\Z)", source, re.M | re.S)
    arguments: dict[str, str] = {}
    if match is None:
        return arguments
    for raw_line in match.group("body").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            name, _, value = line.partition("=")
            arguments[name.strip()] = value.strip().strip('"')
    return arguments


def _environment_specs() -> list[str]:
    environment = yaml.safe_load(ENVIRONMENT.read_text(encoding="utf-8"))
    specs: list[str] = []
    for item in environment["dependencies"]:
        if isinstance(item, dict):
            specs.extend(item.get("pip", []))
        else:
            specs.append(item)
    return specs


def test_definitions_and_wrappers_are_found():
    assert len(DEFINITIONS) >= 8
    assert any(path.name == "build_containers.sh" for path in BUILD_WRAPPERS)


@pytest.mark.parametrize("definition", DEFINITIONS, ids=lambda path: path.name)
def test_no_definition_version_argument_defaults_to_latest(definition):
    arguments = _arguments(definition.read_text(encoding="utf-8"))
    latest = sorted(
        name
        for name, value in arguments.items()
        if name.endswith("_VERSION") and value == "latest"
    )
    assert latest == [], f"{definition.name} defaults {latest} to latest"


@pytest.mark.parametrize("wrapper", BUILD_WRAPPERS, ids=lambda path: path.name)
def test_no_build_wrapper_version_defaults_to_latest(wrapper):
    source = wrapper.read_text(encoding="utf-8")
    assert not re.search(r"_VERSION:-latest\b", source), f"{wrapper.name} defaults to latest"


def test_every_environment_dependency_is_exactly_pinned():
    specs = _environment_specs()
    assert specs, "environment.yaml lists no dependencies"
    unpinned = [spec for spec in specs if not EXACT_PIN.match(spec)]
    assert unpinned == []


def test_package_metadata_pins_the_snakemake_of_the_environment():
    """The conda package of Snakemake reports version 0.0.0 to pip.

    A range in pyproject.toml therefore makes ``pip install -e .`` replace the pinned
    Snakemake with the newest release of that range. An exact pin keeps it.
    """
    pinned = [spec.split("=")[1] for spec in _environment_specs() if spec.startswith("snakemake=")]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = [spec for spec in project["dependencies"] if spec.startswith("snakemake")]
    assert len(pinned) == 1
    assert declared == [f"snakemake=={pinned[0]}"]


def test_documentation_extra_pins_pymdown_extensions():
    """mkdocs-material accepts any pymdown-extensions from 10.2 on.

    pymdown-extensions 14.0 needs Pygments 2.20 or later at build time, while the
    environment pins Pygments 2.19.2, so an unpinned install breaks the strict
    documentation build. The extra pins the last release that builds with it.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    docs = project["optional-dependencies"]["docs"]
    assert "pymdown-extensions==13.1.2" in docs
    assert all("==" in spec for spec in docs), docs
