"""Release-facing documentation and metadata contracts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
COMPONENT_DOCUMENTS = (
    "Test/README.md",
    "Test/docs/command-builder-smoke.md",
    "Test/dryruns/README.md",
    "Test/numerical/README.md",
    "demo/README.md",
    "workflow/analyzes/METHODOLOGY.md",
    "workflow/analyzes/README.md",
    "workflow/configs/defaults/README.md",
    "workflow/data_transfer/README.md",
)


def public_documents() -> list[Path]:
    paths = [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "SECURITY.md")]
    paths.extend(sorted((ROOT / "docs").glob("*.md")))
    paths.extend(ROOT / name for name in COMPONENT_DOCUMENTS)
    return paths


def nav_markdown(value) -> set[str]:
    if isinstance(value, str):
        return {value} if value.endswith(".md") else set()
    if isinstance(value, list):
        return set().union(*(nav_markdown(item) for item in value))
    if isinstance(value, dict):
        return set().union(*(nav_markdown(item) for item in value.values()))
    return set()



def test_every_documentation_page_is_in_the_site_navigation():
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    listed = nav_markdown(config["nav"])
    present = {path.name for path in (ROOT / "docs").glob("*.md")}
    assert listed == present


def test_public_documents_do_not_leak_private_or_frozen_study_details():
    forbidden = {
        "personal home path": re.compile(
            r"/home/(?!user(?:name)?(?:/|$))[^/\s]+", re.IGNORECASE
        ),
        "storage path": re.compile(r"/storage/[A-Za-z0-9_.-]+"),
        "full Git commit ID": re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", re.IGNORECASE),
        "placeholder DOI": re.compile(r"(?:10\.\S*(?:TBD|TODO)|softx\.(?:TBD|TODO))", re.IGNORECASE),
    }
    failures = []
    for path in public_documents():
        text = path.read_text(encoding="utf-8")
        for label, pattern in forbidden.items():
            if match := pattern.search(text):
                failures.append(f"{path.relative_to(ROOT)}: {label}: {match.group(0)}")
    assert not failures, "\n".join(failures)


def test_public_resource_guidance_has_no_hardware_eligibility_gate():
    text = "\n".join(path.read_text(encoding="utf-8") for path in public_documents())
    forbidden_claims = (
        r"GPU\s+access\s+is\s+blocked",
        r"cannot run without (?:an? )?(?:NVIDIA )?GPU",
        r"requires? (?:at least )?\d+\s*(?:GB|GiB) (?:of )?(?:RAM|memory)",
        r"minimum (?:supported )?(?:RAM|memory)",
        r"cohort size (?:is|as) (?:a )?(?:hard )?limit",
    )
    for claim in forbidden_claims:
        assert re.search(claim, text, re.IGNORECASE) is None, claim

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "no hardware eligibility gate" in readme
    assert "4-core, 16-GB CPU-only" in readme
    assert "cohort size" in readme


def test_relative_markdown_links_resolve():
    link_pattern = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
    failures = []
    for path in public_documents():
        for raw_target in link_pattern.findall(path.read_text(encoding="utf-8")):
            target = raw_target.strip().split(maxsplit=1)[0].strip("<>")
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            relative = target.split("#", 1)[0]
            if relative and not (path.parent / relative).resolve().exists():
                failures.append(f"{path.relative_to(ROOT)} -> {target}")
    assert not failures, "\n".join(failures)


def test_release_version_is_consistent():
    expected = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    cli = (ROOT / "workflow/lib/neurosnake/cli.py").read_text(encoding="utf-8")

    assert expected == "1.0.0"
    assert pyproject["project"]["version"] == expected
    assert citation["version"] == expected
    assert codemeta["softwareVersion"] == expected
    assert f'VERSION = "{expected}"' in cli


def test_generated_configuration_builder_asset_is_current():
    result = subprocess.run(
        [sys.executable, "workflow/scripts/generate_docs_assets.py", "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
