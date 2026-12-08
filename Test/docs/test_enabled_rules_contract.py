"""Keep the deprecated stage-selector alias out of active repository guidance."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TOKEN = re.compile(r"\benabled_rules\b")
TEXT_SUFFIXES = {
    ".json",
    ".md",
    ".mjs",
    ".py",
    ".sh",
    ".smk",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}

# Generated output, caches and local datasets are not repository source.
IGNORED_PARTS = {
    ".cache",
    ".git",
    ".nv",
    ".pytest_cache",
    ".ruff_cache",
    ".snakemake",
    "Data",
    "HCP",
    "__pycache__",
    "logs",
    "site",
}

# Whole-file exceptions are deliberately narrow: the normalization helper,
# focused compatibility tests, this lint's own fixture, and explicit historical
# documentation. A normal generator scenario is intentionally absent.
WHOLE_FILE_ALLOWLIST = {
    "Test/docs/fixtures/enabled_rules_contract/invalid_active_example.yaml",
    "Test/docs/test_enabled_rules_contract.py",
    "workflow/scripts/config_stage_selector.py",
    "workflow/scripts/tests/test_compose_config.py",
    "workflow/scripts/tests/test_config_stage_selector.py",
    "workflow/lib/neurosnake/config.py",
    "workflow/scripts/tests/test_run_spec_cli.py",
}

# Explicit deprecation/migration prose is allowed wherever it occurs. These
# expressions require negative or migration language; a prescriptive example
# such as ``enabled_rules: [preprocess]`` does not match.
DEPRECATION_CONTEXT_ALLOWLIST = (
    re.compile(r"\bdeprecated\b", re.IGNORECASE),
    re.compile(r"\bdeprecation\b", re.IGNORECASE),
    re.compile(r"\benabled_rules\b.{0,120}\brenam(?:e|ed|ing)\b", re.IGNORECASE),
    re.compile(r"\brenam(?:e|ed|ing)\b.{0,120}\benabled_rules\b", re.IGNORECASE),
    re.compile(r"\b(?:do not|must not|never)\b.{0,120}\benabled_rules\b", re.IGNORECASE),
    re.compile(
        r"\benabled_rules\b.{0,120}\b(?:ignored|removed|no longer|must not)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignored|no longer)\b.{0,120}\benabled_rules\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\benabled_rules\b.{0,120}\bnormalized\b.{0,80}\bwarning\b",
        re.IGNORECASE,
    ),
    re.compile(r"\brejects? prescriptive\b.{0,120}\benabled_rules\b", re.IGNORECASE),
)

# These path-specific contexts implement the one frozen compatibility scenario.
# Keeping exact expressions here prevents a blanket exemption for the active
# generator or current design docs.
PATH_CONTEXT_ALLOWLIST = {
    "Test/dryruns/test_dryrun_harness.py": (
        re.compile(r"legacy_enabled_rules_compat"),
        re.compile(r'assert "enabled_rules" not in normal'),
        re.compile(r'compatibility\["enabled_rules"\]'),
    ),
    "Test/dryruns/generate_dryrun_matrix.py": (
        re.compile(r'^\s*config\.pop\("enabled_rules", None\)\s*$'),
        re.compile(
            r'^\s*config\["enabled_rules"\]\s*=\s*config\.pop\("enabled_stages"\)\s*$'
        ),
    ),
}


def _whole_file_allowed(relative_path: str) -> bool:
    return relative_path in WHOLE_FILE_ALLOWLIST


def _line_allowed(relative_path: str, line: str) -> bool:
    if any(pattern.search(line) for pattern in DEPRECATION_CONTEXT_ALLOWLIST):
        return True
    return any(
        pattern.search(line)
        for pattern in PATH_CONTEXT_ALLOWLIST.get(relative_path, ())
    )


def find_violations(path: Path, *, relative_path: str) -> list[tuple[int, str]]:
    """Return non-allowlisted alias occurrences in one text source file."""

    if _whole_file_allowed(relative_path):
        return []
    violations = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(),
        start=1,
    ):
        if TOKEN.search(line) and not _line_allowed(relative_path, line):
            violations.append((line_number, line.strip()))
    return violations


def _repository_text_files():
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(ROOT)
        if any(part in IGNORED_PARTS for part in relative.parts):
            continue
        yield path, relative.as_posix()


def test_active_repository_surfaces_do_not_prescribe_deprecated_selector():
    violations = []
    for path, relative_path in _repository_text_files():
        for line_number, line in find_violations(path, relative_path=relative_path):
            violations.append(f"{relative_path}:{line_number}: {line}")

    assert not violations, (
        "Active repository surfaces must use enabled_stages. The deprecated alias "
        "is allowed only in the explicit compatibility/deprecation/archive "
        "allowlist:\n" + "\n".join(violations)
    )


def test_regression_fixture_is_caught_as_a_new_active_example():
    fixture = (
        ROOT
        / "Test/docs/fixtures/enabled_rules_contract/invalid_active_example.yaml"
    )
    violations = find_violations(
        fixture,
        relative_path="docs/examples/new-active-config.yaml",
    )
    assert violations == [(2, "enabled_rules:")]
