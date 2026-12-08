#!/usr/bin/env python3
"""Regenerate documentation assets from maintained NeuroSnake YAML sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
DESTINATION = ROOT / "docs/assets/config-builder-templates.json"


def public_yaml(directories: tuple[str, ...]) -> dict[str, str]:
    """Map each public overlay stem to its path. Frozen validation presets are left out."""
    found: dict[str, str] = {}
    for directory in directories:
        for path in sorted((ROOT / directory).glob("*.yaml")):
            if "softwarex" in path.stem:
                continue
            if path.stem in found:
                raise ValueError(f"duplicate overlay name {path.stem!r}")
            found[path.stem] = path.relative_to(ROOT).as_posix()
    return found


SOURCES = {
    "base": "workflow/configs/base.yaml",
    "resources": "workflow/configs/resources.yaml",
    "environment": "workflow/configs/environments/wsl.yaml",
    "datasets": public_yaml(("workflow/configs/datasets",)),
    "combos": public_yaml(("workflow/configs/combos", "workflow/configs/defaults")),
}


def load_yaml(relative: str) -> dict:
    payload = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a YAML mapping in {relative}")
    return payload


def build_payload() -> dict:
    datasets = {name: load_yaml(path) for name, path in SOURCES["datasets"].items()}
    combos = {name: load_yaml(path) for name, path in SOURCES["combos"].items()}
    return {
        "version": 1,
        "sources": SOURCES,
        "base": load_yaml(SOURCES["base"]),
        "resources": load_yaml(SOURCES["resources"]),
        "environment": load_yaml(SOURCES["environment"]),
        "datasets": datasets,
        "combos": combos,
    }


def render() -> str:
    return json.dumps(build_payload(), indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed asset differs from maintained YAML",
    )
    args = parser.parse_args()
    expected = render()
    if args.check:
        if not DESTINATION.exists() or DESTINATION.read_text(encoding="utf-8") != expected:
            parser.error(
                "docs asset is stale; run workflow/scripts/generate_docs_assets.py"
            )
        return 0
    DESTINATION.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
