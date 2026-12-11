#!/usr/bin/env python3
"""Fill the placeholders of config_demo*.yaml and check that the result parses as YAML.

Each value is escaped as the body of a JSON string, so quotes, backslashes and
other special characters stay inside the double-quoted scalars of the template.
All placeholders are replaced in one pass, so a value cannot introduce another
placeholder.

Usage: render_config.py TEMPLATE OUTPUT NAME=VALUE...
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

PLACEHOLDERS = ("DEMO_DIR", "DEMO_OUTPUT", "CONTAINER_RUNTIME", "NEUROSNAKE_ROOT")
# Required only when the template uses them. IMAGE_<ROLE> is the image file of
# one demo role (see container_set.py).
OPTIONAL_PLACEHOLDERS = (
    "IMAGE_FSL",
    "IMAGE_ANTS",
    "IMAGE_BASH_PYTHON",
    "IMAGE_MRTRIX_WITH_FSL",
    "IMAGE_MRTRIX_WITH_ANTS",
    "IMAGE_FREESURFER_FSL_ANTS",
    "SYNTHMORPH_SIF",
    "FS_LICENSE_PATH",
)
ALL_PLACEHOLDERS = (*PLACEHOLDERS, *OPTIONAL_PLACEHOLDERS)


def render(template: str, values: dict[str, str]) -> str:
    missing = [name for name in PLACEHOLDERS if name not in values]
    missing += [name for name in OPTIONAL_PLACEHOLDERS if name in template and name not in values]
    if missing:
        raise ValueError(f"no value for placeholder(s): {', '.join(missing)}")
    escaped = {name: json.dumps(values[name])[1:-1] for name in ALL_PLACEHOLDERS if name in values}
    ordered_names = sorted(escaped, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(name) for name in ordered_names))
    return pattern.sub(lambda match: escaped[match.group(0)], template)


def parse_pairs(pairs: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep or not name:
            raise ValueError(f"expected NAME=VALUE, got {pair!r}")
        if name not in ALL_PLACEHOLDERS:
            raise ValueError(f"unknown placeholder {name!r}")
        if name in values:
            raise ValueError(f"repeated placeholder {name!r}")
        values[name] = value
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pairs", nargs="+", metavar="NAME=VALUE")
    args = parser.parse_args(argv)

    try:
        values = parse_pairs(args.pairs)
        text = render(args.template.read_text(encoding="utf-8"), values)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    try:
        yaml.safe_load(text)
    except yaml.YAMLError as error:
        print(f"ERROR: rendered config is not valid YAML: {error}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
