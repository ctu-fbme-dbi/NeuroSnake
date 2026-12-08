#!/usr/bin/env python3
"""Assert exact job and rendered-command parity for declared scenario groups."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def parity_errors(
    expectations_dir: Path, inventories_dir: Path, commands_dir: Path
) -> list[str]:
    groups: dict[tuple[str, str], list[tuple[str, Path, Path]]] = defaultdict(list)
    for path in sorted(expectations_dir.glob("*.expect.json")):
        expectation = json.loads(path.read_text())
        group = expectation.get("inventory_parity_group")
        if not group:
            continue
        scenario = expectation["scenario"]
        runtime = expectation["runtime"]
        inventory_path = inventories_dir / f"{scenario}.{runtime}.tsv"
        command_path = commands_dir / f"{scenario}.{runtime}.tsv"
        groups[(group, runtime)].append((scenario, inventory_path, command_path))

    errors: list[str] = []
    for (group, runtime), members in sorted(groups.items()):
        if len(members) != 2:
            errors.append(
                f"parity group {group}/{runtime} requires exactly 2 members, "
                f"observed {len(members)}"
            )
            continue
        missing = [
            str(path)
            for _, inventory_path, command_path in members
            for path in (inventory_path, command_path)
            if not path.is_file()
        ]
        if missing:
            errors.append(
                f"parity group {group}/{runtime} missing inventories: {missing}"
            )
            continue
        (
            (left_name, left_inventory, left_commands),
            (
                right_name,
                right_inventory,
                right_commands,
            ),
        ) = members
        for evidence, left_path, right_path in (
            ("job inventory", left_inventory, right_inventory),
            ("command inventory", left_commands, right_commands),
        ):
            if left_path.read_text() != right_path.read_text():
                errors.append(
                    f"parity group {group}/{runtime} {evidence} differs: "
                    f"{left_name} != {right_name}"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expectations-dir", type=Path, required=True)
    parser.add_argument("--inventories-dir", type=Path, required=True)
    parser.add_argument("--commands-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    errors = parity_errors(
        args.expectations_dir, args.inventories_dir, args.commands_dir
    )
    if errors:
        print("FAIL inventory parity")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("PASS job/command inventory parity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
