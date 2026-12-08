"""Stage a study's persistent paths into cluster job scratch.

``build_plan`` is pure: it reads the filesystem and returns the rewritten config and the
roots to copy. ``stage`` performs the copies. ``python -m neurosnake.cluster_staging`` runs both.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

import yaml

PLACEHOLDER = "/<path_to_scratch>/"
RESERVED_DATA_NAMES = frozenset({"input", "output"})


class StagingError(ValueError):
    """One or more staging problems; the message lists all of them."""


@dataclass(frozen=True)
class StagedRoot:
    key: str
    source: str
    destination: str
    kind: str


@dataclass(frozen=True)
class StagingPlan:
    roots: tuple[StagedRoot, ...]
    subjects: tuple[str, ...]
    output_destination: str
    config: dict


def _leaves(node: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(node, Mapping):
        for name, child in node.items():
            yield from _leaves(child, f"{prefix}.{name}" if prefix else str(name))
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from _leaves(child, f"{prefix}[{index}]")
    else:
        yield prefix, node


def _map_leaves(node: Any, fn: Callable[[str, Any], Any], prefix: str = "") -> Any:
    if isinstance(node, Mapping):
        return {
            name: _map_leaves(child, fn, f"{prefix}.{name}" if prefix else str(name))
            for name, child in node.items()
        }
    if isinstance(node, list):
        return [_map_leaves(child, fn, f"{prefix}[{index}]") for index, child in enumerate(node)]
    return fn(prefix, node)


def _under(path: PurePath, root: PurePath) -> bool:
    return path == root or root in path.parents


def _is_absolute_str(value: Any) -> bool:
    return isinstance(value, str) and PurePath(value).is_absolute()


def _unique_name(base: str, used: set[str]) -> str:
    name, n = base, 2
    while name in used:
        name = f"{base}_{n}"
        n += 1
    return name


def _valid_subject(name: Any) -> bool:
    return isinstance(name, str) and name not in ("", ".", "..") and "/" not in name


def _rewrite(value: str, mapping: Sequence[tuple[PurePath, Path]]) -> str:
    path = PurePath(value)
    best_src, best_dst = max(
        (pair for pair in mapping if _under(path, pair[0])),
        key=lambda pair: len(pair[0].parts),
    )
    return str(best_dst / path.relative_to(best_src))


CONTAINER_SUFFIXES = (".sif", ".simg", ".img")


def _is_container_key(key: str, value: str) -> bool:
    """`singularity.*` image entries; other entries there (licence, env script) are ordinary paths."""
    in_block = key == "singularity" or key.startswith("singularity.")
    return in_block and ("://" in value or value.endswith(CONTAINER_SUFFIXES))


def build_plan(config: Mapping, subjects: Sequence[str], scratch: Path, checkout: Path) -> StagingPlan:
    if not isinstance(config, Mapping):
        raise StagingError("config must be a mapping")

    scratch_root = Path(os.path.abspath(scratch))
    checkout_src = os.path.abspath(checkout)
    subject_names = tuple(subjects)
    problems: list[str] = []

    for key, value in _leaves(config):
        if not isinstance(value, str):
            continue
        if PLACEHOLDER in value:
            problems.append(
                f"scratch placeholders are not supported; give persistent paths (key: {key})"
            )
        elif _is_absolute_str(value) and any(part in (".", "..") for part in value.split("/")):
            problems.append(f"{key}: absolute path has a '.' or '..' component: {value}")

    if not subject_names:
        problems.append("no subjects selected")
    if len(set(subject_names)) != len(subject_names):
        problems.append("duplicate subjects selected")
    invalid = [s for s in subject_names if not _valid_subject(s)]
    if invalid:
        problems.append(f"invalid subject names: {', '.join(map(str, invalid))}")

    input_src = config.get("input_path")
    output_src = config.get("output_path")
    for key, value in (("input_path", input_src), ("output_path", output_src)):
        if not _is_absolute_str(value):
            problems.append(f"{key} is required and must be an absolute path")

    special_roots: list[StagedRoot] = []
    if Path(checkout_src).is_dir():
        special_roots.append(
            StagedRoot("checkout", checkout_src, str(scratch_root / "NeuroSnake"), "checkout")
        )
    else:
        problems.append(f"checkout is not a directory: {checkout_src}")
    if _is_absolute_str(input_src):
        special_roots.append(
            StagedRoot("input_path", input_src, str(scratch_root / "Data/input"), "input")
        )
        if not Path(input_src).is_dir():
            problems.append(f"input_path is not a directory: {input_src}")
        else:
            missing = [
                s for s in subject_names
                if _valid_subject(s) and not (Path(input_src) / s).is_dir()
            ]
            if missing:
                problems.append(
                    f"subject folders missing under input_path: {', '.join(missing)}"
                )
    if _is_absolute_str(output_src):
        special_roots.append(
            StagedRoot("output_path", output_src, str(scratch_root / "Data/output"), "output")
        )
    special_map = [(PurePath(r.source), Path(r.destination)) for r in special_roots]

    containers: list[tuple[str, str]] = []
    generics: dict[str, tuple[str, str]] = {}
    for key, value in _leaves(config):
        if not isinstance(value, str) or PLACEHOLDER in value:
            continue
        if _is_container_key(key, value):
            if "://" in value or not PurePath(value).is_absolute():
                continue
            if not Path(value).exists():
                problems.append(f"{key}: container not found: {value}")
            elif not Path(value).is_file():
                problems.append(f"{key}: container is not a file: {value}")
            else:
                containers.append((key, value))
            continue
        path = PurePath(value)
        if not path.is_absolute():
            continue
        outer = next((r.key for r in special_roots if _under(PurePath(r.source), path)), None)
        if outer is not None and key not in ("input_path", "output_path"):
            problems.append(f"{key}: generic root {value} is an ancestor of or equal to {outer}")
            continue
        if any(_under(path, src) for src, _ in special_map):
            continue
        if "{" in value:
            problems.append(f"{key}: templated path outside input_path, output_path or checkout: {value}")
            continue
        if path.parent == path:
            problems.append(f"{key}: the filesystem root cannot be staged")
            continue
        if not Path(value).exists():
            problems.append(f"{key}: path does not exist: {value}")
            continue
        generics.setdefault(str(path), (key, "directory" if Path(value).is_dir() else "file"))

    if problems:
        raise StagingError("\n".join(problems))

    generic_paths = {source: PurePath(source) for source in generics}
    kept: list[StagedRoot] = []
    used = set(RESERVED_DATA_NAMES)
    data_dir = scratch_root / "Data"
    for source, (key, kind) in generics.items():
        path = generic_paths[source]
        if any(other != path and _under(path, other) for other in generic_paths.values()):
            continue
        name = _unique_name(path.name, used)
        used.add(name)
        kept.append(StagedRoot(key, source, str(data_dir / name), kind))

    # Images stay at their persistent path: they are read only, and frozen provenance
    # writers refuse a symlinked input.
    container_roots: list[StagedRoot] = []
    seen_containers: set[str] = set()
    for key, source in containers:
        if source in seen_containers:
            continue
        seen_containers.add(source)
        container_roots.append(StagedRoot(key, source, source, "container"))

    all_roots = [*special_roots, *kept, *container_roots]
    rewrite_map = [(PurePath(r.source), Path(r.destination)) for r in special_roots + kept]
    container_sources = {r.source for r in container_roots}

    def rewrite_leaf(key: str, value: Any) -> Any:
        if not isinstance(value, str) or PLACEHOLDER in value:
            return value
        if value in container_sources and _is_container_key(key, value):
            return value
        if _is_absolute_str(value) and any(_under(PurePath(value), src) for src, _ in rewrite_map):
            return _rewrite(value, rewrite_map)
        return value

    new_config = _map_leaves(config, rewrite_leaf)
    runtime = new_config.get("runtime")
    new_config["runtime"] = {**(runtime if isinstance(runtime, Mapping) else {}), "mode": "cluster"}
    pipeline = new_config.get("pipeline_settings")
    new_config["pipeline_settings"] = {
        **(pipeline if isinstance(pipeline, Mapping) else {}),
        "subjects": list(subject_names),
    }

    return StagingPlan(
        roots=tuple(all_roots),
        subjects=subject_names,
        output_destination=output_src,
        config=new_config,
    )


@contextmanager
def _staging_root(root: StagedRoot) -> Iterator[None]:
    try:
        yield
    except (OSError, shutil.Error) as exc:
        detail = " ".join(str(exc).split())
        raise StagingError(f"staging {root.key} from {root.source} failed: {detail}") from exc


def _copy_root(root: StagedRoot) -> None:
    src, dst = Path(root.source), Path(root.destination)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if root.kind == "directory":
        shutil.copytree(src, dst, symlinks=False)
    elif root.kind == "file":
        shutil.copy2(src, dst)


def stage(plan: StagingPlan, *, copy_subjects: bool) -> None:
    input_root = next(r for r in plan.roots if r.kind == "input")
    output_root = next(r for r in plan.roots if r.kind == "output")

    for root in plan.roots:
        if root.kind in ("checkout", "input", "output", "container"):
            continue
        with _staging_root(root):
            _copy_root(root)

    input_dir = Path(input_root.destination)
    with _staging_root(input_root):
        input_dir.mkdir(parents=True, exist_ok=True)
        if copy_subjects:
            for subject in plan.subjects:
                shutil.copytree(
                    Path(input_root.source) / subject, input_dir / subject, symlinks=False
                )
    with _staging_root(output_root):
        Path(output_root.destination).mkdir(parents=True, exist_ok=True)


def _parse_subjects(text: str) -> list[str]:
    return [s for s in re.split(r"[\s,]+", text) if s]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m neurosnake.cluster_staging",
        description="Plan and stage a study's persistent paths into cluster job scratch.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--subjects", required=True, help="space or comma separated")
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--plan-json", required=True, type=Path)
    parser.add_argument("--no-copy-subjects", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        config = yaml.safe_load(args.config.read_text())
        plan = build_plan(config, _parse_subjects(args.subjects), args.scratch, args.checkout)
    except (StagingError, OSError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(yaml.safe_dump(plan.config, sort_keys=False))
    plan_doc = {
        "subjects": list(plan.subjects),
        "output_destination": plan.output_destination,
        "roots": [
            {"key": r.key, "source": r.source, "destination": r.destination, "kind": r.kind}
            for r in plan.roots
        ],
    }
    args.plan_json.parent.mkdir(parents=True, exist_ok=True)
    args.plan_json.write_text(json.dumps(plan_doc, indent=2) + "\n")

    if not args.dry_run:
        try:
            stage(plan, copy_subjects=not args.no_copy_subjects)
        except StagingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
