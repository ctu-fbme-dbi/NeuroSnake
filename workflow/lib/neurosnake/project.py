"""Project-root discovery for the installed CLI and checkout-bound workflow."""

from __future__ import annotations

import os
from pathlib import Path

from .errors import ConfigError


def _is_project_root(path: Path) -> bool:
    return (path / "workflow/NeuroSnake.smk").is_file() and (
        path / "workflow/configs"
    ).is_dir()


def discover_project_root(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    environment_root = os.environ.get("NEUROSNAKE_ROOT", "").strip()
    if environment_root:
        candidates.append(Path(environment_root))
    candidates.extend([Path.cwd(), Path(__file__).resolve().parents[3]])

    visited: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        for path in (candidate, *candidate.parents):
            if path in visited:
                continue
            visited.add(path)
            if _is_project_root(path):
                return path
    raise ConfigError(
        "PROJECT_ROOT_NOT_FOUND",
        "Could not locate a NeuroSnake checkout containing workflow/NeuroSnake.smk.",
        hint="Run from a checkout, set NEUROSNAKE_ROOT, or pass --project-root.",
    )
