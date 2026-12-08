"""Durable run-attempt records used by ``run`` and ``report``."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from .errors import ReportError

RECORD_DIR = ".neurosnake"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_attempt(output_path: str | Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = Path(output_path).expanduser().resolve() / RECORD_DIR / "attempts" / f"{stamp}-{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_yaml(path: Path, value: Any) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def find_attempt(output_path: str | Path, attempt: str | Path | None = None) -> Path:
    if attempt:
        path = Path(attempt).expanduser()
        if not path.is_absolute():
            path = Path(output_path).expanduser() / RECORD_DIR / "attempts" / path
        path = path.resolve()
        if not path.is_dir():
            raise ReportError("REPORT_ATTEMPT_NOT_FOUND", "Run attempt does not exist.", path=str(path))
        return path
    root = Path(output_path).expanduser() / RECORD_DIR / "attempts"
    candidates = sorted(path for path in root.glob("*") if path.is_dir()) if root.is_dir() else []
    if not candidates:
        raise ReportError("REPORT_ATTEMPT_NOT_FOUND", "No recorded NeuroSnake attempts were found.", path=str(root))
    return candidates[-1]
