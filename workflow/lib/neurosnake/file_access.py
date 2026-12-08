"""Permission normalization for immutable outputs on shared HPC storage."""

from __future__ import annotations

import stat
from pathlib import Path


def normalize_shared_output_tree(root: str | Path) -> None:
    """Make a private temporary data tree group-readable before publication."""

    base = Path(root)
    paths = [base, *base.rglob("*")]
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"shared output tree contains a symlink: {path}")
        mode = stat.S_IMODE(path.stat().st_mode)
        if path.is_dir():
            path.chmod((mode | 0o2770) & ~0o007)
        elif path.is_file():
            path.chmod((mode | 0o660) & ~0o007)
        else:
            raise ValueError(f"shared output tree contains a special file: {path}")
