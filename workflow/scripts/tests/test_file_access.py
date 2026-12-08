from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake.file_access import normalize_shared_output_tree  # noqa: E402


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_shared_output_tree_normalizes_private_atomic_paths(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    child = root / "nested"
    child.mkdir(parents=True, mode=0o700)
    root.chmod(0o700)
    child.chmod(0o700)
    data = child / "result.json"
    data.write_text("{}\n", encoding="utf-8")
    data.chmod(0o600)

    normalize_shared_output_tree(root)

    assert _mode(root) == 0o2770
    assert _mode(child) == 0o2770
    assert _mode(data) == 0o660


def test_shared_output_tree_rejects_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    target = tmp_path / "outside"
    target.write_text("data", encoding="utf-8")
    (root / "link").symlink_to(target)

    with pytest.raises(ValueError, match="contains a symlink"):
        normalize_shared_output_tree(root)
