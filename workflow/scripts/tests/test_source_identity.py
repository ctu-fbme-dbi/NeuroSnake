import os
import subprocess
import sys
from pathlib import Path

import pytest


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.source_identity import (  # noqa: E402
    SourceIdentityError,
    is_checkout_root,
    read_release_version,
)


def _git(repo, *arguments):
    return subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _init_checkout(path):
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "test")
    (path / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    _git(path, "add", "VERSION")
    _git(path, "commit", "-q", "-m", "init")
    return path


def _fake_git(bin_dir, stderr, status):
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "git"
    script.write_text(
        f"#!/bin/sh\necho '{stderr}' >&2\nexit {status}\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return bin_dir


def test_checkout_root_is_its_own_work_tree(tmp_path):
    repo = _init_checkout(tmp_path / "repo")

    assert is_checkout_root(repo) is True


def test_tree_without_git_entry_is_not_a_checkout_even_when_git_is_missing(tmp_path, monkeypatch):
    plain = tmp_path / "archive"
    plain.mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "no-git-here"))

    assert is_checkout_root(plain) is False


def test_git_entry_that_git_cannot_read_is_an_error_with_git_stderr(tmp_path):
    broken = tmp_path / "broken"
    (broken / ".git").mkdir(parents=True)

    with pytest.raises(SourceIdentityError, match="not a git repository"):
        is_checkout_root(broken)


def test_git_entry_with_git_failing_for_ownership_raises_with_its_stderr(tmp_path, monkeypatch):
    repo = _init_checkout(tmp_path / "repo")
    bin_dir = _fake_git(
        tmp_path / "bin", "fatal: detected dubious ownership in repository", 128
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(SourceIdentityError, match="detected dubious ownership"):
        is_checkout_root(repo)


def test_git_entry_with_no_git_binary_is_an_error(tmp_path, monkeypatch):
    repo = _init_checkout(tmp_path / "repo")
    monkeypatch.setenv("PATH", str(tmp_path / "no-git-here"))

    with pytest.raises(SourceIdentityError, match="cannot run git"):
        is_checkout_root(repo)


def test_symlink_to_a_checkout_root_is_the_checkout_root(tmp_path):
    repo = _init_checkout(tmp_path / "repo")
    link = tmp_path / "link"
    link.symlink_to(repo, target_is_directory=True)

    assert is_checkout_root(link) is True


def test_symlink_to_a_subdirectory_of_a_checkout_is_not_its_root(tmp_path):
    outer = _init_checkout(tmp_path / "outer")
    (outer / "inner").mkdir()
    link = tmp_path / "link"
    link.symlink_to(outer / "inner", target_is_directory=True)

    assert is_checkout_root(link) is False


def test_directory_inside_a_worktree_is_not_a_checkout_root(tmp_path):
    outer = _init_checkout(tmp_path / "outer")
    worktree = tmp_path / "worktree"
    _git(outer, "worktree", "add", "-q", "--detach", str(worktree))
    assert (worktree / ".git").is_file()
    (worktree / "unpacked").mkdir()

    assert is_checkout_root(worktree) is True
    assert is_checkout_root(worktree / "unpacked") is False


def test_release_version_is_read_and_stripped(tmp_path):
    (tmp_path / "VERSION").write_text("2.0.1\n", encoding="utf-8")

    assert read_release_version(tmp_path) == "2.0.1"


@pytest.mark.parametrize("content", [None, "  \n"])
def test_missing_or_empty_release_version_is_an_error(tmp_path, content):
    if content is not None:
        (tmp_path / "VERSION").write_text(content, encoding="utf-8")

    with pytest.raises(SourceIdentityError, match="VERSION"):
        read_release_version(tmp_path)
