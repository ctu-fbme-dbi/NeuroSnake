"""Release version and git checkout state of a project tree.

Standard library only: run identity and the traversal route both import it.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


class SourceIdentityError(ValueError):
    """The source identity of a project tree cannot be established."""


def read_release_version(root: Path) -> str:
    """Return the release version named by ``root/VERSION``."""
    try:
        version = (Path(root) / "VERSION").read_text(encoding="utf-8").strip()
    except OSError as error:
        raise SourceIdentityError(f"cannot read VERSION in {root}: {error}") from error
    if not version:
        raise SourceIdentityError(f"VERSION in {root} is empty")
    return version


def is_checkout_root(repo: Path) -> bool:
    """True when ``repo`` is the top level of its own git work tree.

    A checkout root always has a ``.git`` entry, so a tree without one is not a
    checkout whatever git reports about an enclosing repository. A tree with one
    must be answered by git: if git fails, the state is unknown and an error is
    raised rather than recording the tree as an archive. A ``.git`` entry whose
    work tree is an enclosing directory also means "not a checkout root".
    """
    repo = Path(repo)
    if not os.path.lexists(repo / ".git"):
        return False
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise SourceIdentityError(f"cannot run git to inspect {repo}: {error}") from error
    if completed.returncode != 0:
        raise SourceIdentityError(
            f"git cannot read the checkout at {repo}: {completed.stderr.strip()}"
        )
    return Path(completed.stdout.strip()).resolve() == repo.resolve()
