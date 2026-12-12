"""Preparing the FreeSurfer subject directory for a new recon-all run.

``recon-all -i`` exits with "You are trying to re-run an existing subject" when the
subject directory exists at all. Snakemake creates the parent directories of a job's
declared outputs before the job starts, so a rule whose outputs live inside the subject
directory always finds it present. Those directories are empty; this module removes
them, and refuses (without deleting anything) when the tree holds any file or link.
"""

from __future__ import annotations

import os
from pathlib import Path


class FreeSurferSubjectNotEmpty(RuntimeError):
    """The subject directory holds files from an earlier run."""


def clear_pre_created_subject_dir(subject_dir: str | os.PathLike[str]) -> None:
    """Remove ``subject_dir`` if it is a tree of empty directories.

    A missing directory is left missing. Anything other than a directory (a file, a
    symlink to a file or a directory) stops the call with FreeSurferSubjectNotEmpty;
    symlinks are never followed and nothing is deleted in that case.
    """
    root = Path(subject_dir)
    if not root.exists() and not root.is_symlink():
        return
    if root.is_symlink() or not root.is_dir():
        raise FreeSurferSubjectNotEmpty(
            f"{root} is not a plain directory; remove it before rerunning recon-all."
        )
    directories = []
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        entries = [Path(current, name) for name in filenames]
        entries += [Path(current, name) for name in dirnames if Path(current, name).is_symlink()]
        if entries:
            raise FreeSurferSubjectNotEmpty(
                f"FreeSurfer subject directory {root} already holds {sorted(entries)[0]}; "
                "remove the subject directory to rerun recon-all."
            )
        directories.append(Path(current))
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        directory.rmdir()
