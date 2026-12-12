"""recon-all -i refuses a subject directory that already exists.

Snakemake creates the parent directories of a job's declared outputs before the job
starts, so the FreeSurfer subject directory of
prepare_freesurfer_reconstruction_for_thalamic_nuclei exists (empty) when recon-all
runs. The rule removes that empty tree first and never deletes a file.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake.freesurfer_recon import (  # noqa: E402
    FreeSurferSubjectNotEmpty,
    clear_pre_created_subject_dir,
)

RULE_FILE = ROOT / "workflow/rules_singularity/validation/thalamic_nuclei.smk"


def _pre_created_tree(subjects_dir: Path) -> Path:
    subject_dir = subjects_dir / "sub01"
    for relative in ("mri/transforms", "scripts", "stats"):
        (subject_dir / relative).mkdir(parents=True)
    return subject_dir


def test_removes_a_tree_of_empty_directories(tmp_path):
    subject_dir = _pre_created_tree(tmp_path)

    clear_pre_created_subject_dir(subject_dir)

    assert not subject_dir.exists()
    assert tmp_path.is_dir()


def test_missing_subject_directory_is_left_missing(tmp_path):
    subject_dir = tmp_path / "sub01"

    clear_pre_created_subject_dir(subject_dir)

    assert not subject_dir.exists()


def test_refuses_a_directory_that_holds_a_file(tmp_path):
    subject_dir = _pre_created_tree(tmp_path)
    earlier = subject_dir / "mri" / "orig" / "001.mgz"
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(b"earlier reconstruction")

    with pytest.raises(FreeSurferSubjectNotEmpty, match="001.mgz"):
        clear_pre_created_subject_dir(subject_dir)

    assert earlier.read_bytes() == b"earlier reconstruction"


def test_refuses_a_symlink_without_following_it(tmp_path):
    subject_dir = _pre_created_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep\n")
    (subject_dir / "surf").symlink_to(outside, target_is_directory=True)

    with pytest.raises(FreeSurferSubjectNotEmpty, match="surf"):
        clear_pre_created_subject_dir(subject_dir)

    assert (outside / "keep.txt").read_text() == "keep\n"


def _prepare_rule_run_block() -> str:
    text = RULE_FILE.read_text(encoding="utf-8")
    start = text.index("rule prepare_freesurfer_reconstruction_for_thalamic_nuclei:")
    end = text.index("\nrule ", start + 1)
    rule = text[start:end]
    return rule[rule.index("    run:"):]


def test_run_mode_clears_the_subject_directory_before_recon_all():
    block = _prepare_rule_run_block()
    recon = block.index("recon-all -sd")
    clear = block.index("clear_pre_created_subject_dir(")

    assert clear < recon
    assert not re.search(r"os\.makedirs", block[:recon])
