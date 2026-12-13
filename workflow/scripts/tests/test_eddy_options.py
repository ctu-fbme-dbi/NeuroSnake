"""eddy --initrand: on by default, disabled by dwi_preprocessing.eddy_initrand: false.

Without --initrand eddy selects the voxels for its hyperparameter estimation with an
unseeded random generator, so two runs on the same input differ. --initrand seeds it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake.eddy_options import eddy_options_argument  # noqa: E402

PREPROCESS = ROOT / "workflow/rules_singularity/preprocess"


@pytest.mark.parametrize("preprocessing", [None, {}, {"eddy_initrand": True}])
def test_initrand_is_added_unless_disabled(preprocessing):
    assert eddy_options_argument(" --slm=linear ", preprocessing) == " --slm=linear --initrand "
    assert (
        eddy_options_argument(" --slm=linear --data_is_shelled", preprocessing)
        == " --slm=linear --data_is_shelled --initrand "
    )


def test_disabled_initrand_keeps_the_base_options_exactly():
    disabled = {"eddy_initrand": False}
    assert eddy_options_argument(" --slm=linear ", disabled) == " --slm=linear "
    assert (
        eddy_options_argument(" --slm=linear --data_is_shelled", disabled)
        == " --slm=linear --data_is_shelled"
    )


@pytest.mark.parametrize("value", ["false", "no", 0, 1, None])
def test_a_value_that_is_not_a_boolean_is_refused(value):
    with pytest.raises(ValueError, match="eddy_initrand"):
        eddy_options_argument(" --slm=linear ", {"eddy_initrand": value})


def test_base_options_that_already_seed_eddy_are_refused():
    with pytest.raises(ValueError, match="--initrand"):
        eddy_options_argument(" --slm=linear --initrand=7 ", {})


@pytest.mark.parametrize(
    ("name", "base"),
    [
        ("preprocess_ss.smk", '" --slm=linear "'),
        ("preprocess_ms.smk", '" --slm=linear --data_is_shelled"'),
    ],
)
def test_both_eddy_rules_build_their_options_with_the_helper(name, base):
    source = (PREPROCESS / name).read_text(encoding="utf-8")
    assert f"eddy_options=lambda w: get_eddy_options({base})" in source
    assert '-eddy_options "{params.eddy_options}"' in source
    assert not re.search(r'-eddy_options " --', source)


def test_snakemake_helper_reads_the_preprocessing_block():
    functions = (ROOT / "workflow/rules_singularity/functions.smk").read_text(encoding="utf-8")
    block = functions.split("def get_eddy_options", 1)[1].split("\n\ndef ", 1)[0]
    assert "eddy_options_argument(base_options, config.get('dwi_preprocessing'))" in block
