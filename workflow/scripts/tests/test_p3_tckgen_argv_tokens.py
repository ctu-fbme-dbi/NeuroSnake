"""Weighted P3 tckgen argv must match the seal's frozen contract token-for-token.

Regression: the typed RunSpec resolves tckgen numbers as
floats (angle 45 -> 45.0), so a rule formatting them from config wrote
``-angle 45.0`` into the TCK header while the contract expects ``-angle 45``;
the fail-closed seal then correctly refused the bundle.
"""
import pytest
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))
from neurosnake.p3_maps import P3_TCKGEN_PARAMETERS, p3_tckgen_argv_token  # noqa: E402

RULES = {
    ROOT / "workflow/rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_ct.smk":
        "tckgen_composite_mrtrix_ct_competitive_weighted",
    ROOT / "workflow/rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_st.smk":
        "tckgen_single_target_mrtrix_st_competitive_weighted",
}
NUMERIC_PARAMS = ("tckgen_algo", "spv", "step", "angle", "minlength", "maxlength", "cutoff")


def test_token_is_independent_of_typed_float_resolution():
    assert p3_tckgen_argv_token("angle") == "45"
    assert p3_tckgen_argv_token("minlength") == "10"
    assert p3_tckgen_argv_token("maxlength") == "200"
    assert p3_tckgen_argv_token("step") == "0.5"
    assert p3_tckgen_argv_token("cutoff") == "0.05"
    assert p3_tckgen_argv_token("spv") == "5000"
    assert p3_tckgen_argv_token("algorithm") == "iFOD2"
    for name, value in P3_TCKGEN_PARAMETERS.items():
        assert p3_tckgen_argv_token(name) == str(value)


def test_weighted_rules_take_tckgen_tokens_from_the_frozen_contract():
    for path, rule in RULES.items():
        text = path.read_text()
        block = text.split(f"rule {rule}:", 1)[1].split("\nrule ", 1)[0]
        for param in NUMERIC_PARAMS:
            line = re.search(rf"^\s+{param}=(.+)$", block, re.M)
            assert line, (rule, param)
            assert "p3_tckgen_argv_token(" in line.group(1), (rule, param, line.group(1))


def test_numerically_different_config_value_still_fails_closed():
    import pytest
    assert p3_tckgen_argv_token("angle", 45.0) == "45"
    with pytest.raises(ValueError, match="frozen contract"):
        p3_tckgen_argv_token("angle", 46)


def test_thread_guard_refuses_a_granted_count_below_the_frozen_threads():
    import subprocess

    from neurosnake.p3_maps import p3_tckgen_cores_error, p3_tckgen_thread_guard

    guard = p3_tckgen_thread_guard()
    granted_ok = subprocess.run(
        ["bash", "-c", f"set -euo pipefail; p3_granted_threads=18; {guard}"],
        capture_output=True, text=True,
    )
    assert granted_ok.returncode == 0, granted_ok.stderr

    refused = subprocess.run(
        ["bash", "-c", f"p3_granted_threads=14; {guard}"],
        capture_output=True, text=True,
    )
    message = (
        "P3 tckgen needs exactly 18 threads but Snakemake granted 14; "
        "run with --cores >= 18 (cluster: --cpus >= 20)"
    )
    assert refused.returncode == 1
    assert refused.stderr.strip() == message
    assert p3_tckgen_cores_error(14) == message
    assert p3_tckgen_cores_error(18) is None


def test_weighted_rules_guard_threads_before_any_work():
    for path, rule in RULES.items():
        text = path.read_text()
        block = text.split(f"rule {rule}:", 1)[1].split("\nrule ", 1)[0]
        assert "p3_thread_guard=p3_tckgen_thread_guard()" in block, rule
        assert "p3_granted_threads={threads}" in block, rule
        shell = block.split("shell:", 1)[1]
        guard_at = shell.index("{params.p3_thread_guard}")
        assert guard_at < shell.index("source {params.env_file_setter}"), rule


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"tckgen": {"profile": "p3_native_union_stop"}, "WTA_tractography": {"engines": {"mrtrix": {"enabled": True}}}}, 18),
        ({"tckgen": {"profile": "p3_native_union_stop"}, "WTA_tractography": {"engines": {"mrtrix": True}}}, 18),
        ({"tckgen": {"profile": "p3_native_union_stop"}, "WTA_tractography": {"engines": {"mrtrix": {}}}}, 18),
        ({"tckgen": {"profile": "legacy_act"}, "WTA_tractography": {"engines": {"mrtrix": {"enabled": True}}}}, None),
        ({"WTA_tractography": {"engines": {"mrtrix": {"enabled": True}}}}, None),
        ({"tckgen": {"profile": "p3_native_union_stop"}, "WTA_tractography": {"engines": {"mrtrix": False}}}, None),
        ({"tckgen": {"profile": "p3_native_union_stop"}, "WTA_tractography": {"engines": {"mrtrix": {"enabled": False}}}}, None),
        ({"tckgen": {"profile": "p3_native_union_stop"}, "WTA_tractography": {"engines": {"fsl": {"enabled": True}}}}, None),
        ({"tckgen": {"profile": "p3_native_union_stop"}}, None),
    ],
)
def test_threads_required_only_for_enabled_native_p3_mrtrix(config, expected):
    from neurosnake.p3_maps import p3_tckgen_threads_required

    assert p3_tckgen_threads_required(config) == expected
