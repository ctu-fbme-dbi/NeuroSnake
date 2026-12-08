import json
import sys
from pathlib import Path

import pytest
from snakemake.io import Namedlist


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.p3_maps import (  # noqa: E402
    normalize_snakemake_path_inputs,
    require_mrtrix_p3_competitive_mode,
    resolve_p3_target_maps,
    resolve_p3_target_maps_from_input,
)


@pytest.mark.parametrize("compartments", [["whole_striatum"], ["striosome", "matrix"], []])
def test_workflow_dynamic_rows_require_one_or_more_compartments(compartments):
    import ast
    from types import SimpleNamespace

    source = (WORKFLOW_LIB.parent / "rules_singularity/functions.smk").read_text()
    # Compile the real helper without executing Snakemake's global configuration.
    start = source.index("def get_mrtrix_native_target_stop_rows(")
    end = source.index("\ndef ", start + 1)
    namespace = {
        "validate_mrtrix_native_target_stop_config": lambda: None,
        "get_configured_compartments": lambda: compartments,
    }
    exec(compile(ast.parse(source[start:end]), "functions.smk", "exec"), namespace)
    wc = SimpleNamespace(output_path="/synthetic", subject="S1", hemisphere="left", alg="ants")
    helper = namespace["get_mrtrix_native_target_stop_rows"]
    if not compartments:
        with pytest.raises(ValueError, match="at least one configured"):
            helper(wc, "ct")
    else:
        rows = helper(wc, "ct")
        assert [row["comparison_target_id"] for row in rows] == compartments
        assert [row["source_mask_path"] for row in rows] == [
            f"/synthetic/S1/masks_dwi/target_left/left_{name}_ants_composite_target.nii.gz"
            for name in compartments
        ]


def _bundle(tmp_path):
    maps = {}
    for target in ("striosome", "matrix"):
        unit = tmp_path / f"{target}.unit.nii.gz"
        arc = tmp_path / f"{target}.arc.nii.gz"
        unit.write_bytes(b"unit")
        arc.write_bytes(b"arc")
        maps[target] = {
            "unit_hit_over_attempts": unit.name,
            "first_hit_arc_sum_over_attempts_mm": arc.name,
        }
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "p3-production-analysis.result.v3",
                "target_contract": "dynamic",
                "target_ids": ["striosome", "matrix"],
                "output_manifest": {"target_maps": maps},
            }
        )
    )


def test_dynamic_selector_rejects_empty_targets_even_in_matching_summary(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({
        "schema_version": "p3-production-analysis.result.v3",
        "target_contract": "dynamic", "target_ids": [],
        "output_manifest": {"target_maps": {}},
    }))
    with pytest.raises(ValueError, match="at least one target"):
        resolve_p3_target_maps(tmp_path, [], "unit", require_dynamic=True)


def test_dynamic_composite_selector_uses_real_arc_channel(tmp_path):
    _bundle(tmp_path)
    selected = resolve_p3_target_maps(
        tmp_path,
        ["striosome", "matrix"],
        "path_length",
        require_dynamic=True,
    )
    assert [path.name for path in selected] == [
        "striosome.arc.nii.gz",
        "matrix.arc.nii.gz",
    ]


def test_selector_rejects_order_drift_or_non_dynamic_bundle(tmp_path):
    _bundle(tmp_path)
    with pytest.raises(ValueError, match="target order"):
        resolve_p3_target_maps(
            tmp_path, ["matrix", "striosome"], "unit", require_dynamic=True
        )
    summary = json.loads((tmp_path / "summary.json").read_text())
    summary["target_contract"] = "frozen-thalamus"
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="dynamic v3"):
        resolve_p3_target_maps(
            tmp_path, ["striosome", "matrix"], "unit", require_dynamic=True
        )


def test_frozen_selector_rejects_dynamic_bundle(tmp_path):
    _bundle(tmp_path)

    with pytest.raises(ValueError, match="frozen v2"):
        resolve_p3_target_maps(
            tmp_path,
            ["striosome", "matrix"],
            "unit",
            require_frozen=True,
        )


def test_selector_rejects_conflicting_contract_requirements(tmp_path):
    _bundle(tmp_path)

    with pytest.raises(ValueError, match="cannot require dynamic and frozen"):
        resolve_p3_target_maps(
            tmp_path,
            ["striosome", "matrix"],
            "unit",
            require_dynamic=True,
            require_frozen=True,
        )


def test_named_singleton_is_not_split_into_path_characters(tmp_path):
    _bundle(tmp_path)
    inputs = Namedlist(toclone=[str(tmp_path)])
    inputs._set_name("raw_maps", 0)

    assert isinstance(inputs.raw_maps, str)
    assert normalize_snakemake_path_inputs(
        inputs.raw_maps,
        context="test raw maps",
    ) == [str(tmp_path)]
    selected = resolve_p3_target_maps_from_input(
        inputs.raw_maps,
        ["striosome", "matrix"],
        "unit",
        require_dynamic=True,
    )
    assert [path.name for path in selected] == [
        "striosome.unit.nii.gz",
        "matrix.unit.nii.gz",
    ]


def test_p3_input_rejects_more_than_one_atomic_bundle(tmp_path):
    inputs = Namedlist(toclone=[str(tmp_path / "one"), str(tmp_path / "two")])
    inputs._set_name("raw_maps", 0, end=2)

    with pytest.raises(ValueError, match="exactly one atomic"):
        resolve_p3_target_maps_from_input(
            inputs.raw_maps,
            ["striosome", "matrix"],
            "unit",
            require_dynamic=True,
        )


def test_mrtrix_p3_consumer_mode_guard_rejects_independent_identity():
    require_mrtrix_p3_competitive_mode("competitive")
    with pytest.raises(ValueError, match="requires competitive mode"):
        require_mrtrix_p3_competitive_mode("independent")


def _rule_block(source: str, rule_name: str) -> str:
    marker = f"rule {rule_name}:"
    return source.split(marker, 1)[1].split("\nrule ", 1)[0]


def test_all_p3_bundle_consumers_reject_incompatible_preexisting_suffixes():
    root = Path(__file__).resolve().parents[3]
    ct_source = (
        root
        / "workflow/rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_ct.smk"
    ).read_text()
    st_source = (
        root
        / "workflow/rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_st.smk"
    ).read_text()
    target_source = (
        root / "workflow/rules_singularity/p_tractography/target_parcellation.smk"
    ).read_text()

    assert (
        'return [get_mrtrix_native_target_stop_postanalysis_dir(wc, "ct")]'
        in ct_source
    )
    assert "resolve_p3_target_maps_from_input(" in ct_source
    assert "input.raw_inputs," in ct_source
    assert (
        'return [get_mrtrix_native_target_stop_postanalysis_dir(wc, "st")]'
        in target_source
    )
    assert "require_mrtrix_p3_competitive_mode(" in target_source

    ct_postanalysis = _rule_block(
        ct_source, "postanalysis_native_target_stop_mrtrix_ct_competitive"
    )
    assert (
        'mode_suffix="_competitive_weight-(?:unit|path_length)"'
        in ct_postanalysis
    )
    ct_combine = _rule_block(
        ct_source, "combine_competitive_compartments_mrtrix_ct"
    )
    assert 'mode_suffix="(?:_competitive)?"' in ct_combine
    weighted_ct_combine = _rule_block(
        ct_source, "combine_competitive_compartments_mrtrix_ct_weighted"
    )
    assert (
        'mode_suffix="_competitive_weight-(?:unit|path_length)"'
        in weighted_ct_combine
    )
    st_postanalysis = _rule_block(
        st_source, "postanalysis_native_target_stop_mrtrix_st_competitive"
    )
    assert (
        'mode_suffix="_competitive_weight-(?:unit|path_length)"'
        in st_postanalysis
    )
    target_builder = _rule_block(
        target_source, "build_connectivity_target_parcellation"
    )
    competitive_suffix = (
        'mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"'
    )
    assert competitive_suffix in target_builder
    assert "upstream_receipts=_target_parcellation_fsl_receipts" in target_builder
    assert "upstream_receipt_roles=_target_parcellation_fsl_receipt_roles" in target_builder
    assert "return [_fsl_st_receipt_path(wc)]" in target_source
    assert 'return ["upstream:fsl_producer_receipt"]' in target_source
    assert "fsl_compartment_bundle" not in target_source
    legacy_converter = _rule_block(
        target_source, "convert_mrtrix_target_density_to_nifti"
    )
    assert 'mode_suffix="(?:_competitive)?"' in legacy_converter


def test_remaining_mode_suffix_result_producers_declare_exact_namespaces():
    root = Path(__file__).resolve().parents[3]
    fsl_ct_source = (
        root / "workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_ct.smk"
    ).read_text()
    fsl_st_source = (
        root / "workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_st.smk"
    ).read_text()
    convergence_source = (
        root
        / "workflow/rules_singularity/validation/thalamic_convergence.smk"
    ).read_text()

    legacy_modes = 'mode_suffix="(?:_(?:competitive|independent))?"'
    weighted_modes = (
        'mode_suffix="_(?:competitive|independent)_weight-'
        '(?:unit|path_length)"'
    )
    for source, legacy_rule_names, weighted_rule_names in (
        (
            fsl_ct_source,
            (
                "collect_probtrackx_ct_raw_compartment",
                "combine_probtrackx_ct_compartments",
            ),
            (
                "collect_weighted_probtrackx_ct_raw_compartment",
                "combine_weighted_probtrackx_ct_compartments",
            ),
        ),
        (
            fsl_st_source,
            (
                "collect_probtrackx_st_raw_compartment",
                "combine_probtrackx_st_compartments",
            ),
            (
                "collect_weighted_probtrackx_st_raw_compartment",
                "combine_weighted_probtrackx_st_compartments",
            ),
        ),
    ):
        for rule_name in legacy_rule_names:
            assert legacy_modes in _rule_block(source, rule_name)
        for rule_name in weighted_rule_names:
            assert weighted_modes in _rule_block(source, rule_name)

    convergence = _rule_block(
        convergence_source, "analyze_thalamic_freesurfer_convergence"
    )
    assert (
        'mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"'
        in convergence
    )


def test_traversal_contract_is_distinct_from_the_p3_contract():
    """The no-stop producer must declare its own mechanics.

    P3's contract is what makes the retained P3 evidence trustworthy. The
    traversal producer needs untruncated bidirectional tracking, so the
    temptation is to loosen P3's validation to admit it. That would silently
    weaken every existing P3 seal, so the two contracts are kept separate and
    each is validated against its own.
    """
    from neurosnake.p3_maps import (
        P3_POLICY,
        P3_TCKGEN_MECHANICS,
        P3_TCKGEN_PARAMETERS,
        TRAVERSAL_POLICY,
        TRAVERSAL_TCKGEN_MECHANICS,
        TRAVERSAL_TCKGEN_PARAMETERS,
    )

    assert TRAVERSAL_POLICY != P3_POLICY
    assert TRAVERSAL_TCKGEN_MECHANICS != P3_TCKGEN_MECHANICS

    # The three mechanics that define the difference.
    assert P3_TCKGEN_MECHANICS["stop_at_include"] is True
    assert TRAVERSAL_TCKGEN_MECHANICS["stop_at_include"] is False
    assert P3_TCKGEN_MECHANICS["seed_unidirectional"] is True
    assert TRAVERSAL_TCKGEN_MECHANICS["seed_unidirectional"] is False
    assert TRAVERSAL_TCKGEN_MECHANICS["include_union"] is False

    # Neither route may quietly acquire ACT/SIFT2 or smoothing.
    for mechanics in (P3_TCKGEN_MECHANICS, TRAVERSAL_TCKGEN_MECHANICS):
        assert mechanics["act"] is False
        assert mechanics["backtrack"] is False
        assert mechanics["sift2"] is False

    # A target can lie closer to the seed than 10 mm, so the P3 minimum length
    # must not carry over.
    assert P3_TCKGEN_PARAMETERS["minlength"] == 10
    assert TRAVERSAL_TCKGEN_PARAMETERS["minlength"] == 0


def test_traversal_mechanics_are_rejected_by_the_p3_producer_validator():
    """A traversal run must never be sealed as P3 evidence."""
    import pytest

    from neurosnake.p3_maps import (
        TRAVERSAL_TCKGEN_MECHANICS,
        TRAVERSAL_TCKGEN_PARAMETERS,
        _validate_producer_contract,
    )

    with pytest.raises(ValueError):
        _validate_producer_contract(
            {
                "tckgen_parameters": dict(TRAVERSAL_TCKGEN_PARAMETERS),
                "tckgen_mechanics": dict(TRAVERSAL_TCKGEN_MECHANICS),
            }
        )


def test_traversal_argv_encodes_no_stop_bidirectional_mechanics():
    """One builder is the source of truth for the traversal command.

    With a single builder, the executed command and a receipt check cannot drift
    apart.
    """
    from neurosnake.p3_maps import build_traversal_tckgen_argv

    argv = build_traversal_tckgen_argv(
        fod="fod/wm_fod_norm.mif",
        output_tck="out/traversal.tck",
        output_seeds="out/seeds.csv",
        seed_mask="masks_dwi/seed.nii.gz",
        exclude_mask="masks_dwi/midline.nii.gz",
        threads=18,
    )

    assert argv[0] == "tckgen"
    # The three mechanics that define traversal, by their absence.
    assert "-stop" not in argv
    assert "-include" not in argv
    assert "-seed_unidirectional" not in argv
    # And what must be present.
    for token in (
        "-seed_random_per_voxel",
        "-output_seeds",
        "-exclude",
        "-config",
        "TckgenEarlyExit",
        "-algorithm",
        "iFOD2",
    ):
        assert token in argv, token
    # Never ACT/SIFT2.
    assert "-act" not in argv
    assert "-backtrack" not in argv
    # minlength 0, not P3's 10: a target can be closer to the seed than 10 mm.
    assert argv[argv.index("-minlength") + 1] == "0"
    assert argv[argv.index("-nthreads") + 1] == "18"
    # No global cap, so per-voxel seeding is what bounds the run.
    assert argv[argv.index("-select") + 1] == "0"


def test_traversal_argv_rejects_a_negative_thread_count():
    import pytest

    from neurosnake.p3_maps import build_traversal_tckgen_argv

    with pytest.raises(ValueError):
        build_traversal_tckgen_argv(
            fod="f.mif",
            output_tck="o.tck",
            output_seeds="s.csv",
            seed_mask="seed.nii.gz",
            exclude_mask="mid.nii.gz",
            threads=-1,
        )


@pytest.mark.parametrize(("hemisphere", "seed"), [("left", 915014039), ("right", 752312248)])
def test_traversal_rng_seed_of_the_demo_is_unchanged(hemisphere, seed):
    from neurosnake.p3_maps import traversal_rng_record

    record = traversal_rng_record(
        subject="demo", hemisphere=hemisphere, registration_backend="ants", threads=4
    )
    assert record["stage_seed"] == seed


def test_traversal_rng_is_derived_stably_per_scientific_cell():
    from neurosnake.p3_maps import (
        TRAVERSAL_STOCHASTIC_CONTROL,
        traversal_rng_record,
    )

    first = traversal_rng_record(
        subject="900002",
        hemisphere="left",
        registration_backend="ants",
        threads=18,
    )
    repeated = traversal_rng_record(
        subject="900002",
        hemisphere="left",
        registration_backend="ants",
        threads=18,
    )
    other = traversal_rng_record(
        subject="900002",
        hemisphere="right",
        registration_backend="ants",
        threads=18,
    )
    assert TRAVERSAL_STOCHASTIC_CONTROL == {
        "mode": "scientific_ensemble",
        "master_seed": 20260807,
        "replicate_id": "r01",
        "scientific_run_id": "neurosnake-traversal-v1",
    }
    assert first["stage"] == "traversal_tckgen"
    assert first == repeated
    assert first["state"] == "controlled"
    assert first["stage_seed"] != other["stage_seed"]
    assert first["bitwise_replay_guaranteed"] is False


def test_frozen_p3_seed_mask_boundary_tolerance_matches_the_producer_default():
    """The seal compares the recorded postanalysis parameters with the frozen
    record, so the record must equal what p3prod.cli writes by default."""

    from neurosnake.p3_maps import P3_ANALYSIS_PARAMETERS
    from p3prod.constants import DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM

    assert P3_ANALYSIS_PARAMETERS["seed_mask_boundary_tolerance_mm"] == 1.0e-4
    assert (
        P3_ANALYSIS_PARAMETERS["seed_mask_boundary_tolerance_mm"]
        == DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM
    )


def test_traversal_postanalysis_keeps_its_own_seed_mask_boundary_tolerance():
    """The traversal validation route has its own frozen contract; the P3
    tolerance change (1e-6 -> 1e-4) must not move it."""

    import inspect

    from neurosnake import traversal_postanalysis

    signature = inspect.signature(traversal_postanalysis.analyze_traversal)
    assert (
        signature.parameters["seed_mask_boundary_tolerance_mm"].default
        == 1.0e-6
    )
