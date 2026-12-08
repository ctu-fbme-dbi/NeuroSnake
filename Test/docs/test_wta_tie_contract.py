from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _read(relative_path):
    return (ROOT / relative_path).read_text()


def test_fsl_compartment_wta_uses_unique_winner_mask_for_ct_and_st():
    for tract_type in ("ct", "st"):
        source = _read(
            f"workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_{tract_type}.smk"
        )
        assert "winner_count" in source
        assert "unique_winner" in source
        assert '-uthr 1 -bin "{unique_winner}"' in source
        assert "_avail_tmp" not in source
        assert "tie_comparison" in source
        assert "positive_total_threshold" in source
        assert "positive_total_comparison" in source
        assert '-thr 1e-12 -bin "{nonzero_total}"' not in source
        assert "\\texclusive\\tneurosnake-categorical-assignment-v1" in source
        assert "neurosnake-categorical-assignment-v1" in source


def test_mrtrix_compartment_wta_requires_positive_total_and_unique_winner():
    for tract_type in ("ct", "st"):
        source = _read(
            "workflow/rules_singularity/p_tractography/mrtrix/"
            f"prob_t_mrtrix_{tract_type}.smk"
        )
        assert "positive_total" in source
        assert "winner_count" in source
        assert "unique_winner" in source
        assert "1 -eq {unique_winner}" in source
        assert "get_mrtrix_wta_eq_tolerance" in source
        assert "tie_comparison" in source
        assert "positive_total_threshold" in source
        assert "positive_total_comparison" in source
        assert "rm -f {positive_total} {winner_count} {unique_winner}" in source
        assert "\\texclusive\\tneurosnake-categorical-assignment-v1" in source
        assert "neurosnake-categorical-assignment-v1" in source


def test_legacy_tail_wta_records_realized_threshold_and_masks_ties():
    source = _read("workflow/rules_singularity/functions.smk")
    threshold_source = _read("workflow/lib/neurosnake/quant_tail.py")
    assert "effective_threshold\\teffective_threshold_state" in source
    assert "threshold_comparison" in source
    assert "resolve_tail_threshold(shell, max_map, p, engine)" in source
    assert "no_positive_support" in threshold_source
    assert "tie_comparison" in source
    assert "positive_total_threshold" in source
    assert "positive_total_comparison" in source
    assert "-output max" in threshold_source
    assert "if maximum <= 0" in threshold_source
    assert "\\texclusive\\tneurosnake-categorical-assignment-v1" in source
    assert "tail_winner_count" in source
    assert "tail_unique_winner" in source
    assert "positive_total" in source
    assert "neurosnake-categorical-assignment-v1" in source


def test_weighted_waugh_quant_uses_p3_raw_maps_and_explicit_sidecar_identity():
    source = _read("workflow/rules_singularity/functions.smk")
    classify = _read(
        "workflow/rules_singularity/p_tractography/quant/classify_tail.smk"
    )
    equal_volume = _read(
        "workflow/rules_singularity/p_tractography/quant/equal_volume_masks.smk"
    )

    for rule_source in (classify, equal_volume):
        assert "source_manifest=_cq_mrtrix_weighted_manifest" in rule_source
        assert "density_seeded=_cq_mrtrix_legacy_density_inputs" in rule_source
        assert "raw_maps=_cq_mrtrix_weighted_raw_inputs" in rule_source
        assert "derived_maps=_cq_mrtrix_weighted_derived_inputs" in rule_source
        assert "source_seal=_cq_mrtrix_weighted_seal" in rule_source
        assert "raw_maps=list(input.raw_maps)" in rule_source

    for combine_path in (
        "workflow/rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_ct.smk",
        "workflow/rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_st.smk",
    ):
        combine = _read(combine_path)
        assert "raw_maps=[" in combine
        assert "map(str, output.raw_maps)" in combine

    assert "_validate_cq_mrtrix_weighted_sources" in source
    assert "_validate_cq_fsl_weighted_sources" in source
    assert "_validate_cq_fsl_rule_inputs" in source
    assert "verify_mrtrix_ct_compartment_manifest" in source
    assert "expected_raw_maps=raw_maps" in source
    assert "expected_derived_maps=derived_maps" in source
    assert "expected_compartments=compartments" in source
    assert "expected_artifact_identity=artifact_identity" in source
    assert "allow_legacy=False" in source
    assert "def _cq_connectivity_identity" in source
    assert "_resolve_mode_from_suffix(" in source
    assert "get_manifest_weighting_for_wildcards(engine, w)" in source
    assert "get_connectivity_raw_unit_for_wildcards(engine, w)" in source
    assert source.count("mode\\tconnectivity_weighting\\t") >= 3
