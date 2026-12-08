from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml


DRYRUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DRYRUN_DIR))

import assert_dryrun_inventory as inventory  # noqa: E402
import assert_inventory_parity as parity  # noqa: E402
import generate_dryrun_matrix as generator  # noqa: E402
import prepare_dryrun_fixtures as fixtures  # noqa: E402
import read_expectation_argv as expectation_argv  # noqa: E402


def test_command_inventory_is_independent_of_python_environment_root() -> None:
    template = (
        "rule select_csf:\n"
        "    wildcards: subject=merged\n"
        "Shell command: {prefix}/bin/python3.13 /workspace/select_csf.py\n"
    )
    local_prefix = Path("/home/researcher/miniconda3/envs/neurosnake")
    ci_prefix = Path("/opt/hostedtoolcache/miniconda/envs/neurosnake")

    local_rows = inventory.parse_command_inventory(
        template.format(prefix=local_prefix),
        inventory._environment_path_replacements(local_prefix),
    )
    ci_rows = inventory.parse_command_inventory(
        template.format(prefix=ci_prefix),
        inventory._environment_path_replacements(ci_prefix),
    )

    assert local_rows == ci_rows == [
        (
            "select_csf",
            "subject=merged",
            "shell",
            "<PYTHON_ENV>/bin/python3.13 /workspace/select_csf.py",
        )
    ]
    assert inventory.command_inventory_digest(local_rows) == (
        inventory.command_inventory_digest(ci_rows)
    )


def _gradient_counts(base: Path, stem: str) -> tuple[int, tuple[int, int]]:
    bvals = np.loadtxt(base / f"{stem}.bval", ndmin=1)
    bvecs = np.loadtxt(base / f"{stem}.bvec", ndmin=2)
    return int(bvals.size), tuple(bvecs.shape)


def test_fixtures_are_valid_and_shell_families_are_distinct(tmp_path: Path) -> None:
    root = fixtures.build_fixtures(tmp_path / "fixtures")

    multi = root / "custom_multi" / "merged" / "base"
    single = root / "custom_single" / "merged" / "base"
    for base in (multi, single):
        image = nib.load(base / "AP.nii.gz")
        assert image.shape == (3, 3, 3, 7)
        assert _gradient_counts(base, "AP") == (7, (3, 7))
        assert nib.load(base / "T1.nii.gz").shape == (3, 3, 3)

    assert set(np.loadtxt(multi / "AP.bval").astype(int)) == {0, 1000, 2000}
    assert set(np.loadtxt(single / "AP.bval").astype(int)) == {0, 1000}

    bids_dwi = root / "bids_multi" / "sub-merged" / "dwi"
    assert nib.load(bids_dwi / "sub-merged_dir-LR_dwi.nii.gz").shape[-1] == 7
    hcp = root / "hcp_preprocessed" / "merged" / "base" / "hcp_preprocessed"
    assert nib.load(hcp / "data.nii.gz").shape[-1] == 7
    assert (hcp / "hcp_bedpostx" / "dyads1.nii.gz").is_file()
    assert nib.load(root / "masks/thalamic_new/seeds/L_thalamus_seed.nii.gz").shape == (
        3,
        3,
        3,
    )
    assert (root / "masks/thalamic_new/targets/empty").is_dir()
    assert not any((root / "masks/thalamic_new/targets/empty").iterdir())


def test_scenarios_inherit_no_connectivity_weighting_from_base_config(
    tmp_path: Path,
) -> None:
    output = tmp_path / "configs"
    fixture_root = (tmp_path / "fixtures").resolve()
    assert (
        generator.main(
            [
                "--output-dir",
                str(output),
                "--fixtures-dir",
                str(fixture_root),
                "--runtime",
                "local",
                "--scenario",
                "scope_registered_masks",
                "--scenario",
                "striosome_p3_path_length",
            ]
        )
        == 0
    )

    unweighted = yaml.safe_load(
        (output / "scope_registered_masks.local.yaml").read_text()
    )
    assert "connectivity_weighting" not in unweighted

    weighted = yaml.safe_load(
        (output / "striosome_p3_path_length.local.yaml").read_text()
    )
    assert weighted["connectivity_weighting"] == "path_length"


def test_generator_uses_enabled_stages_except_explicit_compat_case(
    tmp_path: Path,
) -> None:
    output = tmp_path / "configs"
    fixture_root = (tmp_path / "fixtures").resolve()
    assert (
        generator.main(
            [
                "--output-dir",
                str(output),
                "--fixtures-dir",
                str(fixture_root),
                "--runtime",
                "both",
                "--scenario",
                "preprocess_lr_rl_split",
                "--scenario",
                "legacy_enabled_rules_compat",
            ]
        )
        == 0
    )

    for runtime in ("local", "cluster"):
        normal = yaml.safe_load(
            (output / f"preprocess_lr_rl_split.{runtime}.yaml").read_text()
        )
        assert normal["enabled_stages"] == ["preprocess"]
        assert "enabled_rules" not in normal
        assert normal["runtime"]["mode"] == runtime
        assert normal["input_path"] == str(fixture_root / "custom_multi")
        assert normal["output_path"].startswith(str(fixture_root / "output"))
        for key, path in generator.REPOSITORY_SINGULARITY_PATHS.items():
            assert normal["singularity"][key] == str(path)
        assert normal["singularity"]["env_file_setter"] == str(
            generator.ROOT / "workflow" / "scripts" / "export_vars.sh"
        )

        compatibility = yaml.safe_load(
            (output / f"legacy_enabled_rules_compat.{runtime}.yaml").read_text()
        )
        assert compatibility["enabled_rules"] == ["preprocess"]
        assert "enabled_stages" not in compatibility

        expected = json.loads(
            (output / f"legacy_enabled_rules_compat.{runtime}.expect.json").read_text()
        )
        assert expected["wrapper_rule"] == f"wrapper_default_{runtime}"
        assert expected["expected_normalized_stages"] == ["preprocess"]
        assert (
            "config key 'enabled_rules' is deprecated"
            in expected["required_log_patterns"]
        )

    assert generator.expected_normalized_stages(
        {
            "enabled_stages": [
                {"seed_mni2dwi": {"algorithms": ["ants", "fsl"]}},
                "seed_t12dwi_ants",
                "seed_mni2dwi_ants",
            ]
        }
    ) == ["seed_mni2dwi_ants", "seed_mni2dwi_fsl"]


def test_boundary_scenarios_encode_completion_roots_and_negative_contracts(
    tmp_path: Path,
) -> None:
    fixture_root = tmp_path / "fixtures"
    positive = {
        "scope_preprocessed_dwi": "preprocessed_dwi",
        "scope_registered_masks": "registered_masks",
        "scope_tractography_inputs": "tractography_inputs",
        "scope_tractography_outputs": "tractography_outputs",
        "scope_parcellation_outputs": "parcellation_outputs",
        "scope_evaluation_outputs": "evaluation_outputs",
    }
    for scenario, boundary in positive.items():
        config, expectation = generator.build_config(scenario, fixture_root, "local")
        assert config["execution_scope"] == {
            "mode": "boundary",
            "boundary": boundary,
        }
        assert expectation["expected_snakemake_exit"] == 0
        assert expectation["required_rules"]
        assert expectation["forbidden_rules"]
        evidence = (
            generator.EVALUATION_SCOPE_EVIDENCE[scenario]
            if boundary == "evaluation_outputs"
            else generator.PARTIAL_SCOPE_EVIDENCE[boundary]
        )
        assert (
            expectation["expected_selected_boundary_root_roles"]
            == evidence["selected_roles"]
        )
        assert (
            expectation["expected_resolved_producer_rule_families"]
            == evidence["producers"]
        )
        assert (
            expectation["expected_resolved_wildcard_dimensions"]
            == evidence["wildcards"]
        )
        if scenario.startswith("scope_"):
            for standalone_model_stage in (
                "bedpostx_gpu",
                "5tt_mrtrix",
                "multishell_fod_mrtrix",
            ):
                assert standalone_model_stage not in config["enabled_stages"]

    for scenario, code in (
        (
            "scope_unavailable_evaluation_outputs",
            "[EXECUTION_BOUNDARY_UNAVAILABLE]",
        ),
        (
            "scope_generalized_profile_rejected",
            "[PROFILE_EXECUTION_NOT_AVAILABLE]",
        ),
        (
            "scope_incomplete_parcellation_targets",
            "[EXECUTION_BOUNDARY_INCOMPLETE]",
        ),
        (
            "scope_empty_wta_blocks_legacy_fallback",
            "[EXECUTION_BOUNDARY_UNAVAILABLE]",
        ),
        (
            "scope_midline_only_preprocessed_unavailable",
            "[EXECUTION_BOUNDARY_UNAVAILABLE]",
        ),
        (
            "weighting_mrtrix_legacy_rejected",
            "tckgen.profile: p3_native_union_stop",
        ),
        (
            "weighting_mrtrix_independent_rejected",
            "currently supports MRtrix competitive mode only",
        ),
        (
            "weighting_without_wta_rejected",
            "Explicit connectivity_weighting requires WTA_tractography",
        ),
        (
            "weighting_unit_nonzero_minimum_total_rejected",
            "raw FSL and MRtrix engine units are incomparable",
        ),
        (
            "weighting_path_length_nonzero_minimum_total_rejected",
            "raw FSL and MRtrix engine units are incomparable",
        ),
        (
            "weighting_sift2_namespace_rejected",
            "MissingRuleException",
        ),
    ):
        _, expectation = generator.build_config(scenario, fixture_root, "local")
        assert expectation["expected_snakemake_exit"] != 0
        assert code in expectation["required_log_patterns"]
        assert expectation["required_rules"] == []

    for scenario, weighting in (
        ("weighting_unit_nonzero_minimum_total_rejected", "unit"),
        (
            "weighting_path_length_nonzero_minimum_total_rejected",
            "path_length",
        ),
    ):
        config, expectation = generator.build_config(
            scenario, fixture_root, "local"
        )
        assert config["connectivity_weighting"] == weighting
        assert (
            config["connectivity_parcellation"]["assignment"][
                "minimum_total_connectivity"
            ]
            == 1
        )
        assert expectation["expected_snakemake_exit"] == 1

    for scenario, (target, producer_rule) in (
        generator.WEIGHTING_DIRECT_TARGET_REJECTIONS.items()
    ):
        _, expectation = generator.build_config(scenario, fixture_root, "local")
        assert expectation["expected_snakemake_exit"] != 0
        assert "MissingRuleException" in expectation["required_log_patterns"]
        assert target in expectation["required_log_patterns"]
        assert producer_rule in expectation["note"]
        assert expectation["required_rules"] == []

    target_config, target_expectation = generator.build_config(
        "thalamus_target_parcellation", fixture_root, "local"
    )
    assert target_config["execution_scope"]["boundary"] == "evaluation_outputs"
    assert target_config["connectivity_parcellation"]["level"] == "target"
    assert (
        "build_connectivity_target_parcellation" in target_expectation["required_rules"]
    )
    assert target_expectation["expected_selected_boundary_root_roles"] == [
        "target_parcellation_evaluation"
    ]

    striosome_config, striosome_expectation = generator.build_config(
        "striosome_p3_path_length", fixture_root, "local"
    )
    assert striosome_config["connectivity_weighting"] == "path_length"
    assert striosome_config["tckgen"]["profile"] == "p3_native_union_stop"
    assert (
        "fsl_probtrackx_receipt.json"
        in striosome_expectation["required_log_patterns"]
    )
    assert (
        "postanalysis_native_target_stop_mrtrix_ct_competitive"
        in striosome_expectation["required_rules"]
    )

    waugh_config, waugh_expectation = generator.build_config(
        "striosome_matrix_waugh", fixture_root, "local"
    )
    assert waugh_config["execution_scope"]["boundary"] == "evaluation_outputs"
    assert waugh_config["connectivity_weighting"] == "path_length"
    assert waugh_config["compartment_quant"]["reverse_tract"]["enabled"] is False
    for rule in (
        "classify_tail_mrtrix_ct",
        "equal_volume_mask_mrtrix_ct",
        "compartment_microstructure_mrtrix_ct",
    ):
        assert rule in waugh_expectation["required_rules"]
    for rule in (
        "sift2_weighting_mrtrix_ct_competitive",
        "weighted_density_per_target_mrtrix_ct_competitive",
    ):
        assert rule in waugh_expectation["forbidden_rules"]
    assert "left_striosome_raw.mif" in waugh_expectation["required_log_patterns"]

    midline_config, midline_expectation = generator.build_config(
        "scope_configured_outputs_midline_only", fixture_root, "local"
    )
    assert "execution_scope" not in midline_config
    assert midline_config["enabled_stages"] == ["create_midline_mask_fsl"]
    assert midline_expectation["execution_boundary"] == "configured_outputs"
    assert midline_expectation["execution_source"] == "default"
    assert midline_expectation["expected_resolved_producer_rule_families"] == [
        "create_midline_mask_fsl"
    ]
    assert midline_expectation["expected_resolved_wildcard_dimensions"] == [
        "subject"
    ]

    _, legacy_mrtrix_expectation = generator.build_config(
        "scope_legacy_mrtrix_outputs", fixture_root, "local"
    )
    assert legacy_mrtrix_expectation[
        "expected_resolved_producer_rule_families"
    ] == [
        "tckgen_single_target_mrtrix_st_competitive",
        "tckgen_composite_mrtrix_ct_competitive",
    ]
    assert legacy_mrtrix_expectation[
        "expected_resolved_wildcard_dimensions"
    ] == ["subject", "hemisphere", "alg", "mode_suffix"]

    for configured_scenario in (
        "scope_configured_outputs_default",
        "scope_configured_outputs_explicit",
    ):
        _, configured_expectation = generator.build_config(
            configured_scenario, fixture_root, "local"
        )
        configured_producers = configured_expectation[
            "expected_resolved_producer_rule_families"
        ]
        assert (
            "combine_competitive_compartments_mrtrix_st"
            in configured_producers
        )
        assert not any(producer.startswith("tckgen_") for producer in configured_producers)


def test_direct_selector_scenarios_preserve_argv_and_precedence(
    tmp_path: Path,
) -> None:
    fixture_root = tmp_path / "fixtures"
    expert_config, expert_expectation = generator.build_config(
        "scope_raw_until_expert", fixture_root, "local"
    )
    assert "execution_scope" not in expert_config
    assert expert_expectation["snakemake_argv"] == [
        "--until",
        "eddy_and_topup_multishell",
    ]
    assert expert_expectation["execution_mode"] == "expert"
    assert expert_expectation["execution_boundary"] is None
    assert expert_expectation["portable_boundary_complete"] is False
    assert expert_expectation["wrapper_count"] == 0

    namespace_config, namespace_expectation = generator.build_config(
        "weighting_sift2_namespace_rejected", fixture_root, "local"
    )
    assert "execution_scope" not in namespace_config
    assert namespace_expectation["expected_snakemake_exit"] != 0
    assert namespace_expectation["execution_mode"] == "expert"
    assert namespace_expectation["wrapper_count"] == 0
    assert len(namespace_expectation["snakemake_argv"]) == 1
    assert namespace_expectation["snakemake_argv"][0].endswith(
        "/merged/mrtrix_tract_ct/"
        "left_ants_competitive_weight-path_length/sift2_weights.txt"
    )

    for scenario, (target, _) in (
        generator.WEIGHTING_DIRECT_TARGET_REJECTIONS.items()
    ):
        config, expectation = generator.build_config(scenario, fixture_root, "local")
        assert "execution_scope" not in config
        assert expectation["execution_mode"] == "expert"
        assert expectation["execution_boundary"] is None
        assert expectation["execution_source"] == "expert_argv"
        assert expectation["portable_boundary_complete"] is False
        assert expectation["wrapper_count"] == 0
        assert expectation["snakemake_argv"] == [
            str(fixture_root / "output" / scenario / "local" / target)
        ]

    allowed_config, allowed_expectation = generator.build_config(
        "weighting_direct_fsl_reverse_weighted_allowed", fixture_root, "local"
    )
    assert "execution_scope" not in allowed_config
    assert allowed_expectation["execution_mode"] == "expert"
    assert allowed_expectation["execution_source"] == "expert_argv"
    assert allowed_expectation["wrapper_count"] == 0
    assert "reverse_tract_fsl_ct" in allowed_expectation["required_rules"]
    assert "reverse_tract_mrtrix_ct" in allowed_expectation["forbidden_rules"]
    assert allowed_expectation["snakemake_argv"][0].endswith(
        "/merged/reverse_quant/"
        "fsl_left_ants_competitive_weight-path_length_connectivity.tsv"
    )

    conflict_config, conflict_expectation = generator.build_config(
        "scope_selector_conflict", fixture_root, "cluster"
    )
    assert conflict_config["execution_scope"]["boundary"] == "preprocessed_dwi"
    assert conflict_expectation["expected_snakemake_exit"] != 0
    assert (
        "[EXECUTION_SELECTOR_CONFLICT]" in conflict_expectation["required_log_patterns"]
    )

    path = tmp_path / "expert.expect.json"
    path.write_text(json.dumps(expert_expectation))
    assert expectation_argv.read_argv(path) == expert_expectation["snakemake_argv"]


def test_partial_boundary_scope_record_requires_exact_resolved_metadata() -> None:
    record = {
        "argv": [],
        "boundary": "registered_masks",
        "configured_boundary_root_roles": [
            "configured_output",
            "registered_seed_masks",
            "registered_target_masks",
        ],
        "execution_plan_id": "plan-registered",
        "mode": "boundary",
        "portable_boundary_complete": True,
        "registry_hash": "sha256:registry",
        "registry_version": "2",
        "resolved_root_producer_rule_families": [
            "mni2dwi_seeds_ants",
            "mni2dwi_targets_ants",
        ],
        "resolved_wildcard_dimensions": [
            "subject",
            "hemisphere",
            "alg",
            "compartment",
        ],
        "selected_boundary_root_roles": [
            "registered_seed_masks",
            "registered_target_masks",
        ],
        "targets": ["registered/seed", "registered/target"],
        "unselected_boundary_root_roles": ["configured_output"],
    }
    expectation = {
        "execution_boundary": "registered_masks",
        "expected_selected_boundary_root_roles": [
            "registered_seed_masks",
            "registered_target_masks",
        ],
        "expected_resolved_producer_rule_families": [
            "mni2dwi_seeds_ants",
            "mni2dwi_targets_ants",
        ],
        "expected_resolved_wildcard_dimensions": [
            "subject",
            "hemisphere",
            "alg",
            "compartment",
        ],
        "forbidden_resolved_producer_rule_families": ["resolved_tractography"],
    }
    marker = inventory.SCOPE_RECORD_PREFIX + json.dumps(record)
    assert inventory._scope_record_errors(expectation, marker, []) == []

    record["resolved_root_producer_rule_families"] = []
    errors = inventory._scope_record_errors(
        expectation,
        inventory.SCOPE_RECORD_PREFIX + json.dumps(record),
        [],
    )
    assert (
        "portable partial boundary has no resolved "
        "resolved_root_producer_rule_families" in errors
    )
    assert any(
        "resolved_root_producer_rule_families mismatch" in error for error in errors
    )


def test_configured_outputs_pair_is_generated_and_compared_exactly(
    tmp_path: Path,
) -> None:
    output = tmp_path / "configs"
    fixture_root = tmp_path / "fixtures"
    generator.main(
        [
            "--output-dir",
            str(output),
            "--fixtures-dir",
            str(fixture_root),
            "--runtime",
            "local",
            "--scenario",
            "scope_configured_outputs_explicit",
        ]
    )
    names = sorted(path.name for path in output.glob("*.yaml"))
    assert names == [
        "scope_configured_outputs_default.local.yaml",
        "scope_configured_outputs_explicit.local.yaml",
    ]

    inventories = tmp_path / "inventories"
    commands = tmp_path / "commands"
    inventories.mkdir()
    commands.mkdir()
    payload = "rule\twildcards\nwrapper_default_local\t-\n"
    command_payload = (
        "rule\twildcards\tcommand_kind\tcommand\n"
        "wrapper_default_local\t-\tnone\t<NONE>\n"
    )
    for scenario in (
        "scope_configured_outputs_default",
        "scope_configured_outputs_explicit",
    ):
        (inventories / f"{scenario}.local.tsv").write_text(payload)
        (commands / f"{scenario}.local.tsv").write_text(command_payload)
    assert parity.parity_errors(output, inventories, commands) == []

    (inventories / "scope_configured_outputs_explicit.local.tsv").write_text(
        payload + "unexpected\tsubject=merged\n"
    )
    assert parity.parity_errors(output, inventories, commands) == [
        "parity group configured_outputs/local job inventory differs: "
        "scope_configured_outputs_default != scope_configured_outputs_explicit"
    ]

    (inventories / "scope_configured_outputs_explicit.local.tsv").write_text(payload)
    (commands / "scope_configured_outputs_explicit.local.tsv").write_text(
        command_payload + "unexpected\t-\tshell\ttrue\n"
    )
    assert parity.parity_errors(output, inventories, commands) == [
        "parity group configured_outputs/local command inventory differs: "
        "scope_configured_outputs_default != scope_configured_outputs_explicit"
    ]


def test_quant_default_off_pair_is_explicit_and_generated_together(
    tmp_path: Path,
) -> None:
    output = tmp_path / "configs"
    generator.main(
        [
            "--output-dir",
            str(output),
            "--fixtures-dir",
            str(tmp_path / "fixtures"),
            "--runtime",
            "local",
            "--scenario",
            "quant_default_off_absent",
        ]
    )
    absent = yaml.safe_load(
        (output / "quant_default_off_absent.local.yaml").read_text()
    )
    explicit = yaml.safe_load(
        (output / "quant_default_off_explicit_empty.local.yaml").read_text()
    )
    assert "compartment_quant" not in absent
    assert explicit["compartment_quant"] == {}
    for scenario in (
        "quant_default_off_absent",
        "quant_default_off_explicit_empty",
    ):
        expectation = json.loads((output / f"{scenario}.local.expect.json").read_text())
        assert expectation["inventory_parity_group"] == "quant_default_off"
        assert "compartment_ratio_qc_fsl_ct" in expectation["forbidden_rules"]


def test_frozen_baseline_covers_every_passing_wrapper_case(tmp_path: Path) -> None:
    baseline_path = DRYRUN_DIR / "expected_inventory.tsv"
    with baseline_path.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    observed = [(row["scenario"], row["runtime"]) for row in rows]
    assert len(observed) == len(set(observed))
    expected = set()
    for scenario in generator.SCENARIOS:
        for runtime in ("local", "cluster"):
            _, expectation = generator.build_config(scenario, tmp_path, runtime)
            if expectation["expected_snakemake_exit"] == 0 and expectation.get(
                "expected_outcome", "pass"
            ) == "pass":
                expected.add((scenario, runtime))
    assert set(observed) == expected

    for row in rows:
        assert int(row["job_count"]) > 0
        assert int(row["command_count"]) == int(row["job_count"])
        assert len(row["inventory_sha256"]) == 64
        assert len(row["command_sha256"]) == 64
        int(row["inventory_sha256"], 16)
        int(row["command_sha256"], 16)


def test_inventory_is_path_normalized_sorted_and_baseline_checked(
    tmp_path: Path,
) -> None:
    fixture_root = (tmp_path / "fixtures").resolve()
    run_root = (tmp_path / "run").resolve()
    log_dir = run_root / "logs"
    log_dir.mkdir(parents=True)
    log = log_dir / "smoke.local.log"
    scope_record = {
        "argv": [],
        "boundary": "configured_outputs",
        "configured_boundary_root_roles": ["configured_output"],
        "execution_plan_id": "plan-123",
        "mode": "boundary",
        "portable_boundary_complete": True,
        "registry_hash": "sha256:registry",
        "registry_version": "2",
        "resolved_root_producer_rule_families": [],
        "resolved_wildcard_dimensions": [],
        "selected_boundary_root_roles": ["configured_output"],
        "targets": [str(fixture_root / "output")],
        "unselected_boundary_root_roles": [],
    }
    log.write_text(
        "\n".join(
            [
                inventory.STAGES_RECORD_PREFIX
                + json.dumps(
                    {
                        "canonical_key": "enabled_stages",
                        "expanded": ["route_stage"],
                        "normalized": ["route_stage"],
                        "raw": ["route_stage"],
                        "record_version": "1",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                inventory.SCOPE_RECORD_PREFIX
                + json.dumps(scope_record, sort_keys=True, separators=(",", ":")),
                "rule route_job:",
                "    wildcards: subject=merged, source=" + str(fixture_root / "input"),
                "Shell command:",
                "    route-tool " + str(fixture_root / "input"),
                "      --flag enabled",
                "rule wrapper_default_local:",
                "    wildcards: None",
                "Shell command: None",
                "",
            ]
        )
    )
    replacements = {
        str(fixture_root): "<FIXTURES>",
        str(run_root): "<RUN_ROOT>",
    }
    rows = inventory.parse_inventory(log.read_text(), replacements)
    assert rows == [
        ("route_job", "source=<FIXTURES>/input,subject=merged"),
        ("wrapper_default_local", "-"),
    ]
    command_rows = inventory.parse_command_inventory(log.read_text(), replacements)
    assert command_rows == [
        (
            "route_job",
            "source=<FIXTURES>/input,subject=merged",
            "shell",
            "route-tool <FIXTURES>/input --flag enabled",
        ),
        ("wrapper_default_local", "-", "none", "<NONE>"),
    ]

    digest = inventory.inventory_digest(rows)
    command_digest = inventory.command_inventory_digest(command_rows)
    expectation = tmp_path / "smoke.expect.json"
    expectation.write_text(
        json.dumps(
            {
                "scenario": "smoke",
                "runtime": "local",
                "wrapper_rule": "wrapper_default_local",
                "required_rules": ["route_job"],
                "forbidden_rules": ["wrong_route"],
                "required_log_patterns": ["source="],
                "forbidden_log_patterns": ["deprecated"],
                "required_wildcards": [
                    {"rule": "route_job", "contains": ["subject=merged"]}
                ],
                "expected_normalized_stages": ["route_stage"],
                "execution_boundary": "configured_outputs",
                "expected_outcome": "pass",
            }
        )
    )
    baseline = tmp_path / "expected.tsv"
    baseline.write_text(
        "scenario\truntime\tjob_count\tinventory_sha256\t"
        "command_count\tcommand_sha256\n"
        f"smoke\tlocal\t2\t{digest}\t2\t{command_digest}\n"
    )
    status, count, observed, command_count, observed_command, errors = (
        inventory.validate(
            log_path=log,
            expectation_path=expectation,
            inventory_path=tmp_path / "inventory.tsv",
            command_inventory_path=tmp_path / "commands.tsv",
            baseline_path=baseline,
            fixture_root=fixture_root,
            allow_missing_baseline=False,
        )
    )
    assert (
        status,
        count,
        observed,
        command_count,
        observed_command,
        errors,
    ) == ("PASS", 2, digest, 2, command_digest, [])


def test_known_defect_requires_a_real_semantic_failure(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "defect.local.log"
    log.parent.mkdir()
    log.write_text(
        "rule wrapper_default_local:\n"
        "    wildcards: None\n"
        "rule wrong_route:\n"
        "    wildcards: subject=merged\n"
    )
    expectation = tmp_path / "defect.expect.json"
    expectation.write_text(
        json.dumps(
            {
                "scenario": "defect",
                "runtime": "local",
                "wrapper_rule": "wrapper_default_local",
                "required_rules": ["right_route"],
                "forbidden_rules": ["wrong_route"],
                "expected_outcome": "xfail",
                "expected_xfail_errors": [
                    "required rule absent: right_route",
                    "forbidden rule present (1 jobs): wrong_route",
                    "expected exactly one NEUROSNAKE_ENABLED_STAGES_RECORD= marker, "
                    "observed 0",
                    "expected exactly one NEUROSNAKE_EXECUTION_SCOPE_RECORD= marker, "
                    "observed 0",
                    "no Shell command blocks found in " + str(log),
                    "rendered-command coverage differs from planned jobs: "
                    "missing=[('wrapper_default_local', '-'), "
                    "('wrong_route', 'subject=merged')], unexpected=[]",
                ],
            }
        )
    )
    status, _, _, _, _, errors = inventory.validate(
        log_path=log,
        expectation_path=expectation,
        inventory_path=tmp_path / "inventory.tsv",
        command_inventory_path=tmp_path / "commands.tsv",
        baseline_path=tmp_path / "unused.tsv",
        fixture_root=tmp_path,
        allow_missing_baseline=False,
    )
    assert status == "XFAIL"
    assert errors


def test_expected_parse_failure_requires_nonzero_exit_and_matching_log(
    tmp_path: Path,
) -> None:
    log = tmp_path / "logs" / "invalid.local.log"
    log.parent.mkdir()
    log.write_text("[EXPECTED_REASON] invalid execution boundary\n")
    expectation = tmp_path / "invalid.expect.json"
    expectation.write_text(
        json.dumps(
            {
                "scenario": "invalid",
                "runtime": "local",
                "wrapper_rule": "wrapper_default_local",
                "required_rules": [],
                "forbidden_rules": [],
                "required_log_patterns": ["[EXPECTED_REASON]"],
                "expected_snakemake_exit": 1,
            }
        )
    )
    status, count, _, command_count, _, errors = inventory.validate(
        log_path=log,
        expectation_path=expectation,
        inventory_path=tmp_path / "inventory.tsv",
        command_inventory_path=tmp_path / "commands.tsv",
        baseline_path=tmp_path / "unused.tsv",
        fixture_root=tmp_path,
        allow_missing_baseline=False,
        snakemake_exit_code=1,
    )
    assert (status, count, command_count, errors) == (
        "EXPECTED_FAILURE",
        0,
        0,
        [],
    )
