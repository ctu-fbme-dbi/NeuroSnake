import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution_scope import (  # noqa: E402
    BOUNDARY_REGISTRY,
    EXECUTION_BOUNDARY_REGISTRY_HASH,
    EXECUTION_BOUNDARY_REGISTRY_VERSION,
    ExecutionScopeError,
    get_direct_snakemake_selector_argv,
    normalize_boundary_name,
    normalize_execution_scope,
    parse_expert_argv,
    reject_unavailable_profile_execution,
    resolve_execution_targets,
    validate_selector_precedence,
)


class ExecutionScopeTests(unittest.TestCase):
    def setUp(self):
        self.configured = ["full/a", "full/b", "full/a"]
        self.roles = {
            "preprocessed_dwi": ["prep/sub-01", "prep/sub-02"],
            "registered_seed_masks": ["masks/seed-left", "masks/seed-right"],
            "registered_target_masks": ["masks/target-left", "masks/target-right"],
            "tractography_runs": ["tract/fsl", "tract/mrtrix"],
            "wta_parcellations": ["wta/fsl", "wta/mrtrix"],
            "legacy_quant_evaluation": ["eval/legacy"],
            "thalamic_reference_evaluation": ["eval/reference"],
        }
        self.role_metadata = {
            "configured_output": {
                "producer_rule_families": ["dynamic_configured_producers"],
                "wildcard_dimensions": ["subject"],
            },
            "registered_seed_masks": {
                "producer_rule_families": [
                    "mni2dwi_seeds_ants",
                    "mni2dwi_seeds_ants",
                ],
                "wildcard_dimensions": ["subject", "hemisphere"],
            },
            "registered_target_masks": {
                "producer_rule_families": ["mni2dwi_targets_ants"],
                "wildcard_dimensions": [
                    "subject",
                    "hemisphere",
                    "compartment",
                ],
            },
            "tractography_runs": {
                "producer_rule_families": [
                    "run_single_target_prob_tractography_fsl_competitive"
                ],
                "wildcard_dimensions": ["subject", "alg"],
            },
        }

    def assert_code(self, code, callback):
        with self.assertRaises(ExecutionScopeError) as caught:
            callback()
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(str(caught.exception).startswith(f"[{code}]"))

    def test_registry_version_and_public_names_are_frozen(self):
        self.assertEqual(EXECUTION_BOUNDARY_REGISTRY_VERSION, "2")
        self.assertEqual(
            EXECUTION_BOUNDARY_REGISTRY_HASH,
            "143343e74ef55da5172ec3f23c322fdb96e4ed1650c0e641a99b8d3756fb2818",
        )
        self.assertEqual(
            list(BOUNDARY_REGISTRY),
            [
                "configured_outputs",
                "preprocessed_dwi",
                "registered_masks",
                "tractography_inputs",
                "tractography_outputs",
                "parcellation_outputs",
                "evaluation_outputs",
            ],
        )

    def test_tractography_inputs_registry_roles_are_frozen_and_complete(self):
        self.assertEqual(
            BOUNDARY_REGISTRY["tractography_inputs"].artifact_roles,
            (
                "fsl_tractography_model",
                "mrtrix_tractography_model",
                "tractography_target_lists",
                "tractography_seed_inputs",
                "fsl_tractography_aux_inputs",
                "mrtrix_tractography_mask_inputs",
            ),
        )

    def test_tractography_outputs_registry_includes_explicit_weighting_producers(self):
        producers = BOUNDARY_REGISTRY["tractography_outputs"].producer_rule_families
        for target_type in ("single", "composite"):
            for mode in ("competitive", "independent"):
                self.assertIn(
                    f"run_weighted_{target_type}_target_prob_tractography_fsl_{mode}",
                    producers,
                )
        self.assertIn(
            "tckgen_single_target_mrtrix_st_competitive_weighted", producers
        )
        self.assertIn(
            "tckgen_composite_mrtrix_ct_competitive_weighted", producers
        )

    def test_parcellation_registry_includes_weighted_fsl_combiners(self):
        producers = BOUNDARY_REGISTRY["parcellation_outputs"].producer_rule_families
        self.assertIn("combine_weighted_probtrackx_st_compartments", producers)
        self.assertIn("combine_weighted_probtrackx_ct_compartments", producers)

    def test_snakefile_reports_weighted_and_legacy_fsl_producer_names_truthfully(self):
        source = (Path(__file__).resolve().parents[3] / "workflow/NeuroSnake.smk").read_text(
            encoding="utf-8"
        )
        tractography_metadata = source.split("tractography_producers = []", 1)[
            1
        ].split("tractography_dimensions =", 1)[0]
        self.assertIn(
            "'weighted_' if spec.get('connectivity_weighting') is not None else ''",
            tractography_metadata,
        )
        self.assertIn(
            'f"{target_name}_target_prob_tractography_fsl_{spec[\'mode\']}"',
            tractography_metadata,
        )

    def test_boundary_name_normalization_is_stable(self):
        self.assertEqual(
            normalize_boundary_name(" Registered_Masks "), "registered_masks"
        )
        self.assert_code(
            "EXECUTION_BOUNDARY_MISSING", lambda: normalize_boundary_name("")
        )

    def test_absent_scope_preserves_configured_targets_exactly(self):
        targets, record = resolve_execution_targets(
            {},
            self.configured,
            self.roles,
            resolved_role_metadata=self.role_metadata,
        )
        self.assertEqual(targets, self.configured)
        self.assertEqual(record["boundary"], "configured_outputs")
        self.assertEqual(record["source"], "default")
        self.assertEqual(record["selected_boundary_root_roles"], ["configured_output"])
        self.assertEqual(
            record["configured_boundary_root_roles"],
            ["configured_output", *self.roles],
        )
        self.assertEqual(record["unselected_boundary_root_roles"], list(self.roles))
        self.assertEqual(
            record["resolved_root_producer_rule_families"],
            ["dynamic_configured_producers"],
        )
        self.assertEqual(record["resolved_wildcard_dimensions"], ["subject"])
        self.assertNotIn("configured_artifact_roles", record)
        self.assertNotIn("artifact_roles", record)
        self.assertNotIn("omitted_artifact_roles", record)

    def test_explicit_configured_scope_has_exact_default_parity(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "configured_outputs"}
        }
        explicit, record = resolve_execution_targets(
            config, self.configured, self.roles
        )
        implicit, implicit_record = resolve_execution_targets(
            {}, self.configured, self.roles
        )
        self.assertEqual(explicit, implicit)
        self.assertEqual(record["source"], "config")
        self.assertEqual(
            record["execution_plan_id"], implicit_record["execution_plan_id"]
        )

    def test_catalog_mapping_order_does_not_change_execution_plan(self):
        forward_targets, forward = resolve_execution_targets(
            {}, self.configured, self.roles
        )
        reversed_roles = dict(reversed(list(self.roles.items())))
        reversed_targets, reversed_record = resolve_execution_targets(
            {}, self.configured, reversed_roles
        )
        self.assertEqual(forward_targets, reversed_targets)
        self.assertEqual(
            forward["configured_boundary_root_roles"],
            reversed_record["configured_boundary_root_roles"],
        )
        self.assertEqual(
            forward["execution_plan_id"], reversed_record["execution_plan_id"]
        )

    def test_configured_root_order_and_duplicates_do_not_change_plan_identity(self):
        forward_targets, forward = resolve_execution_targets(
            {}, ["full/b", "full/a", "full/a"], self.roles
        )
        canonical_targets, canonical = resolve_execution_targets(
            {}, ["full/a", "full/b"], self.roles
        )
        self.assertEqual(forward_targets, ["full/b", "full/a", "full/a"])
        self.assertEqual(canonical_targets, ["full/a", "full/b"])
        self.assertEqual(forward["execution_plan_id"], canonical["execution_plan_id"])

    def test_partial_roots_and_metadata_are_canonical_sets(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "tractography_outputs"}
        }
        roles = {"tractography_runs": ["tract/mrtrix", "tract/fsl"]}
        metadata = {
            "tractography_runs": {
                "producer_rule_families": [
                    "tckgen_single_target_mrtrix_st_competitive",
                    "run_single_target_prob_tractography_fsl_competitive",
                ],
                "wildcard_dimensions": ["mode_suffix", "alg", "subject"],
            }
        }
        targets, record = resolve_execution_targets(
            config, self.configured, roles, resolved_role_metadata=metadata
        )
        reversed_targets, reversed_record = resolve_execution_targets(
            config,
            self.configured,
            {"tractography_runs": list(reversed(roles["tractography_runs"]))},
            resolved_role_metadata={
                "tractography_runs": {
                    "producer_rule_families": list(
                        reversed(metadata["tractography_runs"]["producer_rule_families"])
                    ),
                    "wildcard_dimensions": list(
                        reversed(metadata["tractography_runs"]["wildcard_dimensions"])
                    ),
                }
            },
        )
        self.assertEqual(targets, ["tract/fsl", "tract/mrtrix"])
        self.assertEqual(reversed_targets, targets)
        self.assertEqual(
            record["resolved_root_producer_rule_families"],
            [
                "run_single_target_prob_tractography_fsl_competitive",
                "tckgen_single_target_mrtrix_st_competitive",
            ],
        )
        self.assertEqual(
            record["resolved_wildcard_dimensions"],
            ["subject", "alg", "mode_suffix"],
        )
        self.assertEqual(record["execution_plan_id"], reversed_record["execution_plan_id"])

    def test_boundary_selects_only_populated_registered_roles(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        targets, record = resolve_execution_targets(
            config,
            self.configured,
            self.roles,
            resolved_role_metadata=self.role_metadata,
        )
        self.assertEqual(
            targets,
            [
                "masks/seed-left",
                "masks/seed-right",
                "masks/target-left",
                "masks/target-right",
            ],
        )
        self.assertEqual(
            record["selected_boundary_root_roles"],
            ["registered_seed_masks", "registered_target_masks"],
        )
        self.assertIn("configured_output", record["unselected_boundary_root_roles"])
        self.assertIn("tractography_runs", record["unselected_boundary_root_roles"])
        self.assertEqual(
            record["resolved_root_producer_rule_families"],
            ["mni2dwi_seeds_ants", "mni2dwi_targets_ants"],
        )
        self.assertEqual(
            record["resolved_wildcard_dimensions"],
            ["subject", "hemisphere", "compartment"],
        )
        # Registry fields remain the versioned universe of possible producers;
        # resolved fields above are the applicable evidence for this attempt.
        self.assertIn("mni2dwi_seeds_ants", record["producer_rule_families"])
        self.assertIn("hemisphere", record["wildcard_dimensions"])

    def test_partial_boundary_deduplicates_without_reordering(self):
        self.roles["tractography_runs"] = ["tract/fsl", "tract/fsl", "tract/mrtrix"]
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "tractography_outputs"}
        }
        targets, _ = resolve_execution_targets(config, self.configured, self.roles)
        self.assertEqual(targets, ["tract/fsl", "tract/mrtrix"])

    def test_empty_boundary_is_unavailable(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "tractography_inputs"}
        }
        self.assert_code(
            "EXECUTION_BOUNDARY_UNAVAILABLE",
            lambda: resolve_execution_targets(config, self.configured, {}),
        )

    def test_required_populated_roles_and_groups_pass(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        targets, record = resolve_execution_targets(
            config,
            self.configured,
            self.roles,
            required_roles=[
                "registered_seed_masks",
                "registered_target_masks",
                "registered_seed_masks",
            ],
            required_target_groups={
                "subject=01;hemisphere=left;alg=ants": ["masks/seed-left"],
                "subject=01;hemisphere=right;alg=ants": ["masks/seed-right"],
            },
        )
        self.assertEqual(
            targets,
            [
                "masks/seed-left",
                "masks/seed-right",
                "masks/target-left",
                "masks/target-right",
            ],
        )
        self.assertTrue(record["portable_boundary_complete"])

    def test_expected_role_missing_from_nonempty_boundary_is_incomplete(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        self.assert_code(
            "EXECUTION_BOUNDARY_INCOMPLETE",
            lambda: resolve_execution_targets(
                config,
                self.configured,
                self.roles,
                required_roles=["registered_exclusion_masks"],
            ),
        )

    def test_expected_spec_group_missing_from_nonempty_boundary_is_incomplete(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        self.assert_code(
            "EXECUTION_BOUNDARY_INCOMPLETE",
            lambda: resolve_execution_targets(
                config,
                self.configured,
                self.roles,
                required_target_groups={
                    "subject=01;hemisphere=left;compartment=matrix": [],
                    "subject=01;hemisphere=right;compartment=matrix": [
                        "masks/target-right"
                    ],
                },
            ),
        )

    def test_required_role_must_belong_to_selected_boundary_contract(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        self.assert_code(
            "EXECUTION_COMPLETENESS_CONTRACT_INVALID",
            lambda: resolve_execution_targets(
                config,
                self.configured,
                self.roles,
                required_roles=["tractography_runs"],
            ),
        )

    def test_required_group_contract_rejects_bad_shapes_and_empty_ids(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        cases = [
            ["not", "a", "mapping"],
            {"": ["masks/seed-left"]},
            {"seed-left": "masks/seed-left"},
        ]
        for required_groups in cases:
            with self.subTest(required_groups=required_groups):
                self.assert_code(
                    "EXECUTION_COMPLETENESS_CONTRACT_INVALID",
                    lambda required_groups=required_groups: resolve_execution_targets(
                        config,
                        self.configured,
                        self.roles,
                        required_target_groups=required_groups,
                    ),
                )

    def test_resolved_metadata_ignores_unselected_roles_and_deduplicates(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        _, record = resolve_execution_targets(
            config,
            self.configured,
            self.roles,
            resolved_role_metadata=self.role_metadata,
        )
        self.assertNotIn(
            "run_single_target_prob_tractography_fsl_competitive",
            record["resolved_root_producer_rule_families"],
        )
        self.assertEqual(
            record["resolved_root_producer_rule_families"].count("mni2dwi_seeds_ants"),
            1,
        )

    def test_invalid_selected_role_metadata_fails_but_unselected_is_not_consumed(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        metadata = {
            "registered_seed_masks": "not-a-mapping",
            "tractography_runs": "also-not-a-mapping",
        }
        self.assert_code(
            "EXECUTION_ROLE_METADATA_INVALID",
            lambda: resolve_execution_targets(
                config,
                self.configured,
                self.roles,
                resolved_role_metadata=metadata,
            ),
        )

        metadata = {"tractography_runs": "not-a-mapping"}
        _, record = resolve_execution_targets(
            config,
            self.configured,
            self.roles,
            resolved_role_metadata=metadata,
        )
        self.assertEqual(record["resolved_root_producer_rule_families"], [])
        self.assertEqual(record["resolved_wildcard_dimensions"], [])

    def test_resolved_metadata_must_fit_versioned_registry_universe(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        cases = (
            {
                "registered_seed_masks": {
                    "producer_rule_families": ["not_a_registered_mask_producer"],
                    "wildcard_dimensions": ["subject"],
                }
            },
            {
                "registered_seed_masks": {
                    "producer_rule_families": ["mni2dwi_seeds_ants"],
                    "wildcard_dimensions": ["engine"],
                }
            },
        )
        for metadata in cases:
            with self.subTest(metadata=metadata):
                self.assert_code(
                    "EXECUTION_ROLE_METADATA_REGISTRY_MISMATCH",
                    lambda metadata=metadata: resolve_execution_targets(
                        config,
                        self.configured,
                        self.roles,
                        resolved_role_metadata=metadata,
                    ),
                )

    def test_null_unknown_and_unsupported_scope_forms_fail(self):
        cases = [
            ({"execution_scope": None}, "EXECUTION_SCOPE_NULL"),
            ({"execution_scope": []}, "EXECUTION_SCOPE_TYPE"),
            ({"execution_scope": {}}, "EXECUTION_SCOPE_MODE_MISSING"),
            (
                {
                    "execution_scope": {
                        "mode": "boundary",
                        "boundary": "registered_masks",
                        "extra": 1,
                    }
                },
                "EXECUTION_SCOPE_UNKNOWN_FIELD",
            ),
            (
                {"execution_scope": {"mode": "expert", "boundary": "registered_masks"}},
                "EXECUTION_SCOPE_MODE_NOT_AVAILABLE",
            ),
            (
                {"execution_scope": {"mode": "boundary", "boundary": "not-a-boundary"}},
                "EXECUTION_BOUNDARY_UNKNOWN",
            ),
        ]
        for config, code in cases:
            with self.subTest(code=code):
                self.assert_code(
                    code, lambda config=config: normalize_execution_scope(config)
                )

    def test_generalized_profile_is_explicitly_non_executing(self):
        self.assert_code(
            "PROFILE_EXECUTION_NOT_AVAILABLE",
            lambda: reject_unavailable_profile_execution(
                {"parcellation_evaluation": {"profiles": ["thalamus"]}}
            ),
        )

    def test_empty_disabled_profile_placeholder_remains_default_off(self):
        for value in (None, False, {}, []):
            with self.subTest(value=value):
                reject_unavailable_profile_execution({"parcellation_evaluation": value})

    def test_explicit_boundary_conflicts_with_expert_argv(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        self.assert_code(
            "EXECUTION_SELECTOR_CONFLICT",
            lambda: validate_selector_precedence(config, ["--until", "some_rule"]),
        )

    def test_worker_subprocess_selectors_are_not_user_attempt_scope(self):
        class ParserMustNotRun:
            def parse_args(self, _argv):
                raise AssertionError("worker argv must not be parsed as user selectors")

        worker_argv = [
            "--target-jobs",
            "prepare_single_targets_competitive:subject=900001",
            "--allowed-rules",
            "prepare_single_targets_competitive",
            "--force",
            "--mode",
            "subprocess",
        ]
        self.assertEqual(
            get_direct_snakemake_selector_argv(
                worker_argv,
                ParserMustNotRun(),
                is_main_process=False,
            ),
            [],
        )

    def test_controller_direct_selector_preserves_exact_argv(self):
        class StaticParser:
            def parse_args(self, argv):
                self.argv = list(argv)
                return SimpleNamespace(
                    targets=set(),
                    target_jobs=[],
                    until={"some_rule"},
                    omit_from=set(),
                    forcerun=set(),
                    allowed_rules=[],
                    force=False,
                    forceall=False,
                    batch=None,
                )

        parser = StaticParser()
        controller_argv = ["--until", "some_rule", "--printshellcmds"]
        self.assertEqual(
            get_direct_snakemake_selector_argv(
                controller_argv,
                parser,
                is_main_process=True,
            ),
            controller_argv,
        )
        self.assertEqual(parser.argv, controller_argv)

    def test_raw_selector_alone_normalizes_to_recorded_expert_scope(self):
        record = validate_selector_precedence({}, ["--until", "some_rule"])
        self.assertEqual(record["mode"], "expert")
        self.assertEqual(record["argv"], ["--until", "some_rule"])
        self.assertFalse(record["portable_boundary_complete"])

        targets, resolved = resolve_execution_targets(
            {}, self.configured, self.roles, ["--until", "some_rule"]
        )
        self.assertEqual(targets, self.configured)
        self.assertEqual(resolved["mode"], "expert")
        self.assertIsNone(resolved["boundary"])
        self.assertEqual(resolved["argv"], ["--until", "some_rule"])
        self.assertFalse(resolved["portable_boundary_complete"])
        self.assertEqual(
            resolved["selected_boundary_root_roles"], ["configured_output"]
        )

    def test_expert_scope_does_not_claim_or_enforce_portable_completeness(self):
        targets, record = resolve_execution_targets(
            {},
            self.configured,
            self.roles,
            ["--until", "some_rule"],
            required_roles=["not-a-registered-role"],
            required_target_groups={"missing-spec": []},
            resolved_role_metadata=self.role_metadata,
        )
        self.assertEqual(targets, self.configured)
        self.assertEqual(record["mode"], "expert")
        self.assertFalse(record["portable_boundary_complete"])
        self.assertEqual(
            record["resolved_root_producer_rule_families"],
            ["dynamic_configured_producers"],
        )

    def test_direct_selector_conflicts_with_explicit_boundary_during_resolution(self):
        config = {
            "execution_scope": {"mode": "boundary", "boundary": "registered_masks"}
        }
        self.assert_code(
            "EXECUTION_SELECTOR_CONFLICT",
            lambda: resolve_execution_targets(
                config, self.configured, self.roles, ["--until", "some_rule"]
            ),
        )

    def test_strict_confirmatory_mode_rejects_expert_scope(self):
        self.assert_code(
            "EXPERT_SCOPE_FORBIDDEN_STRICT",
            lambda: validate_selector_precedence(
                {}, ["--omit-from", "some_rule"], strict_confirmatory=True
            ),
        )

    def test_legacy_extra_args_are_shell_lexed_without_globbing(self):
        self.assertEqual(
            parse_expert_argv('--until "rule with space" *.nii.gz'),
            ["--until", "rule with space", "*.nii.gz"],
        )

    def test_structured_extra_args_are_preferred_and_mutually_exclusive(self):
        self.assertEqual(
            parse_expert_argv(json_value='["--until", "rule with space"]'),
            ["--until", "rule with space"],
        )
        self.assert_code(
            "EXPERT_SELECTOR_ENCODING_CONFLICT",
            lambda: parse_expert_argv("--until x", '["--until", "x"]'),
        )

    def test_expert_argv_rejects_nul_that_would_corrupt_launcher_transport(self):
        self.assert_code(
            "EXPERT_SELECTOR_ARG_INVALID",
            lambda: parse_expert_argv(json_value='["--until", "bad\\u0000target"]'),
        )
        self.assert_code(
            "EXPERT_SELECTOR_ARG_INVALID",
            lambda: validate_selector_precedence({}, ["--until", "bad\0target"]),
        )


if __name__ == "__main__":
    unittest.main()
