"""Stable execution-boundary resolution for NeuroSnake.

The public boundary names in this module describe artifact roles, not Snakemake
rule names.  Keeping the resolver free of Snakemake imports makes the contract
unit-testable and lets launchers validate the same schema before execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


EXECUTION_BOUNDARY_REGISTRY_VERSION = "2"


class ExecutionScopeError(ValueError):
    """Configuration error with a stable, machine-readable reason code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class BoundaryDefinition:
    artifact_roles: tuple[str, ...]
    description: str
    producer_rule_families: tuple[str, ...] = ()
    wildcard_dimensions: tuple[str, ...] = ()


BOUNDARY_REGISTRY: dict[str, BoundaryDefinition] = {
    "configured_outputs": BoundaryDefinition(
        artifact_roles=("configured_output",),
        description="Every output selected by the effective NeuroSnake configuration.",
        producer_rule_families=("dynamic_configured_producers",),
        wildcard_dimensions=(
            "subject",
            "hemisphere",
            "engine",
            "alg",
            "tr_type",
            "compartment",
            "name",
            "target_name",
            "mode_suffix",
            "relpath",
        ),
    ),
    "preprocessed_dwi": BoundaryDefinition(
        artifact_roles=("preprocessed_dwi",),
        description="Route-resolved preprocessed diffusion data and import provenance.",
        producer_rule_families=(
            "bias_correction_to_nifti",
            "conversion_mri3",
            "import_hcp_preprocessed_dwi",
        ),
        wildcard_dimensions=("subject",),
    ),
    "registered_masks": BoundaryDefinition(
        artifact_roles=(
            "registered_seed_masks",
            "registered_target_masks",
            "registered_exclusion_masks",
            "registered_anatomy_masks",
        ),
        description="All configured seed, target, exclusion, and anatomy mask roots.",
        producer_rule_families=(
            "mni2dwi_seeds_ants",
            "t1_2dwi_seeds_fsl",
            "t1_2dwi_seed_fs",
            "mni2dwi_targets_ants",
            "t1_2dwi_targets_fsl",
            "t1_2dwi_targets_fs",
            "mni2dwi_exclusion_ants",
            "merge_exclusions_ants",
            "mni2dwi_exclusion_fsl",
            "merge_exclusions",
            "t1_2dwi_exclusion_fs",
            "merge_exclusions_fs",
            "t1_brain_correction_with_mask_ants",
            "create_midline_mask_fsl",
            "create_midline_mask_mrtrix",
        ),
        wildcard_dimensions=("subject", "hemisphere", "compartment", "name"),
    ),
    "tractography_inputs": BoundaryDefinition(
        artifact_roles=(
            "fsl_tractography_model",
            "mrtrix_tractography_model",
            "tractography_target_lists",
            "tractography_seed_inputs",
            "fsl_tractography_aux_inputs",
            "mrtrix_tractography_mask_inputs",
        ),
        description="All configured model, seed, target, and exclusion inputs required by tractography.",
        producer_rule_families=(
            "bedpostx_cpu_fsl",
            "bedpostx_gpu_fsl",
            "import_hcp_bedpostx",
            "import_hcp_preprocessed_dwi",
            "gmwmi_mrtrix_ants",
            "fod_mrtrix_ms",
            "fod_mrtrix_ss",
            "prepare_single_targets_competitive",
            "prepare_single_targets_independent",
            "prepare_composite_targets_competitive",
            "prepare_composite_targets_independent",
            "mni2dwi_seeds_ants",
            "t1_2dwi_seeds_fsl",
            "t1_2dwi_seed_fs",
            "seed_to_mif_mrtrix",
            "merge_exclusions_ants",
            "merge_exclusions",
            "merge_exclusions_fs",
            "b0_brain_mask_fsl",
            "target_to_mif_mrtrix",
            "composite_target_to_mif_mrtrix",
            "prepare_competitive_targets_mrtrix_st",
            "prepare_competitive_targets_mrtrix_ct",
            "midline_exclusion_to_mif_mrtrix",
        ),
        wildcard_dimensions=(
            "subject",
            "hemisphere",
            "alg",
            "compartment",
            "name",
            "mode_suffix",
        ),
    ),
    "tractography_outputs": BoundaryDefinition(
        artifact_roles=("tractography_runs",),
        description="Configured FSL/MRtrix tractography run roots before WTA summaries.",
        producer_rule_families=(
            "run_single_target_prob_tractography_fsl_competitive",
            "run_single_target_prob_tractography_fsl_independent",
            "run_composite_target_prob_tractography_fsl_competitive",
            "run_composite_target_prob_tractography_fsl_independent",
            "run_weighted_single_target_prob_tractography_fsl_competitive",
            "run_weighted_single_target_prob_tractography_fsl_independent",
            "run_weighted_composite_target_prob_tractography_fsl_competitive",
            "run_weighted_composite_target_prob_tractography_fsl_independent",
            "tckgen_single_target_mrtrix_st",
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_single_target_mrtrix_st_competitive_weighted",
            "tckgen_composite_mrtrix_ct",
            "tckgen_composite_mrtrix_ct_competitive",
            "tckgen_composite_mrtrix_ct_competitive_weighted",
        ),
        wildcard_dimensions=(
            "subject",
            "hemisphere",
            "alg",
            "compartment",
            "target_name",
            "mode_suffix",
        ),
    ),
    "parcellation_outputs": BoundaryDefinition(
        artifact_roles=("wta_parcellations",),
        description="Configured WTA parcellation and connectivity-map roots.",
        producer_rule_families=(
            "combine_probtrackx_st_compartments",
            "combine_probtrackx_ct_compartments",
            "combine_weighted_probtrackx_st_compartments",
            "combine_weighted_probtrackx_ct_compartments",
            "postanalysis_native_target_stop_mrtrix_st_competitive",
            "combine_competitive_compartments_mrtrix_st",
            "combine_competitive_compartments_mrtrix_ct",
            "combine_competitive_compartments_mrtrix_ct_weighted",
            "connectivity_ratio_map_mrtrix_st",
            "connectivity_ratio_map_mrtrix_ct",
            "mrtrix_competitive_results_to_nifti",
        ),
        wildcard_dimensions=(
            "subject",
            "hemisphere",
            "alg",
            "tr_type",
            "compartment",
            "mode_suffix",
        ),
    ),
    "evaluation_outputs": BoundaryDefinition(
        artifact_roles=(
            "legacy_quant_evaluation",
            "target_parcellation_evaluation",
            "thalamic_reference_evaluation",
            "thalamic_convergence_evaluation",
        ),
        description="Existing Change-0 evaluation roots only; generalized profiles are inactive.",
        producer_rule_families=(
            "classify_tail_fsl_ct",
            "classify_tail_mrtrix_ct",
            "equal_volume_mask_fsl_ct",
            "equal_volume_mask_mrtrix_ct",
            "compartment_microstructure_fsl_ct",
            "compartment_microstructure_mrtrix_ct",
            "reverse_tract_fsl_ct",
            "reverse_tract_mrtrix_ct",
            "compartment_ratio_qc_fsl_ct",
            "compartment_ratio_qc_mrtrix_ct",
            "build_connectivity_target_parcellation",
            "export_thalamic_nuclei_t1_reference",
            "analyze_thalamic_freesurfer_convergence",
            "build_thalamic_validation_bundle",
        ),
        wildcard_dimensions=(
            "subject",
            "hemisphere",
            "engine",
            "alg",
            "compartment",
            "mode_suffix",
        ),
    ),
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _registry_payload() -> dict[str, Any]:
    return {
        "version": EXECUTION_BOUNDARY_REGISTRY_VERSION,
        "boundaries": {
            name: {
                "artifact_roles": list(definition.artifact_roles),
                "description": definition.description,
                "producer_rule_families": list(definition.producer_rule_families),
                "wildcard_dimensions": list(definition.wildcard_dimensions),
            }
            for name, definition in BOUNDARY_REGISTRY.items()
        },
    }


EXECUTION_BOUNDARY_REGISTRY_HASH = hashlib.sha256(
    _canonical_json(_registry_payload()).encode("utf-8")
).hexdigest()


def _fail(code: str, message: str) -> None:
    raise ExecutionScopeError(code, message)


def _as_target_list(
    value: Any,
    context: str,
    *,
    code: str = "EXECUTION_TARGET_CATALOG_INVALID",
) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _fail(
            code,
            f"{context} must be a sequence of concrete target paths.",
        )

    targets: list[str] = []
    for index, raw_target in enumerate(value):
        target = str(raw_target).strip()
        if not target:
            _fail(
                code,
                f"{context}[{index}] is empty.",
            )
        targets.append(target)
    return targets


def _unique_in_order(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _ordered_populated_root_roles(populated_roles: Sequence[str]) -> list[str]:
    """Order catalog roles by the versioned registry, not mapping insertion."""

    populated = set(populated_roles)
    registry_order = _unique_in_order(
        [
            role
            for definition in BOUNDARY_REGISTRY.values()
            for role in definition.artifact_roles
            if role != "configured_output"
        ]
    )
    known = [role for role in registry_order if role in populated]
    unknown = sorted(
        populated.difference(registry_order).difference({"configured_output"})
    )
    return [*known, *unknown]


def _as_name_list(value: Any, context: str, *, code: str) -> list[str]:
    """Normalize a sequence of non-empty provenance/completeness names."""

    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _fail(code, f"{context} must be a sequence of non-empty strings.")

    names: list[str] = []
    for index, raw_name in enumerate(value):
        name = str(raw_name).strip()
        if not name:
            _fail(code, f"{context}[{index}] is empty.")
        names.append(name)
    return _unique_in_order(names)


def _resolved_metadata_values(
    metadata_by_role: Mapping[str, Mapping[str, Sequence[str]]] | None,
    selected_roles: Sequence[str],
    field: str,
) -> list[str]:
    """Collect one metadata field only from populated, selected root roles."""

    if metadata_by_role is None:
        return []
    if not isinstance(metadata_by_role, Mapping):
        _fail(
            "EXECUTION_ROLE_METADATA_INVALID",
            "resolved_role_metadata must be a mapping keyed by artifact role.",
        )

    values: list[str] = []
    for role in selected_roles:
        role_metadata = metadata_by_role.get(role)
        if role_metadata is None:
            continue
        if not isinstance(role_metadata, Mapping):
            _fail(
                "EXECUTION_ROLE_METADATA_INVALID",
                f"resolved_role_metadata[{role!r}] must be a mapping.",
            )
        values.extend(
            _as_name_list(
                role_metadata.get(field, []),
                f"resolved_role_metadata[{role!r}][{field!r}]",
                code="EXECUTION_ROLE_METADATA_INVALID",
            )
        )
    return _unique_in_order(values)


def normalize_boundary_name(value: Any) -> str:
    boundary = str(value or "").strip().lower()
    if not boundary:
        _fail("EXECUTION_BOUNDARY_MISSING", "An execution boundary name is required.")
    if boundary not in BOUNDARY_REGISTRY:
        _fail(
            "EXECUTION_BOUNDARY_UNKNOWN",
            f"Unknown boundary {boundary!r}; expected one of {sorted(BOUNDARY_REGISTRY)}.",
        )
    return boundary


def normalize_execution_scope(config: Mapping[str, Any]) -> dict[str, str]:
    """Validate and normalize the public ``execution_scope`` object.

    Absence is deliberately different from explicit null: absence preserves the
    historical complete configured target set, while null is ambiguous and is
    rejected.
    """

    if "execution_scope" not in config:
        return {
            "mode": "boundary",
            "boundary": "configured_outputs",
            "source": "default",
        }

    raw_scope = config["execution_scope"]
    if raw_scope is None:
        _fail(
            "EXECUTION_SCOPE_NULL",
            "execution_scope cannot be null; omit it or provide a boundary mapping.",
        )
    if not isinstance(raw_scope, Mapping):
        _fail("EXECUTION_SCOPE_TYPE", "execution_scope must be a mapping.")

    allowed_fields = {"mode", "boundary"}
    unknown_fields = sorted(set(raw_scope).difference(allowed_fields))
    if unknown_fields:
        _fail(
            "EXECUTION_SCOPE_UNKNOWN_FIELD",
            f"Unsupported execution_scope fields: {unknown_fields}.",
        )

    mode = str(raw_scope.get("mode", "")).strip().lower()
    if not mode:
        _fail("EXECUTION_SCOPE_MODE_MISSING", "execution_scope.mode is required.")
    if mode != "boundary":
        _fail(
            "EXECUTION_SCOPE_MODE_NOT_AVAILABLE",
            "Only execution_scope.mode='boundary' is supported; "
            "artifact and expert selectors remain non-portable launcher interfaces.",
        )

    boundary = normalize_boundary_name(raw_scope.get("boundary"))

    return {"mode": mode, "boundary": boundary, "source": "config"}


def reject_unavailable_profile_execution(config: Mapping[str, Any]) -> None:
    """Reject the reserved parcellation_evaluation key unless it is empty."""

    if "parcellation_evaluation" not in config:
        return
    value = config["parcellation_evaluation"]
    if value in (None, False, {}, []):
        return
    _fail(
        "PROFILE_EXECUTION_NOT_AVAILABLE",
        "parcellation_evaluation is reserved for the reviewed profile compiler and "
        "cannot alter the production DAG.",
    )


def _validated_expert_argv(values: Sequence[Any]) -> list[str]:
    """Return argv that is safe for the launchers' NUL-delimited transport."""

    argv = [str(value) for value in values]
    for index, value in enumerate(argv):
        if "\0" in value:
            _fail(
                "EXPERT_SELECTOR_ARG_INVALID",
                f"Expert argv element {index} contains a NUL byte.",
            )
    return argv


def parse_expert_argv(raw_value: str = "", json_value: str = "") -> list[str]:
    """Parse compatibility expert arguments without shell word splitting/globbing."""

    raw_value = str(raw_value or "").strip()
    json_value = str(json_value or "").strip()
    if raw_value and json_value:
        _fail(
            "EXPERT_SELECTOR_ENCODING_CONFLICT",
            "Set either EXTRA_SNAKEMAKE_ARGS or EXTRA_SNAKEMAKE_ARGS_JSON, not both.",
        )
    if json_value:
        try:
            parsed = json.loads(json_value)
        except json.JSONDecodeError as exc:
            _fail(
                "EXPERT_SELECTOR_JSON_INVALID", f"Invalid expert argv JSON: {exc.msg}."
            )
        if not isinstance(parsed, list) or any(
            not isinstance(item, str) for item in parsed
        ):
            _fail(
                "EXPERT_SELECTOR_JSON_INVALID",
                "EXTRA_SNAKEMAKE_ARGS_JSON must encode a list of strings.",
            )
        return _validated_expert_argv(parsed)
    if not raw_value:
        return []
    try:
        return _validated_expert_argv(shlex.split(raw_value, posix=True))
    except ValueError as exc:
        _fail(
            "EXPERT_SELECTOR_PARSE_ERROR", f"Cannot parse EXTRA_SNAKEMAKE_ARGS: {exc}."
        )


def get_direct_snakemake_selector_argv(
    process_argv: Sequence[Any],
    argument_parser: Any,
    *,
    is_main_process: bool,
) -> list[str]:
    """Return exact user DAG-selector argv from the controller invocation.

    Snakemake re-evaluates the Snakefile for Python ``run:`` jobs and supplies
    internal selectors such as ``--target-jobs``, ``--allowed-rules``, and
    ``--force`` to that subprocess. Those arguments describe the already
    authorized job selected by the controller; they are not a second user
    execution selector and must not conflict with an explicit
    ``execution_scope``.

    ``argument_parser`` is injected by the Snakefile so this module remains
    free of Snakemake imports and unit-testable. Avoid parsing altogether in a
    worker process: the controller is the only process where direct user
    selectors establish attempt scope.
    """

    argv = _validated_expert_argv(process_argv)
    if not is_main_process:
        return []

    parsed = argument_parser.parse_args(argv)
    selector_values = (
        parsed.targets,
        parsed.target_jobs,
        parsed.until,
        parsed.omit_from,
        parsed.forcerun,
        parsed.allowed_rules,
    )
    has_selector = any(bool(value) for value in selector_values)
    has_selector = has_selector or bool(parsed.force) or bool(parsed.forceall)
    has_selector = has_selector or parsed.batch is not None
    return argv if has_selector else []


def validate_selector_precedence(
    config: Mapping[str, Any],
    expert_argv: Sequence[str] = (),
    *,
    strict_confirmatory: bool = False,
) -> dict[str, Any]:
    """Validate configured-boundary versus raw-selector precedence.

    Raw arguments are retained as an exact argv record. They remain an expert
    compatibility interface and never produce a portable boundary-complete claim.
    """

    reject_unavailable_profile_execution(config)
    argv = _validated_expert_argv(expert_argv)
    explicit_scope = "execution_scope" in config
    if explicit_scope and argv:
        _fail(
            "EXECUTION_SELECTOR_CONFLICT",
            "An explicit execution_scope cannot be combined with positional targets, "
            "DAG selector flags, or expert Snakemake arguments.",
        )
    if argv:
        if strict_confirmatory:
            _fail(
                "EXPERT_SCOPE_FORBIDDEN_STRICT",
                "Raw Snakemake selectors are unavailable in strict confirmatory mode.",
            )
        return {
            "registry_version": EXECUTION_BOUNDARY_REGISTRY_VERSION,
            "mode": "expert",
            "source": "expert_argv",
            "argv": argv,
            "portable_boundary_complete": False,
        }

    scope = normalize_execution_scope(config)
    return {
        "registry_version": EXECUTION_BOUNDARY_REGISTRY_VERSION,
        "mode": scope["mode"],
        "boundary": scope["boundary"],
        "source": scope["source"],
        "argv": [],
        "portable_boundary_complete": True,
    }


def resolve_execution_targets(
    config: Mapping[str, Any],
    configured_targets: Sequence[str],
    targets_by_role: Mapping[str, Sequence[str]],
    expert_argv: Sequence[str] = (),
    *,
    strict_confirmatory: bool = False,
    resolved_role_metadata: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    required_roles: Sequence[str] = (),
    required_target_groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Resolve a public boundary to concrete targets and an auditable record."""

    selector_record = validate_selector_precedence(
        config,
        expert_argv,
        strict_confirmatory=strict_confirmatory,
    )
    if selector_record["mode"] == "expert":
        # Direct Snakemake selectors are applied by Snakemake outside rule-all
        # target construction. Keep the historical configured roots here while
        # recording the selector as non-portable attempt scope.
        scope = {
            "mode": "expert",
            "boundary": "configured_outputs",
            "source": selector_record["source"],
        }
    else:
        scope = normalize_execution_scope(config)
    boundary = scope["boundary"]
    definition = BOUNDARY_REGISTRY[boundary]
    configured = _as_target_list(configured_targets, "configured_targets")

    # A boundary may be globally non-empty while silently omitting one expected
    # role or one WTA/spec expansion. The Snakefile supplies only the roles and
    # concrete spec groups that are applicable to the effective configuration.
    # Expert selectors retain their historical configured-output base and do
    # not inherit portable-boundary completeness claims.
    if selector_record["mode"] == "boundary" and boundary != "configured_outputs":
        expected_roles = _as_name_list(
            required_roles,
            "required_roles",
            code="EXECUTION_COMPLETENESS_CONTRACT_INVALID",
        )
        invalid_roles = [
            role for role in expected_roles if role not in definition.artifact_roles
        ]
        if invalid_roles:
            _fail(
                "EXECUTION_COMPLETENESS_CONTRACT_INVALID",
                f"Boundary {boundary!r} cannot require roles outside its registry "
                f"definition: {invalid_roles}.",
            )
        missing_roles = [
            role
            for role in expected_roles
            if not _as_target_list(
                targets_by_role.get(role, []), f"targets_by_role[{role!r}]"
            )
        ]

        if required_target_groups is None:
            target_groups: Mapping[str, Sequence[str]] = {}
        elif isinstance(required_target_groups, Mapping):
            target_groups = required_target_groups
        else:
            _fail(
                "EXECUTION_COMPLETENESS_CONTRACT_INVALID",
                "required_target_groups must be a mapping from group ID to targets.",
            )

        missing_groups: list[str] = []
        seen_group_ids: set[str] = set()
        for raw_group_id, group_targets in target_groups.items():
            group_id = str(raw_group_id).strip()
            if not group_id:
                _fail(
                    "EXECUTION_COMPLETENESS_CONTRACT_INVALID",
                    "required_target_groups contains an empty group ID.",
                )
            if group_id in seen_group_ids:
                _fail(
                    "EXECUTION_COMPLETENESS_CONTRACT_INVALID",
                    f"required_target_groups contains duplicate normalized ID {group_id!r}.",
                )
            seen_group_ids.add(group_id)
            if not _as_target_list(
                group_targets,
                f"required_target_groups[{group_id!r}]",
                code="EXECUTION_COMPLETENESS_CONTRACT_INVALID",
            ):
                missing_groups.append(group_id)

        if missing_roles or missing_groups:
            details = []
            if missing_roles:
                details.append(f"roles={missing_roles}")
            if missing_groups:
                details.append(f"target_groups={missing_groups}")
            _fail(
                "EXECUTION_BOUNDARY_INCOMPLETE",
                f"Boundary {boundary!r} is missing required expansion roots "
                f"({', '.join(details)}).",
            )

    if boundary == "configured_outputs":
        # Preserve historical ordering and multiplicity exactly for DAG parity.
        resolved_targets = list(configured)
        selected_roles = ["configured_output"]
    else:
        selected_roles = []
        resolved_targets = []
        for role in definition.artifact_roles:
            role_targets = _as_target_list(
                targets_by_role.get(role, []), f"targets_by_role[{role!r}]"
            )
            if not role_targets:
                continue
            selected_roles.append(role)
            resolved_targets.extend(role_targets)
        # Public boundary roots are a semantic set. Canonical sorting makes
        # selector-list order irrelevant without perturbing the historical
        # configured_outputs ordering/multiplicity contract above.
        resolved_targets = sorted(set(resolved_targets))

    if not resolved_targets:
        _fail(
            "EXECUTION_BOUNDARY_UNAVAILABLE",
            f"Boundary {boundary!r} has no targets for the effective configuration.",
        )

    populated_catalog_roles = [
        role
        for role, values in targets_by_role.items()
        if _as_target_list(values, f"targets_by_role[{role!r}]")
    ]
    configured_root_roles = _unique_in_order(
        (["configured_output"] if configured else [])
        + _ordered_populated_root_roles(populated_catalog_roles)
    )
    unselected_root_roles = [
        role for role in configured_root_roles if role not in selected_roles
    ]
    resolved_producers = _resolved_metadata_values(
        resolved_role_metadata, selected_roles, "producer_rule_families"
    )
    resolved_wildcards = _resolved_metadata_values(
        resolved_role_metadata, selected_roles, "wildcard_dimensions"
    )
    dynamic_producer_universe = (
        "dynamic_configured_producers" in definition.producer_rule_families
    )
    unsupported_producers = (
        []
        if dynamic_producer_universe
        else sorted(
            set(resolved_producers).difference(definition.producer_rule_families)
        )
    )
    unsupported_wildcards = sorted(
        set(resolved_wildcards).difference(definition.wildcard_dimensions)
    )
    if unsupported_producers or unsupported_wildcards:
        details = []
        if unsupported_producers:
            details.append(f"producer_rule_families={unsupported_producers}")
        if unsupported_wildcards:
            details.append(f"wildcard_dimensions={unsupported_wildcards}")
        _fail(
            "EXECUTION_ROLE_METADATA_REGISTRY_MISMATCH",
            f"Resolved metadata for boundary {boundary!r} exceeds its versioned "
            f"registry universe ({', '.join(details)}).",
        )

    if dynamic_producer_universe:
        resolved_producers = sorted(set(resolved_producers))
    else:
        resolved_producer_set = set(resolved_producers)
        resolved_producers = [
            producer
            for producer in definition.producer_rule_families
            if producer in resolved_producer_set
        ]
    resolved_wildcard_set = set(resolved_wildcards)
    resolved_wildcards = [
        dimension
        for dimension in definition.wildcard_dimensions
        if dimension in resolved_wildcard_set
    ]

    record: dict[str, Any] = {
        "registry_version": EXECUTION_BOUNDARY_REGISTRY_VERSION,
        "registry_hash": EXECUTION_BOUNDARY_REGISTRY_HASH,
        "mode": selector_record["mode"],
        "boundary": (boundary if selector_record["mode"] == "boundary" else None),
        "source": scope["source"],
        "argv": list(selector_record.get("argv", [])),
        "portable_boundary_complete": selector_record["portable_boundary_complete"],
        "configured_boundary_root_roles": configured_root_roles,
        "selected_boundary_root_roles": selected_roles,
        "unselected_boundary_root_roles": unselected_root_roles,
        "producer_rule_families": list(definition.producer_rule_families),
        "wildcard_dimensions": list(definition.wildcard_dimensions),
        "resolved_root_producer_rule_families": resolved_producers,
        "resolved_wildcard_dimensions": resolved_wildcards,
        "targets": list(resolved_targets),
    }
    plan_payload = {
        key: value
        for key, value in record.items()
        if key not in {"source", "execution_plan_id"}
    }
    # Root ordering and duplicate spelling are compatibility details for
    # configured_outputs, not distinct execution plans.
    plan_payload["targets"] = sorted(set(record["targets"]))
    record["execution_plan_id"] = hashlib.sha256(
        _canonical_json(plan_payload).encode("utf-8")
    ).hexdigest()
    return resolved_targets, record


def _load_yaml_config(path: str) -> Mapping[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - launcher environment guard
        _fail("EXECUTION_SCOPE_YAML_UNAVAILABLE", f"PyYAML is required: {exc}.")
    with open(path, encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, Mapping):
        _fail("EXECUTION_CONFIG_TYPE", "The NeuroSnake config root must be a mapping.")
    return loaded


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="validate a config/selector combination and emit its scope record",
    )
    inspect_parser.add_argument("config")
    inspect_parser.add_argument("--extra-args", default="")
    inspect_parser.add_argument("--extra-args-json", default="")
    inspect_parser.add_argument("--strict-confirmatory", action="store_true")

    parse_parser = subparsers.add_parser(
        "parse-extra", help="emit expert arguments as a NUL-delimited argv stream"
    )
    parse_parser.add_argument("--extra-args", default="")
    parse_parser.add_argument("--extra-args-json", default="")

    boundary_parser = subparsers.add_parser(
        "validate-boundary", help="validate and normalize one public boundary name"
    )
    boundary_parser.add_argument("boundary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    try:
        if args.command == "validate-boundary":
            print(normalize_boundary_name(args.boundary))
            return 0
        expert_argv = parse_expert_argv(args.extra_args, args.extra_args_json)
        if args.command == "parse-extra":
            for value in expert_argv:
                sys.stdout.buffer.write(value.encode("utf-8") + b"\0")
            return 0

        config = _load_yaml_config(args.config)
        record = validate_selector_precedence(
            config,
            expert_argv,
            strict_confirmatory=args.strict_confirmatory,
        )
        print(json.dumps(record, sort_keys=True, separators=(",", ":")))
        return 0
    except ExecutionScopeError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
