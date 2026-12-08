#!/usr/bin/env python3
"""Generate isolated NeuroSnake dry-run configs and assertion sidecars.

Generated configs intentionally live outside the tracked source tree.  Each
config has a neighboring ``.expect.json`` file describing the route families
that must (and must not) appear in the normalized Snakemake job inventory.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = Path(__file__).resolve().parent / "base_config.yaml"
DEFAULT_RUN_ROOT = Path(tempfile.gettempdir()) / "neurosnake-dryrun"
sys.path.insert(0, str(ROOT / "workflow" / "scripts"))

REPOSITORY_SINGULARITY_PATHS = {
    "fsl": ROOT / "profiles" / "containers" / "fsl.sif",
    "mrtrix": ROOT / "profiles" / "containers" / "mrtrix_with_fsl.sif",
    "ants": ROOT / "profiles" / "containers" / "ants.sif",
    "synthstrip": ROOT / "profiles" / "containers" / "freesurfer.sif",
    "freesurfer": ROOT / "profiles" / "containers" / "freesurfer.sif",
    "synthmorph": ROOT / "profiles" / "containers" / "synthmorph_latest.sif",
    "freesurfer_fsl_ants": (
        ROOT / "profiles" / "containers" / "freesurfer_fsl_ants.sif"
    ),
    "bash_python": ROOT / "profiles" / "containers" / "bash_python.sif",
    "mrtrix_ants": ROOT / "profiles" / "containers" / "mrtrix_with_ants.sif",
    "env_file_setter": ROOT / "workflow" / "scripts" / "export_vars.sh",
}

from config_stage_selector import canonicalize_stage_selector  # noqa: E402


EXECUTION_REGISTRY_HASH = (
    "143343e74ef55da5172ec3f23c322fdb96e4ed1650c0e641a99b8d3756fb2818"
)

STAGE_RULE_ALIASES = {
    "seed_t12dwi_ants": "seed_mni2dwi_ants",
    "composite_post_tract_fsl_single_targets": "single_target_post_tract_fsl",
    "composite_post_tract_fsl_composite_targets": "composite_post_tract_fsl",
}

CONFIGURED_SCOPE_EVIDENCE = {
    "selected_roles": ["configured_output"],
    "producers": [
        "bias_correction_to_nifti",
        "combine_competitive_compartments_mrtrix_ct",
        "combine_competitive_compartments_mrtrix_st",
        "combine_probtrackx_ct_compartments",
        "combine_probtrackx_st_compartments",
        "create_midline_mask_fsl",
        "create_midline_mask_mrtrix",
        "merge_exclusions",
        "merge_exclusions_ants",
        "merge_exclusions_fs",
        "mni2dwi_exclusion_ants",
        "mni2dwi_exclusion_fsl",
        "mni2dwi_seeds_ants",
        "mni2dwi_targets_ants",
        "mrtrix_competitive_results_to_nifti",
        "prepare_composite_targets_competitive",
        "prepare_single_targets_competitive",
        "run_composite_target_prob_tractography_fsl_competitive",
        "run_single_target_prob_tractography_fsl_competitive",
        "t1_2dwi_exclusion_fs",
        "t1_2dwi_seed_fs",
        "t1_2dwi_seeds_fsl",
        "t1_2dwi_targets_fs",
        "t1_2dwi_targets_fsl",
    ],
    "wildcards": [
        "subject",
        "hemisphere",
        "alg",
        "tr_type",
        "compartment",
        "name",
        "mode_suffix",
    ],
}

PARTIAL_SCOPE_EVIDENCE = {
    "preprocessed_dwi": {
        "selected_roles": ["preprocessed_dwi"],
        "producers": ["bias_correction_to_nifti", "conversion_mri3"],
        "wildcards": ["subject"],
    },
    "registered_masks": {
        "selected_roles": [
            "registered_seed_masks",
            "registered_target_masks",
            "registered_exclusion_masks",
            "registered_anatomy_masks",
        ],
        "producers": [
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
            "create_midline_mask_fsl",
            "create_midline_mask_mrtrix",
        ],
        "wildcards": ["subject", "hemisphere", "compartment", "name"],
    },
    "tractography_inputs": {
        "selected_roles": [
            "fsl_tractography_model",
            "mrtrix_tractography_model",
            "tractography_target_lists",
            "tractography_seed_inputs",
            "fsl_tractography_aux_inputs",
            "mrtrix_tractography_mask_inputs",
        ],
        "producers": [
            "bedpostx_cpu_fsl",
            "gmwmi_mrtrix_ants",
            "fod_mrtrix_ms",
            "prepare_single_targets_competitive",
            "prepare_composite_targets_competitive",
            "mni2dwi_seeds_ants",
            "seed_to_mif_mrtrix",
            "merge_exclusions_ants",
            "b0_brain_mask_fsl",
            "target_to_mif_mrtrix",
            "composite_target_to_mif_mrtrix",
            "prepare_competitive_targets_mrtrix_st",
            "prepare_competitive_targets_mrtrix_ct",
            "midline_exclusion_to_mif_mrtrix",
        ],
        "wildcards": [
            "subject",
            "hemisphere",
            "alg",
            "compartment",
            "name",
            "mode_suffix",
        ],
    },
    "tractography_outputs": {
        "selected_roles": ["tractography_runs"],
        "producers": [
            "run_single_target_prob_tractography_fsl_competitive",
            "run_composite_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
        ],
        "wildcards": [
            "subject",
            "hemisphere",
            "alg",
            "mode_suffix",
        ],
    },
    "parcellation_outputs": {
        "selected_roles": ["wta_parcellations"],
        "producers": [
            "combine_probtrackx_st_compartments",
            "combine_probtrackx_ct_compartments",
            "combine_competitive_compartments_mrtrix_st",
            "combine_competitive_compartments_mrtrix_ct",
            "mrtrix_competitive_results_to_nifti",
        ],
        "wildcards": [
            "subject",
            "hemisphere",
            "alg",
            "tr_type",
            "mode_suffix",
        ],
    },
}

EVALUATION_SCOPE_EVIDENCE = {
    "scope_evaluation_outputs": {
        "selected_roles": ["legacy_quant_evaluation"],
        "producers": [
            "classify_tail_fsl_ct",
            "classify_tail_mrtrix_ct",
            "equal_volume_mask_fsl_ct",
            "equal_volume_mask_mrtrix_ct",
            "compartment_microstructure_fsl_ct",
            "compartment_microstructure_mrtrix_ct",
            "reverse_tract_mrtrix_ct",
            "compartment_ratio_qc_fsl_ct",
            "compartment_ratio_qc_mrtrix_ct",
        ],
        "wildcards": [
            "subject",
            "hemisphere",
            "alg",
            "compartment",
            "mode_suffix",
        ],
    },
    "thalamus_target_parcellation": {
        "selected_roles": ["target_parcellation_evaluation"],
        "producers": ["build_connectivity_target_parcellation"],
        "wildcards": [
            "subject",
            "hemisphere",
            "engine",
            "alg",
            "mode_suffix",
        ],
    },
}


def deep_merge(dst: dict, src: dict) -> None:
    """Recursively merge mappings; lists and scalars replace wholesale."""
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            deep_merge(dst[key], value)
        else:
            dst[key] = copy.deepcopy(value)


def expected_normalized_stages(config: dict) -> list[str]:
    """Independently expand a generated selector into its expected record."""
    canonical_config = canonicalize_stage_selector(config, require=True)
    raw_stages = canonical_config["enabled_stages"]
    if not isinstance(raw_stages, list):
        raise ValueError("generated scenario must contain a list stage selector")

    expanded: list[str] = []
    for entry in raw_stages:
        if isinstance(entry, str):
            token = entry.strip()
            if token:
                expanded.append(token)
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"unsupported generated stage entry: {entry!r}")
        for raw_base, raw_algorithms in entry.items():
            base = str(raw_base).strip()
            if not base:
                continue
            algorithms = raw_algorithms
            if isinstance(algorithms, dict):
                algorithms = algorithms.get("algorithms", algorithms.get("backends"))
            if isinstance(algorithms, bool):
                if algorithms:
                    expanded.append(base)
                continue
            if algorithms is None:
                expanded.append(base)
                continue
            if isinstance(algorithms, str):
                algorithms = [algorithms]
            if not isinstance(algorithms, (list, tuple, set)):
                raise ValueError(
                    f"unsupported algorithms for generated stage {base!r}: "
                    f"{raw_algorithms!r}"
                )
            normalized_algorithms = [
                str(value).strip().lower() for value in algorithms if str(value).strip()
            ]
            if normalized_algorithms:
                expanded.extend(
                    f"{base}_{algorithm}" for algorithm in normalized_algorithms
                )
            else:
                expanded.append(base)

    normalized: list[str] = []
    seen: set[str] = set()
    for stage in expanded:
        resolved = STAGE_RULE_ALIASES.get(stage.lower(), stage)
        if resolved not in seen:
            seen.add(resolved)
            normalized.append(resolved)
    return normalized


COMMON_STAGES = [
    "preprocess",
    {"seed_mni2dwi": ["ants", "fsl", "fs"]},
    {"target_left_to_DWI": ["ants", "fsl", "fs"]},
    {"target_right_to_DWI": ["ants", "fsl", "fs"]},
    "exclusion_masks_ants",
    "exclusion_masks_fsl",
    "exclusion_masks_fs",
    "bedpostx_gpu",
    "5tt_mrtrix",
    "multishell_fod_mrtrix",
    "create_midline_mask_fsl",
    "create_midline_mask_mrtrix",
]

# Production WTA overlays request tractography outputs and rely on Snakemake to
# pull the engine-specific BedpostX/FOD/5TT models through the dependency graph.
# Keeping those model stages absent here prevents the boundary tests from
# masking catalog omissions with explicitly configured standalone model roots.
WTA_STAGES = [
    "preprocess",
    {"seed_mni2dwi": ["ants", "fsl", "fs"]},
    {"target_left_to_DWI": ["ants", "fsl", "fs"]},
    {"target_right_to_DWI": ["ants", "fsl", "fs"]},
    "exclusion_masks_ants",
    "exclusion_masks_fsl",
    "exclusion_masks_fs",
    "create_midline_mask_fsl",
    "create_midline_mask_mrtrix",
]

FSL_LEGACY_STAGES = [
    "tractography_single_target_fsl",
    "tractography_composite_target_fsl",
    "single_target_post_tract_fsl",
    "composite_post_tract_fsl",
]

MRTRIX_LEGACY_STAGES = [
    "tractography_single_target_mrtrix",
    "tractography_composite_target_mrtrix",
]


def _expect(
    *,
    required: list[str],
    forbidden: list[str] | None = None,
    required_log_patterns: list[str] | None = None,
    forbidden_log_patterns: list[str] | None = None,
    expected_outcome: str = "pass",
    expected_snakemake_exit: int = 0,
    note: str = "",
) -> dict:
    return {
        "required_rules": required,
        "forbidden_rules": forbidden or [],
        "required_log_patterns": required_log_patterns or [],
        "forbidden_log_patterns": forbidden_log_patterns or [],
        "expected_outcome": expected_outcome,
        "expected_snakemake_exit": expected_snakemake_exit,
        "note": note,
    }


def _fsl_legacy(mode: str, algorithm: str) -> dict:
    other = "independent" if mode == "competitive" else "competitive"
    return {
        "overrides": {
            "enabled_stages": COMMON_STAGES + FSL_LEGACY_STAGES,
            "probtrackx_fsl": {"mode": mode, "mask_alg": algorithm},
        },
        "expect": _expect(
            required=[
                "eddy_and_topup_multishell",
                f"run_single_target_prob_tractography_fsl_{mode}",
                f"run_composite_target_prob_tractography_fsl_{mode}",
            ],
            forbidden=[
                "eddy_and_topup_singleshell",
                "import_hcp_preprocessed_dwi",
                f"run_single_target_prob_tractography_fsl_{other}",
                f"run_composite_target_prob_tractography_fsl_{other}",
            ],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    }


def _mrtrix_legacy(mode: str) -> dict:
    if mode == "competitive":
        required = [
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
        ]
        forbidden = [
            "tckgen_single_target_mrtrix_st",
            "tckgen_composite_mrtrix_ct",
        ]
    else:
        required = [
            "tckgen_single_target_mrtrix_st",
            "tckgen_composite_mrtrix_ct",
        ]
        forbidden = [
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
        ]
    return {
        "overrides": {
            "enabled_stages": COMMON_STAGES + MRTRIX_LEGACY_STAGES,
            "mrtrix_tractography": {"mode": mode},
        },
        "expect": _expect(
            required=["eddy_and_topup_multishell", *required],
            forbidden=[
                "eddy_and_topup_singleshell",
                "import_hcp_preprocessed_dwi",
                *forbidden,
            ],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    }


def _wta(engine: str) -> dict:
    engines = {}
    required = ["eddy_and_topup_multishell"]
    if engine in {"fsl", "both"}:
        engines["fsl"] = {
            "enabled": True,
            "mask_algs": ["ants", "fsl", "fs"],
            "target_types": ["single", "composite"],
            "modes": ["competitive", "independent"],
        }
        required.extend(
            [
                "run_single_target_prob_tractography_fsl_competitive",
                "run_single_target_prob_tractography_fsl_independent",
                "run_composite_target_prob_tractography_fsl_competitive",
                "run_composite_target_prob_tractography_fsl_independent",
            ]
        )
    if engine in {"mrtrix", "both"}:
        engines["mrtrix"] = {
            "enabled": True,
            "mask_algs": ["ants", "fsl", "fs"],
            "target_types": ["single", "composite"],
            "modes": ["competitive", "independent"],
        }
        required.extend(
            [
                "tckgen_single_target_mrtrix_st",
                "tckgen_single_target_mrtrix_st_competitive",
                "tckgen_composite_mrtrix_ct",
                "tckgen_composite_mrtrix_ct_competitive",
            ]
        )
    return {
        "overrides": {
            "enabled_stages": WTA_STAGES,
            "WTA_tractography": {"engines": engines},
        },
        "expect": _expect(
            required=required,
            forbidden=[
                "eddy_and_topup_singleshell",
                "import_hcp_preprocessed_dwi",
            ],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    }


def _scope_wta(boundary: str) -> dict:
    """Build one WTA-only scenario for an execution-boundary completion root."""
    required_by_boundary = {
        "preprocessed_dwi": ["eddy_and_topup_multishell"],
        "registered_masks": [
            "eddy_and_topup_multishell",
            "mni2dwi_seeds_ants",
            "mni2dwi_targets_ants",
            "mni2dwi_exclusion_ants",
            "create_midline_mask_fsl",
        ],
        "tractography_inputs": [
            "eddy_and_topup_multishell",
            "bedpostx_cpu_fsl",
            "tt5_mrtrix",
            "fod_mrtrix_ms",
            "prepare_single_targets_competitive",
            "prepare_composite_targets_competitive",
        ],
        "tractography_outputs": [
            "eddy_and_topup_multishell",
            "bedpostx_cpu_fsl",
            "fod_mrtrix_ms",
            "run_single_target_prob_tractography_fsl_competitive",
            "run_composite_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
        ],
        "parcellation_outputs": [
            "eddy_and_topup_multishell",
            "run_single_target_prob_tractography_fsl_competitive",
            "run_composite_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
            "combine_competitive_compartments_mrtrix_st",
            "combine_competitive_compartments_mrtrix_ct",
            "mrtrix_competitive_results_to_nifti",
        ],
    }
    forbidden_by_boundary = {
        "preprocessed_dwi": [
            "mni2dwi_seeds_ants",
            "mni2dwi_targets_ants",
            "bedpostx_cpu_fsl",
            "bedpostx_gpu_fsl",
            "fod_mrtrix_ms",
            "prepare_single_targets_competitive",
            "run_single_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive",
            "combine_competitive_compartments_mrtrix_st",
            "classify_tail_fsl_ct",
        ],
        "registered_masks": [
            "bedpostx_cpu_fsl",
            "bedpostx_gpu_fsl",
            "fod_mrtrix_ms",
            "prepare_single_targets_competitive",
            "run_single_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive",
            "combine_competitive_compartments_mrtrix_st",
            "classify_tail_fsl_ct",
        ],
        "tractography_inputs": [
            "run_single_target_prob_tractography_fsl_competitive",
            "run_composite_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
            "collect_probtrackx_st_raw_compartment",
            "combine_competitive_compartments_mrtrix_st",
            "classify_tail_fsl_ct",
        ],
        "tractography_outputs": [
            "collect_probtrackx_st_raw_compartment",
            "combine_probtrackx_st_compartments",
            "sift2_weighting_single_target_mrtrix_st_competitive",
            "weighted_density_per_target_mrtrix_st_competitive",
            "combine_competitive_compartments_mrtrix_st",
            "mrtrix_competitive_results_to_nifti",
            "classify_tail_fsl_ct",
        ],
        "parcellation_outputs": [
            "classify_tail_fsl_ct",
            "classify_tail_mrtrix_ct",
            "build_connectivity_target_parcellation",
            "export_thalamic_nuclei_t1_reference",
            "analyze_thalamic_freesurfer_convergence",
        ],
    }
    return {
        "overrides": {
            "enabled_stages": WTA_STAGES,
            "execution_scope": {"mode": "boundary", "boundary": boundary},
            "mrtrix_nifti_export": True,
            "WTA_tractography": {
                "engines": {
                    "fsl": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["single", "composite"],
                        "modes": ["competitive"],
                    },
                    "mrtrix": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["single", "composite"],
                        "modes": ["competitive"],
                    },
                }
            },
        },
        "expect": _expect(
            required=required_by_boundary[boundary],
            forbidden=forbidden_by_boundary[boundary],
            forbidden_log_patterns=[
                "config key 'enabled_rules' is deprecated",
            ],
        ),
    }


def _incomplete_parcellation_targets() -> dict:
    """Require cumulative boundary completeness to reject empty discovery."""
    spec = _scope_wta("parcellation_outputs")
    deep_merge(
        spec["overrides"],
        {
            "masks": {
                "left": {
                    "target_mask_dir": {
                        "thalamus": {
                            "path": "thalamic_new/targets/empty",
                        }
                    }
                }
            }
        },
    )
    spec["expect"] = _expect(
        required=[],
        required_log_patterns=[
            "[EXECUTION_BOUNDARY_INCOMPLETE]",
            "target_groups=",
        ],
        forbidden_log_patterns=["NEUROSNAKE_EXECUTION_SCOPE_RECORD="],
        expected_snakemake_exit=1,
    )
    return spec


def _empty_wta_blocks_legacy_fallback() -> dict:
    return {
        "overrides": {
            "enabled_stages": COMMON_STAGES + FSL_LEGACY_STAGES,
            "WTA_tractography": {},
            "execution_scope": {
                "mode": "boundary",
                "boundary": "tractography_outputs",
            },
        },
        "expect": _expect(
            required=[],
            required_log_patterns=[
                "[EXECUTION_BOUNDARY_UNAVAILABLE]",
                "has no targets",
            ],
            forbidden_log_patterns=["NEUROSNAKE_EXECUTION_SCOPE_RECORD="],
            expected_snakemake_exit=1,
        ),
    }


def _midline_only_preprocessed_unavailable() -> dict:
    return {
        "overrides": {
            "enabled_stages": ["create_midline_mask_fsl"],
            "execution_scope": {
                "mode": "boundary",
                "boundary": "preprocessed_dwi",
            },
        },
        "expect": _expect(
            required=[],
            required_log_patterns=[
                "[EXECUTION_BOUNDARY_UNAVAILABLE]",
                "has no targets",
            ],
            forbidden_log_patterns=["NEUROSNAKE_EXECUTION_SCOPE_RECORD="],
            expected_snakemake_exit=1,
        ),
    }


def _configured_outputs_midline_only() -> dict:
    return {
        "overrides": {
            "enabled_stages": ["create_midline_mask_fsl"],
        },
        "expect": {
            **_expect(
                required=["create_midline_mask_fsl"],
                forbidden=[
                    "bias_correction_to_nifti",
                    "import_hcp_preprocessed_dwi",
                    "bedpostx_gpu_fsl",
                    "run_single_target_prob_tractography_fsl_competitive",
                    "tckgen_single_target_mrtrix_st_competitive",
                ],
                forbidden_log_patterns=[
                    "config key 'enabled_rules' is deprecated"
                ],
            ),
            "expected_selected_boundary_root_roles": ["configured_output"],
            "expected_resolved_producer_rule_families": [
                "create_midline_mask_fsl"
            ],
            "expected_resolved_wildcard_dimensions": ["subject"],
        },
    }


def _legacy_fsl_inputs_scope() -> dict:
    spec = _fsl_legacy("independent", "fs")
    spec["overrides"]["execution_scope"] = {
        "mode": "boundary",
        "boundary": "tractography_inputs",
    }
    spec["expect"] = _expect(
        required=[
            "eddy_and_topup_multishell",
            "bedpostx_gpu_fsl",
            "prepare_single_targets_independent",
            "prepare_composite_targets_independent",
            "t1_2dwi_seed_fs",
            "merge_exclusions_fs",
            "b0_brain_mask_fsl",
        ],
        forbidden=[
            "run_single_target_prob_tractography_fsl_independent",
            "run_composite_target_prob_tractography_fsl_independent",
            "tckgen_single_target_mrtrix_st",
            "tckgen_composite_mrtrix_ct",
        ],
        forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
    )
    spec["expect"].update(
        {
            "expected_selected_boundary_root_roles": [
                "fsl_tractography_model",
                "tractography_target_lists",
                "tractography_seed_inputs",
                "fsl_tractography_aux_inputs",
            ],
            "expected_resolved_producer_rule_families": [
                "bedpostx_gpu_fsl",
                "prepare_single_targets_independent",
                "prepare_composite_targets_independent",
                "t1_2dwi_seed_fs",
                "merge_exclusions_fs",
                "b0_brain_mask_fsl",
            ],
            "expected_resolved_wildcard_dimensions": [
                "subject",
                "hemisphere",
                "alg",
                "compartment",
            ],
        }
    )
    spec["mask_family"] = "striatum"
    spec["suppress_default_scope_evidence"] = True
    return spec


def _legacy_mrtrix_outputs_scope() -> dict:
    spec = _mrtrix_legacy("competitive")
    spec["overrides"]["execution_scope"] = {
        "mode": "boundary",
        "boundary": "tractography_outputs",
    }
    spec["expect"].update(
        {
            "expected_selected_boundary_root_roles": ["tractography_runs"],
            "expected_resolved_producer_rule_families": [
                "tckgen_single_target_mrtrix_st_competitive",
                "tckgen_composite_mrtrix_ct_competitive",
            ],
            "expected_resolved_wildcard_dimensions": [
                "subject",
                "hemisphere",
                "alg",
                "mode_suffix",
            ],
        }
    )
    spec["mask_family"] = "striatum"
    spec["suppress_default_scope_evidence"] = True
    return spec


def _legacy_mixed_parcellation_scope() -> dict:
    return {
        "overrides": {
            "enabled_stages": COMMON_STAGES + FSL_LEGACY_STAGES + MRTRIX_LEGACY_STAGES,
            "probtrackx_fsl": {"mode": "independent", "mask_alg": "ants"},
            "mrtrix_tractography": {"mode": "independent"},
            "execution_scope": {
                "mode": "boundary",
                "boundary": "parcellation_outputs",
            },
        },
        "expect": {
            **_expect(
                required=[
                    "eddy_and_topup_multishell",
                    "run_single_target_prob_tractography_fsl_independent",
                    "run_composite_target_prob_tractography_fsl_independent",
                    "tckgen_single_target_mrtrix_st",
                    "tckgen_composite_mrtrix_ct",
                    "combine_probtrackx_st_compartments",
                    "combine_probtrackx_ct_compartments",
                    "connectivity_ratio_map_mrtrix_st",
                    "connectivity_ratio_map_mrtrix_ct",
                ],
                forbidden=[
                    "run_single_target_prob_tractography_fsl_competitive",
                    "run_composite_target_prob_tractography_fsl_competitive",
                    "tckgen_single_target_mrtrix_st_competitive",
                    "tckgen_composite_mrtrix_ct_competitive",
                    "combine_competitive_compartments_mrtrix_st",
                    "combine_competitive_compartments_mrtrix_ct",
                ],
                forbidden_log_patterns=[
                    "config key 'enabled_rules' is deprecated"
                ],
            ),
            "expected_selected_boundary_root_roles": ["wta_parcellations"],
            "expected_resolved_producer_rule_families": [
                "combine_probtrackx_st_compartments",
                "combine_probtrackx_ct_compartments",
                "connectivity_ratio_map_mrtrix_st",
                "connectivity_ratio_map_mrtrix_ct",
            ],
            "expected_resolved_wildcard_dimensions": [
                "subject",
                "hemisphere",
                "alg",
                "compartment",
                "mode_suffix",
            ],
        },
        "mask_family": "striatum",
        "suppress_default_scope_evidence": True,
    }


def _quant(boundary: str | None = None) -> dict:
    overrides = {
        "pipeline_settings": {"compartments": ["striosome", "matrix"]},
        "enabled_stages": WTA_STAGES,
        "WTA_tractography": {
            "engines": {
                "fsl": {
                    "enabled": True,
                    "mask_algs": ["ants"],
                    "target_types": ["composite"],
                    "modes": ["competitive"],
                },
                "mrtrix": {
                    "enabled": True,
                    "mask_algs": ["ants"],
                    "target_types": ["composite"],
                    "modes": ["competitive"],
                },
            }
        },
        "compartment_quant": {
            "classification": {"enabled": True, "engines": ["fsl", "mrtrix"]},
            "equal_volume_masks": {"enabled": True, "engines": ["fsl", "mrtrix"]},
            "ratio_qc": {"enabled": True, "engines": ["fsl", "mrtrix"]},
            "microstructure": {"enabled": True, "engines": ["fsl", "mrtrix"]},
            "reverse_tract": {"enabled": True, "engines": ["mrtrix"]},
        },
    }
    required = [
        "eddy_and_topup_multishell",
        "classify_tail_fsl_ct",
        "classify_tail_mrtrix_ct",
        "equal_volume_mask_fsl_ct",
        "equal_volume_mask_mrtrix_ct",
        "compartment_ratio_qc_fsl_ct",
        "compartment_ratio_qc_mrtrix_ct",
    ]
    forbidden = ["eddy_and_topup_singleshell", "import_hcp_preprocessed_dwi"]
    if boundary:
        overrides["execution_scope"] = {"mode": "boundary", "boundary": boundary}
        required.extend(
            [
                "run_composite_target_prob_tractography_fsl_competitive",
                "tckgen_composite_mrtrix_ct_competitive",
                "combine_competitive_compartments_mrtrix_ct",
            ]
        )
        forbidden.extend(
            [
                "build_connectivity_target_parcellation",
                "export_thalamic_nuclei_t1_reference",
                "analyze_thalamic_freesurfer_convergence",
            ]
        )
    return {
        "overrides": overrides,
        "expect": _expect(
            required=required,
            forbidden=forbidden,
            forbidden_log_patterns=[
                "config key 'enabled_rules' is deprecated",
            ],
        ),
        "mask_family": "striatum",
    }


def _quant_default_off(explicit_empty_block: bool) -> dict:
    """Build one half of the absent/explicit-empty quant default-off gate."""
    overrides = {
        "pipeline_settings": {"compartments": ["striosome", "matrix"]},
        "enabled_stages": WTA_STAGES,
        "WTA_tractography": {
            "engines": {
                "fsl": {
                    "enabled": True,
                    "mask_algs": ["ants"],
                    "target_types": ["composite"],
                    "modes": ["competitive"],
                },
                "mrtrix": {
                    "enabled": True,
                    "mask_algs": ["ants"],
                    "target_types": ["composite"],
                    "modes": ["competitive"],
                },
            }
        },
    }
    if explicit_empty_block:
        overrides["compartment_quant"] = {}

    expectation = _expect(
        required=[
            "run_composite_target_prob_tractography_fsl_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
            "combine_probtrackx_ct_compartments",
            "combine_competitive_compartments_mrtrix_ct",
        ],
        forbidden=[
            "classify_tail_fsl_ct",
            "classify_tail_mrtrix_ct",
            "equal_volume_mask_fsl_ct",
            "equal_volume_mask_mrtrix_ct",
            "compartment_ratio_qc_fsl_ct",
            "compartment_ratio_qc_mrtrix_ct",
            "tensor_fit_fsl",
            "tensor_fit_mrtrix",
            "compartment_microstructure_fsl_ct",
            "compartment_microstructure_mrtrix_ct",
            "extrastriate_gm_seed_cq",
            "reverse_tract_fsl_ct",
            "reverse_tract_mrtrix_ct",
        ],
        forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
    )
    expectation["inventory_parity_group"] = "quant_default_off"
    return {
        "overrides": overrides,
        "expect": expectation,
        "mask_family": "striatum",
    }


def _configured_outputs_parity(explicit: bool) -> dict:
    """Build one half of the absent/explicit configured-output parity gate."""
    overrides = {
        "enabled_stages": WTA_STAGES,
        "mrtrix_nifti_export": True,
        "WTA_tractography": {
            "engines": {
                "fsl": {
                    "enabled": True,
                    "mask_algs": ["ants"],
                    "target_types": ["single", "composite"],
                    "modes": ["competitive"],
                },
                "mrtrix": {
                    "enabled": True,
                    "mask_algs": ["ants"],
                    "target_types": ["single", "composite"],
                    "modes": ["competitive"],
                },
            }
        },
    }
    if explicit:
        overrides["execution_scope"] = {
            "mode": "boundary",
            "boundary": "configured_outputs",
        }
    expectation = _expect(
        required=[
            "eddy_and_topup_multishell",
            "run_single_target_prob_tractography_fsl_competitive",
            "run_composite_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive",
            "tckgen_composite_mrtrix_ct_competitive",
            "combine_competitive_compartments_mrtrix_st",
            "combine_competitive_compartments_mrtrix_ct",
            "mrtrix_competitive_results_to_nifti",
        ],
        forbidden=[
            "eddy_and_topup_singleshell",
            "import_hcp_preprocessed_dwi",
            "classify_tail_fsl_ct",
            "build_connectivity_target_parcellation",
            "export_thalamic_nuclei_t1_reference",
        ],
        forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
    )
    expectation["inventory_parity_group"] = "configured_outputs"
    return {"overrides": overrides, "expect": expectation}


def _thalamus_target_parcellation() -> dict:
    expectation = _expect(
        required=[
            "eddy_and_topup_multishell",
            "run_weighted_single_target_prob_tractography_fsl_competitive",
            "tckgen_single_target_mrtrix_st_competitive_weighted",
            "postanalysis_native_target_stop_mrtrix_st_competitive",
            "build_connectivity_target_parcellation",
        ],
        forbidden=[
            "eddy_and_topup_singleshell",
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
            "export_thalamic_nuclei_t1_reference",
            "analyze_thalamic_freesurfer_convergence",
            "build_thalamic_validation_bundle",
            "sift2_weighting_single_target_mrtrix_st_competitive",
            "weighted_density_per_target_mrtrix_st_competitive",
        ],
        forbidden_log_patterns=[
            "config key 'enabled_rules' is deprecated",
        ],
    )
    expectation["required_wildcards"] = [
        {
            "rule": "build_connectivity_target_parcellation",
            "contains": ["engine=mrtrix"],
        }
    ]
    return {
        "overrides": {
            "enabled_stages": WTA_STAGES,
            "execution_scope": {
                "mode": "boundary",
                "boundary": "evaluation_outputs",
            },
            "WTA_tractography": {
                "engines": {
                    "fsl": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["single"],
                        "modes": ["competitive"],
                    },
                    "mrtrix": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["single"],
                        "modes": ["competitive"],
                    },
                }
            },
            "connectivity_weighting": "unit",
            "masks": {
                "left": {
                    "target_mask_dir": {
                        "thalamus": {"path": "thalamic_p3/targets/left"}
                    }
                },
                "right": {
                    "target_mask_dir": {
                        "thalamus": {"path": "thalamic_p3/targets/right"}
                    }
                },
            },
            "tckgen": {
                "profile": "p3_native_union_stop",
                "spv": 5000,
                "threads": 18,
                "algorithm": "iFOD2",
                "step": 0.5,
                "angle": 45,
                "minlength": 10,
                "maxlength": 200,
                "cutoff": 0.05,
            },
            "connectivity_parcellation": {
                "enabled": True,
                "level": "target",
                "target_discovery": {
                    "source": "mask_directory",
                    "extensions": [".nii.gz"],
                    "id_from": "basename",
                    "ordering": "sorted",
                    "hemisphere_suffix": "auto",
                    "aliases": {},
                },
                "normalization": "within_voxel_sum",
                "assignment": {
                    "method": "argmax",
                    "minimum_total_connectivity": 0,
                    "minimum_dominant_probability": None,
                    "minimum_margin": None,
                    "tie_tolerance": 1e-7,
                    "tie_policy": "unassigned",
                },
            },
        },
        "expect": expectation,
    }


def _striosome_p3_path_length() -> dict:
    return {
        "overrides": {
            "pipeline_settings": {"compartments": ["striosome", "matrix"]},
            "enabled_stages": WTA_STAGES,
            "execution_scope": {
                "mode": "boundary",
                "boundary": "parcellation_outputs",
            },
            "WTA_tractography": {
                "engines": {
                    "fsl": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["composite"],
                        "modes": ["competitive"],
                    },
                    "mrtrix": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["composite"],
                        "modes": ["competitive"],
                    },
                }
            },
            "connectivity_weighting": "path_length",
            "tckgen": {
                "profile": "p3_native_union_stop",
                "spv": 5000,
                "threads": 18,
                "algorithm": "iFOD2",
                "step": 0.5,
                "angle": 45,
                "minlength": 10,
                "maxlength": 200,
                "cutoff": 0.05,
            },
        },
        "expect": {
            **_expect(
                required=[
                    "run_weighted_composite_target_prob_tractography_fsl_competitive",
                    "combine_weighted_probtrackx_ct_compartments",
                    "tckgen_composite_mrtrix_ct_competitive_weighted",
                    "postanalysis_native_target_stop_mrtrix_ct_competitive",
                    "combine_competitive_compartments_mrtrix_ct_weighted",
                ],
                forbidden=[
                    "combine_probtrackx_ct_compartments",
                    "sift2_weighting_mrtrix_ct_competitive",
                    "weighted_density_per_target_mrtrix_ct_competitive",
                    "build_connectivity_target_parcellation",
                ],
                required_log_patterns=[
                    "_competitive_weight-path_length",
                    "fsl_probtrackx_receipt.json",
                    "--target-contract dynamic",
                ],
            ),
            "expected_selected_boundary_root_roles": ["wta_parcellations"],
            "expected_resolved_producer_rule_families": [
                "combine_weighted_probtrackx_ct_compartments",
                "combine_competitive_compartments_mrtrix_ct_weighted",
            ],
            "expected_resolved_wildcard_dimensions": [
                "subject",
                "hemisphere",
                "alg",
                "mode_suffix",
            ],
        },
        "mask_family": "striatum",
        "suppress_default_scope_evidence": True,
    }


def _weighting_tractography_outputs() -> dict:
    """Exercise the versioned tractography boundary with explicit weighting."""
    spec = _striosome_p3_path_length()
    spec["overrides"]["execution_scope"]["boundary"] = "tractography_outputs"
    spec["expect"] = {
        **_expect(
            required=[
                "run_weighted_composite_target_prob_tractography_fsl_competitive",
                "tckgen_composite_mrtrix_ct_competitive_weighted",
            ],
            forbidden=[
                "postanalysis_native_target_stop_mrtrix_ct_competitive",
                "combine_probtrackx_ct_compartments",
                "combine_weighted_probtrackx_ct_compartments",
                "combine_competitive_compartments_mrtrix_ct_weighted",
                "sift2_weighting_mrtrix_ct_competitive",
            ],
            required_log_patterns=[
                "_competitive_weight-path_length",
                "fsl_probtrackx_receipt.json",
                "-output_seeds",
                "-stop",
            ],
        ),
        "expected_selected_boundary_root_roles": ["tractography_runs"],
        "expected_resolved_producer_rule_families": [
            "run_weighted_composite_target_prob_tractography_fsl_competitive",
            "tckgen_composite_mrtrix_ct_competitive_weighted",
        ],
        "expected_resolved_wildcard_dimensions": [
            "subject",
            "hemisphere",
            "alg",
            "mode_suffix",
        ],
    }
    return spec


def _probtrackx_cpu_backend() -> dict:
    """Render the GPU-free FSL route: CPU BedpostX feeding CPU probtrackx.

    Built on the legacy route on purpose. Legacy checkpoints render probtrackx
    through ``shell:``, so the resolved executable reaches the command table and
    can actually be asserted; weighted producers build their argv inside
    ``run:``, which a dry run never renders.
    """
    stages = [stage for stage in COMMON_STAGES if stage != "bedpostx_gpu"]
    return {
        "overrides": {
            "enabled_stages": stages + ["bedpostx_cpu"] + FSL_LEGACY_STAGES,
            "probtrackx_fsl": {"mode": "competitive", "mask_alg": "ants"},
            "probtrackx_compute": "cpu",
        },
        "expect": _expect(
            required=[
                "bedpostx_cpu_fsl",
                "run_single_target_prob_tractography_fsl_competitive",
                "run_composite_target_prob_tractography_fsl_competitive",
            ],
            forbidden=["bedpostx_gpu_fsl"],
            required_log_patterns=["probtrackx2 --rseed", "bedpostx_cpu"],
            forbidden_log_patterns=["probtrackx2_gpu", "bedpostx_gpu"],
        ),
    }


def _striosome_matrix_waugh() -> dict:
    """Exercise the full weighted Waugh quantification route."""
    spec = _striosome_p3_path_length()
    spec["overrides"]["execution_scope"]["boundary"] = "evaluation_outputs"
    spec["overrides"]["tensor_fit"] = {"max_bval": 1000}
    spec["overrides"]["compartment_quant"] = {
        "classification": {
            "enabled": True,
            "engines": ["fsl", "mrtrix"],
            "threshold_mode": "absolute",
            "absolute_threshold": 0.87,
            "sd_above_mean": 1.5,
            "min_probability_floor": 0.55,
        },
        "equal_volume_masks": {
            "enabled": True,
            "engines": ["fsl", "mrtrix"],
            "min_probability_floor": 0.55,
            "volume": {
                "mode": "fixed",
                "target_voxels": 76,
                "tie_tolerance": 2,
            },
        },
        "ratio_qc": {
            "enabled": True,
            "engines": ["fsl", "mrtrix"],
            "source": "tail",
            "matrix_fraction": 0.85,
            "striosome_fraction": 0.15,
            "tolerance": 0.10,
        },
        "microstructure": {
            "enabled": True,
            "engines": ["fsl", "mrtrix"],
            "tensor_backend": "mrtrix",
        },
        "reverse_tract": {
            "enabled": False,
            "engines": ["fsl", "mrtrix"],
            "bait_subtract": True,
        },
    }
    spec["expect"] = _expect(
        required=[
            "eddy_and_topup_multishell",
            "run_weighted_composite_target_prob_tractography_fsl_competitive",
            "combine_weighted_probtrackx_ct_compartments",
            "tckgen_composite_mrtrix_ct_competitive_weighted",
            "postanalysis_native_target_stop_mrtrix_ct_competitive",
            "combine_competitive_compartments_mrtrix_ct_weighted",
            "classify_tail_fsl_ct",
            "classify_tail_mrtrix_ct",
            "equal_volume_mask_fsl_ct",
            "equal_volume_mask_mrtrix_ct",
            "tensor_fit_prepare_input",
            "tensor_fit_mrtrix",
            "compartment_microstructure_fsl_ct",
            "compartment_microstructure_mrtrix_ct",
            "compartment_ratio_qc_fsl_ct",
            "compartment_ratio_qc_mrtrix_ct",
        ],
        forbidden=[
            "combine_probtrackx_ct_compartments",
            "tckgen_composite_mrtrix_ct_competitive",
            "sift2_weighting_mrtrix_ct_competitive",
            "weighted_density_per_target_mrtrix_ct_competitive",
            "tensor_fit_fsl",
            "reverse_tract_fsl_ct",
            "reverse_tract_mrtrix_ct",
            "build_connectivity_target_parcellation",
        ],
        required_log_patterns=[
            "_competitive_weight-path_length",
            "fsl_probtrackx_receipt.json",
            "left_striosome_raw.mif",
            "left_matrix_raw.mif",
            "compartment_voxels_manifest.tsv",
        ],
        forbidden_log_patterns=[
            "sift2_weights.txt",
            "density_striosome_",
            "density_matrix_",
        ],
    )
    spec["suppress_default_scope_evidence"] = True
    return spec


def _weighting_st_parcellation_outputs() -> dict:
    """Exercise the ST P3 producer at the versioned parcellation boundary."""
    spec = _thalamus_target_parcellation()
    spec["overrides"]["execution_scope"]["boundary"] = "parcellation_outputs"
    spec["expect"] = {
        **_expect(
            required=[
                "run_weighted_single_target_prob_tractography_fsl_competitive",
                "combine_weighted_probtrackx_st_compartments",
                "tckgen_single_target_mrtrix_st_competitive_weighted",
                "postanalysis_native_target_stop_mrtrix_st_competitive",
            ],
            forbidden=[
                "build_connectivity_target_parcellation",
                "combine_probtrackx_st_compartments",
                "combine_competitive_compartments_mrtrix_st",
                "sift2_weighting_single_target_mrtrix_st_competitive",
                "weighted_density_per_target_mrtrix_st_competitive",
                "mrtrix_competitive_results_to_nifti",
            ],
            required_log_patterns=[
                "_competitive_weight-unit",
                "-output_seeds",
                "-stop",
                "--target motor=",
            ],
            forbidden_log_patterns=["--pd"],
        ),
        "expected_selected_boundary_root_roles": ["wta_parcellations"],
        "expected_resolved_producer_rule_families": [
            "combine_weighted_probtrackx_st_compartments",
            "postanalysis_native_target_stop_mrtrix_st_competitive",
        ],
        "expected_resolved_wildcard_dimensions": [
            "subject",
            "hemisphere",
            "alg",
            "mode_suffix",
        ],
    }
    spec["suppress_default_scope_evidence"] = True
    return spec


def _weighting_mrtrix_legacy_rejected() -> dict:
    return {
        "overrides": {
            "enabled_stages": WTA_STAGES,
            "WTA_tractography": {
                "engines": {
                    "mrtrix": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["composite"],
                        "modes": ["competitive"],
                    }
                }
            },
            "connectivity_weighting": "unit",
            "tckgen": {"profile": "legacy_act"},
        },
        "expect": _expect(
            required=[],
            required_log_patterns=[
                "Explicit connectivity_weighting with an MRtrix WTA route requires",
                "tckgen.profile: p3_native_union_stop",
            ],
            expected_snakemake_exit=1,
        ),
    }


def _weighting_mrtrix_independent_rejected() -> dict:
    spec = _striosome_p3_path_length()
    spec["overrides"]["WTA_tractography"]["engines"] = {
        "mrtrix": {
            "enabled": True,
            "mask_algs": ["ants"],
            "target_types": ["composite"],
            "modes": ["independent"],
        }
    }
    spec["expect"] = _expect(
        required=[],
        required_log_patterns=[
            "currently supports MRtrix competitive mode only",
            "unsupported specs=[('composite', 'independent')]",
        ],
        expected_snakemake_exit=1,
    )
    return spec


def _weighting_without_wta_rejected() -> dict:
    return {
        "overrides": {
            "enabled_stages": ["tractography_single_target_mrtrix"],
            "connectivity_weighting": "unit",
        },
        "expect": _expect(
            required=[],
            required_log_patterns=[
                "Explicit connectivity_weighting requires WTA_tractography",
            ],
            expected_snakemake_exit=1,
        ),
    }


def _weighting_nonzero_minimum_total_rejected(weighting: str) -> dict:
    """Reject a raw-unit threshold that cannot be shared across engines."""
    if weighting == "unit":
        spec = _thalamus_target_parcellation()
    elif weighting == "path_length":
        spec = _striosome_p3_path_length()
    else:
        raise ValueError(f"unsupported weighting fixture: {weighting!r}")
    parcellation = spec["overrides"].setdefault(
        "connectivity_parcellation", {}
    )
    parcellation.setdefault("assignment", {})[
        "minimum_total_connectivity"
    ] = 1
    spec["expect"] = _expect(
        required=[],
        required_log_patterns=[
            "connectivity_parcellation.assignment.minimum_total_connectivity=0",
            "raw FSL and MRtrix engine units are incomparable",
            "got 1",
        ],
        expected_snakemake_exit=1,
    )
    return spec


def _weighting_sift2_namespace_rejected() -> dict:
    """Prove an explicit weighted path has no legacy SIFT2 producer."""
    spec = _striosome_p3_path_length()
    spec["remove_keys"] = ["execution_scope"]
    spec["snakemake_output_targets"] = [
        "merged/mrtrix_tract_ct/"
        "left_ants_competitive_weight-path_length/sift2_weights.txt"
    ]
    spec["expect"] = {
        **_expect(
            required=[],
            required_log_patterns=[
                "MissingRuleException",
                "_competitive_weight-path_length/sift2_weights.txt",
            ],
            expected_snakemake_exit=1,
            note=(
                "Weighted P3 directories must not be claimed by legacy "
                "ACT/SIFT2 rules."
            ),
        ),
        "execution_mode": "expert",
        "execution_boundary": None,
        "execution_source": "expert_argv",
        "portable_boundary_complete": False,
        "wrapper_count": 0,
    }
    spec["suppress_default_scope_evidence"] = True
    return spec


WEIGHTING_DIRECT_TARGET_REJECTIONS = {
    "weighting_direct_mrtrix_ct_weighted_independent_rejected": (
        "merged/mrtrix_tract_ct/"
        "left_striosome_ants_independent_weight-path_length/striosome_all.tck",
        "tckgen_composite_mrtrix_ct",
    ),
    "weighting_direct_mrtrix_st_weighted_independent_rejected": (
        "merged/mrtrix_tract_st/left_striosome_ants_independent_weight-path_length/"
        "to_striosome_target_01.tck",
        "tckgen_single_target_mrtrix_st",
    ),
    "weighting_direct_fsl_ct_independent_as_competitive_rejected": (
        "merged/fsl_tract/tractography_ct_left_ants_independent_weight-path_length/"
        "fdt_paths.nii.gz",
        "run_composite_target_prob_tractography_fsl_competitive",
    ),
    "weighting_direct_fsl_ct_competitive_as_independent_rejected": (
        "merged/fsl_tract/"
        "tractography_ct_left_striosome_ants_competitive_weight-path_length/"
        "fdt_paths.nii.gz",
        "run_composite_target_prob_tractography_fsl_independent",
    ),
    "weighting_direct_fsl_st_independent_as_competitive_rejected": (
        "merged/fsl_tract/tractography_st_left_ants_independent_weight-path_length/"
        "fdt_paths.nii.gz",
        "run_single_target_prob_tractography_fsl_competitive",
    ),
    "weighting_direct_fsl_st_competitive_as_independent_rejected": (
        "merged/fsl_tract/"
        "tractography_st_left_striosome_ants_competitive_weight-path_length/"
        "fdt_paths.nii.gz",
        "run_single_target_prob_tractography_fsl_independent",
    ),
    "weighting_direct_mrtrix_reverse_weighted_rejected": (
        "merged/reverse_quant/"
        "mrtrix_left_ants_competitive_weight-path_length_connectivity.tsv",
        "reverse_tract_mrtrix_ct",
    ),
    "weighting_direct_mrtrix_ct_wta_weighted_independent_rejected": (
        "merged/mrtrix_tract_ct/left_striosome_ants_independent_weight-path_length/"
        "striosome_parcellation.mif",
        "wta_parcellation_mrtrix_ct",
    ),
    "weighting_direct_mrtrix_ct_ratio_weighted_independent_rejected": (
        "merged/mrtrix_tract_ct/left_striosome_ants_independent_weight-path_length/"
        "dominant_ratio.mif",
        "connectivity_ratio_map_mrtrix_ct",
    ),
    "weighting_direct_mrtrix_st_wta_weighted_independent_rejected": (
        "merged/mrtrix_tract_st/left_striosome_ants_independent_weight-path_length/"
        "striosome_parcellation.mif",
        "wta_parcellation_mrtrix_st",
    ),
    "weighting_direct_mrtrix_st_ratio_weighted_independent_rejected": (
        "merged/mrtrix_tract_st/left_striosome_ants_independent_weight-path_length/"
        "dominant_ratio.mif",
        "connectivity_ratio_map_mrtrix_st",
    ),
    "weighting_direct_mrtrix_ct_prep_weighted_independent_rejected": (
        "merged/mrtrix_tract_ct/left_ants_independent_weight-path_length_results/"
        "left_ct_competitive_union_target.mif",
        "prepare_competitive_targets_mrtrix_ct",
    ),
    "weighting_direct_mrtrix_st_prep_weighted_independent_rejected": (
        "merged/mrtrix_tract_st/left_ants_independent_weight-path_length_results/"
        "left_st_competitive_union_target.mif",
        "prepare_competitive_targets_mrtrix_st",
    ),
    "weighting_direct_mrtrix_ct_combine_weighted_independent_rejected": (
        "merged/mrtrix_tract_ct/left_ants_independent_weight-path_length_results/"
        "compartment_voxels_manifest.tsv",
        "combine_competitive_compartments_mrtrix_ct_weighted",
    ),
    "weighting_direct_mrtrix_st_weighted_combine_rejected": (
        "merged/mrtrix_tract_st/left_ants_competitive_weight-path_length_results/"
        "compartment_voxels_manifest.tsv",
        "combine_competitive_compartments_mrtrix_st",
    ),
    "weighting_direct_fsl_classification_independent_rejected": (
        "merged/fsl_tract/"
        "tractography_ct_left_ants_independent_weight-path_length_results/"
        "compartment_voxels_manifest_tail.tsv",
        "classify_tail_fsl_ct",
    ),
    "weighting_direct_mrtrix_classification_independent_rejected": (
        "merged/mrtrix_tract_ct/left_ants_independent_weight-path_length_results/"
        "compartment_voxels_manifest_tail.tsv",
        "classify_tail_mrtrix_ct",
    ),
    "weighting_direct_fsl_equalvol_independent_rejected": (
        "merged/fsl_tract/"
        "tractography_ct_left_ants_independent_weight-path_length_equalvol/"
        "left_striosome_ants_independent_weight-path_length_equalvol_mask.nii.gz",
        "equal_volume_mask_fsl_ct",
    ),
    "weighting_direct_mrtrix_equalvol_independent_rejected": (
        "merged/mrtrix_tract_ct/left_ants_independent_weight-path_length_equalvol/"
        "left_striosome_ants_independent_weight-path_length_equalvol_mask.mif",
        "equal_volume_mask_mrtrix_ct",
    ),
    "weighting_direct_fsl_ratio_qc_independent_rejected": (
        "merged/fsl_tract/"
        "tractography_ct_left_ants_independent_weight-path_length_results/"
        "compartment_ratio_qc.tsv",
        "compartment_ratio_qc_fsl_ct",
    ),
    "weighting_direct_mrtrix_ratio_qc_independent_rejected": (
        "merged/mrtrix_tract_ct/left_ants_independent_weight-path_length_results/"
        "compartment_ratio_qc.tsv",
        "compartment_ratio_qc_mrtrix_ct",
    ),
    "weighting_direct_fsl_microstructure_independent_rejected": (
        "merged/fsl_tract/"
        "tractography_ct_left_ants_independent_weight-path_length_equalvol/"
        "compartment_microstructure.tsv",
        "compartment_microstructure_fsl_ct",
    ),
    "weighting_direct_mrtrix_microstructure_independent_rejected": (
        "merged/mrtrix_tract_ct/left_ants_independent_weight-path_length_equalvol/"
        "compartment_microstructure.tsv",
        "compartment_microstructure_mrtrix_ct",
    ),
    "weighting_direct_fsl_reverse_independent_rejected": (
        "merged/reverse_quant/"
        "fsl_left_ants_independent_weight-path_length_connectivity.tsv",
        "reverse_tract_fsl_ct",
    ),
    "weighting_direct_mrtrix_reverse_independent_rejected": (
        "merged/reverse_quant/"
        "mrtrix_left_ants_independent_weight-path_length_connectivity.tsv",
        "reverse_tract_mrtrix_ct",
    ),
}


def _weighting_direct_target_namespace_rejected(
    output_target: str, producer_rule: str
) -> dict:
    """Prove a direct target cannot relabel a producer's weighting mode."""
    spec = _striosome_p3_path_length()
    spec["remove_keys"] = ["execution_scope"]
    spec["snakemake_output_targets"] = [output_target]
    spec["expect"] = {
        **_expect(
            required=[],
            required_log_patterns=["MissingRuleException", output_target],
            expected_snakemake_exit=1,
            note=(
                f"Direct expert targets outside {producer_rule}'s exact mode and "
                "weighting namespace must fail closed."
            ),
        ),
        "execution_mode": "expert",
        "execution_boundary": None,
        "execution_source": "expert_argv",
        "portable_boundary_complete": False,
        "wrapper_count": 0,
    }
    spec["suppress_default_scope_evidence"] = True
    return spec


def _weighting_direct_fsl_reverse_weighted_allowed() -> dict:
    """Keep the competitive FSL reverse route available to explicit weighting."""
    spec = _striosome_p3_path_length()
    spec["remove_keys"] = ["execution_scope"]
    spec["snakemake_output_targets"] = [
        "merged/reverse_quant/"
        "fsl_left_ants_competitive_weight-path_length_connectivity.tsv"
    ]
    spec["expect"] = {
        **_expect(
            required=[
                "run_weighted_composite_target_prob_tractography_fsl_competitive",
                "combine_weighted_probtrackx_ct_compartments",
                "equal_volume_mask_fsl_ct",
                "reverse_tract_fsl_ct",
            ],
            forbidden=[
                "combine_probtrackx_ct_compartments",
                "reverse_tract_mrtrix_ct",
            ],
            required_log_patterns=[
                "fsl_probtrackx_receipt.json",
                "fsl_left_ants_competitive_weight-path_length_connectivity.tsv",
            ],
            note=(
                "Explicit path-length weighting remains valid for the competitive "
                "FSL reverse-tract compatibility route."
            ),
        ),
        "execution_mode": "expert",
        "execution_boundary": None,
        "execution_source": "expert_argv",
        "portable_boundary_complete": False,
        "wrapper_count": 0,
    }
    spec["suppress_default_scope_evidence"] = True
    return spec


def _thalamus_synthstrip_brain_mask() -> dict:
    spec = _thalamus_target_parcellation()
    spec["overrides"]["pipeline_settings"] = {
        "t1_brain_extraction": "synthstrip",
        "dwi_brain_mask": "synthstrip",
    }
    spec["expect"]["required_rules"].append("b0_brain_mask_synthstrip")
    spec["expect"]["forbidden_rules"].extend(
        ["b0_brain_mask_fsl", "b0_brain_mask_ants"]
    )
    spec["expect"]["required_log_patterns"].extend(
        ["mri_synthstrip", "mean_b0_brain_mask_synthstrip.nii.gz"]
    )
    spec["suppress_default_scope_evidence"] = True
    return spec


SCENARIOS = {
    "legacy_fsl_ants_competitive": _fsl_legacy("competitive", "ants"),
    "legacy_fsl_ants_independent": _fsl_legacy("independent", "ants"),
    "legacy_fsl_fsl_competitive": _fsl_legacy("competitive", "fsl"),
    "legacy_fsl_fsl_independent": _fsl_legacy("independent", "fsl"),
    "legacy_fsl_fs_competitive": _fsl_legacy("competitive", "fs"),
    "legacy_fsl_fs_independent": _fsl_legacy("independent", "fs"),
    "legacy_mrtrix_competitive": _mrtrix_legacy("competitive"),
    "legacy_mrtrix_independent": _mrtrix_legacy("independent"),
    "wta_fsl_full_matrix": _wta("fsl"),
    "wta_mrtrix_full_matrix": _wta("mrtrix"),
    "wta_fsl_mrtrix_full_matrix": _wta("both"),
    "quant_full": _quant(),
    "quant_default_off_absent": _quant_default_off(False),
    "quant_default_off_explicit_empty": _quant_default_off(True),
    "scope_preprocessed_dwi": _scope_wta("preprocessed_dwi"),
    "scope_registered_masks": _scope_wta("registered_masks"),
    "scope_tractography_inputs": _scope_wta("tractography_inputs"),
    "scope_tractography_outputs": _scope_wta("tractography_outputs"),
    "scope_parcellation_outputs": _scope_wta("parcellation_outputs"),
    "scope_incomplete_parcellation_targets": _incomplete_parcellation_targets(),
    "scope_empty_wta_blocks_legacy_fallback": _empty_wta_blocks_legacy_fallback(),
    "scope_configured_outputs_midline_only": _configured_outputs_midline_only(),
    "scope_midline_only_preprocessed_unavailable": (
        _midline_only_preprocessed_unavailable()
    ),
    "scope_legacy_fsl_inputs": _legacy_fsl_inputs_scope(),
    "scope_legacy_mrtrix_outputs": _legacy_mrtrix_outputs_scope(),
    "scope_legacy_mixed_parcellation": _legacy_mixed_parcellation_scope(),
    "scope_evaluation_outputs": _quant("evaluation_outputs"),
    "scope_configured_outputs_default": _configured_outputs_parity(False),
    "scope_configured_outputs_explicit": _configured_outputs_parity(True),
    "thalamus_target_parcellation": _thalamus_target_parcellation(),
    "thalamus_synthstrip_brain_mask": _thalamus_synthstrip_brain_mask(),
    "striosome_p3_path_length": _striosome_p3_path_length(),
    "striosome_matrix_waugh": _striosome_matrix_waugh(),
    "weighting_tractography_outputs": _weighting_tractography_outputs(),
    "probtrackx_cpu_backend": _probtrackx_cpu_backend(),
    "weighting_st_parcellation_outputs": _weighting_st_parcellation_outputs(),
    "weighting_mrtrix_legacy_rejected": _weighting_mrtrix_legacy_rejected(),
    "weighting_mrtrix_independent_rejected": (
        _weighting_mrtrix_independent_rejected()
    ),
    "weighting_without_wta_rejected": _weighting_without_wta_rejected(),
    "weighting_unit_nonzero_minimum_total_rejected": (
        _weighting_nonzero_minimum_total_rejected("unit")
    ),
    "weighting_path_length_nonzero_minimum_total_rejected": (
        _weighting_nonzero_minimum_total_rejected("path_length")
    ),
    "weighting_sift2_namespace_rejected": _weighting_sift2_namespace_rejected(),
    "weighting_direct_fsl_reverse_weighted_allowed": (
        _weighting_direct_fsl_reverse_weighted_allowed()
    ),
    **{
        name: _weighting_direct_target_namespace_rejected(target, producer_rule)
        for name, (target, producer_rule) in WEIGHTING_DIRECT_TARGET_REJECTIONS.items()
    },
    "scope_unavailable_evaluation_outputs": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "execution_scope": {
                "mode": "boundary",
                "boundary": "evaluation_outputs",
            },
        },
        "expect": _expect(
            required=[],
            required_log_patterns=[
                "[EXECUTION_BOUNDARY_UNAVAILABLE]",
                "Boundary 'evaluation_outputs' has no targets",
            ],
            expected_snakemake_exit=1,
        ),
    },
    "scope_generalized_profile_rejected": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "execution_scope": {
                "mode": "boundary",
                "boundary": "preprocessed_dwi",
            },
            "parcellation_evaluation": {"profiles": ["thalamus"]},
        },
        "expect": _expect(
            required=[],
            required_log_patterns=[
                "[PROFILE_EXECUTION_NOT_AVAILABLE]",
                "cannot alter the production DAG",
            ],
            expected_snakemake_exit=1,
        ),
    },
    "scope_raw_until_expert": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "multishell": True,
        },
        "expect": {
            **_expect(
                required=["eddy_and_topup_multishell"],
                forbidden=[
                    "eddy_and_topup_singleshell",
                    "bias_correction_mri3",
                    "bias_correction_to_nifti",
                ],
                forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
            ),
            "snakemake_argv": ["--until", "eddy_and_topup_multishell"],
            "execution_mode": "expert",
            "execution_boundary": None,
            "execution_source": "expert_argv",
            "portable_boundary_complete": False,
            "wrapper_count": 0,
        },
    },
    "scope_selector_conflict": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "multishell": True,
            "execution_scope": {
                "mode": "boundary",
                "boundary": "preprocessed_dwi",
            },
        },
        "expect": {
            **_expect(
                required=[],
                required_log_patterns=[
                    "[EXECUTION_SELECTOR_CONFLICT]",
                    "An explicit execution_scope cannot be combined",
                ],
                expected_snakemake_exit=1,
            ),
            "snakemake_argv": ["--until", "eddy_and_topup_multishell"],
        },
    },
    "preprocess_lr_rl_all": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "dwi_preprocessing": {"phase_pair": ["LR", "RL"], "rpe_mode": "all"},
            "multishell": True,
        },
        "expect": _expect(
            required=["eddy_and_topup_multishell"],
            forbidden=["eddy_and_topup_singleshell", "import_hcp_preprocessed_dwi"],
            required_log_patterns=["-rpe_all"],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    },
    "preprocess_lr_rl_split": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "dwi_preprocessing": {"phase_pair": ["LR", "RL"], "rpe_mode": "split"},
            "multishell": True,
        },
        "expect": _expect(
            required=["eddy_and_topup_multishell"],
            forbidden=["eddy_and_topup_singleshell", "import_hcp_preprocessed_dwi"],
            required_log_patterns=["-rpe_split"],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    },
    "preprocess_bids_lr_rl": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "input_layout": {
                "mode": "bids",
                "bids": {
                    "session": "",
                    "validate": True,
                    "lr": {"direction": "LR"},
                    "rl": {"direction": "RL"},
                    "t1": {},
                },
            },
            "dwi_preprocessing": {"phase_pair": ["LR", "RL"], "rpe_mode": "all"},
        },
        "remove_keys": ["multishell"],
        "input_family": "bids_multi",
        "expect": _expect(
            required=["eddy_and_topup_multishell"],
            forbidden=["eddy_and_topup_singleshell", "import_hcp_preprocessed_dwi"],
            required_log_patterns=["sub-merged_dir-LR_dwi.nii.gz"],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    },
    "preprocess_single_shell": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "dwi_preprocessing": {"phase_pair": ["AP", "PA"], "rpe_mode": "all"},
        },
        "remove_keys": ["multishell"],
        "input_family": "custom_single",
        "expect": _expect(
            required=["eddy_and_topup_singleshell"],
            forbidden=["eddy_and_topup_multishell", "import_hcp_preprocessed_dwi"],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    },
    "hcp_preprocessed_recompute": {
        "overrides": {
            "enabled_stages": ["preprocess", "bedpostx_gpu"],
            "multishell": True,
            "input_data": {
                "processing_level": "hcp_preprocessed",
                "hcp_preprocessed": {"reuse_bedpostx": False},
            },
            "dwi_preprocessing": {"hcp_pipeline": "HCP_1200"},
        },
        "input_family": "hcp_preprocessed",
        "expect": _expect(
            required=["import_hcp_preprocessed_dwi", "bedpostx_gpu_fsl"],
            forbidden=[
                "conversion_mri3",
                "eddy_and_topup_multishell",
                "eddy_and_topup_singleshell",
                "import_hcp_bedpostx",
            ],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    },
    "hcp_preprocessed_reuse": {
        "overrides": {
            "enabled_stages": ["preprocess", "bedpostx_gpu"],
            "multishell": True,
            "input_data": {
                "processing_level": "hcp_preprocessed",
                "hcp_preprocessed": {"reuse_bedpostx": True},
            },
            "dwi_preprocessing": {"hcp_pipeline": "HCP_1200"},
        },
        "input_family": "hcp_preprocessed",
        "expect": _expect(
            required=["import_hcp_preprocessed_dwi", "import_hcp_bedpostx"],
            forbidden=[
                "conversion_mri3",
                "eddy_and_topup_multishell",
                "eddy_and_topup_singleshell",
                "bedpostx_gpu_fsl",
            ],
            forbidden_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    },
    "legacy_enabled_rules_compat": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "multishell": True,
        },
        "legacy_alias": True,
        "expect": _expect(
            required=["eddy_and_topup_multishell"],
            forbidden=["eddy_and_topup_singleshell", "import_hcp_preprocessed_dwi"],
            required_log_patterns=["config key 'enabled_rules' is deprecated"],
        ),
    },
    "auto_multishell_mrtrix": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "WTA_tractography": {
                "engines": {
                    "mrtrix": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["single"],
                        "modes": ["competitive"],
                    }
                }
            },
        },
        "remove_keys": ["multishell"],
        "expect": _expect(
            required=["eddy_and_topup_multishell", "fod_mrtrix_ms"],
            forbidden=["eddy_and_topup_singleshell", "fod_mrtrix_ss"],
        ),
    },
    "auto_singleshell_mrtrix": {
        "overrides": {
            "enabled_stages": ["preprocess"],
            "WTA_tractography": {
                "engines": {
                    "mrtrix": {
                        "enabled": True,
                        "mask_algs": ["ants"],
                        "target_types": ["single"],
                        "modes": ["competitive"],
                    }
                }
            },
        },
        "remove_keys": ["multishell"],
        "input_family": "custom_single",
        "expect": _expect(
            required=["eddy_and_topup_singleshell", "fod_mrtrix_ss"],
            forbidden=["eddy_and_topup_multishell", "fod_mrtrix_ms"],
        ),
    },
}


def common_overrides(name: str, fixtures: Path, runtime: str, spec: dict) -> dict:
    input_family = spec.get("input_family", "custom_multi")
    mask_family = spec.get("mask_family", "thalamus")
    if mask_family == "striatum":
        compartments = ["striosome", "matrix"]
        left_targets = {
            "striosome": {"path": "striatum/targets/left/striosome"},
            "matrix": {"path": "striatum/targets/left/matrix"},
        }
        right_targets = {
            "striosome": {"path": "striatum/targets/right/striosome"},
            "matrix": {"path": "striatum/targets/right/matrix"},
        }
        left_seed = "striatum/seeds/L_striatum_seed.nii.gz"
        right_seed = "striatum/seeds/R_striatum_seed.nii.gz"
        seed_name = "striatum"
    else:
        compartments = ["thalamus"]
        left_targets = {"thalamus": {"path": "thalamic_new/targets/left"}}
        right_targets = {"thalamus": {"path": "thalamic_new/targets/right"}}
        left_seed = "thalamic_new/seeds/L_thalamus_seed.nii.gz"
        right_seed = "thalamic_new/seeds/R_thalamus_seed.nii.gz"
        seed_name = "thalamus"

    return {
        "input_path": str(fixtures / input_family),
        "output_path": str(fixtures / "output" / name / runtime),
        "oasis_brain_masks_ants": str(fixtures / "oasis"),
        "fsl_templates": str(fixtures / "fsl_templates"),
        "runtime": {"mode": runtime},
        "singularity": {
            key: str(path) for key, path in REPOSITORY_SINGULARITY_PATHS.items()
        },
        "input_layout": {
            "mode": "custom",
            "custom": {
                "subject_dir": "{subject}/base",
                "ap_stem": "AP",
                "pa_stem": "PA",
                "lr_stem": "LR",
                "rl_stem": "RL",
                "t1_stem": "T1",
            },
        },
        "output_layout": {"mode": "custom"},
        "multishell": True,
        "pipeline_settings": {
            "subjects": ["merged"],
            "compartments": compartments,
            "hemispheres": ["left", "right"],
            "t1_brain_extraction": "fsl",
            "fsl_brain_extraction": "fsl",
        },
        "midline_exclusion": {
            "source": "generated",
            "generated_with": "fsl",
            "name": "midline_plane.MNI",
            "path": None,
            "include_other_exclusions": False,
        },
        "masks": {
            "path": str(fixtures / "masks"),
            "left": {
                "seed_mask": {"name": seed_name, "path": left_seed},
                "target_mask_dir": left_targets,
            },
            "right": {
                "seed_mask": {"name": seed_name, "path": right_seed},
                "target_mask_dir": right_targets,
            },
            "exclusion_mask_dir": {"path": str(fixtures / "masks" / "Avoid_masks")},
        },
    }


def build_config(name: str, fixtures: Path, runtime: str) -> tuple[dict, dict]:
    spec = SCENARIOS[name]
    config = yaml.safe_load(BASE_CONFIG.read_text()) or {}
    config.pop("enabled_rules", None)
    config.pop("WTA_tractography", None)
    deep_merge(config, common_overrides(name, fixtures, runtime, spec))
    deep_merge(config, spec["overrides"])
    for key in spec.get("remove_keys", []):
        config.pop(key, None)

    if spec.get("legacy_alias"):
        config["enabled_rules"] = config.pop("enabled_stages")
    else:
        config.pop("enabled_rules", None)

    expectation = copy.deepcopy(spec["expect"])
    required_rules = expectation["required_rules"]
    boundary = config.get("execution_scope", {}).get("boundary", "configured_outputs")
    automatic_wildcard_requirement = (
        [{"rule": required_rules[0], "contains": ["subject=merged"]}]
        if required_rules
        else []
    )
    expectation.update(
        {
            "scenario": name,
            "runtime": runtime,
            "wrapper_rule": f"wrapper_default_{runtime}",
            "output_path": config["output_path"],
            "expected_normalized_stages": expected_normalized_stages(config),
            "execution_registry_hash": EXECUTION_REGISTRY_HASH,
            "required_wildcards": automatic_wildcard_requirement
            + expectation.get("required_wildcards", []),
        }
    )
    if output_targets := spec.get("snakemake_output_targets"):
        expectation["snakemake_argv"] = [
            str(Path(config["output_path"]) / target) for target in output_targets
        ]
    expectation.setdefault("execution_mode", "boundary")
    expectation.setdefault("execution_boundary", boundary)
    expectation.setdefault(
        "execution_source", "config" if "execution_scope" in config else "default"
    )
    expectation.setdefault("portable_boundary_complete", True)
    expectation.setdefault("snakemake_argv", [])
    expectation.setdefault("wrapper_count", 1)
    scope_evidence = None
    if not spec.get("suppress_default_scope_evidence"):
        scope_evidence = PARTIAL_SCOPE_EVIDENCE.get(boundary)
        if boundary == "evaluation_outputs":
            scope_evidence = EVALUATION_SCOPE_EVIDENCE.get(name)
        elif boundary == "configured_outputs" and name in {
            "scope_configured_outputs_default",
            "scope_configured_outputs_explicit",
        }:
            scope_evidence = CONFIGURED_SCOPE_EVIDENCE
    if scope_evidence is not None:
        expectation.setdefault(
            "expected_selected_boundary_root_roles",
            scope_evidence["selected_roles"],
        )
        expectation.setdefault(
            "expected_resolved_producer_rule_families",
            scope_evidence["producers"],
        )
        expectation.setdefault(
            "expected_resolved_wildcard_dimensions",
            scope_evidence["wildcards"],
        )
    return config, expectation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RUN_ROOT / "configs",
        help="Destination for generated configs and expectation sidecars.",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=DEFAULT_RUN_ROOT / "fixtures",
        help="Root created by prepare_dryrun_fixtures.py.",
    )
    parser.add_argument(
        "--runtime",
        choices=("local", "cluster", "both"),
        default="both",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=tuple(SCENARIOS),
        help="Generate only this scenario (repeatable). Default: all.",
    )
    parser.add_argument("--list-scenarios", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_scenarios:
        print("\n".join(SCENARIOS))
        return 0

    names = list(args.scenario or SCENARIOS)
    parity_pairs = (
        (
            "scope_configured_outputs_default",
            "scope_configured_outputs_explicit",
        ),
        (
            "quant_default_off_absent",
            "quant_default_off_explicit_empty",
        ),
    )
    for parity_pair in parity_pairs:
        if any(name in names for name in parity_pair):
            for name in parity_pair:
                if name not in names:
                    names.append(name)
    runtimes = ("local", "cluster") if args.runtime == "both" else (args.runtime,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixtures = args.fixtures_dir.resolve()

    for name in names:
        for runtime in runtimes:
            config, expectation = build_config(name, fixtures, runtime)
            stem = f"{name}.{runtime}"
            config_path = args.output_dir / f"{stem}.yaml"
            expectation_path = args.output_dir / f"{stem}.expect.json"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            expectation_path.write_text(
                json.dumps(expectation, indent=2, sort_keys=True) + "\n"
            )
            print(config_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
