import json
import os
import re
import sys
from pathlib import Path
from snakemake.cli import get_argument_parser


WORKFLOW_ROOT = Path(workflow.basedir).resolve()
PROJECT_ROOT = WORKFLOW_ROOT.parent
WORKFLOW_SCRIPTS_ROOT = WORKFLOW_ROOT / "scripts"
WORKFLOW_LIB_ROOT = WORKFLOW_ROOT / "lib"
if str(WORKFLOW_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_SCRIPTS_ROOT))
if str(WORKFLOW_LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB_ROOT))

from neurosnake.snakemake_compat import (
    install_clock_skew_tolerance,
    install_scheduler_resource_fix,
    require_enforced_limits,
)

# Snakemake 9.10.0-9.16.3 (9.11.6 is pinned) does not subtract the resources of a
# job that is the only ready job; without this --cores/--resources are not enforced.
# A scheduler whose accounting cannot be read stops the workflow unless the limits
# canary of `neurosnake run` measured enforcement.
require_enforced_limits(install_scheduler_resource_fix())

# A wall clock that steps back (WSL2 under load) makes Snakemake fail a finished job
# whose touched output is then older than its input. Outputs that trail their newest
# input by up to NEUROSNAKE_CLOCK_SKEW_TOLERANCE_SECONDS (default 30) are re-stamped
# just after it, with a warning; a larger gap still fails.
install_clock_skew_tolerance()

# Rule scripts are child processes; they read the grid policy from this variable.
_qform_quaternion_precision = str(
    (config.get("quality_control") or {}).get("qform_quaternion_precision", "error")
)
if _qform_quaternion_precision not in {"error", "accept"}:
    raise ValueError(
        "quality_control.qform_quaternion_precision must be 'error' or 'accept', "
        f"got {_qform_quaternion_precision!r}."
    )
os.environ["NEUROSNAKE_QFORM_QUATERNION_PRECISION"] = _qform_quaternion_precision

from config_stage_selector import canonicalize_stage_selector
from execution_scope import (
    get_direct_snakemake_selector_argv,
    normalize_execution_scope,
    resolve_execution_targets,
)
from neurosnake.brain_masks import (
    dwi_brain_mask_filename,
    resolve_dwi_brain_mask_providers,
)
from neurosnake.stochastic import (
    mrtrix_rng_record_shell_command as _mrtrix_rng_record_shell_command,
    mrtrix_rng_shell_prefix as _mrtrix_rng_shell_prefix,
)

include: "rules_singularity/functions.smk"


def _mrtrix_stochastic_context(wildcards):
    context = {}
    for source_name, record_name in (
        ("subject", "subject"),
        ("hemisphere", "hemisphere"),
        ("alg", "algorithm"),
        ("mode_suffix", "mode_suffix"),
        ("compartment", "compartment"),
        ("target_name", "target_name"),
    ):
        if hasattr(wildcards, source_name):
            context[record_name] = getattr(wildcards, source_name)
    return context


def get_mrtrix_rng_shell_prefix(wildcards, stage):
    return _mrtrix_rng_shell_prefix(
        config, stage, _mrtrix_stochastic_context(wildcards)
    )


def get_mrtrix_rng_record_shell_command(wildcards, stage, threads, output_path):
    return _mrtrix_rng_record_shell_command(
        config,
        stage,
        _mrtrix_stochastic_context(wildcards),
        threads=threads,
        output_path=output_path,
    )


def _is_truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on", "debug"}


NEUROSNAKE_DEBUG = _is_truthy(config.get("neurosnake_debug", False))
DWI_BRAIN_MASK_PROVIDER_SELECTION = resolve_dwi_brain_mask_providers(config)


def debug_print(*args, **kwargs):
    if NEUROSNAKE_DEBUG:
        print(*args, **kwargs)


RULE_ALIASES = {
    "seed_t12dwi_ants": "seed_mni2dwi_ants",
    "composite_post_tract_fsl_single_targets": "single_target_post_tract_fsl",
    "composite_post_tract_fsl_composite_targets": "composite_post_tract_fsl",
}


def _coerce_algorithm_list(raw_value, context):
    """
    Normalize algorithm/back-end lists for grouped enabled_stages syntax.
    Accepts:
      - "ants"
      - ["ants", "fsl", "fs"]
      - {"algorithms": [...]} or {"backends": [...]}
    """
    value = raw_value
    if isinstance(raw_value, dict):
        if "algorithms" in raw_value:
            value = raw_value["algorithms"]
        elif "backends" in raw_value:
            value = raw_value["backends"]
        else:
            raise ValueError(
                f"{context} must define 'algorithms' or 'backends' when using a mapping."
            )

    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    elif isinstance(value, bool):
        return []
    elif value is None:
        return []
    else:
        raise ValueError(
            f"{context} must be a string, list, or mapping (got {type(raw_value).__name__})."
        )

    normalized = []
    for item in values:
        token = str(item).strip().lower()
        if token:
            normalized.append(token)
    return normalized


def expand_enabled_stages(enabled_stages):
    """
    Flatten enabled_stages after the selector key has been canonicalized.

    Supported formats:
      enabled_stages:
        - preprocess
        - target_left_to_DWI_ants                  # flat stage style
        - target_right_to_DWI: [ants, fsl, fs]     # grouped style
        - seed_mni2dwi:
            algorithms: [ants, fsl]
    """
    if not isinstance(enabled_stages, list):
        raise ValueError("enabled_stages must be a YAML list.")

    expanded = []
    for idx, entry in enumerate(enabled_stages):
        if isinstance(entry, str):
            token = entry.strip()
            if token:
                expanded.append(token)
            continue

        if isinstance(entry, dict):
            for base_rule, algorithm_spec in entry.items():
                base = str(base_rule).strip()
                if not base:
                    continue

                if isinstance(algorithm_spec, bool):
                    if algorithm_spec:
                        expanded.append(base)
                    continue

                algorithms = _coerce_algorithm_list(
                    algorithm_spec,
                    context=f"enabled_stages[{idx!s}].{base}",
                )
                if not algorithms:
                    expanded.append(base)
                else:
                    expanded.extend([f"{base}_{alg}" for alg in algorithms])
            continue

        raise ValueError(
            f"enabled_stages[{idx}] has unsupported type {type(entry).__name__}. "
            "Use either a rule string or a single-key mapping."
        )

    return expanded


def normalize_enabled_stages(enabled_stages):
    normalized = []
    seen = set()
    for rule in enabled_stages:
        key = str(rule).strip()
        if not key:
            continue
        resolved = RULE_ALIASES.get(key.lower(), key)
        if resolved in seen:
            continue
        seen.add(resolved)
        normalized.append(resolved)
    return normalized


def resolve_runtime_mode():
    runtime_cfg = config.get("runtime", {})
    mode = str(runtime_cfg.get("mode", "local")).strip().lower()
    if mode not in {"local", "cluster"}:
        raise ValueError(
            f"Invalid runtime.mode={mode!r}. Expected one of: local, cluster."
        )
    return mode


def resolve_env_file_setter():
    singularity_cfg = config.get("singularity", {})
    current = singularity_cfg.get("env_file_setter", "")
    if current and os.path.isfile(current):
        return current
    fallback = singularity_cfg.get("env_file_setter", "workflow/scripts/export_vars.sh")
    return str(PROJECT_ROOT / fallback)


def get_dwi_brain_mask_input(wildcards, consumer):
    """Resolve one provider-specific diffusion-space mask input path."""
    provider = DWI_BRAIN_MASK_PROVIDER_SELECTION[consumer]
    return str(
        Path(wildcards.output_path)
        / str(wildcards.subject)
        / "masks"
        / dwi_brain_mask_filename(provider)
    )


def get_dwi_brain_mask_roots(consumer):
    provider = DWI_BRAIN_MASK_PROVIDER_SELECTION[consumer]
    return expand(
        "{output_path}/{subject}/masks/{filename}",
        output_path=output_path,
        subject=samples,
        filename=[dwi_brain_mask_filename(provider)],
    )


def get_dwi_brain_mask_producer(consumer):
    provider = DWI_BRAIN_MASK_PROVIDER_SELECTION[consumer]
    if provider == "ants":
        return "b0_brain_mask_ants"
    if provider == "synthstrip":
        return "b0_brain_mask_synthstrip"
    return (
        "import_hcp_preprocessed_dwi"
        if uses_hcp_preprocessed_input()
        else "b0_brain_mask_fsl"
    )


def get_exclusion_zero_reference(wildcards):
    """Avoid computing BET solely to obtain geometry in non-FSL mask runs."""
    if DWI_BRAIN_MASK_PROVIDER_SELECTION["fsl_tractography"] == "fsl":
        return get_dwi_brain_mask_input(wildcards, "fsl_tractography")
    return str(
        Path(wildcards.output_path)
        / str(wildcards.subject)
        / "masks"
        / "mean_b0.nii.gz"
    )


def get_target_mask_names(hemisphere, compartment):
    mask_dir = Path(config["masks"]["path"]) / Path(
        config["masks"][hemisphere]["target_mask_dir"][compartment]["path"]
    )
    return sorted([x.split(".nii.gz")[0] for x in os.listdir(mask_dir) if x.endswith(".nii.gz")])


def add_target_registration_targets(all_targets, hemisphere, alg):
    for compartment in compartments:
        all_targets += expand(
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_{alg}_thr.nii.gz",
            output_path=output_path,
            subject=samples,
            hemisphere=hemisphere,
            compartment=compartment,
            name=get_target_mask_names(hemisphere, compartment),
            alg=alg,
        )


def get_synthstrip_validation_relpaths():
    relpaths = config.get("pipeline_settings", {}).get("synthstrip_validation_relpaths", [])
    if isinstance(relpaths, str):
        relpaths = [relpaths]
    if not isinstance(relpaths, (list, tuple, set)):
        raise ValueError(
            "pipeline_settings.synthstrip_validation_relpaths must be a list of strings."
        )
    cleaned = []
    for rel in relpaths:
        token = str(rel).strip()
        if token:
            cleaned.append(token)
    return cleaned


def synthstrip_validation_uses_dwi_derived_input():
    """Whether an enabled generic SynthStrip target consumes DWI-derived data."""
    if "synthstrip_validation" not in ENABLED:
        return False
    dwi_prefixes = (
        "eddy/",
        "dti/",
        "fod/",
        "masks_dwi/",
        "fsl_tract/",
        "mrtrix_tract_",
        "reverse_quant/",
        "target_parcellation/",
    )
    for relpath in get_synthstrip_validation_relpaths():
        normalized = relpath.strip("/")
        if normalized.startswith("masks/mean_b0") or normalized.startswith(
            dwi_prefixes
        ):
            return True
    return False


LEGACY_TRACTOGRAPHY_RULES = {
    "define_fsl_single_targets",
    "define_fsl_composite_targets",
    "tractography_single_target_fsl",
    "tractography_composite_target_fsl",
    "single_target_post_tract_fsl",
    "composite_post_tract_fsl",
    "tractography_single_target_mrtrix",
    "tractography_composite_target_mrtrix",
}

# Stages whose configured roots consume the preprocessed DWI, either directly
# or through registration/model preparation.  Geometry-only/T1-only stages
# (for example midline-mask creation) deliberately do not make the
# ``preprocessed_dwi`` execution boundary available.
DWI_DEPENDENT_NON_TRACTOGRAPHY_STAGES = {
    "preprocess",
    "seed_mni2dwi_ants",
    "seed_mni2dwi_fsl",
    "seed_mni2dwi_fs",
    "target_left_to_DWI_ants",
    "target_left_to_DWI_fsl",
    "target_left_to_DWI_fs",
    "target_right_to_DWI_ants",
    "target_right_to_DWI_fsl",
    "target_right_to_DWI_fs",
    "exclusion_masks_ants",
    "exclusion_masks_fsl",
    "exclusion_masks_fs",
    "bedpostx_cpu",
    "bedpostx_gpu",
    "multishell_fod_mrtrix",
    "singleshell_fod_mrtrix",
    "5tt_mrtrix",
    "tensor_fit_fsl",
    "tensor_fit_mrtrix",
    "dwi_shell_summary",
}


def _iter_wta_specs(engine=None, tr_type=None):
    for spec in WTA_TRACTOGRAPHY_SPECS:
        if engine and spec["engine"] != engine:
            continue
        if tr_type and spec["tr_type"] != tr_type:
            continue
        yield spec


def _unique_strings(values):
    out = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def add_probtrackx_target_list_targets(all_targets, tr_type):
    """Legacy (non-WTA) target list expansion."""
    if tr_type == "st":
        if probtrackx_mode == "competitive":
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_st_competitive_targets.txt",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[probtrackx_mask_alg],
            )
        else:
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_targets.txt",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                compartment=compartments,
                alg=[probtrackx_mask_alg],
            )
        return

    if probtrackx_mode == "competitive":
        all_targets += expand(
            "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_ct_competitive_targets.txt",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            alg=[probtrackx_mask_alg],
        )
    else:
        all_targets += expand(
            "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_composite_target.txt",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            compartment=compartments,
            alg=[probtrackx_mask_alg],
        )


def add_probtrackx_target_list_targets_wta(all_targets, tr_type, specs):
    competitive_algs = _unique_strings(
        [spec["mask_alg"] for spec in specs if spec["mode"] == "competitive"]
    )
    independent_algs = _unique_strings(
        [spec["mask_alg"] for spec in specs if spec["mode"] == "independent"]
    )

    if tr_type == "st":
        if competitive_algs:
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_st_competitive_targets.txt",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=competitive_algs,
            )
        if independent_algs:
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_targets.txt",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                compartment=compartments,
                alg=independent_algs,
            )
        return

    if competitive_algs:
        all_targets += expand(
            "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_ct_competitive_targets.txt",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            alg=competitive_algs,
        )
    if independent_algs:
        all_targets += expand(
            "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_composite_target.txt",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            compartment=compartments,
            alg=independent_algs,
        )


def add_probtrackx_run_targets(all_targets, tr_type):
    """Legacy probtrackx runs are complete only after semantic validation."""
    if tr_type == "st":
        if probtrackx_mode == "competitive":
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/tractography_st_{hemisphere}_{alg}_results/artifact_validation.json",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[probtrackx_mask_alg],
            )
        else:
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/tractography_st_{hemisphere}_{alg}_results/artifact_validation_{compartment}.json",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                compartment=compartments,
                alg=[probtrackx_mask_alg],
            )
        return

    if probtrackx_mode == "competitive":
        all_targets += expand(
            "{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}_results/artifact_validation.json",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            alg=[probtrackx_mask_alg],
        )
    else:
        all_targets += expand(
            "{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}_results/artifact_validation_{compartment}.json",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            compartment=compartments,
            alg=[probtrackx_mask_alg],
        )


def add_probtrackx_run_targets_wta(all_targets, tr_type, specs):
    for spec in specs:
        if spec["mode"] == "competitive":
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/tractography_{tr_type}_{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
                output_path=output_path,
                subject=samples,
                tr_type=tr_type,
                hemisphere=hemispheres,
                alg=[spec["mask_alg"]],
                mode_suffix=[spec["mode_suffix"]],
            )
        else:
            all_targets += expand(
                "{output_path}/{subject}/fsl_tract/tractography_{tr_type}_{hemisphere}_{alg}{mode_suffix}_results/artifact_validation_{compartment}.json",
                output_path=output_path,
                subject=samples,
                tr_type=tr_type,
                hemisphere=hemispheres,
                compartment=compartments,
                alg=[spec["mask_alg"]],
                mode_suffix=[spec["mode_suffix"]],
            )


def add_probtrackx_manifest_targets_wta(all_targets, tr_type, specs):
    for spec in specs:
        all_targets += expand(
            "{output_path}/{subject}/fsl_tract/tractography_{tr_type}_{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest.tsv",
            output_path=output_path,
            subject=samples,
            tr_type=tr_type,
            hemisphere=hemispheres,
            alg=[spec["mask_alg"]],
            mode_suffix=[spec["mode_suffix"]],
        )


def add_mrtrix_run_targets(all_targets, tr_type):
    """Legacy (non-WTA) MRtrix dominant-ratio targets."""
    if tr_type == "st":
        if mrtrix_mode == "competitive":
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}_results/dominant_ratio.mif",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=["ants"],
            )
        else:
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}/dominant_ratio.mif",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                compartment=compartments,
                alg=["ants"],
            )
        return

    if mrtrix_mode == "competitive":
        all_targets += expand(
            "{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}_results/dominant_ratio.mif",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            alg=["ants"],
        )
    else:
        all_targets += expand(
            "{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}/dominant_ratio.mif",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
            compartment=compartments,
            alg=["ants"],
        )


def add_mrtrix_run_targets_wta(all_targets, tr_type, specs):
    for spec in specs:
        if spec["mode"] == "competitive":
            if (
                tr_type == "st"
                and mrtrix_native_target_stop_enabled()
            ):
                all_targets += expand(
                    "{output_path}/{subject}/mrtrix_tract_st/"
                    "{hemisphere}_{alg}{mode_suffix}/p3_postanalysis",
                    output_path=output_path,
                    subject=samples,
                    hemisphere=hemispheres,
                    alg=[spec["mask_alg"]],
                    mode_suffix=[spec["mode_suffix"]],
                )
                continue
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{alg}{mode_suffix}_results/dominant_ratio.mif",
                output_path=output_path,
                subject=samples,
                tr_type=tr_type,
                hemisphere=hemispheres,
                alg=[spec["mask_alg"]],
                mode_suffix=[spec["mode_suffix"]],
            )
        else:
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{compartment}_{alg}{mode_suffix}/dominant_ratio.mif",
                output_path=output_path,
                subject=samples,
                tr_type=tr_type,
                hemisphere=hemispheres,
                compartment=compartments,
                alg=[spec["mask_alg"]],
                mode_suffix=[spec["mode_suffix"]],
            )


def add_mrtrix_nifti_targets(all_targets, tr_type, specs):
    """Optional NIfTI export of MRtrix competitive result maps (mrtrix_nifti_export)."""
    if not get_mrtrix_nifti_export():
        return
    for spec in specs:
        if spec["mode"] != "competitive":
            continue
        if tr_type == "st" and mrtrix_native_target_stop_enabled():
            # P3 already emits canonical NIfTI target maps and has no SIFT2
            # compartment manifest to convert.
            continue
        all_targets += expand(
            "{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{alg}{mode_suffix}_results/nifti",
            output_path=output_path,
            subject=samples,
            tr_type=tr_type,
            hemisphere=hemispheres,
            alg=[spec["mask_alg"]],
            mode_suffix=[spec["mode_suffix"]],
        )


def get_mrtrix_traversal_targets(kind):
    """Return traversal targets: ``cell`` tractogram outputs or ``postanalysis`` bundle outputs.

    Empty unless ``WTA_tractography.mrtrix_traversal`` is enabled.
    """
    if not mrtrix_traversal_enabled():
        return []
    keys = {
        "cell": ("tck", "seeds", "tckinfo", "artifact_validation", "provenance"),
        "postanalysis": (
            "bundle_complete",
            "bundle_summary",
            "container_validation",
            "immutability",
            "commit_record",
        ),
    }[kind]
    targets = []
    for subject in samples:
        for hemisphere in hemispheres:
            for alg in get_mrtrix_traversal_mask_algs():
                paths = {
                    **traversal_cell_paths(output_path, subject, hemisphere, alg),
                    **traversal_postanalysis_paths(output_path, subject, hemisphere, alg),
                }
                targets += [paths[key] for key in keys]
    return targets


def add_mrtrix_traversal_targets(all_targets):
    all_targets += get_mrtrix_traversal_targets("cell")
    all_targets += get_mrtrix_traversal_targets("postanalysis")


def add_connectivity_target_parcellation_targets(all_targets):
    if not connectivity_target_parcellation_enabled():
        return
    specs = [
        spec for spec in WTA_TRACTOGRAPHY_SPECS
        if spec["target_type"] == "single" and spec["mode"] == "competitive"
    ]
    if not specs:
        raise ValueError(
            "connectivity_parcellation.level='target' requires at least one "
            "competitive WTA engine with target_types: [single]."
        )
    for spec in specs:
        all_targets += expand(
            "{output_path}/{subject}/target_parcellation/{engine}/"
            "{hemisphere}_{alg}{mode_suffix}",
            output_path=output_path,
            subject=samples,
            engine=[spec["engine"]],
            hemisphere=hemispheres,
            alg=[spec["mask_alg"]],
            mode_suffix=[spec["mode_suffix"]],
        )


def add_thalamic_nuclei_reference_targets(all_targets):
    if not thalamic_nuclei_reference_enabled():
        return
    all_targets += expand(
        "{output_path}/{subject}/validation/thalamic_nuclei/freesurfer_t1",
        output_path=output_path,
        subject=samples,
    )


def add_thalamic_convergence_targets(all_targets):
    if not thalamic_convergence_enabled():
        return
    available = {
        (spec["engine"], spec["mask_alg"]): spec
        for spec in WTA_TRACTOGRAPHY_SPECS
        if spec["target_type"] == "single" and spec["mode"] == "competitive"
    }
    requested = {
        (engine, backend)
        for engine in get_thalamic_convergence_engines()
        for backend in get_thalamic_convergence_backends()
    }
    missing = sorted(requested.difference(available))
    if missing:
        raise ValueError(
            "thalamic_convergence requested engine/backend combinations without "
            f"competitive single-target outputs: {missing}"
        )
    for engine, backend in sorted(requested):
        spec = available[(engine, backend)]
        all_targets += expand(
            "{output_path}/{subject}/validation/thalamic_nuclei/convergence/"
            "{engine}/{hemisphere}_{alg}{mode_suffix}",
            output_path=output_path,
            subject=samples,
            engine=[engine],
            hemisphere=hemispheres,
            alg=[backend],
            mode_suffix=[spec["mode_suffix"]],
        )
    if bool(get_thalamic_convergence_cfg().get("create_reduced_bundle", True)):
        all_targets += expand(
            "{output_path}/{subject}/validation/thalamic_nuclei/reduced_bundle",
            output_path=output_path,
            subject=samples,
        )


def _add_role_targets(catalog, role, values):
    """Append concrete targets to one execution-boundary artifact role."""
    catalog.setdefault(role, []).extend(values)


def get_execution_tractography_specs():
    """Return the effective WTA or legacy tractography cross-product.

    WTA configuration is authoritative when present.  Legacy entries are
    represented only when they can pull an actual tractography run (including
    the legacy post-processing roots that depend on those runs); target-list
    preparation alone is not a tractography-input boundary.
    """
    if WTA_TRACTOGRAPHY_CONFIG_PRESENT:
        return [dict(spec) for spec in WTA_TRACTOGRAPHY_SPECS]

    legacy = []
    stage_sets = {
        ("fsl", "st"): {
            "tractography_single_target_fsl",
            "single_target_post_tract_fsl",
        },
        ("fsl", "ct"): {
            "tractography_composite_target_fsl",
            "composite_post_tract_fsl",
        },
        ("mrtrix", "st"): {"tractography_single_target_mrtrix"},
        ("mrtrix", "ct"): {"tractography_composite_target_mrtrix"},
    }
    for (engine, tr_type), stages in stage_sets.items():
        if not ENABLED.intersection(stages):
            continue
        mode = probtrackx_mode if engine == "fsl" else mrtrix_mode
        legacy.append(
            {
                "engine": engine,
                "mask_alg": probtrackx_mask_alg if engine == "fsl" else "ants",
                "target_type": "single" if tr_type == "st" else "composite",
                "tr_type": tr_type,
                "mode": mode,
                # Legacy output paths predate explicit mode suffixes.
                "mode_suffix": "",
            }
        )
    return legacy


def _execution_spec_id(spec):
    suffix = spec["mode_suffix"] or "_legacy"
    return ":".join(
        (
            spec["engine"],
            spec["tr_type"],
            spec["mask_alg"],
            spec["mode"],
            suffix.lstrip("_"),
        )
    )


def get_fsl_target_list_roots(spec):
    """Return every direct target-list/checkpoint-map input for one FSL spec."""
    common = {
        "output_path": output_path,
        "subject": samples,
        "hemisphere": hemispheres,
        "alg": [spec["mask_alg"]],
    }
    if spec["tr_type"] == "st" and spec["mode"] == "competitive":
        roots = expand(
            "{output_path}/{subject}/fsl_tract/targets/"
            "{hemisphere}_{alg}_st_competitive_targets.txt",
            **common,
        )
        roots += expand(
            "{output_path}/{subject}/fsl_tract/targets/"
            "{hemisphere}_{alg}_st_competitive_target_map.tsv",
            **common,
        )
        return roots
    if spec["tr_type"] == "st":
        return expand(
            "{output_path}/{subject}/fsl_tract/targets/"
            "{hemisphere}_{compartment}_{alg}_targets.txt",
            compartment=compartments,
            **common,
        )
    if spec["mode"] == "competitive":
        return expand(
            "{output_path}/{subject}/fsl_tract/targets/"
            "{hemisphere}_{alg}_ct_competitive_targets.txt",
            **common,
        )
    return expand(
        "{output_path}/{subject}/fsl_tract/targets/"
        "{hemisphere}_{compartment}_{alg}_composite_target.txt",
        compartment=compartments,
        **common,
    )


def get_registered_target_roots(alg, hemisphere, compartment, extension="nii.gz"):
    return expand(
        "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/"
        "{name}_from_mni_in_DWI_{alg}_thr.{extension}",
        output_path=output_path,
        subject=samples,
        hemisphere=[hemisphere],
        compartment=[compartment],
        name=get_target_mask_names(hemisphere, compartment),
        alg=[alg],
        extension=[extension],
    )


def get_mrtrix_mask_input_roots(spec):
    """Return direct MRtrix seed/target/exclusion inputs for one run spec."""
    alg = spec["mask_alg"]
    seed_nifti = expand(
        "{output_path}/{subject}/masks_dwi/seed_masks/"
        "seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        output_path=output_path,
        subject=samples,
        hemisphere=hemispheres,
        alg=[alg],
    )
    seed_mif = expand(
        "{output_path}/{subject}/masks_dwi/seed_masks/"
        "seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        output_path=output_path,
        subject=samples,
        hemisphere=hemispheres,
        alg=[alg],
    )
    midline = expand(
        "{output_path}/{subject}/masks_dwi/exclusion_masks/"
        "midline_exclude_{alg}.mif",
        output_path=output_path,
        subject=samples,
        alg=[alg],
    )
    targets = []
    composites = []
    for hemisphere in hemispheres:
        for compartment in compartments:
            targets += get_registered_target_roots(
                alg, hemisphere, compartment, extension="mif"
            )
            if spec["tr_type"] == "ct":
                composites += expand(
                    "{output_path}/{subject}/masks_dwi/target_{hemisphere}/"
                    "{hemisphere}_{compartment}_{alg}_composite_target.mif",
                    output_path=output_path,
                    subject=samples,
                    hemisphere=[hemisphere],
                    compartment=[compartment],
                    alg=[alg],
                )

    competitive = []
    if spec["mode"] == "competitive":
        competitive += expand(
            "{output_path}/{subject}/mrtrix_tract_{tr_type}/"
            "{hemisphere}_{alg}{mode_suffix}_results/"
            "{hemisphere}_{tr_type}_competitive_union_target.mif",
            output_path=output_path,
            subject=samples,
            tr_type=[spec["tr_type"]],
            hemisphere=hemispheres,
            alg=[alg],
            mode_suffix=[spec["mode_suffix"]],
        )
        competitive += expand(
            "{output_path}/{subject}/mrtrix_tract_{tr_type}/"
            "{hemisphere}_{alg}{mode_suffix}_results/"
            "{tr_type}_target_compartment_map.tsv",
            output_path=output_path,
            subject=samples,
            tr_type=[spec["tr_type"]],
            hemisphere=hemispheres,
            alg=[alg],
            mode_suffix=[spec["mode_suffix"]],
        )
    return {
        "seed_nifti": seed_nifti,
        "seed_mif": seed_mif,
        "midline": midline,
        "targets": targets,
        "composites": composites,
        "competitive": competitive,
    }


def add_mrtrix_tractogram_targets_wta(all_targets, specs):
    """Add pre-parcellation tractogram roots for configured MRtrix WTA specs."""
    for spec in specs:
        common = {
            "output_path": output_path,
            "subject": samples,
            "hemisphere": hemispheres,
            "alg": [spec["mask_alg"]],
            "mode_suffix": [spec["mode_suffix"]],
        }
        if spec["mode"] == "competitive":
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_{tr_type}/"
                "{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
                tr_type=[spec["tr_type"]],
                **common,
            )
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_{tr_type}/"
                "{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
                tr_type=[spec["tr_type"]],
                **common,
            )
            continue

        if spec["tr_type"] == "ct":
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_ct/"
                "{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all.tck",
                compartment=compartments,
                **common,
            )
            all_targets += expand(
                "{output_path}/{subject}/mrtrix_tract_ct/"
                "{hemisphere}_{compartment}_{alg}{mode_suffix}/artifact_validation.json",
                compartment=compartments,
                **common,
            )
            continue

        for hemisphere in hemispheres:
            for compartment in compartments:
                all_targets += expand(
                    "{output_path}/{subject}/mrtrix_tract_st/"
                    "{hemisphere}_{compartment}_{alg}{mode_suffix}/to_{target_name}.tck",
                    output_path=output_path,
                    subject=samples,
                    hemisphere=[hemisphere],
                    compartment=[compartment],
                    alg=[spec["mask_alg"]],
                    mode_suffix=[spec["mode_suffix"]],
                    target_name=get_target_mask_names(hemisphere, compartment),
                )
                all_targets += expand(
                    "{output_path}/{subject}/mrtrix_tract_st/"
                    "{hemisphere}_{compartment}_{alg}{mode_suffix}/artifact_validation.json",
                    output_path=output_path,
                    subject=samples,
                    hemisphere=[hemisphere],
                    compartment=[compartment],
                    alg=[spec["mask_alg"]],
                    mode_suffix=[spec["mode_suffix"]],
                )


def build_execution_target_catalog():
    """Build version-1 artifact-role roots without changing configured targets.

    The complete configured output list remains owned by ``build_all_targets``.
    This catalog names narrower roots whose dependency closures exclude unrelated
    sibling branches.
    """
    catalog = {}
    required_groups_by_boundary = {
        "registered_masks": {},
        "tractography_inputs": {},
        "tractography_outputs": {},
        "parcellation_outputs": {},
        "evaluation_outputs": {},
    }
    tractography_specs = get_execution_tractography_specs()
    tractography_mask_algs = {spec["mask_alg"] for spec in tractography_specs}

    preprocessed = []
    legacy_tractography_enabled = (
        not WTA_TRACTOGRAPHY_CONFIG_PRESENT
        and bool(ENABLED.intersection(LEGACY_TRACTOGRAPHY_RULES))
    )
    if (
        ENABLED.intersection(DWI_DEPENDENT_NON_TRACTOGRAPHY_STAGES)
        or tractography_specs
        or legacy_tractography_enabled
        or synthstrip_validation_uses_dwi_derived_input()
    ):
        preprocessed += expand(
            "{output_path}/{subject}/eddy/dwi_unbiased.nii.gz",
            output_path=output_path,
            subject=samples,
        )
        if uses_hcp_preprocessed_input():
            preprocessed += expand(
                "{output_path}/{subject}/provenance/hcp_preprocessed_input.json",
                output_path=output_path,
                subject=samples,
            )
        else:
            preprocessed += expand(
                "{output_path}/{subject}/provenance/raw_input.json",
                output_path=output_path,
                subject=samples,
            )
    _add_role_targets(catalog, "preprocessed_dwi", preprocessed)

    registered_seeds = []
    for alg in ("ants", "fsl", "fs"):
        if f"seed_mni2dwi_{alg}" in ENABLED or alg in tractography_mask_algs:
            registered_seeds += expand(
                "{output_path}/{subject}/masks_dwi/seed_masks/"
                "seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[alg],
            )
    _add_role_targets(catalog, "registered_seed_masks", registered_seeds)

    registered_targets = []
    for alg in ("ants", "fsl", "fs"):
        for hemisphere in hemispheres:
            if (
                f"target_{hemisphere}_to_DWI_{alg}" in ENABLED
                or alg in tractography_mask_algs
            ):
                for compartment in compartments:
                    group_targets = get_registered_target_roots(
                        alg, hemisphere, compartment
                    )
                    registered_targets += group_targets
                    required_groups_by_boundary["registered_masks"][
                        f"registered-targets:{alg}:{hemisphere}:{compartment}"
                    ] = group_targets
    _add_role_targets(catalog, "registered_target_masks", registered_targets)

    registered_exclusions = []
    if "exclusion_masks_fsl" in ENABLED or "fsl" in tractography_mask_algs:
        registered_exclusions += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/"
            "{name}_from_mni_in_DWI_fsl_thr.nii.gz",
            output_path=output_path,
            subject=samples,
            name=get_exclusion_mask_names(),
        )
        registered_exclusions += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_fsl.nii.gz",
            output_path=output_path,
            subject=samples,
        )
    if "exclusion_masks_ants" in ENABLED or "ants" in tractography_mask_algs:
        registered_exclusions += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_in_DWI_ants.nii.gz",
            output_path=output_path,
            subject=samples,
            name=get_exclusion_mask_names(),
        )
        registered_exclusions += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_ants.nii.gz",
            output_path=output_path,
            subject=samples,
        )
    if "exclusion_masks_fs" in ENABLED or "fs" in tractography_mask_algs:
        registered_exclusions += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/"
            "{name}_from_mni_in_DWI_fs_thr.nii.gz",
            output_path=output_path,
            subject=samples,
            name=get_exclusion_mask_names(),
        )
        registered_exclusions += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_fs.nii.gz",
            output_path=output_path,
            subject=samples,
        )
    _add_role_targets(catalog, "registered_exclusion_masks", registered_exclusions)

    registered_anatomy = []
    if "t1_brain_ants" in ENABLED:
        registered_anatomy += expand(
            "{output_path}/{subject}/masks/T1_debiased.nii.gz",
            output_path=output_path,
            subject=samples,
        )
    if "create_midline_mask_fsl" in ENABLED:
        registered_anatomy += expand(
            "{output_path}/{subject}/masks/midline_mask_fsl.nii.gz",
            output_path=output_path,
            subject=samples,
        )
    if "create_midline_mask_mrtrix" in ENABLED:
        registered_anatomy += expand(
            "{output_path}/{subject}/masks/midline_mask_mrtrix.mif",
            output_path=output_path,
            subject=samples,
        )
    _add_role_targets(catalog, "registered_anatomy_masks", registered_anatomy)

    fsl_execution_specs = [
        spec for spec in tractography_specs if spec["engine"] == "fsl"
    ]
    mrtrix_execution_specs = [
        spec for spec in tractography_specs if spec["engine"] == "mrtrix"
    ]

    fsl_model = []
    if fsl_execution_specs:
        bedpostx_stage = get_bedpostx_stage_name()
        fsl_model += expand(
            f"{{output_path}}/{{subject}}/{bedpostx_stage}",
            output_path=output_path,
            subject=samples,
        )
        if reuse_hcp_bedpostx():
            fsl_model += expand(
                "{output_path}/{subject}/provenance/hcp_bedpostx_reuse.json",
                output_path=output_path,
                subject=samples,
            )
    _add_role_targets(catalog, "fsl_tractography_model", fsl_model)

    mrtrix_model = []
    if mrtrix_execution_specs:
        mrtrix_model += expand(
            "{output_path}/{subject}/fod/5TT_dwi.mif",
            output_path=output_path,
            subject=samples,
        )
        mrtrix_model += expand(
            "{output_path}/{subject}/fod/wm_fod_norm.mif",
            output_path=output_path,
            subject=samples,
        )
    _add_role_targets(catalog, "mrtrix_tractography_model", mrtrix_model)

    target_lists = []
    tractography_seed_inputs = []
    fsl_tractography_aux_inputs = []
    mrtrix_tractography_mask_inputs = []

    for spec in tractography_specs:
        spec_id = _execution_spec_id(spec)
        discovered_targets = []
        for hemisphere in hemispheres:
            for compartment in compartments:
                discovered_targets += get_registered_target_roots(
                    spec["mask_alg"], hemisphere, compartment
                )
                required_groups_by_boundary["tractography_inputs"][
                    f"target-discovery:{spec_id}:{hemisphere}:{compartment}"
                ] = get_registered_target_roots(
                    spec["mask_alg"], hemisphere, compartment
                )

        if spec["engine"] == "fsl":
            target_roots = get_fsl_target_list_roots(spec)
            seed_roots = expand(
                "{output_path}/{subject}/masks_dwi/seed_masks/"
                "seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[spec["mask_alg"]],
            )
            avoid_roots = expand(
                "{output_path}/{subject}/masks_dwi/exclusion_masks/"
                "exclusion_in_DWI_{alg}.nii.gz",
                output_path=output_path,
                subject=samples,
                alg=[spec["mask_alg"]],
            )
            brain_roots = get_dwi_brain_mask_roots("fsl_tractography")
            target_lists += target_roots
            tractography_seed_inputs += seed_roots
            fsl_tractography_aux_inputs += avoid_roots + brain_roots
            required_groups_by_boundary["tractography_inputs"][
                f"spec-inputs:{spec_id}"
            ] = (
                fsl_model
                + target_roots
                + seed_roots
                + avoid_roots
                + brain_roots
                + discovered_targets
            )
            continue

        mask_roots = get_mrtrix_mask_input_roots(spec)
        tractography_seed_inputs += (
            mask_roots["seed_nifti"] + mask_roots["seed_mif"]
        )
        mrtrix_tractography_mask_inputs += (
            mask_roots["midline"]
            + mask_roots["targets"]
            + mask_roots["composites"]
            + mask_roots["competitive"]
        )
        required_groups_by_boundary["tractography_inputs"][
            f"spec-inputs:{spec_id}"
        ] = (
            mrtrix_model
            + mask_roots["seed_nifti"]
            + mask_roots["seed_mif"]
            + mask_roots["midline"]
            + mask_roots["targets"]
            + mask_roots["composites"]
            + mask_roots["competitive"]
        )

    _add_role_targets(catalog, "tractography_target_lists", target_lists)
    _add_role_targets(catalog, "tractography_seed_inputs", tractography_seed_inputs)
    _add_role_targets(
        catalog, "fsl_tractography_aux_inputs", fsl_tractography_aux_inputs
    )
    _add_role_targets(
        catalog, "mrtrix_tractography_mask_inputs", mrtrix_tractography_mask_inputs
    )

    tractography_runs = []
    for spec in tractography_specs:
        spec_runs = []
        if spec["engine"] == "fsl":
            add_probtrackx_run_targets_wta(
                spec_runs, spec["tr_type"], [spec]
            )
        else:
            add_mrtrix_tractogram_targets_wta(spec_runs, [spec])
        tractography_runs += spec_runs
        required_groups_by_boundary["tractography_outputs"][
            f"spec-outputs:{_execution_spec_id(spec)}"
        ] = spec_runs

    wta_parcellations = []
    if WTA_TRACTOGRAPHY_CONFIG_PRESENT:
        for tr_type in ("st", "ct"):
            fsl_specs = list(_iter_wta_specs(engine="fsl", tr_type=tr_type))
            mrtrix_specs = list(_iter_wta_specs(engine="mrtrix", tr_type=tr_type))
            for spec in fsl_specs:
                spec_parcellations = []
                add_probtrackx_manifest_targets_wta(
                    spec_parcellations, tr_type, [spec]
                )
                wta_parcellations += spec_parcellations
                required_groups_by_boundary["parcellation_outputs"][
                    f"spec-parcellations:{_execution_spec_id(spec)}"
                ] = spec_parcellations
            for spec in mrtrix_specs:
                spec_parcellations = []
                add_mrtrix_run_targets_wta(
                    spec_parcellations, tr_type, [spec]
                )
                add_mrtrix_nifti_targets(
                    spec_parcellations, tr_type, [spec]
                )
                wta_parcellations += spec_parcellations
                required_groups_by_boundary["parcellation_outputs"][
                    f"spec-parcellations:{_execution_spec_id(spec)}"
                ] = spec_parcellations
    else:
        if "single_target_post_tract_fsl" in ENABLED:
            legacy_st = expand(
                "{output_path}/{subject}/fsl_tract/tractography_st_{hemisphere}_{alg}_results/"
                "compartment_voxels_manifest.tsv",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[probtrackx_mask_alg],
            )
            wta_parcellations += legacy_st
            required_groups_by_boundary["parcellation_outputs"][
                "legacy-parcellations:fsl:st"
            ] = legacy_st
        if "composite_post_tract_fsl" in ENABLED:
            legacy_ct = expand(
                "{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}_results/"
                "compartment_voxels_manifest.tsv",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[probtrackx_mask_alg],
            )
            wta_parcellations += legacy_ct
            required_groups_by_boundary["parcellation_outputs"][
                "legacy-parcellations:fsl:ct"
            ] = legacy_ct
        if "tractography_composite_target_mrtrix" in ENABLED:
            legacy_ct = []
            add_mrtrix_run_targets(legacy_ct, "ct")
            wta_parcellations += legacy_ct
            required_groups_by_boundary["parcellation_outputs"][
                "legacy-parcellations:mrtrix:ct"
            ] = legacy_ct
        if "tractography_single_target_mrtrix" in ENABLED:
            legacy_st = []
            add_mrtrix_run_targets(legacy_st, "st")
            wta_parcellations += legacy_st
            required_groups_by_boundary["parcellation_outputs"][
                "legacy-parcellations:mrtrix:st"
            ] = legacy_st

    if mrtrix_traversal_enabled():
        tractography_runs += get_mrtrix_traversal_targets("cell")
        wta_parcellations += get_mrtrix_traversal_targets("postanalysis")

    _add_role_targets(catalog, "tractography_runs", tractography_runs)
    _add_role_targets(catalog, "wta_parcellations", wta_parcellations)

    quant_targets = []
    quant_builders = (
        ("classification", add_cq_classification_targets),
        ("equal_volume_masks", add_cq_equalvol_targets),
        ("microstructure", add_cq_microstructure_targets),
        ("reverse_tract", add_cq_reverse_targets),
        ("ratio_qc", add_cq_ratio_qc_targets),
    )
    for feature, builder in quant_builders:
        feature_targets = []
        builder(feature_targets)
        quant_targets += feature_targets
        if cq_feature_enabled(feature):
            required_groups_by_boundary["evaluation_outputs"][
                f"legacy-quant:{feature}"
            ] = feature_targets
    _add_role_targets(catalog, "legacy_quant_evaluation", quant_targets)

    target_parcellation_targets = []
    add_connectivity_target_parcellation_targets(target_parcellation_targets)
    _add_role_targets(
        catalog,
        "target_parcellation_evaluation",
        target_parcellation_targets,
    )
    if connectivity_target_parcellation_enabled():
        required_groups_by_boundary["evaluation_outputs"][
            "target-parcellation"
        ] = target_parcellation_targets

    thalamic_reference_targets = []
    add_thalamic_nuclei_reference_targets(thalamic_reference_targets)
    _add_role_targets(
        catalog, "thalamic_reference_evaluation", thalamic_reference_targets
    )
    if thalamic_nuclei_reference_enabled():
        required_groups_by_boundary["evaluation_outputs"][
            "thalamic-reference"
        ] = thalamic_reference_targets

    thalamic_convergence_targets = []
    add_thalamic_convergence_targets(thalamic_convergence_targets)
    _add_role_targets(
        catalog,
        "thalamic_convergence_evaluation",
        thalamic_convergence_targets,
    )
    if thalamic_convergence_enabled():
        required_groups_by_boundary["evaluation_outputs"][
            "thalamic-convergence"
        ] = thalamic_convergence_targets

    # Boundary completeness is cumulative: a syntactically valid run or
    # manifest target cannot prove readiness when an upstream dynamic target
    # discovery group is empty. Propagate prerequisite invariants through the
    # semantic boundary chain while keeping every original group ID visible.
    prerequisite_boundaries = {
        "tractography_outputs": ("tractography_inputs",),
        "parcellation_outputs": ("tractography_outputs",),
    }
    if (
        quant_targets
        or target_parcellation_targets
        or thalamic_convergence_targets
    ):
        prerequisite_boundaries["evaluation_outputs"] = (
            "parcellation_outputs",
        )
    for downstream, upstream_boundaries in prerequisite_boundaries.items():
        for upstream in upstream_boundaries:
            for group_id, group_targets in required_groups_by_boundary[
                upstream
            ].items():
                required_groups_by_boundary[downstream].setdefault(
                    f"prerequisite:{upstream}:{group_id}", group_targets
                )

    return catalog, required_groups_by_boundary, tractography_specs


def build_execution_role_metadata(catalog, tractography_specs, configured_targets):
    """Describe only producer families applicable to the resolved config."""
    metadata = {
        "configured_output": {
            "producer_rule_families": ["dynamic_configured_producers"],
            "wildcard_dimensions": [],
        }
    }

    dimension_order = (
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
    )

    def ordered_dimensions(values):
        values = set(values)
        return [name for name in dimension_order if name in values] + sorted(
            values.difference(dimension_order)
        )

    def add(role, producers, wildcards):
        if not catalog.get(role):
            return
        metadata[role] = {
            "producer_rule_families": _unique_strings(producers),
            "wildcard_dimensions": ordered_dimensions(wildcards),
        }

    add(
        "preprocessed_dwi",
        (
            ["import_hcp_preprocessed_dwi"]
            if uses_hcp_preprocessed_input()
            else ["bias_correction_to_nifti", "conversion_mri3"]
        ),
        ["subject"],
    )

    seed_producers = {
        "ants": "mni2dwi_seeds_ants",
        "fsl": "t1_2dwi_seeds_fsl",
        "fs": "t1_2dwi_seed_fs",
    }
    target_producers = {
        "ants": "mni2dwi_targets_ants",
        "fsl": "t1_2dwi_targets_fsl",
        "fs": "t1_2dwi_targets_fs",
    }
    exclusion_producers = {
        "ants": ("mni2dwi_exclusion_ants", "merge_exclusions_ants"),
        "fsl": ("mni2dwi_exclusion_fsl", "merge_exclusions"),
        "fs": ("t1_2dwi_exclusion_fs", "merge_exclusions_fs"),
    }
    tract_algs = {spec["mask_alg"] for spec in tractography_specs}
    seed_algs = [
        alg
        for alg in ("ants", "fsl", "fs")
        if f"seed_mni2dwi_{alg}" in ENABLED or alg in tract_algs
    ]
    target_algs = [
        alg
        for alg in ("ants", "fsl", "fs")
        if any(f"target_{hemisphere}_to_DWI_{alg}" in ENABLED for hemisphere in hemispheres)
        or alg in tract_algs
    ]
    exclusion_algs = [
        alg
        for alg in ("ants", "fsl", "fs")
        if f"exclusion_masks_{alg}" in ENABLED or alg in tract_algs
    ]
    add(
        "registered_seed_masks",
        [seed_producers[alg] for alg in seed_algs],
        ["subject", "hemisphere"],
    )
    add(
        "registered_target_masks",
        [target_producers[alg] for alg in target_algs],
        ["subject", "hemisphere", "compartment", "name"],
    )
    add(
        "registered_exclusion_masks",
        [producer for alg in exclusion_algs for producer in exclusion_producers[alg]],
        ["subject", "name"],
    )
    anatomy_producers = []
    if "t1_brain_ants" in ENABLED:
        anatomy_producers.append("t1_brain_correction_with_mask_ants")
    if "create_midline_mask_fsl" in ENABLED:
        anatomy_producers.append("create_midline_mask_fsl")
    if "create_midline_mask_mrtrix" in ENABLED:
        anatomy_producers.append("create_midline_mask_mrtrix")
    add("registered_anatomy_masks", anatomy_producers, ["subject"])

    fsl_specs = [spec for spec in tractography_specs if spec["engine"] == "fsl"]
    mrtrix_specs = [
        spec for spec in tractography_specs if spec["engine"] == "mrtrix"
    ]
    fsl_model_producers = []
    if fsl_specs:
        bedpostx_stage = get_bedpostx_stage_name()
        if reuse_hcp_bedpostx():
            fsl_model_producers.append("import_hcp_bedpostx")
        elif bedpostx_stage == "bedpostx_cpu":
            fsl_model_producers.append("bedpostx_cpu_fsl")
        else:
            fsl_model_producers.append("bedpostx_gpu_fsl")
    add(
        "fsl_tractography_model",
        fsl_model_producers,
        ["subject"],
    )
    add(
        "mrtrix_tractography_model",
        ["gmwmi_mrtrix_ants", "fod_mrtrix_ms" if multishell else "fod_mrtrix_ss"],
        ["subject"],
    )
    target_list_producers = []
    for spec in fsl_specs:
        target_list_producers.append(
            (
                "prepare_single_targets_"
                if spec["tr_type"] == "st"
                else "prepare_composite_targets_"
            )
            + spec["mode"]
        )
    add(
        "tractography_target_lists",
        target_list_producers,
        ["subject", "hemisphere", "alg"]
        + (
            ["compartment"]
            if any(spec["mode"] == "independent" for spec in fsl_specs)
            else []
        ),
    )
    add(
        "tractography_seed_inputs",
        [seed_producers[alg] for alg in sorted(tract_algs)]
        + (["seed_to_mif_mrtrix"] if mrtrix_specs else []),
        ["subject", "hemisphere"] + (["alg"] if mrtrix_specs else []),
    )
    add(
        "fsl_tractography_aux_inputs",
        [
            exclusion_producers[alg][1]
            for alg in sorted({spec["mask_alg"] for spec in fsl_specs})
        ]
        + [get_dwi_brain_mask_producer("fsl_tractography")],
        ["subject"],
    )
    mrtrix_mask_producers = ["target_to_mif_mrtrix", "midline_exclusion_to_mif_mrtrix"]
    if any(spec["tr_type"] == "ct" for spec in mrtrix_specs):
        mrtrix_mask_producers.append("composite_target_to_mif_mrtrix")
    for spec in mrtrix_specs:
        if spec["mode"] == "competitive":
            mrtrix_mask_producers.append(
                f"prepare_competitive_targets_mrtrix_{spec['tr_type']}"
            )
    add(
        "mrtrix_tractography_mask_inputs",
        mrtrix_mask_producers,
        [
            "subject",
            "hemisphere",
            "alg",
            "compartment",
            "name",
        ]
        + (
            ["mode_suffix"]
            if any(spec["mode"] == "competitive" for spec in mrtrix_specs)
            else []
        ),
    )

    tractography_producers = []
    parcellation_producers = []
    for spec in tractography_specs:
        if spec["engine"] == "fsl":
            target_name = "single" if spec["tr_type"] == "st" else "composite"
            tractography_producers.append(
                f"run_{'weighted_' if spec.get('connectivity_weighting') is not None else ''}"
                f"{target_name}_target_prob_tractography_fsl_{spec['mode']}"
            )
            if WTA_TRACTOGRAPHY_ACTIVE or (
                spec["tr_type"] == "st" and "single_target_post_tract_fsl" in ENABLED
            ) or (
                spec["tr_type"] == "ct" and "composite_post_tract_fsl" in ENABLED
            ):
                parcellation_producers.append(
                    f"combine_{'weighted_' if spec.get('connectivity_weighting') is not None else ''}"
                    f"probtrackx_{spec['tr_type']}_compartments"
                )
            continue
        mrtrix_producer = (
            "tckgen_single_target_mrtrix_st"
            if spec["tr_type"] == "st"
            else "tckgen_composite_mrtrix_ct"
        )
        if spec["mode"] == "competitive":
            mrtrix_producer += (
                "_competitive_weighted"
                if spec.get("connectivity_weighting") is not None
                else "_competitive"
            )
        tractography_producers.append(mrtrix_producer)
        if spec["mode"] == "competitive":
            if (
                spec["tr_type"] == "st"
                and mrtrix_native_target_stop_enabled()
            ):
                parcellation_producers.append(
                    "postanalysis_native_target_stop_mrtrix_st_competitive"
                )
            else:
                parcellation_producers.append(
                    f"combine_competitive_compartments_mrtrix_{spec['tr_type']}"
                    + (
                        "_weighted"
                        if spec["tr_type"] == "ct"
                        and spec.get("connectivity_weighting") is not None
                        else ""
                    )
                )
        else:
            parcellation_producers.append(
                f"connectivity_ratio_map_mrtrix_{spec['tr_type']}"
            )
        if (
            get_mrtrix_nifti_export()
            and spec["mode"] == "competitive"
            and not (
                spec["tr_type"] == "st"
                and mrtrix_native_target_stop_enabled()
            )
        ):
            parcellation_producers.append("mrtrix_competitive_results_to_nifti")
    tractography_dimensions = ["subject", "hemisphere", "alg"]
    if any(spec["mode"] == "independent" for spec in tractography_specs):
        tractography_dimensions.append("compartment")
    if any(
        spec["engine"] == "mrtrix"
        and spec["tr_type"] == "st"
        and spec["mode"] == "independent"
        for spec in tractography_specs
    ):
        tractography_dimensions.append("target_name")
    if tractography_specs:
        tractography_dimensions.append("mode_suffix")
    add("tractography_runs", tractography_producers, tractography_dimensions)

    parcellation_dimensions = ["subject", "hemisphere", "alg"]
    if any(
        spec["engine"] == "mrtrix" and spec["mode"] == "independent"
        for spec in tractography_specs
    ):
        parcellation_dimensions.append("compartment")
    if tractography_specs:
        parcellation_dimensions.append("mode_suffix")
    if get_mrtrix_nifti_export() and any(
        spec["engine"] == "mrtrix"
        and spec["mode"] == "competitive"
        and not (
            spec["tr_type"] == "st"
            and mrtrix_native_target_stop_enabled()
        )
        for spec in tractography_specs
    ):
        parcellation_dimensions.append("tr_type")
    add("wta_parcellations", parcellation_producers, parcellation_dimensions)

    quant_rules = {
        "classification": "classify_tail_{engine}_ct",
        "equal_volume_masks": "equal_volume_mask_{engine}_ct",
        "microstructure": "compartment_microstructure_{engine}_ct",
        "reverse_tract": "reverse_tract_{engine}_ct",
        "ratio_qc": "compartment_ratio_qc_{engine}_ct",
    }
    quant_producers = []
    for feature, template in quant_rules.items():
        if cq_feature_enabled(feature):
            quant_producers += [
                template.format(engine=engine)
                for engine in cq_feature_engines(feature)
            ]
    add(
        "legacy_quant_evaluation",
        quant_producers,
        ["subject", "hemisphere", "alg", "mode_suffix"]
        + (["compartment"] if cq_feature_enabled("equal_volume_masks") else []),
    )
    add(
        "target_parcellation_evaluation",
        ["build_connectivity_target_parcellation"],
        ["subject", "hemisphere", "engine", "alg", "mode_suffix"],
    )
    add(
        "thalamic_reference_evaluation",
        ["export_thalamic_nuclei_t1_reference"],
        ["subject"],
    )
    add(
        "thalamic_convergence_evaluation",
        ["analyze_thalamic_freesurfer_convergence", "build_thalamic_validation_bundle"],
        ["subject", "hemisphere", "engine", "alg"],
    )

    # ``configured_outputs`` is a heterogeneous compatibility union. Describe
    # its direct roots from the same selectors as ``build_all_targets``;
    # intersecting aggregate boundary roles would incorrectly attribute
    # dependency producers (for example MRtrix tckgen) to final ratio roots.
    configured_set = set(configured_targets)
    configured_dimensions = ["subject"] if configured_set else []
    configured_producers = []

    if "preprocess" in ENABLED:
        configured_producers.append(
            "import_hcp_preprocessed_dwi"
            if uses_hcp_preprocessed_input()
            else "bias_correction_to_nifti"
        )
    for alg in ("ants", "fsl", "fs"):
        if f"seed_mni2dwi_{alg}" in ENABLED:
            configured_producers.append(seed_producers[alg])
            configured_dimensions.append("hemisphere")
        if any(
            f"target_{hemisphere}_to_DWI_{alg}" in ENABLED
            for hemisphere in hemispheres
        ):
            configured_producers.append(target_producers[alg])
            configured_dimensions.extend(["hemisphere", "compartment", "name"])
        if f"exclusion_masks_{alg}" in ENABLED:
            configured_producers.extend(exclusion_producers[alg])
            configured_dimensions.append("name")
    if "t1_brain_ants" in ENABLED:
        configured_producers.append("t1_brain_correction_with_mask_ants")
    if "synthstrip_validation" in ENABLED:
        configured_dimensions.append("relpath")
        configured_producers.append("synthstrip_brain_mask_generic")
    if "create_midline_mask_fsl" in ENABLED:
        configured_producers.append("create_midline_mask_fsl")
    if "create_midline_mask_mrtrix" in ENABLED:
        configured_producers.append("create_midline_mask_mrtrix")
    if "bedpostx_cpu" in ENABLED:
        configured_producers.append("bedpostx_cpu_fsl")
    if "bedpostx_gpu" in ENABLED:
        configured_producers.append(
            "import_hcp_bedpostx" if reuse_hcp_bedpostx() else "bedpostx_gpu_fsl"
        )
    if "5tt_mrtrix" in ENABLED:
        configured_producers.append("gmwmi_mrtrix_ants")
    if "tensor_fit_fsl" in ENABLED:
        configured_producers.append("tensor_fit_fsl")
    if "tensor_fit_mrtrix" in ENABLED:
        configured_producers.append("tensor_fit_mrtrix")
    if "dwi_shell_summary" in ENABLED:
        configured_producers.append("dwi_shell_summary")
    if "multishell_fod_mrtrix" in ENABLED and multishell:
        configured_producers.append("fod_mrtrix_ms")
    if "singleshell_fod_mrtrix" in ENABLED:
        configured_producers.append("fod_mrtrix_ss")

    if WTA_TRACTOGRAPHY_CONFIG_PRESENT:
        for spec in tractography_specs:
            configured_dimensions.extend(
                ["hemisphere", "alg", "mode_suffix"]
            )
            if spec["engine"] == "fsl":
                target_name = (
                    "single" if spec["tr_type"] == "st" else "composite"
                )
                configured_producers.extend(
                    [
                        f"prepare_{target_name}_targets_{spec['mode']}",
                        f"run_{'weighted_' if spec.get('connectivity_weighting') is not None else ''}"
                        f"{target_name}_target_prob_tractography_fsl_{spec['mode']}",
                        f"combine_{'weighted_' if spec.get('connectivity_weighting') is not None else ''}"
                        f"probtrackx_{spec['tr_type']}_compartments",
                    ]
                )
                if spec["mode"] == "independent":
                    configured_dimensions.append("compartment")
                continue
            if (
                spec["mode"] == "competitive"
                and spec["tr_type"] == "st"
                and mrtrix_native_target_stop_enabled()
            ):
                configured_producers.append(
                    "postanalysis_native_target_stop_mrtrix_st_competitive"
                )
            else:
                configured_producers.append(
                    (
                        f"combine_competitive_compartments_mrtrix_{spec['tr_type']}"
                        + (
                            "_weighted"
                            if spec["tr_type"] == "ct"
                            and spec.get("connectivity_weighting") is not None
                            else ""
                        )
                        if spec["mode"] == "competitive"
                        else f"connectivity_ratio_map_mrtrix_{spec['tr_type']}"
                    )
                )
            if spec["mode"] == "independent":
                configured_dimensions.append("compartment")
            elif get_mrtrix_nifti_export() and not (
                spec["tr_type"] == "st"
                and mrtrix_native_target_stop_enabled()
            ):
                configured_producers.append("mrtrix_competitive_results_to_nifti")
                configured_dimensions.append("tr_type")
    else:
        configured_dimensions.extend(
            ["hemisphere", "alg"]
            if ENABLED.intersection(LEGACY_TRACTOGRAPHY_RULES)
            else []
        )
        if "define_fsl_single_targets" in ENABLED:
            configured_producers.append(
                f"prepare_single_targets_{probtrackx_mode}"
            )
        if "define_fsl_composite_targets" in ENABLED:
            configured_producers.append(
                f"prepare_composite_targets_{probtrackx_mode}"
            )
        if "tractography_single_target_fsl" in ENABLED:
            configured_producers.append(
                f"run_single_target_prob_tractography_fsl_{probtrackx_mode}"
            )
        if "tractography_composite_target_fsl" in ENABLED:
            configured_producers.append(
                f"run_composite_target_prob_tractography_fsl_{probtrackx_mode}"
            )
        if "single_target_post_tract_fsl" in ENABLED:
            configured_producers.append("combine_probtrackx_st_compartments")
        if "composite_post_tract_fsl" in ENABLED:
            configured_producers.append("combine_probtrackx_ct_compartments")
        for tr_type, stage in (
            ("st", "tractography_single_target_mrtrix"),
            ("ct", "tractography_composite_target_mrtrix"),
        ):
            if stage not in ENABLED:
                continue
            configured_producers.append(
                (
                    f"combine_competitive_compartments_mrtrix_{tr_type}"
                    if mrtrix_mode == "competitive"
                    else f"connectivity_ratio_map_mrtrix_{tr_type}"
                )
            )
        if (
            probtrackx_mode == "independent"
            and ENABLED.intersection(
                {
                    "define_fsl_single_targets",
                    "define_fsl_composite_targets",
                    "tractography_single_target_fsl",
                    "tractography_composite_target_fsl",
                }
            )
        ) or (
            mrtrix_mode == "independent"
            and ENABLED.intersection(
                {
                    "tractography_single_target_mrtrix",
                    "tractography_composite_target_mrtrix",
                }
            )
        ):
            configured_dimensions.append("compartment")
        if ENABLED.intersection(
            {
                "tractography_single_target_fsl",
                "tractography_composite_target_fsl",
                "single_target_post_tract_fsl",
                "composite_post_tract_fsl",
                "tractography_single_target_mrtrix",
                "tractography_composite_target_mrtrix",
            }
        ):
            configured_dimensions.append("mode_suffix")

    configured_producers.extend(quant_producers)
    if quant_producers:
        configured_dimensions.extend(["hemisphere", "alg", "mode_suffix"])
        if cq_feature_enabled("equal_volume_masks"):
            configured_dimensions.append("compartment")
    if catalog.get("target_parcellation_evaluation"):
        configured_producers.append("build_connectivity_target_parcellation")
        configured_dimensions.extend(
            ["hemisphere", "engine", "alg", "mode_suffix"]
        )
    if catalog.get("thalamic_reference_evaluation"):
        configured_producers.append("export_thalamic_nuclei_t1_reference")
    if catalog.get("thalamic_convergence_evaluation"):
        configured_producers.extend(
            [
                "analyze_thalamic_freesurfer_convergence",
                "build_thalamic_validation_bundle",
            ]
        )
        configured_dimensions.extend(["hemisphere", "engine", "alg"])
    if output_layout_wants_bids_derivatives():
        configured_producers.extend(
            [
                "write_bids_derivatives_dataset_description",
                "export_bids_derivatives_core",
            ]
        )
    metadata["configured_output"]["producer_rule_families"] = _unique_strings(
        configured_producers or ["dynamic_configured_producers"]
    )
    metadata["configured_output"]["wildcard_dimensions"] = ordered_dimensions(
        configured_dimensions
    )
    return metadata


def build_execution_required_roles(boundary, catalog, tractography_specs):
    """Return config-derived roles that a portable partial boundary must fill."""
    if boundary == "configured_outputs":
        return []
    if boundary == "preprocessed_dwi":
        return ["preprocessed_dwi"] if catalog.get("preprocessed_dwi") else []
    if boundary == "registered_masks":
        required = []
        tract_algs = {spec["mask_alg"] for spec in tractography_specs}
        if tract_algs or any(f"seed_mni2dwi_{alg}" in ENABLED for alg in ("ants", "fsl", "fs")):
            required.append("registered_seed_masks")
        if tract_algs or any(
            f"target_{hemisphere}_to_DWI_{alg}" in ENABLED
            for alg in ("ants", "fsl", "fs")
            for hemisphere in hemispheres
        ):
            required.append("registered_target_masks")
        if tract_algs or any(f"exclusion_masks_{alg}" in ENABLED for alg in ("ants", "fsl", "fs")):
            required.append("registered_exclusion_masks")
        if ENABLED.intersection(
            {"t1_brain_ants", "create_midline_mask_fsl", "create_midline_mask_mrtrix"}
        ):
            required.append("registered_anatomy_masks")
        return required
    if boundary == "tractography_inputs":
        required = []
        if any(spec["engine"] == "fsl" for spec in tractography_specs):
            required += [
                "fsl_tractography_model",
                "tractography_target_lists",
                "tractography_seed_inputs",
                "fsl_tractography_aux_inputs",
            ]
        if any(spec["engine"] == "mrtrix" for spec in tractography_specs):
            required += [
                "mrtrix_tractography_model",
                "tractography_seed_inputs",
                "mrtrix_tractography_mask_inputs",
            ]
        return _unique_strings(required)
    if boundary == "tractography_outputs":
        return ["tractography_runs"] if tractography_specs else []
    if boundary == "parcellation_outputs":
        return ["wta_parcellations"] if catalog.get("wta_parcellations") else []
    if boundary == "evaluation_outputs":
        return [
            role
            for role in (
                "legacy_quant_evaluation",
                "target_parcellation_evaluation",
                "thalamic_reference_evaluation",
                "thalamic_convergence_evaluation",
            )
            if catalog.get(role)
        ]
    return []


def build_all_targets():
    targets = []

    if "preprocess" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/eddy/dwi_unbiased.nii.gz",
            output_path=output_path,
            subject=samples,
        )
        if uses_hcp_preprocessed_input():
            targets += expand(
                "{output_path}/{subject}/provenance/hcp_preprocessed_input.json",
                output_path=output_path,
                subject=samples,
            )
        else:
            targets += expand(
                "{output_path}/{subject}/provenance/raw_input.json",
                output_path=output_path,
                subject=samples,
            )

    if "seed_mni2dwi_ants" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_ants_corrected.nii.gz",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
        )

    if "seed_mni2dwi_fsl" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fsl_corrected.nii.gz",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
        )

    if "seed_mni2dwi_fs" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fs_corrected.nii.gz",
            output_path=output_path,
            subject=samples,
            hemisphere=hemispheres,
        )

    if "target_left_to_DWI_ants" in ENABLED:
        add_target_registration_targets(targets, hemisphere="left", alg="ants")

    if "target_right_to_DWI_ants" in ENABLED:
        add_target_registration_targets(targets, hemisphere="right", alg="ants")

    if "target_left_to_DWI_fsl" in ENABLED:
        add_target_registration_targets(targets, hemisphere="left", alg="fsl")

    if "target_right_to_DWI_fsl" in ENABLED:
        add_target_registration_targets(targets, hemisphere="right", alg="fsl")

    if "target_left_to_DWI_fs" in ENABLED:
        add_target_registration_targets(targets, hemisphere="left", alg="fs")

    if "target_right_to_DWI_fs" in ENABLED:
        add_target_registration_targets(targets, hemisphere="right", alg="fs")

    if "t1_brain_ants" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks/T1_debiased.nii.gz",
            output_path=output_path,
            subject=samples,
        )

    if "synthstrip_validation" in ENABLED:
        relpaths = get_synthstrip_validation_relpaths()
        if not relpaths:
            raise ValueError(
                "enabled_stages includes 'synthstrip_validation' but "
                "pipeline_settings.synthstrip_validation_relpaths is empty."
            )
        targets += expand(
            "{output_path}/{subject}/synthstrip/{relpath}_brain.nii.gz",
            output_path=output_path,
            subject=samples,
            relpath=relpaths,
        )
        targets += expand(
            "{output_path}/{subject}/synthstrip/{relpath}_mask.nii.gz",
            output_path=output_path,
            subject=samples,
            relpath=relpaths,
        )

    if "create_midline_mask_fsl" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks/midline_mask_fsl.nii.gz",
            output_path=output_path,
            subject=samples,
        )

    if "create_midline_mask_mrtrix" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks/midline_mask_mrtrix.mif",
            output_path=output_path,
            subject=samples,
        )

    if "exclusion_masks_fsl" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fsl_thr.nii.gz",
            output_path=output_path,
            subject=samples,
            name=get_exclusion_mask_names(),
        )
        targets += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_fsl.nii.gz",
            output_path=output_path,
            subject=samples,
        )

    if "exclusion_masks_ants" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_in_DWI_ants.nii.gz",
            output_path=output_path,
            subject=samples,
            name=get_exclusion_mask_names(),
        )
        targets += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_ants.nii.gz",
            output_path=output_path,
            subject=samples,
        )

    if "exclusion_masks_fs" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fs_thr.nii.gz",
            output_path=output_path,
            subject=samples,
            name=get_exclusion_mask_names(),
        )
        targets += expand(
            "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_fs.nii.gz",
            output_path=output_path,
            subject=samples,
        )

    if "bedpostx_cpu" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/bedpostx_cpu",
            output_path=output_path,
            subject=samples,
        )

    if "bedpostx_gpu" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/bedpostx_gpu",
            output_path=output_path,
            subject=samples,
        )
        if reuse_hcp_bedpostx():
            targets += expand(
                "{output_path}/{subject}/provenance/hcp_bedpostx_reuse.json",
                output_path=output_path,
                subject=samples,
            )

    if "5tt_mrtrix" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/fod/gmwmSeed.mif",
            output_path=output_path,
            subject=samples,
        )

    # FA anchors each backend's whole 9-map set: the rest are same-rule outputs.
    if "tensor_fit_fsl" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/dti/fsl/FA.nii.gz",
            output_path=output_path,
            subject=samples,
        )

    if "tensor_fit_mrtrix" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/dti/mrtrix/FA.nii.gz",
            output_path=output_path,
            subject=samples,
        )

    if "dwi_shell_summary" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/dwi_summary/shells.tsv",
            output_path=output_path,
            subject=samples,
        )

    if "multishell_fod_mrtrix" in ENABLED and multishell:
        targets += expand(
            "{output_path}/{subject}/fod/csf_fod_norm.mif",
            output_path=output_path,
            subject=samples,
        )

    if "singleshell_fod_mrtrix" in ENABLED:
        targets += expand(
            "{output_path}/{subject}/fod/wm_fod_norm.mif",
            output_path=output_path,
            subject=samples,
        )

    if WTA_TRACTOGRAPHY_CONFIG_PRESENT:
        fsl_st_specs = list(_iter_wta_specs(engine="fsl", tr_type="st"))
        fsl_ct_specs = list(_iter_wta_specs(engine="fsl", tr_type="ct"))
        mrtrix_st_specs = list(_iter_wta_specs(engine="mrtrix", tr_type="st"))
        mrtrix_ct_specs = list(_iter_wta_specs(engine="mrtrix", tr_type="ct"))

        if fsl_st_specs:
            add_probtrackx_target_list_targets_wta(targets, tr_type="st", specs=fsl_st_specs)
            add_probtrackx_run_targets_wta(targets, tr_type="st", specs=fsl_st_specs)
            add_probtrackx_manifest_targets_wta(targets, tr_type="st", specs=fsl_st_specs)

        if fsl_ct_specs:
            add_probtrackx_target_list_targets_wta(targets, tr_type="ct", specs=fsl_ct_specs)
            add_probtrackx_run_targets_wta(targets, tr_type="ct", specs=fsl_ct_specs)
            add_probtrackx_manifest_targets_wta(targets, tr_type="ct", specs=fsl_ct_specs)

        if mrtrix_ct_specs:
            add_mrtrix_run_targets_wta(targets, tr_type="ct", specs=mrtrix_ct_specs)
            add_mrtrix_nifti_targets(targets, tr_type="ct", specs=mrtrix_ct_specs)

        if mrtrix_st_specs:
            add_mrtrix_run_targets_wta(targets, tr_type="st", specs=mrtrix_st_specs)
            add_mrtrix_nifti_targets(targets, tr_type="st", specs=mrtrix_st_specs)

        add_mrtrix_traversal_targets(targets)
    else:
        if "define_fsl_single_targets" in ENABLED:
            add_probtrackx_target_list_targets(targets, tr_type="st")

        if "define_fsl_composite_targets" in ENABLED:
            add_probtrackx_target_list_targets(targets, tr_type="ct")

        if "tractography_single_target_fsl" in ENABLED:
            add_probtrackx_run_targets(targets, tr_type="st")

        if "tractography_composite_target_fsl" in ENABLED:
            add_probtrackx_run_targets(targets, tr_type="ct")

        if "single_target_post_tract_fsl" in ENABLED:
            targets += expand(
                "{output_path}/{subject}/fsl_tract/tractography_st_{hemisphere}_{alg}_results/compartment_voxels_manifest.tsv",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[probtrackx_mask_alg],
            )

        if "composite_post_tract_fsl" in ENABLED:
            targets += expand(
                "{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}_results/compartment_voxels_manifest.tsv",
                output_path=output_path,
                subject=samples,
                hemisphere=hemispheres,
                alg=[probtrackx_mask_alg],
            )

        if "tractography_composite_target_mrtrix" in ENABLED:
            add_mrtrix_run_targets(targets, tr_type="ct")

        if "tractography_single_target_mrtrix" in ENABLED:
            add_mrtrix_run_targets(targets, tr_type="st")

    add_cq_classification_targets(targets)
    add_cq_equalvol_targets(targets)
    add_cq_microstructure_targets(targets)
    add_cq_reverse_targets(targets)
    add_cq_ratio_qc_targets(targets)
    add_connectivity_target_parcellation_targets(targets)
    add_thalamic_nuclei_reference_targets(targets)
    add_thalamic_convergence_targets(targets)

    if output_layout_wants_bids_derivatives():
        targets += [get_bids_derivatives_dataset_description_path(output_path)]
        targets += get_all_bids_derivatives_subject_outputs(output_path, samples)

    return targets


runtime_mode = resolve_runtime_mode()

config.setdefault("singularity", {})
config["singularity"]["env_file_setter"] = resolve_env_file_setter()

output_path = config.get("output_path")
if not output_path:
    raise ValueError("Output_path not set in config.yaml")

hemispheres = config.get("pipeline_settings", {}).get("hemispheres")
if not hemispheres:
    raise ValueError("Hemispheres not set in config.yaml (pipeline_settings.hemispheres)")

compartments = config.get("pipeline_settings", {}).get("compartments")
if not compartments:
    raise ValueError("Compartments not set in config.yaml (pipeline_settings.compartments)")

# `enabled_stages` gates the non-tractography pipeline stages (preprocessing,
# registration, exclusion masks). Tractography is defined solely in
# WTA_tractography. A lone `enabled_rules` key is normalized as a deprecated
# whole-config alias; mixed keys and explicit `enabled_stages: null` fail.
normalized_stage_config = canonicalize_stage_selector(
    config,
    source="Snakemake effective config",
    require=True,
    warn=lambda message: print(f"WARNING: {message}"),
)
config.clear()
config.update(normalized_stage_config)
enabled_stages = config["enabled_stages"]

INPUT_COHORT_MANIFEST = resolve_workflow_input_manifest()
samples = list(INPUT_COHORT_MANIFEST.subjects)
enabled_stages_expanded = expand_enabled_stages(enabled_stages)
enabled_stages_normalized = normalize_enabled_stages(enabled_stages_expanded)
config["_enabled_stages_flat"] = enabled_stages_normalized
ENABLED = set(enabled_stages_normalized)

# Stable, always-visible evidence for dry-run and production attempt records.
# This does not become a DAG target and therefore cannot change artifact
# identity or configured-output parity.
print(
    "NEUROSNAKE_ENABLED_STAGES_RECORD="
    + json.dumps(
        {
            "canonical_key": "enabled_stages",
            "expanded": enabled_stages_expanded,
            "normalized": enabled_stages_normalized,
            "raw": enabled_stages,
            "record_version": "1",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
)

probtrackx_mode = get_probtrackx_fsl_mode()
probtrackx_mask_alg = get_probtrackx_fsl_mask_alg()
mrtrix_mode = get_mrtrix_tractography_mode()
WTA_TRACTOGRAPHY_CONFIG_PRESENT = has_wta_tractography_config()
WTA_TRACTOGRAPHY_SPECS = get_wta_tractography_specs()
WTA_TRACTOGRAPHY_ACTIVE = bool(WTA_TRACTOGRAPHY_SPECS)
validate_connectivity_weighting_contract(WTA_TRACTOGRAPHY_SPECS)
midline_excl = get_midline_exclusion_settings()
validate_compartment_quant_cfg()
validate_thalamic_nuclei_reference_cfg()
validate_thalamic_convergence_cfg()
validate_input_data_cfg()

if WTA_TRACTOGRAPHY_CONFIG_PRESENT and not WTA_TRACTOGRAPHY_ACTIVE:
    debug_print(" Warning: WTA_tractography is configured but produced no enabled combos.")

if WTA_TRACTOGRAPHY_CONFIG_PRESENT:
    ignored_legacy = sorted(ENABLED.intersection(LEGACY_TRACTOGRAPHY_RULES))
    if ignored_legacy:
        print(
            "WARNING: WTA_tractography is configured; ignoring legacy tractography "
            f"enabled_stages entries: {ignored_legacy}"
        )

debug_print(f" ConfigFile is {config}")
debug_print(f" Runtime mode: {runtime_mode}")
debug_print(f" Input layout mode: {get_input_layout_mode()}")
debug_print(f" Output layout mode: {get_output_layout_mode()}")
debug_print(f" DWI phase pair: {get_dwi_first_phase_label()}/{get_dwi_reverse_phase_label()}")
debug_print(f" DWI RPE mode: {get_dwi_rpe_mode()}")
debug_print(f" Input processing level: {get_input_processing_level()}")
debug_print(f" Reuse HCP BedpostX: {reuse_hcp_bedpostx()}")
debug_print(f" Samples: {samples}")
debug_print(f" Enabled stages (raw): {enabled_stages}")
debug_print(f" Enabled stages (expanded): {enabled_stages_expanded}")
debug_print(f" Enabled stages (normalized): {enabled_stages_normalized}")
debug_print(f" FSL probtrackx mode: {probtrackx_mode}")
debug_print(f" FSL probtrackx mask algorithm: {probtrackx_mask_alg}")
debug_print(f" MRtrix tractography mode: {mrtrix_mode}")
debug_print(f" WTA tractography active: {WTA_TRACTOGRAPHY_ACTIVE}")
if WTA_TRACTOGRAPHY_ACTIVE:
    debug_print(f" WTA tractography specs: {WTA_TRACTOGRAPHY_SPECS}")
debug_print(f" Midline exclusion settings: {midline_excl}")

if "multishell" in config:
    multishell = config["multishell"]
    if not isinstance(multishell, bool):
        raise ValueError(
            "multishell must be a boolean when explicitly configured; omit the "
            "key to use b-value auto-detection."
        )
else:
    multishell = INPUT_COHORT_MANIFEST.multishell

if uses_hcp_preprocessed_input():
    include: "rules_singularity/preprocess/import_hcp_preprocessed.smk"
else:
    include: "rules_singularity/preprocess/preprocess_general.smk"
    if multishell:
        include: "rules_singularity/preprocess/preprocess_ms.smk"
    else:
        include: "rules_singularity/preprocess/preprocess_ss.smk"

include: "rules_singularity/masks_processing/masks.smk"
include: "rules_singularity/masks_processing/masks_ants.smk"
include: "rules_singularity/masks_processing/masks_fsl.smk"
include: "rules_singularity/masks_processing/masks_fs.smk"
include: "rules_singularity/masks_processing/mask_creation.smk"
include: "rules_singularity/validation/thalamic_nuclei.smk"
include: "rules_singularity/validation/thalamic_convergence.smk"
if reuse_hcp_bedpostx():
    include: "rules_singularity/preprocess/import_hcp_bedpostx.smk"
else:
    include: "rules_singularity/bedpostX.smk"
include: "rules_singularity/fod_5tt.smk"
include: "rules_singularity/p_tractography/fsl/prob_t_fsl_st.smk"
include: "rules_singularity/p_tractography/fsl/prob_t_fsl_ct.smk"
include: "rules_singularity/p_tractography/mrtrix/common_sections.smk"
include: "rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_ct.smk"
include: "rules_singularity/p_tractography/mrtrix/prob_t_mrtrix_st.smk"
include: "rules_singularity/p_tractography/mrtrix/traversal_st.smk"
include: "rules_singularity/validation/artifacts.smk"
include: "rules_singularity/validation/subject_qc.smk"
include: "rules_singularity/p_tractography/mrtrix/mrtrix_to_nifti.smk"
include: "rules_singularity/p_tractography/target_parcellation.smk"
include: "rules_singularity/p_tractography/quant/classify_tail.smk"
include: "rules_singularity/p_tractography/quant/equal_volume_masks.smk"
include: "rules_singularity/p_tractography/quant/tensor_fit.smk"
include: "rules_singularity/p_tractography/quant/microstructure.smk"
include: "rules_singularity/p_tractography/quant/reverse_tract.smk"
include: "rules_singularity/p_tractography/quant/ratio_qc.smk"
include: "rules_singularity/dwi_shell_summary.smk"
include: "rules_singularity/io_layout/bids_derivatives.smk"

sample_pattern = "|".join([re.escape(x) for x in samples])
compartment_pattern = "|".join([re.escape(x) for x in compartments])

wildcard_constraints:
    sample=sample_pattern,
    subject=sample_pattern,
    alg="ants|fsl|fs|mrtrix",
    hemisphere="left|right",
    tr_type="st|ct",
    engine="fsl|mrtrix",
    compartment=compartment_pattern,
    mode_suffix=(
        "|_competitive|_independent|"
        "_(?:competitive|independent)_weight-(?:unit|path_length)"
    )

CONFIGURED_TARGETS = build_all_targets()
(
    TARGETS_BY_ARTIFACT_ROLE,
    REQUIRED_TARGET_GROUPS_BY_BOUNDARY,
    EXECUTION_TRACTOGRAPHY_SPECS,
) = build_execution_target_catalog()
EXECUTION_BOUNDARY_FOR_REQUIREMENTS = normalize_execution_scope(config)["boundary"]
# The versioned execution-scope registry has no producer families for the
# traversal rules, and its version is not bumped for this route. A partial
# boundary would therefore silently skip traversal jobs, so reject it instead.
if mrtrix_traversal_enabled() and EXECUTION_BOUNDARY_FOR_REQUIREMENTS != "configured_outputs":
    raise ValueError(
        "WTA_tractography.mrtrix_traversal requires execution_scope.boundary "
        "'configured_outputs'; the versioned execution-scope registry does not yet "
        f"name traversal producers (boundary was {EXECUTION_BOUNDARY_FOR_REQUIREMENTS!r})."
    )
EXECUTION_ROLE_METADATA = build_execution_role_metadata(
    TARGETS_BY_ARTIFACT_ROLE,
    EXECUTION_TRACTOGRAPHY_SPECS,
    CONFIGURED_TARGETS,
)
EXECUTION_REQUIRED_ROLES = build_execution_required_roles(
    EXECUTION_BOUNDARY_FOR_REQUIREMENTS,
    TARGETS_BY_ARTIFACT_ROLE,
    EXECUTION_TRACTOGRAPHY_SPECS,
)
DIRECT_SNAKEMAKE_SELECTOR_ARGV = get_direct_snakemake_selector_argv(
    sys.argv[1:],
    get_argument_parser(),
    is_main_process=workflow.is_main_process,
)
EXECUTION_TARGETS, EXECUTION_SCOPE_RECORD = resolve_execution_targets(
    config,
    CONFIGURED_TARGETS,
    TARGETS_BY_ARTIFACT_ROLE,
    DIRECT_SNAKEMAKE_SELECTOR_ARGV,
    strict_confirmatory=_is_truthy(
        os.environ.get("NEUROSNAKE_STRICT_CONFIRMATORY", False)
    ),
    resolved_role_metadata=EXECUTION_ROLE_METADATA,
    required_roles=EXECUTION_REQUIRED_ROLES,
    required_target_groups=REQUIRED_TARGET_GROUPS_BY_BOUNDARY.get(
        EXECUTION_BOUNDARY_FOR_REQUIREMENTS, {}
    ),
)
SCIENTIFIC_EXECUTION_TARGETS = list(EXECUTION_TARGETS)
SUBJECT_QC_GATE_TARGETS = expand(
    "{output_path}/{subject}/qc/subject-report/qc.accepted.json",
    output_path=output_path,
    subject=samples,
)
# This stable machine-readable log record is operational attempt evidence. It
# intentionally does not become a scientific output target or alter artifact
# identity, so configured-output DAG parity remains exact.
print(
    "NEUROSNAKE_EXECUTION_SCOPE_RECORD="
    + json.dumps(EXECUTION_SCOPE_RECORD, sort_keys=True, separators=(",", ":"))
)
debug_print(f" Execution scope: {EXECUTION_SCOPE_RECORD}")

rule all:
    input:
        SCIENTIFIC_EXECUTION_TARGETS + SUBJECT_QC_GATE_TARGETS
    default_target: True
