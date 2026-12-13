import json
import glob
import math
import shlex
import csv
from types import SimpleNamespace
from snakemake.io import glob_wildcards, expand
from snakemake.shell import shell
import os
from pathlib import Path
import sys

_WORKFLOW_SCRIPTS_DIR = str(Path(workflow.basedir).resolve() / "scripts")
if _WORKFLOW_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _WORKFLOW_SCRIPTS_DIR)

from compartment_quant_config import validate_and_resolve_compartment_quant
from neurosnake.compartment_manifest import verify_mrtrix_ct_compartment_manifest
from neurosnake.eddy_options import eddy_options_argument
from neurosnake.config import MrtrixTraversal
from neurosnake.traversal_route import (
    CELL_SCRIPT,
    DRIVER_SCRIPT,
    TraversalRouteError,
    build_cell_arguments,
    build_driver_arguments,
    checkout_policy_error,
    project_source,
    ordered_target_arguments,
    shell_join,
)
from neurosnake.traversal_route import cell_paths as traversal_cell_paths
from neurosnake.traversal_route import postanalysis_paths as traversal_postanalysis_paths
from neurosnake.inputs import load_cohort_manifest, resolve_input_cohort
from neurosnake.fsl_provenance import (
    FSL_COMPARTMENT_BUNDLE_SCHEMA,
    PROBTRACKX_CPU_EXECUTABLE,
    PROBTRACKX_GPU_EXECUTABLE,
    build_fsl_identity,
    normalize_probtrackx_executable,
    sha256_file as fsl_sha256_file,
    verify_fsl_compartment_bundle,
)
from neurosnake.p3_maps import (
    P3_TCKGEN_MECHANICS,
    P3_TCKGEN_PARAMETERS,
    p3_tckgen_argv_token,
    p3_tckgen_thread_guard,
)
from neurosnake.quant_tail import resolve_tail_threshold
from neurosnake.stochastic import mrtrix_rng_record
from neurosnake.tool_options import render_argv as render_registered_tool_argv
from neurosnake.tool_options import resolve_options as resolve_registered_tool_options
from neurosnake.weighting import (
    mode_suffix as build_weighted_mode_suffix,
    normalize_connectivity_weighting,
    parse_mode_suffix,
    probtrackx_path_distribution_flag,
    raw_unit_id,
    validate_weighted_minimum_total_connectivity,
)

import inspect as _inspect

try:
    from snakemake.common import RULEFUNC_CONTEXT_MARKER as _RULEFUNC_CONTEXT_MARKER
except ImportError:  # pragma: no cover - older Snakemake without the constant
    _RULEFUNC_CONTEXT_MARKER = "__is_snakemake_rule_func"

# Keys Snakemake's shell() reads out of the rule function's locals to decide
# how a command is deployed. `container_img` is the load-bearing one here.
_RULE_SHELL_CONTEXT_KEYS = (
    "container_img",
    "singularity_args",
    "conda_env",
    "conda_base_path",
    "env_modules",
    "shadow_dir",
    "resources",
    "threads",
)


def rule_shell(command, **kwargs):
    """Run `command` with the enclosing rule's software-deployment context.

    Snakemake's shell() recovers the container, conda env and singularity args
    from `inspect.currentframe().f_back.f_locals` — the locals of its *direct*
    caller — and only when that frame carries the rule-function marker. A
    shell() inside a module-level helper therefore finds no context and runs
    the command on the bare host, ignoring the rule's `container:` entirely.

    Nothing warns about it. On a workstation with FSL and MRtrix installed the
    host binaries answer and the pipeline looks correct; on a clean machine the
    same rule dies with `command not found`.

    This walks out to the nearest rule function and passes that context to
    shell() explicitly, so a helper deploys exactly like an inline call.

    Commands passed here must already be fully formed: shell() re-runs
    Snakemake's formatter, and `{...}` placeholders would resolve against this
    frame rather than the rule's.
    """
    frame = _inspect.currentframe().f_back
    context = {}
    while frame is not None:
        if frame.f_locals.get(_RULEFUNC_CONTEXT_MARKER):
            context = {
                key: frame.f_locals[key]
                for key in _RULE_SHELL_CONTEXT_KEYS
                if key in frame.f_locals
            }
            break
        frame = frame.f_back
    context.update(kwargs)
    return shell(command, **context)


IN=Path(config['input_path'])
INPUT_COHORT_MANIFEST = None


def resolve_workflow_input_manifest():
    """Load the CLI-sealed manifest or resolve the active provider directly."""
    global INPUT_COHORT_MANIFEST
    if INPUT_COHORT_MANIFEST is not None:
        return INPUT_COHORT_MANIFEST
    manifest_path = str(config.get("_input_manifest_path", "")).strip()
    INPUT_COHORT_MANIFEST = (
        load_cohort_manifest(manifest_path)
        if manifest_path
        else resolve_input_cohort(config, validate_content=False)
    )
    return INPUT_COHORT_MANIFEST


def get_tool_options_shell(suite, command, context="default"):
    """Render configured typed options as a safely quoted shell fragment."""
    configured = (
        config.get("tool_options", {})
        .get(suite, {})
        .get(command, {})
    )
    values, _ = resolve_registered_tool_options(
        suite, command, configured=configured, context=context
    )
    return shlex.join(render_registered_tool_argv(suite, command, values))


def get_probtrackx_tool_options(context):
    command = "probtrackx2_gpu" if get_probtrackx_executable() == PROBTRACKX_GPU_EXECUTABLE else "probtrackx2"
    return get_tool_options_shell("fsl", command, context)


def get_resource(rule_name, resource_type, profile='default', default_value=None):
    """Safely get resource value from config with fallback chain"""
    rule_value = (config.get('resources', {})
                  .get('rules', {})
                  .get(rule_name, {})
                  .get(resource_type))

    if rule_value is not None:
        return int(rule_value) if resource_type in ['threads', 'mem_mb', 'runtime', 'gpu'] else rule_value

    profile_value = (config.get('resources', {})
                     .get(profile, {})
                     .get(resource_type))

    if profile_value is not None:
        return int(profile_value) if resource_type in ['threads', 'mem_mb', 'runtime', 'gpu'] else profile_value

    if default_value is not None:
        return int(default_value) if resource_type in ['threads', 'mem_mb', 'runtime', 'gpu'] else default_value

    # If nothing found, return sensible defaults to prevent -1
    print("Warning: Resource not found in config, using hardcoded defaults.")
    defaults = {'threads': 1, 'mem_mb': 4000, 'runtime': 60, 'gpu': 0}
    return defaults.get(resource_type, 1)


def get_eddy_mem_mb(rule_name, profile='gpu', default_value=24000, attempt=1):
    """Return the fixed dataset-configured eddy scheduling estimate."""
    override = str(os.environ.get('EDDY_MEM_MB', '')).strip()
    if override:
        value = int(override)
        if value < 1:
            raise ValueError("EDDY_MEM_MB must be a positive integer in MiB.")
        return value
    return int(config.get('dwi_preprocessing', {}).get(
        'eddy_mem_mb', get_resource(rule_name, 'mem_mb', profile, default_value)
    ))


def get_eddy_options(base_options):
    """Return the dwifslpreproc -eddy_options value: base options plus --initrand.

    --initrand seeds eddy's random voxel selection so repeated runs give identical
    output; dwi_preprocessing.eddy_initrand: false keeps the base options unchanged.
    """
    return eddy_options_argument(base_options, config.get('dwi_preprocessing'))


def get_eddy_gpu_slots():
    """Return an opt-in scheduling semaphore for eddy.

    ``dwifslpreproc`` selects CUDA when it is usable and otherwise falls back
    to the CPU implementation. Reserving a Snakemake GPU resource by default
    would turn that performance choice into a hardware eligibility gate, so
    sites that want CUDA-job serialization opt in explicitly.
    """
    return int(config.get('dwi_preprocessing', {}).get('eddy_gpu_slots', 0))

def _normalize_session_label(value):
    raw = str(value or "").strip()
    if not raw:
        return ""
    return raw if raw.startswith("ses-") else f"ses-{raw}"


DWI_PHASES = {"ap", "pa", "lr", "rl"}
DWI_PHASE_LABELS = {"ap": "AP", "pa": "PA", "lr": "LR", "rl": "RL"}
DWI_VALID_PHASE_PAIRS = {
    ("ap", "pa"),
    ("pa", "ap"),
    ("lr", "rl"),
    ("rl", "lr"),
}
DWI_RPE_OPTIONS = {
    "all": "-rpe_all",
    "rpe_all": "-rpe_all",
    "split": "-rpe_split",
    "rpe_split": "-rpe_split",
}
DWI_READOUT_TIME_PRESETS = {
    "HCP_1200": "0.05148",
}


def _normalize_dwi_phase(value):
    phase = str(value or "").strip().lower()
    if phase not in DWI_PHASES:
        raise ValueError(
            f"Invalid DWI phase direction {value!r}. Expected one of: AP, PA, LR, RL."
        )
    return phase


def get_dwi_preprocessing_cfg():
    return config.get("dwi_preprocessing", {})


def get_input_data_cfg():
    return config.get("input_data", {}) or {}


def get_raw_input_cfg():
    return get_input_data_cfg().get("raw", {}) or {}


def get_raw_input_metadata(wc, name, default=""):
    value = str(get_raw_input_cfg().get(name, default))
    return value.format(subject=wc.subject)


def get_input_processing_level():
    return str(get_input_data_cfg().get("processing_level", "raw")).strip().lower()


def uses_hcp_preprocessed_input():
    return get_input_processing_level() == "hcp_preprocessed"


def get_hcp_preprocessed_cfg():
    return get_input_data_cfg().get("hcp_preprocessed", {}) or {}


def reuse_hcp_bedpostx():
    value = get_hcp_preprocessed_cfg().get("reuse_bedpostx", False)
    if isinstance(value, str):
        value = value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return uses_hcp_preprocessed_input() and bool(value)


def get_hcp_preprocessed_input(wc, name):
    roles = {
        "data": "hcp.data",
        "bvals": "hcp.bvals",
        "bvecs": "hcp.bvecs",
        "brain_mask": "hcp.brain_mask",
        "manifest": "hcp.manifest",
        "bedpostx": "hcp.bedpostx",
    }
    return resolve_workflow_input_manifest().path(wc.subject, roles[name])


def validate_input_data_cfg():
    level = get_input_processing_level()
    if level not in {"raw", "hcp_preprocessed"}:
        raise ValueError(
            "input_data.processing_level must be 'raw' or 'hcp_preprocessed'."
        )
    if level == "hcp_preprocessed":
        if str(get_dwi_preprocessing_cfg().get("hcp_pipeline", "")).strip() != "HCP_1200":
            raise ValueError(
                "hcp_preprocessed input requires dwi_preprocessing.hcp_pipeline: HCP_1200."
            )
        if get_input_layout_mode() != "custom":
            raise ValueError("hcp_preprocessed input currently requires input_layout.mode: custom.")
        if reuse_hcp_bedpostx() and "bedpostx_cpu" in config.get("_enabled_stages_flat", []):
            raise ValueError(
                "HCP BedpostX reuse provides bedpostx_gpu; do not enable bedpostx_cpu."
            )


def get_configured_dwi_total_readout_time():
    cfg = get_dwi_preprocessing_cfg()
    explicit = cfg.get("total_readout_time")
    if explicit is not None and str(explicit).strip() != "":
        return str(explicit)

    hcp_pipeline = str(cfg.get("hcp_pipeline", "") or "").strip()
    if not hcp_pipeline:
        return None
    if hcp_pipeline not in DWI_READOUT_TIME_PRESETS:
        allowed = ", ".join(sorted(DWI_READOUT_TIME_PRESETS))
        raise ValueError(
            f"Invalid dwi_preprocessing.hcp_pipeline={hcp_pipeline!r}. "
            f"Expected one of: {allowed}."
        )
    return DWI_READOUT_TIME_PRESETS[hcp_pipeline]


def get_dwi_phase_pair():
    cfg = get_dwi_preprocessing_cfg()
    pair = cfg.get("phase_pair", ["AP", "PA"])
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(
            "Invalid dwi_preprocessing.phase_pair. Expected two values, e.g. [AP, PA] or [LR, RL]."
        )
    normalized = tuple(_normalize_dwi_phase(x) for x in pair)
    if normalized not in DWI_VALID_PHASE_PAIRS:
        pretty = [DWI_PHASE_LABELS[x] for x in normalized]
        raise ValueError(
            f"Invalid dwi_preprocessing.phase_pair={pretty!r}. "
            "Expected one reversed pair: [AP, PA], [PA, AP], [LR, RL], or [RL, LR]."
        )
    return normalized


def get_dwi_first_phase():
    return get_dwi_phase_pair()[0]


def get_dwi_reverse_phase():
    return get_dwi_phase_pair()[1]


def get_dwi_phase_label(phase):
    return DWI_PHASE_LABELS[_normalize_dwi_phase(phase)]


def get_dwi_first_phase_label():
    return get_dwi_phase_label(get_dwi_first_phase())


def get_dwi_reverse_phase_label():
    return get_dwi_phase_label(get_dwi_reverse_phase())


def get_dwi_rpe_mode():
    mode = str(get_dwi_preprocessing_cfg().get("rpe_mode", "all")).strip().lower()
    if mode == "pair" or mode == "rpe_pair":
        raise ValueError(
            "dwi_preprocessing.rpe_mode='pair' is not implemented yet. "
            "Use 'all' or 'split', or add a future -se_epi input contract first."
        )
    if mode not in DWI_RPE_OPTIONS:
        raise ValueError(
            f"Invalid dwi_preprocessing.rpe_mode={mode!r}. Expected one of: all, split."
        )
    return mode


def get_dwi_rpe_option():
    return DWI_RPE_OPTIONS[get_dwi_rpe_mode()]


def get_dwi_pe_dir():
    return get_dwi_first_phase_label()


def get_input_layout_mode():
    mode = str(config.get("input_layout", {}).get("mode", "custom")).strip().lower()
    if mode not in {"custom", "bids"}:
        raise ValueError(
            f"Invalid input_layout.mode={mode!r}. Expected one of: custom, bids."
        )
    return mode


def get_output_layout_mode():
    mode = str(config.get("output_layout", {}).get("mode", "custom")).strip().lower()
    if mode not in {"custom", "bids_derivatives", "both"}:
        raise ValueError(
            f"Invalid output_layout.mode={mode!r}. Expected one of: custom, bids_derivatives, both."
        )
    return mode


def output_layout_wants_bids_derivatives():
    return get_output_layout_mode() in {"bids_derivatives", "both"}


def get_input_layout_custom_cfg():
    return config.get("input_layout", {}).get("custom", {})


def get_input_layout_bids_cfg():
    return config.get("input_layout", {}).get("bids", {})


def get_subject_input_file(subject, modality, file_kind):
    """
    Resolve raw input files for AP/PA/LR/RL/T1 in custom or BIDS layout.
    file_kind: nifti | bvec | bval | json
    """
    modality = str(modality).strip().lower()
    file_kind = str(file_kind).strip().lower()
    if modality not in {*DWI_PHASES, "t1"}:
        raise ValueError(
            f"Invalid input modality={modality!r}. Expected one of: ap, pa, lr, rl, t1."
        )
    return resolve_workflow_input_manifest().path(
        str(subject), f"{modality}.{file_kind}"
    )


def get_input_dwi_nifti(wc, phase):
    return get_subject_input_file(wc.subject, phase, "nifti")


def get_input_dwi_bvec(wc, phase):
    return get_subject_input_file(wc.subject, phase, "bvec")


def get_input_dwi_bval(wc, phase):
    return get_subject_input_file(wc.subject, phase, "bval")


def get_input_dwi_json(wc, phase):
    return get_subject_input_file(wc.subject, phase, "json")


def get_input_first_dwi_nifti(wc):
    return get_input_dwi_nifti(wc, get_dwi_first_phase())


def get_input_first_dwi_bvec(wc):
    return get_input_dwi_bvec(wc, get_dwi_first_phase())


def get_input_first_dwi_bval(wc):
    return get_input_dwi_bval(wc, get_dwi_first_phase())


def get_input_reverse_dwi_nifti(wc):
    return get_input_dwi_nifti(wc, get_dwi_reverse_phase())


def get_input_reverse_dwi_bvec(wc):
    return get_input_dwi_bvec(wc, get_dwi_reverse_phase())


def get_input_reverse_dwi_bval(wc):
    return get_input_dwi_bval(wc, get_dwi_reverse_phase())


def get_input_t1_nifti(wc):
    return get_subject_input_file(wc.subject, "t1", "nifti")


def get_bids_derivatives_cfg():
    return config.get("output_layout", {}).get("bids_derivatives", {})


def get_bids_derivatives_name():
    return str(get_bids_derivatives_cfg().get("name", "neurosnake"))


def get_bids_derivatives_desc():
    desc = str(get_bids_derivatives_cfg().get("desc", "")).strip()
    return desc if desc else get_bids_derivatives_name()


def get_bids_derivatives_dataset_name():
    return str(get_bids_derivatives_cfg().get("dataset_name", "NeuroSnake derivatives"))


def get_bids_derivatives_session_label():
    cfg = get_bids_derivatives_cfg()
    session = cfg.get("session", "")
    if str(session).strip():
        return _normalize_session_label(session)
    return _normalize_session_label(get_input_layout_bids_cfg().get("session", ""))


def _to_bids_subject_label(subject):
    return str(subject)


def get_bids_derivatives_root(output_path):
    cfg = get_bids_derivatives_cfg()
    root = str(cfg.get("root", "")).strip()
    if root:
        p = Path(root)
        if p.is_absolute():
            return str(p)
        return str(Path(output_path) / p)
    return str(Path(output_path) / "derivatives" / get_bids_derivatives_name())


def get_bids_derivatives_dataset_description_path(output_path):
    return str(Path(get_bids_derivatives_root(output_path)) / "dataset_description.json")


def get_bids_derivatives_subject_dir(output_path, subject):
    root = Path(get_bids_derivatives_root(output_path))
    sub = _to_bids_subject_label(subject)
    ses = get_bids_derivatives_session_label()
    if ses:
        return str(root / sub / ses)
    return str(root / sub)


def get_bids_derivatives_entity_prefix(subject):
    sub = _to_bids_subject_label(subject)
    ses = get_bids_derivatives_session_label()
    return f"{sub}_{ses}" if ses else sub


def get_bids_derivatives_dwi_nifti_path(output_path, subject):
    base = Path(get_bids_derivatives_subject_dir(output_path, subject))
    prefix = get_bids_derivatives_entity_prefix(subject)
    desc = get_bids_derivatives_desc()
    return str(base / "dwi" / f"{prefix}_desc-{desc}_dwi.nii.gz")


def get_bids_derivatives_dwi_bval_path(output_path, subject):
    base = Path(get_bids_derivatives_subject_dir(output_path, subject))
    prefix = get_bids_derivatives_entity_prefix(subject)
    desc = get_bids_derivatives_desc()
    return str(base / "dwi" / f"{prefix}_desc-{desc}_dwi.bval")


def get_bids_derivatives_dwi_bvec_path(output_path, subject):
    base = Path(get_bids_derivatives_subject_dir(output_path, subject))
    prefix = get_bids_derivatives_entity_prefix(subject)
    desc = get_bids_derivatives_desc()
    return str(base / "dwi" / f"{prefix}_desc-{desc}_dwi.bvec")


def get_bids_derivatives_t1w_path(output_path, subject):
    base = Path(get_bids_derivatives_subject_dir(output_path, subject))
    prefix = get_bids_derivatives_entity_prefix(subject)
    desc = get_bids_derivatives_desc()
    return str(base / "anat" / f"{prefix}_desc-{desc}_T1w.nii.gz")


def get_bids_derivatives_subject_outputs(output_path, subject):
    return [
        get_bids_derivatives_dwi_nifti_path(output_path, subject),
        get_bids_derivatives_dwi_bval_path(output_path, subject),
        get_bids_derivatives_dwi_bvec_path(output_path, subject),
        get_bids_derivatives_t1w_path(output_path, subject),
    ]


def get_all_bids_derivatives_subject_outputs(output_path, subjects):
    outputs = []
    for subject in subjects:
        outputs.extend(get_bids_derivatives_subject_outputs(output_path, subject))
    return outputs


def get_bids_derivatives_t1_source_path_wc(wc):
    prefer_debiased = bool(get_bids_derivatives_cfg().get("prefer_debiased_t1", False))
    if prefer_debiased:
        return "{output_path}/{subject}/masks/T1_debiased.nii.gz".format(
            output_path=wc.output_path,
            subject=wc.subject,
        )
    return "{output_path}/{subject}/masks/T1.nii.gz".format(
        output_path=wc.output_path,
        subject=wc.subject,
    )

def _read_total_readout_time_from_json(path):
    if not path or not os.path.isfile(path):
        return None
    payload = load_config_json(path)
    value = payload.get("TotalReadoutTime", payload.get("Total Readout Time"))
    if value is None or str(value).strip() == "":
        return None
    return str(value)


def get_optional_dwi_json(wc, phase):
    try:
        path = get_subject_input_file(wc.subject, phase, "json")
    except FileNotFoundError:
        return None
    return path if os.path.isfile(path) else None


def get_dwi_readout_time(wc):
    manifest = resolve_workflow_input_manifest().subject(wc.subject)
    resolved = manifest.metadata.get("total_readout_time")
    if resolved is not None and str(resolved).strip():
        return str(resolved)
    first_json = get_optional_dwi_json(wc, get_dwi_first_phase())
    reverse_json = get_optional_dwi_json(wc, get_dwi_reverse_phase())
    fallback = get_configured_dwi_total_readout_time()

    first = _read_total_readout_time_from_json(first_json) or fallback
    reverse = _read_total_readout_time_from_json(reverse_json) or fallback
    if first is None or reverse is None:
        raise FileNotFoundError(
            "Missing DWI TotalReadoutTime for phase pair "
            f"{get_dwi_first_phase_label()}/{get_dwi_reverse_phase_label()}. "
            "Provide AP/PA/LR/RL JSON sidecars or set "
            "dwi_preprocessing.total_readout_time / dwi_preprocessing.hcp_pipeline."
        )
    try:
        equal = abs(float(first) - float(reverse)) < 1e-9
    except (TypeError, ValueError):
        equal = str(first) == str(reverse)
    if not equal:
        first_src = first_json or "config fallback"
        reverse_src = reverse_json or "config fallback"
        raise ValueError(
            "Mismatched TotalReadoutTime for DWI phase pair "
            f"{get_dwi_first_phase_label()}/{get_dwi_reverse_phase_label()}: "
            f"{first_src}={first}, {reverse_src}={reverse}"
        )
    return str(first)

def load_config_json(path):
    with open(path) as f:
        data = json.load(f)
    return data


def get_mask_path(mask_path:str,path:str=None,filename:str=None) -> str:
    """Get the full path to a mask file."""
    if path and not filename:
        return str(Path(mask_path).joinpath(path))
    elif path and filename:
        return str(Path(mask_path).joinpath(path).joinpath(filename))
    else:
        raise ValueError("Either dir_path or path must be provided")


def _resolve_exclusion_mask_dir():
    """Resolve exclusion mask source directory (supports relative or absolute config paths)."""
    mask_dir = Path(config["masks"]["exclusion_mask_dir"]["path"])
    if not mask_dir.is_absolute():
        mask_dir = Path(config["masks"]["path"]) / mask_dir
    return mask_dir


def _resolve_optional_mask_path(path_value):
    """Resolve optional path relative to masks.path when not absolute."""
    if not path_value:
        return None
    p = Path(path_value)
    if not p.is_absolute():
        p = Path(config["masks"]["path"]) / p
    return str(p)


def _flatten_enabled_stages_for_lookup(enabled_stages):
    """
    Flattener for canonical enabled_stages.
    Supports both:
      - flat entries: "target_left_to_DWI_ants"
      - grouped entries: {"target_left_to_DWI": ["ants", "fsl"]}
    """
    flattened = []
    if not isinstance(enabled_stages, (list, tuple, set)):
        return flattened

    for entry in enabled_stages:
        if isinstance(entry, str):
            token = entry.strip()
            if token:
                flattened.append(token)
            continue

        if not isinstance(entry, dict):
            continue

        for base_rule, algorithm_spec in entry.items():
            base = str(base_rule).strip()
            if not base:
                continue

            if isinstance(algorithm_spec, bool):
                if algorithm_spec:
                    flattened.append(base)
                continue

            value = algorithm_spec
            if isinstance(value, dict):
                if "algorithms" in value:
                    value = value["algorithms"]
                elif "backends" in value:
                    value = value["backends"]

            if isinstance(value, str):
                algorithms = [value]
            elif isinstance(value, (list, tuple, set)):
                algorithms = list(value)
            elif isinstance(value, bool):
                algorithms = []
            elif value is None:
                algorithms = []
            else:
                algorithms = []

            if not algorithms:
                flattened.append(base)
            else:
                for alg in algorithms:
                    alg_token = str(alg).strip().lower()
                    if alg_token:
                        flattened.append(f"{base}_{alg_token}")

    return flattened


def get_enabled_stages_flat():
    cached = config.get("_enabled_stages_flat")
    if cached is None:
        cached = _flatten_enabled_stages_for_lookup(config.get("enabled_stages", []))

    flattened = []
    for rule in cached:
        token = str(rule).strip()
        if token:
            flattened.append(token)
    return flattened


def get_midline_exclusion_settings():
    """
    Midline exclusion selector.

    Config:
      midline_exclusion.source: auto | existing | generated | supplied_dwi
      midline_exclusion.generated_with: fsl | mrtrix
      midline_exclusion.name: exclusion mask stem used for registration/merge
      midline_exclusion.path: optional path for existing/supplied modes
      midline_exclusion.include_other_exclusions: include masks from exclusion_mask_dir

    Backward compatibility:
      masks.midline_exclusion_mask.path/name are still honored.
    """
    user_cfg = config.get("midline_exclusion", {})
    legacy_cfg = config.get("masks", {}).get("midline_exclusion_mask", {})
    enabled_stages = set(get_enabled_stages_flat())

    has_gen_fsl = "create_midline_mask_fsl" in enabled_stages
    has_gen_mrtrix = "create_midline_mask_mrtrix" in enabled_stages

    source = str(user_cfg.get("source", "")).strip().lower()
    if not source:
        source = "auto"

    if source == "auto":
        if has_gen_mrtrix or has_gen_fsl:
            source = "generated"
        elif legacy_cfg.get("path"):
            source = "supplied_dwi"
        else:
            source = "existing"

    if source not in {"existing", "generated", "supplied_dwi"}:
        raise ValueError(
            f"Invalid midline_exclusion.source={source!r}. "
            "Expected one of: auto, existing, generated, supplied_dwi."
        )

    generated_with = str(user_cfg.get("generated_with", "")).strip().lower()
    if not generated_with:
        if has_gen_mrtrix:
            generated_with = "mrtrix"
        elif has_gen_fsl:
            generated_with = "fsl"
        else:
            generated_with = "fsl"
    if generated_with not in {"fsl", "mrtrix"}:
        raise ValueError(
            f"Invalid midline_exclusion.generated_with={generated_with!r}. "
            "Expected one of: fsl, mrtrix."
        )

    name = str(user_cfg.get("name", legacy_cfg.get("name", "midline_plane.MNI"))).strip()
    path = _resolve_optional_mask_path(user_cfg.get("path", legacy_cfg.get("path")))
    include_other = bool(user_cfg.get("include_other_exclusions", True))

    return {
        "source": source,
        "generated_with": generated_with,
        "name": name,
        "path": path,
        "include_other_exclusions": include_other,
    }


def get_exclusion_mask_names():
    """
    Return exclusion mask stems that should be transformed to DWI and merged.
    Generated/existing midline can be added in addition to directory masks.
    """
    settings = get_midline_exclusion_settings()
    names = []

    if settings["include_other_exclusions"]:
        mask_dir = _resolve_exclusion_mask_dir()
        if mask_dir.is_dir():
            names.extend(
                [p.name[:-7] for p in mask_dir.glob("*.nii.gz") if p.name.endswith(".nii.gz")]
            )

    if settings["source"] == "generated" and settings["name"]:
        names.append(settings["name"])
    elif settings["source"] == "existing" and settings["name"] and settings["path"]:
        names.append(settings["name"])

    unique = []
    seen = set()
    for name in names:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def get_midline_generated_source_nifti(wc):
    """
    Source MNI-space NIfTI created in-workflow and then transformed to DWI.
    """
    mode = get_midline_exclusion_settings()["generated_with"]
    if mode == "mrtrix":
        return "{output_path}/{subject}/masks/midline_mask_mrtrix.nii.gz".format(
            output_path=wc.output_path,
            subject=wc.subject,
        )
    return "{output_path}/{subject}/masks/midline_mask_fsl.nii.gz".format(
        output_path=wc.output_path,
        subject=wc.subject,
    )


def get_exclusion_source_nifti_for_registration(wc):
    """
    Resolve MNI-space source NIfTI for one exclusion mask registration job.
    """
    settings = get_midline_exclusion_settings()
    if wc.name == settings["name"]:
        if settings["source"] == "generated":
            return get_midline_generated_source_nifti(wc)
        if settings["source"] == "existing" and settings["path"]:
            return settings["path"]

    return get_mask_path(
        config["masks"]["path"],
        path=config["masks"]["exclusion_mask_dir"]["path"],
        filename=wc.name + ".nii.gz",
    )


def find_target_masks(wc):
    if wc.alg == "ants":
        patt = (
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/"
            "{name}_from_mni_in_DWI_ants_thr.nii.gz"
        )
    elif wc.alg == "fsl":
        patt = (
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/"
            "{name}_from_mni_in_DWI_fsl_thr.nii.gz"
        )
    elif wc.alg == "fs":
        patt = (
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/"
            "{name}_from_mni_in_DWI_fs_thr.nii.gz"
        )
    else:
        raise ValueError(f"Unknown alg: {wc.alg}")

    mask_dir = Path(config["masks"]["path"]) / Path(
        config["masks"][wc.hemisphere]["target_mask_dir"][wc.compartment]["path"]
    )
    names = [x.split(".nii.gz")[0] for x in os.listdir(mask_dir) if x.endswith(".nii.gz")]

    return expand(
        patt,
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        compartment=wc.compartment,
        name=names,
    )


def find_exclusion_masks(wc, alg_override=None):
    alg = alg_override or getattr(wc, "alg", "fsl")

    names = get_exclusion_mask_names()

    if not names:
        return []  # merge rule handles empty case (creates zero mask)

    if alg == "fsl":
        patt = "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fsl_thr.nii.gz"
    elif alg == "fs":
        patt = "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fs_thr.nii.gz"
    else:
        patt = "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_in_DWI_{alg}_thr.nii.gz"

    return expand(
        patt,
        output_path=wc.output_path,
        subject=wc.subject,
        name=names,
        alg=alg,
    )


def get_composite_target_masks(wildcards):
    """Return composite target mask paths produced by create_composite_targets."""
    # Single composite mask produced by create_composite_targets
    return expand(
        "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{hemisphere}_{compartment}_{alg}_composite_target.nii.gz",
        output_path=wildcards.output_path,
        subject=wildcards.subject,
        hemisphere=wildcards.hemisphere,
        compartment=wildcards.compartment,
        alg=wildcards.alg,
    )


def get_configured_compartments():
    """Return compartment list in canonical config order."""
    compartments = config.get("pipeline_settings", {}).get("compartments", [])
    if not compartments:
        raise ValueError("No compartments configured in pipeline_settings.compartments")
    return list(compartments)


WTA_VALID_ENGINES = {"fsl", "mrtrix"}
MRTRIX_TRAVERSAL_KEY = "mrtrix_traversal"
WTA_VALID_MASK_ALGS = {"ants", "fsl", "fs"}
WTA_VALID_TARGET_TYPES = {"single", "composite"}
WTA_VALID_MODES = {"competitive", "independent"}

WTA_TARGET_TYPE_ALIASES = {
    "single": "single",
    "st": "single",
    "composite": "composite",
    "ct": "composite",
}


def _normalize_token_list(raw_value, *, context, allowed=None, aliases=None):
    if isinstance(raw_value, str):
        values = [raw_value]
    elif isinstance(raw_value, (list, tuple, set)):
        values = list(raw_value)
    else:
        raise ValueError(
            f"{context} must be a string or list (got {type(raw_value).__name__})."
        )

    normalized = []
    for item in values:
        token = str(item).strip().lower()
        if not token:
            continue
        if aliases:
            token = aliases.get(token, token)
        if allowed and token not in allowed:
            raise ValueError(
                f"Invalid value {item!r} in {context}. Allowed values: {sorted(allowed)}"
            )
        normalized.append(token)

    dedup = []
    seen = set()
    for token in normalized:
        if token in seen:
            continue
        seen.add(token)
        dedup.append(token)
    return dedup


def has_wta_tractography_config():
    return config.get("WTA_tractography") is not None


# Module-level caches for traversal parse-time state. They stay out of ``config``,
# which is dumped and snapshotted elsewhere.
_TRAVERSAL_CACHE = {}


def _traversal_checkout_state():
    """Return the source state of the tree running this workflow, read once."""
    if "checkout" not in _TRAVERSAL_CACHE:
        _TRAVERSAL_CACHE["checkout"] = project_source(
            Path(workflow.basedir).resolve().parent
        )
    return _TRAVERSAL_CACHE["checkout"]


def get_mrtrix_traversal_settings():
    """Return the validated ``WTA_tractography.mrtrix_traversal`` block, or None.

    None means no traversal jobs: the block is absent or ``enabled: false``.
    An enabled block is checked against the checkout here, at DAG build, so a
    run that would fail its provenance check never reaches a PBS job.
    """
    if "settings" in _TRAVERSAL_CACHE:
        return _TRAVERSAL_CACHE["settings"]

    raw_cfg = config.get("WTA_tractography")
    block = raw_cfg.get(MRTRIX_TRAVERSAL_KEY) if isinstance(raw_cfg, dict) else None
    settings = None
    if block is not None:
        if "engines" not in raw_cfg:
            raise ValueError(
                "WTA_tractography.mrtrix_traversal must sit beside "
                "WTA_tractography.engines; the flat WTA_tractography layout cannot carry it"
            )
        parsed = MrtrixTraversal.model_validate(block)
        if parsed.enabled:
            problem = checkout_policy_error(_traversal_checkout_state())
            if problem is not None:
                raise TraversalRouteError(f"WTA_tractography.mrtrix_traversal: {problem}")
            settings = parsed.model_dump()
    _TRAVERSAL_CACHE["settings"] = settings
    return settings


def mrtrix_traversal_enabled():
    return get_mrtrix_traversal_settings() is not None


def get_mrtrix_traversal_mask_algs():
    settings = get_mrtrix_traversal_settings()
    return list(settings["mask_algs"]) if settings else []


def get_mrtrix_traversal_python():
    """Interpreter for the traversal scripts: configured, else this Snakemake's."""
    settings = get_mrtrix_traversal_settings()
    return (settings or {}).get("python") or sys.executable


def get_repository_head_commit():
    """Return the checkout HEAD that traversal provenance must match, or "" without git."""
    return _traversal_checkout_state()["commit"]


def get_traversal_target_masks(output_path, subject, hemisphere, alg):
    """Return ``{compartment: DWI-space target mask}`` for one cell.

    The paths come from the FSL route's own helper, so ants/fsl/fs naming is
    identical. Each compartment must map to exactly one mask, because the
    compartment name is the dynamic target ID.
    """
    cell = SimpleNamespace(output_path=output_path, subject=subject, hemisphere=hemisphere, alg=alg)
    masks = {}
    for compartment in get_configured_compartments():
        paths = get_single_target_masks_for_compartment(cell, compartment)
        if len(paths) != 1:
            raise ValueError(
                f"traversal needs exactly one target mask per compartment, but "
                f"{compartment!r} has {len(paths)} for {hemisphere}: the compartment "
                "name is the traversal target ID"
            )
        masks[compartment] = paths[0]
    return masks


def get_traversal_runtime():
    """Container runtime for the traversal cell and post-analysis (default singularity)."""
    return config.get("singularity", {}).get("runtime", "singularity")


def get_fod_mrtrix_ss_gmwmi_input(wildcards):
    """Keep the ``gmwmSeed`` ordering input whenever an MRtrix ACT engine needs it.

    ``fod_mrtrix_ss`` never reads this input in its shell. It only orders the FOD
    after the 5TT/ACT chain. Dropping it is safe only when no MRtrix engine is
    configured, so that the traversal selector alone does not pull in 5TT.
    """
    mrtrix_engine = any(spec["engine"] == "mrtrix" for spec in get_wta_tractography_specs())
    if mrtrix_traversal_enabled() and not mrtrix_engine:
        return []
    return f"{wildcards.output_path}/{wildcards.subject}/fod/gmwmSeed.mif"


def get_connectivity_weighting():
    """Return the explicit public weighting mode, or None for legacy configs."""
    return normalize_connectivity_weighting(config.get("connectivity_weighting"))


def get_mode_suffix_from_mode(mode, weighting=None):
    return build_weighted_mode_suffix(mode, weighting)


def _resolve_mode_from_suffix(mode_suffix, default_mode=None):
    return parse_mode_suffix(mode_suffix, default_mode=default_mode)[0]


def get_connectivity_weighting_for_wildcards(wc):
    """Resolve and cross-check weighting carried by config and artifact path."""
    configured = get_connectivity_weighting()
    suffix = str(getattr(wc, "mode_suffix", "") or "").strip().lower()
    suffix_weighting = parse_mode_suffix(suffix)[1] if suffix else None
    if suffix_weighting is None:
        if configured is not None and has_wta_tractography_config() and not suffix:
            raise ValueError(
                "An explicit connectivity_weighting requires every WTA artifact "
                "to carry a weighting-bearing mode_suffix; none was provided."
            )
        if configured is not None and suffix:
            raise ValueError(
                "An explicit connectivity_weighting requires a weighting-bearing "
                f"mode_suffix, got {suffix!r}."
            )
        return configured
    if configured is None:
        raise ValueError(
            f"Artifact suffix {suffix!r} declares weighting={suffix_weighting!r}, "
            "but connectivity_weighting is absent from the config."
        )
    if configured != suffix_weighting:
        raise ValueError(
            "Connectivity-weighting identity mismatch: config declares "
            f"{configured!r}, path declares {suffix_weighting!r}."
        )
    return configured


def get_probtrackx_weighting_for_wildcards(wc):
    """Return explicit weighting, preserving --pd for unversioned legacy paths."""
    return get_connectivity_weighting_for_wildcards(wc) or "path_length"


def get_probtrackx_weighting_flag(wc):
    return probtrackx_path_distribution_flag(
        get_probtrackx_weighting_for_wildcards(wc)
    )


def get_probtrackx_compute():
    """Return the configured ProbtrackX backend, defaulting to portable CPU."""
    value = str(config.get("probtrackx_compute", "cpu")).strip().lower()
    if value not in {"gpu", "cpu"}:
        raise ValueError(
            f"probtrackx_compute must be 'gpu' or 'cpu', got {value!r}."
        )
    return value


def get_probtrackx_executable():
    """Return the probtrackx binary matching the configured backend."""
    if get_probtrackx_compute() == "cpu":
        return normalize_probtrackx_executable(PROBTRACKX_CPU_EXECUTABLE)
    return normalize_probtrackx_executable(PROBTRACKX_GPU_EXECUTABLE)


def get_probtrackx_resource_key():
    """Select the resource block for the configured probtrackx backend.

    The key is deliberately not the executable name: `resources.yaml` already
    ships a `probtrackx2_cpu` block, and CPU tracking needs its own wall time.
    """
    return (
        "probtrackx2_cpu"
        if get_probtrackx_compute() == "cpu"
        else "probtrackx2_gpu"
    )


def get_probtrackx_resource(resource_type, default_value=None):
    """Read one probtrackx resource under the configured backend's key."""
    profile = "gpu" if get_probtrackx_compute() == "gpu" else "default"
    return get_resource(
        get_probtrackx_resource_key(), resource_type, profile, default_value
    )


def get_probtrackx_gpu_slots():
    """Reserve a GPU slot only when probtrackx actually runs on the GPU."""
    return 1 if get_probtrackx_compute() == "gpu" else 0


def get_bedpostx_stage_name():
    """Resolve which BedpostX stage feeds tractography and reverse tracking.

    BedpostX backend selection stays where it already lives — `enabled_stages`
    — so there is one source of truth. Enabling both stages is ambiguous for
    every downstream consumer and is rejected rather than silently resolved.
    """
    enabled = set(get_enabled_stages_flat())
    cpu_enabled = "bedpostx_cpu" in enabled
    gpu_enabled = "bedpostx_gpu" in enabled
    if cpu_enabled and gpu_enabled:
        raise ValueError(
            "enabled_stages selects both bedpostx_cpu and bedpostx_gpu; "
            "downstream FSL tractography cannot resolve which model to use. "
            "Enable exactly one."
        )
    if reuse_hcp_bedpostx():
        return "bedpostx_gpu"
    return "bedpostx_gpu" if gpu_enabled else "bedpostx_cpu"


def get_bedpostx_folder(wc):
    """Return the subject BedpostX directory for the selected backend."""
    return os.path.join(
        str(wc.output_path), str(wc.subject), get_bedpostx_stage_name()
    )


def get_connectivity_raw_unit_for_wildcards(engine, wc):
    weighting = get_connectivity_weighting_for_wildcards(wc)
    engine_token = str(engine).strip().lower()
    if weighting is not None:
        return raw_unit_id(engine_token, weighting)
    if engine_token == "fsl":
        return raw_unit_id("fsl", "path_length")
    if engine_token == "mrtrix":
        return "sift2_weighted_endpoint_density"
    raise ValueError(f"Unsupported connectivity engine: {engine!r}")


def get_manifest_weighting_for_wildcards(engine, wc):
    weighting = get_connectivity_weighting_for_wildcards(wc)
    if weighting is not None:
        return weighting
    return "path_length" if str(engine).lower() == "fsl" else "legacy_sift2"


def get_target_parcellation_weighting_for_wildcards(engine, wc):
    """Return only explicit weighting; an empty value selects legacy v2 output."""
    del engine
    return get_connectivity_weighting_for_wildcards(wc) or ""


def get_target_parcellation_raw_unit_for_wildcards(engine, wc):
    """Preserve historical v2 raw-unit identities when weighting is omitted."""
    weighting = get_connectivity_weighting_for_wildcards(wc)
    engine_token = str(engine).strip().lower()
    if weighting is not None:
        return raw_unit_id(engine_token, weighting)
    if engine_token == "fsl":
        return "probtrackx_samples"
    if engine_token == "mrtrix":
        return (
            "mrtrix_first_union_hits_per_seed_attempt"
            if mrtrix_native_target_stop_enabled()
            else "sift2_weighted_endpoint_density"
        )
    raise ValueError(f"Unsupported connectivity engine: {engine!r}")


def validate_connectivity_weighting_contract(specs=None):
    """Fail closed when an explicit cross-engine weighting cannot be produced."""
    weighting = get_connectivity_weighting()
    if weighting is None:
        if mrtrix_native_target_stop_enabled() and has_wta_tractography_config():
            active_specs = (
                get_wta_tractography_specs() if specs is None else list(specs)
            )
            if any(spec["engine"] == "mrtrix" for spec in active_specs):
                raise ValueError(
                    "New p3_native_union_stop WTA execution requires explicit "
                    "connectivity_weighting and its weighted artifact namespace."
                )
        return
    if not has_wta_tractography_config():
        raise ValueError(
            "Explicit connectivity_weighting requires WTA_tractography; legacy "
            "tractography stages keep their historical unweighted output identity."
        )
    active_specs = get_wta_tractography_specs() if specs is None else list(specs)
    if not active_specs:
        raise ValueError(
            "Explicit connectivity_weighting requires at least one enabled "
            "WTA_tractography route."
        )
    parcellation_cfg = get_connectivity_parcellation_cfg()
    assignment_cfg = parcellation_cfg.get("assignment", {}) or {}
    validate_weighted_minimum_total_connectivity(
        weighting,
        assignment_cfg.get("minimum_total_connectivity", 0),
        field="connectivity_parcellation.assignment.minimum_total_connectivity",
    )
    mrtrix_specs = [spec for spec in active_specs if spec["engine"] == "mrtrix"]
    if not mrtrix_specs:
        return
    if not mrtrix_native_target_stop_enabled():
        raise ValueError(
            "Explicit connectivity_weighting with an MRtrix WTA route requires "
            f"tckgen.profile: {MRTRIX_NATIVE_TARGET_STOP_PROFILE}; SIFT2 endpoint "
            "density is not a unit or path-length P3 channel."
        )
    unsupported = [
        (spec["target_type"], spec["mode"])
        for spec in mrtrix_specs
        if spec["mode"] != "competitive"
    ]
    if unsupported:
        raise ValueError(
            "The P3 connectivity-weighting contract currently supports MRtrix "
            f"competitive mode only; unsupported specs={unsupported}."
        )
    validate_mrtrix_native_target_stop_config()


def get_wta_tractography_specs():
    """
    Parse WTA_tractography into normalized cross-product specs.

    Returns list of dictionaries with keys:
      engine, mask_alg, target_type, tr_type, mode, mode_suffix
    """
    cache_key = "_wta_tractography_specs"
    if cache_key in config:
        return config[cache_key]

    raw_cfg = config.get("WTA_tractography")
    if raw_cfg is None:
        config[cache_key] = []
        return []

    if not isinstance(raw_cfg, dict):
        raise ValueError(
            f"WTA_tractography must be a mapping, got {type(raw_cfg).__name__}."
        )

    engines_cfg = raw_cfg.get("engines", raw_cfg)
    if not isinstance(engines_cfg, dict):
        raise ValueError(
            "WTA_tractography.engines must be a mapping keyed by engine name."
        )

    weighting = get_connectivity_weighting()
    specs = []
    for engine_key, engine_raw in engines_cfg.items():
        engine = str(engine_key).strip().lower()
        if engine not in WTA_VALID_ENGINES:
            raise ValueError(
                f"Invalid WTA engine {engine_key!r}. Allowed engines: {sorted(WTA_VALID_ENGINES)}."
            )

        if isinstance(engine_raw, bool):
            enabled = bool(engine_raw)
            engine_cfg = {}
        elif isinstance(engine_raw, dict):
            enabled = bool(engine_raw.get("enabled", True))
            engine_cfg = engine_raw
        else:
            raise ValueError(
                f"WTA_tractography.engines.{engine} must be a mapping (or bool), "
                f"got {type(engine_raw).__name__}."
            )

        if not enabled:
            continue

        if "mask_algs" not in engine_cfg:
            raise ValueError(f"WTA_tractography.engines.{engine}.mask_algs is required.")
        if "target_types" not in engine_cfg:
            raise ValueError(f"WTA_tractography.engines.{engine}.target_types is required.")

        mask_algs = _normalize_token_list(
            engine_cfg.get("mask_algs"),
            context=f"WTA_tractography.engines.{engine}.mask_algs",
            allowed=WTA_VALID_MASK_ALGS,
        )
        target_types = _normalize_token_list(
            engine_cfg.get("target_types"),
            context=f"WTA_tractography.engines.{engine}.target_types",
            allowed=WTA_VALID_TARGET_TYPES,
            aliases=WTA_TARGET_TYPE_ALIASES,
        )

        default_mode = (
            get_probtrackx_fsl_mode()
            if engine == "fsl"
            else get_mrtrix_tractography_mode()
        )
        modes_raw = engine_cfg.get("modes", [default_mode])
        modes = _normalize_token_list(
            modes_raw,
            context=f"WTA_tractography.engines.{engine}.modes",
            allowed=WTA_VALID_MODES,
        )

        for alg in mask_algs:
            for target_type in target_types:
                tr_type = "st" if target_type == "single" else "ct"
                for mode in modes:
                    specs.append(
                        {
                            "engine": engine,
                            "mask_alg": alg,
                            "target_type": target_type,
                            "tr_type": tr_type,
                            "mode": mode,
                            "mode_suffix": get_mode_suffix_from_mode(
                                mode, weighting
                            ),
                            "connectivity_weighting": weighting,
                        }
                    )

    unique = []
    seen = set()
    for spec in specs:
        key = (
            spec["engine"],
            spec["mask_alg"],
            spec["target_type"],
            spec["mode"],
            spec["connectivity_weighting"],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(spec)

    config[cache_key] = unique
    return unique


def get_probtrackx_mode_for_wildcards(wc):
    return _resolve_mode_from_suffix(
        getattr(wc, "mode_suffix", ""),
        default_mode=get_probtrackx_fsl_mode(),
    )


def get_mrtrix_mode_for_wildcards(wc):
    return _resolve_mode_from_suffix(
        getattr(wc, "mode_suffix", ""),
        default_mode=get_mrtrix_tractography_mode(),
    )


def get_mode_suffix_for_wildcards(wc):
    suffix = str(getattr(wc, "mode_suffix", "") or "").strip().lower()
    if not suffix:
        return ""
    token, weighting = parse_mode_suffix(suffix)
    configured = get_connectivity_weighting_for_wildcards(wc)
    if weighting != configured:
        raise ValueError(
            f"Mode suffix weighting {weighting!r} differs from configured "
            f"weighting {configured!r}."
        )
    return get_mode_suffix_from_mode(token, weighting)


def get_probtrackx_fsl_mode():
    """Execution mode for FSL probtrackx: competitive or independent."""
    mode = str(config.get("probtrackx_fsl", {}).get("mode", "competitive")).strip().lower()
    if mode not in {"competitive", "independent"}:
        raise ValueError(
            f"Invalid probtrackx_fsl.mode={mode!r}. Expected 'competitive' or 'independent'."
        )
    return mode


def get_probtrackx_fsl_mask_alg():
    """
    Select which registered mask family FSL probtrackx should use.
    Supported values: ants | fsl | fs
    """
    alg = str(config.get("probtrackx_fsl", {}).get("mask_alg", "ants")).strip().lower()
    if alg not in {"ants", "fsl", "fs"}:
        raise ValueError(
            f"Invalid probtrackx_fsl.mask_alg={alg!r}. Expected 'ants', 'fsl', or 'fs'."
        )
    return alg


def get_mask_registration_fs_settings():
    """
    FS (SynthMorph/FreeSurfer) mask-registration settings.
    """
    cfg = config.get("mask_registration_fs", {})

    model = str(cfg.get("model", "affine")).strip().lower()
    if model not in {"rigid", "affine", "deform", "joint"}:
        raise ValueError(
            f"Invalid mask_registration_fs.model={model!r}. "
            "Expected rigid, affine, deform, or joint."
        )

    backend = str(cfg.get("t1_to_dwi_backend", "fsl")).strip().lower()
    if backend not in {"fs", "fsl", "ants"}:
        raise ValueError(
            f"Invalid mask_registration_fs.t1_to_dwi_backend={backend!r}. "
            "Expected fs, fsl, or ants."
        )

    fs_mode = str(cfg.get("t1_to_dwi_fs_mode", "rigid")).strip().lower()
    if fs_mode not in {"rigid", "affine"}:
        raise ValueError(
            f"Invalid mask_registration_fs.t1_to_dwi_fs_mode={fs_mode!r}. "
            "Expected rigid or affine."
        )

    return {
        "model": model,
        "t1_to_dwi_backend": backend,
        "t1_to_dwi_fs_mode": fs_mode,
    }


def get_mask_registration_fs_model():
    return get_mask_registration_fs_settings()["model"]


def get_mask_registration_fs_t1_to_dwi_backend():
    return get_mask_registration_fs_settings()["t1_to_dwi_backend"]


def get_mask_registration_fs_t1_to_dwi_fs_mode():
    return get_mask_registration_fs_settings()["t1_to_dwi_fs_mode"]


def get_probtrackx_wta_min_ratio():
    """Minimum ratio threshold for WTA assignment."""
    post_cfg = config.get("probtrackx_fsl", {}).get("post", {})
    value = float(post_cfg.get("wta_min_ratio", 0.05))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("probtrackx_fsl.post.wta_min_ratio must be within [0, 1].")
    return value


def get_probtrackx_wta_eq_tolerance():
    """Absolute tolerance for winner comparison against max raw map."""
    post_cfg = config.get("probtrackx_fsl", {}).get("post", {})
    value = float(post_cfg.get("wta_eq_tolerance", 1e-12))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("probtrackx_fsl.post.wta_eq_tolerance must be finite and > 0.")
    return value


def get_probtrackx_single_map_max_fraction():
    """Single-map fallback threshold fraction (keeps legacy key compatibility)."""
    post_cfg = config.get("probtrackx_fsl", {}).get("post", {})
    if "single_map_max_fraction" in post_cfg:
        return float(post_cfg.get("single_map_max_fraction"))
    legacy = config.get("probtrackx_post", {})
    return float(legacy.get("single_map_max_fraction", 0.05))


def get_probtrackx_run_dir(wc, tr_type, compartment=None):
    """Resolve mode-aware probtrackx run directory for ct/st."""
    mode = get_probtrackx_mode_for_wildcards(wc)
    mode_suffix = get_mode_suffix_for_wildcards(wc)
    if mode == "competitive":
        return "{output_path}/{subject}/fsl_tract/tractography_{tr_type}_{hemisphere}_{alg}{mode_suffix}".format(
            output_path=wc.output_path,
            subject=wc.subject,
            tr_type=tr_type,
            hemisphere=wc.hemisphere,
            alg=wc.alg,
            mode_suffix=mode_suffix,
        )

    comp = compartment if compartment is not None else getattr(wc, "compartment", None)
    if not comp:
        raise ValueError("Compartment is required for independent probtrackx mode.")
    return "{output_path}/{subject}/fsl_tract/tractography_{tr_type}_{hemisphere}_{compartment}_{alg}{mode_suffix}".format(
        output_path=wc.output_path,
        subject=wc.subject,
        tr_type=tr_type,
        hemisphere=wc.hemisphere,
        compartment=comp,
        alg=wc.alg,
        mode_suffix=mode_suffix,
    )


def get_probtrackx_output_seeds_file(wc, tr_type):
    """Resolve mode-aware output_seeds.txt path for ct/st."""
    return os.path.join(get_probtrackx_run_dir(wc, tr_type), "output_seeds.txt")


def get_probtrackx_output_seeds_file_ct(wc):
    return get_probtrackx_output_seeds_file(wc, "ct")


def get_probtrackx_output_seeds_file_st(wc):
    return get_probtrackx_output_seeds_file(wc, "st")


def get_probtrackx_results_dir(wc, tr_type):
    mode_suffix = get_mode_suffix_for_wildcards(wc)
    return "{output_path}/{subject}/fsl_tract/tractography_{tr_type}_{hemisphere}_{alg}{mode_suffix}_results".format(
        output_path=wc.output_path,
        subject=wc.subject,
        tr_type=tr_type,
        hemisphere=wc.hemisphere,
        alg=wc.alg,
        mode_suffix=mode_suffix,
    )


def get_ct_target_file_independent(wc):
    return "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_composite_target.txt".format(
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        compartment=wc.compartment,
        alg=wc.alg,
    )


def get_ct_target_file_competitive(wc):
    return "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_ct_competitive_targets.txt".format(
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        alg=wc.alg,
    )


def get_st_target_file_independent(wc):
    return "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_targets.txt".format(
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        compartment=wc.compartment,
        alg=wc.alg,
    )


def get_st_target_file_competitive(wc):
    return "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_st_competitive_targets.txt".format(
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        alg=wc.alg,
    )


def get_st_competitive_target_map_file(wc):
    return "{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_st_competitive_target_map.tsv".format(
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        alg=wc.alg,
    )


def get_st_target_map_input_for_mode(wc):
    if get_probtrackx_mode_for_wildcards(wc) == "competitive":
        return get_st_competitive_target_map_file(wc)
    return []


def get_target_mask_names_for_compartment(hemisphere, compartment):
    """Discover target mask stems from configured source directory for one compartment."""
    mask_dir = Path(config["masks"]["path"]) / Path(
        config["masks"][hemisphere]["target_mask_dir"][compartment]["path"]
    )
    return sorted([x.split(".nii.gz")[0] for x in os.listdir(mask_dir) if x.endswith(".nii.gz")])


def get_single_target_masks_for_compartment(wc, compartment):
    """Return transformed per-target masks for one hemisphere/compartment/alg."""
    if wc.alg == "ants":
        patt = (
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/"
            "{name}_from_mni_in_DWI_ants_thr.nii.gz"
        )
    elif wc.alg == "fsl":
        patt = (
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/"
            "{name}_from_mni_in_DWI_fsl_thr.nii.gz"
        )
    elif wc.alg == "fs":
        patt = (
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/"
            "{name}_from_mni_in_DWI_fs_thr.nii.gz"
        )
    else:
        raise ValueError(f"Unknown alg: {wc.alg}")

    names = get_target_mask_names_for_compartment(wc.hemisphere, compartment)
    return expand(
        patt,
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        compartment=compartment,
        name=names,
    )


def get_all_single_targets_with_compartment(wc):
    """Return ordered (compartment, mask_path) pairs for competitive ST target lists."""
    rows = []
    for comp in get_configured_compartments():
        for mask_path in get_single_target_masks_for_compartment(wc, comp):
            rows.append((comp, mask_path))
    return rows


def get_all_single_target_masks_competitive(wc):
    return [path for _, path in get_all_single_targets_with_compartment(wc)]


def get_connectivity_parcellation_cfg():
    return config.get("connectivity_parcellation", {}) or {}


def connectivity_target_parcellation_enabled():
    cfg = get_connectivity_parcellation_cfg()
    return bool(cfg.get("enabled", False)) and str(cfg.get("level", "target")).lower() == "target"


def _target_comparison_id(hemisphere, compartment, source_target_id):
    """Return a stable comparison ID without replacing directory discovery."""
    discovery = get_connectivity_parcellation_cfg().get("target_discovery", {}) or {}
    aliases = discovery.get("aliases", {}) or {}
    hemi_aliases = aliases.get(hemisphere, {}) if isinstance(aliases.get(hemisphere), dict) else {}
    explicit = hemi_aliases.get(source_target_id, aliases.get(source_target_id))
    if explicit:
        return str(explicit)

    mode = str(discovery.get("hemisphere_suffix", "auto")).strip().lower()
    if mode != "auto":
        return source_target_id

    suffix = "_L" if hemisphere == "left" else "_R"
    opposite_suffix = "_R" if hemisphere == "left" else "_L"
    if not source_target_id.endswith(suffix):
        return source_target_id

    candidate = source_target_id[:-2]
    opposite = "right" if hemisphere == "left" else "left"
    opposite_names = get_target_mask_names_for_compartment(opposite, compartment)
    expected_opposite = candidate + opposite_suffix
    if expected_opposite not in opposite_names:
        return source_target_id

    current_names = get_target_mask_names_for_compartment(hemisphere, compartment)
    current_matches = [name for name in current_names if name[:-2] == candidate and name.endswith(suffix)]
    opposite_matches = [
        name for name in opposite_names
        if name[:-2] == candidate and name.endswith(opposite_suffix)
    ]
    return candidate if len(current_matches) == len(opposite_matches) == 1 else source_target_id


def get_target_parcellation_rows(wc):
    """Discover target metadata from mask directories in deterministic order."""
    rows = []
    comparison_ids = set()
    for compartment in get_configured_compartments():
        mask_dir = Path(config["masks"][wc.hemisphere]["target_mask_dir"][compartment]["path"])
        for source_id in get_target_mask_names_for_compartment(wc.hemisphere, compartment):
            comparison_id = _target_comparison_id(wc.hemisphere, compartment, source_id)
            if comparison_id in comparison_ids:
                raise ValueError(
                    f"Duplicate comparison_target_id={comparison_id!r} after target-name "
                    "normalisation. Add connectivity_parcellation.target_discovery.aliases."
                )
            comparison_ids.add(comparison_id)
            rows.append({
                "compartment": compartment,
                "source_target_id": source_id,
                "comparison_target_id": comparison_id,
                "source_mask_path": str(Path(config["masks"]["path"]) / mask_dir / f"{source_id}.nii.gz"),
            })

    if len(rows) < 2:
        raise ValueError(
            f"Target-level parcellation requires at least two discovered masks for {wc.hemisphere}."
        )
    return rows


def get_mrtrix_target_nifti_paths(wc):
    shared = get_mrtrix_competitive_shared_dir(wc, "st")
    return [
        f"{shared}/target_nifti/{row['compartment']}/{row['source_target_id']}.nii.gz"
        for row in get_target_parcellation_rows(wc)
    ]


def get_thalamic_nuclei_reference_cfg():
    return config.get("thalamic_nuclei_reference", {}) or {}


def thalamic_nuclei_reference_enabled():
    return bool(get_thalamic_nuclei_reference_cfg().get("enabled", False))


def get_thalamic_nuclei_reconstruction_cfg():
    return get_thalamic_nuclei_reference_cfg().get("reconstruction", {}) or {}


def get_thalamic_nuclei_reconstruction_mode():
    return str(get_thalamic_nuclei_reconstruction_cfg().get("mode", "run")).strip().lower()


def get_existing_freesurfer_subject_dir(wc):
    reconstruction = get_thalamic_nuclei_reconstruction_cfg()
    root = Path(str(reconstruction.get("subjects_dir", "")).strip())
    if not root.is_absolute():
        root = Path(config["input_path"]) / root
    template = str(reconstruction.get("subject_template", "{subject}"))
    subject_name = template.format(subject=wc.subject)
    return root / subject_name


def get_existing_freesurfer_input(wc, relative_path):
    if get_thalamic_nuclei_reconstruction_mode() != "existing":
        return []
    return str(get_existing_freesurfer_subject_dir(wc) / relative_path)


def get_freesurfer_recon_t1_input(wc):
    if get_thalamic_nuclei_reconstruction_mode() != "run":
        return []
    return f"{wc.output_path}/{wc.subject}/masks/T1.nii.gz"


def validate_thalamic_nuclei_reference_cfg():
    if not thalamic_nuclei_reference_enabled():
        return
    cfg = get_thalamic_nuclei_reference_cfg()
    implementation = str(cfg.get("implementation", "freesurfer_t1")).strip().lower()
    if implementation != "freesurfer_t1":
        raise ValueError(
            "thalamic_nuclei_reference.implementation must be 'freesurfer_t1'."
        )
    mode = get_thalamic_nuclei_reconstruction_mode()
    if mode not in {"run", "existing"}:
        raise ValueError(
            "thalamic_nuclei_reference.reconstruction.mode must be 'run' or 'existing'."
        )
    if mode == "existing" and not str(
        get_thalamic_nuclei_reconstruction_cfg().get("subjects_dir", "")
    ).strip():
        raise ValueError(
            "Existing FreeSurfer mode requires "
            "thalamic_nuclei_reference.reconstruction.subjects_dir."
        )
    atlas_version = str(cfg.get("atlas_version", "v13")).strip().lower()
    if atlas_version != "v13":
        raise ValueError(
            "The pinned FreeSurfer 8.1 container emits thalamic atlas v13; "
            "set thalamic_nuclei_reference.atlas_version: v13."
        )
    if bool(cfg.get("use_as_seed", False)):
        raise ValueError(
            "thalamic_nuclei_reference.use_as_seed is not implemented in the "
            "independent-reference stage. Keep it false to avoid circular validation."
        )
    if not config.get("singularity", {}).get("freesurfer"):
        raise ValueError(
            "thalamic_nuclei_reference requires singularity.freesurfer."
        )


def get_thalamic_convergence_cfg():
    return config.get("thalamic_convergence", {}) or {}


def thalamic_convergence_enabled():
    return bool(get_thalamic_convergence_cfg().get("enabled", False))


def get_thalamic_convergence_mapping_file():
    value = str(
        get_thalamic_convergence_cfg().get(
            "mapping_file",
            "workflow/analyzes/configs/mappings/"
            "freesurfer_nuclei_to_connectivity_groups.yaml",
        )
    ).strip()
    return value


def get_thalamic_convergence_engines():
    return [
        str(item).strip().lower()
        for item in get_thalamic_convergence_cfg().get("engines", ["fsl", "mrtrix"])
    ]


def get_thalamic_convergence_backends():
    return [
        str(item).strip().lower()
        for item in get_thalamic_convergence_cfg().get(
            "registration_backends", ["ants", "fsl", "fs"]
        )
    ]


def validate_thalamic_convergence_cfg():
    if not thalamic_convergence_enabled():
        return
    if not thalamic_nuclei_reference_enabled():
        raise ValueError(
            "thalamic_convergence requires thalamic_nuclei_reference.enabled: true."
        )
    if not connectivity_target_parcellation_enabled():
        raise ValueError(
            "thalamic_convergence requires connectivity_parcellation.enabled: true."
        )
    engines = get_thalamic_convergence_engines()
    backends = get_thalamic_convergence_backends()
    invalid_engines = sorted(set(engines).difference({"fsl", "mrtrix"}))
    invalid_backends = sorted(set(backends).difference({"ants", "fsl", "fs"}))
    if not engines or invalid_engines:
        raise ValueError(
            f"thalamic_convergence.engines must use fsl/mrtrix: {invalid_engines}"
        )
    if not backends or invalid_backends:
        raise ValueError(
            "thalamic_convergence.registration_backends must use ants/fsl/fs: "
            f"{invalid_backends}"
        )
    if str(get_thalamic_convergence_cfg().get("mode", "competitive")).lower() != "competitive":
        raise ValueError("Thalamic convergence currently requires mode: competitive.")
    if int(get_thalamic_convergence_cfg().get("minimum_nucleus_voxels", 10)) < 1:
        raise ValueError("thalamic_convergence.minimum_nucleus_voxels must be positive.")
    mapping_file = Path(get_thalamic_convergence_mapping_file())
    if not mapping_file.is_file():
        raise ValueError(f"Thalamic convergence mapping file not found: {mapping_file}")


def get_all_composite_target_masks_for_hemisphere(wc):
    """Return all per-compartment composite masks for one hemisphere/alg."""
    return [
        "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{hemisphere}_{compartment}_{alg}_composite_target.nii.gz".format(
            output_path=wc.output_path,
            subject=wc.subject,
            hemisphere=wc.hemisphere,
            compartment=comp,
            alg=wc.alg,
        )
        for comp in get_configured_compartments()
    ]


def get_all_compartment_seed_files_for_type(wildcards, tr_type):
    """Return per-compartment output_seeds.txt paths for ct/st tractography."""
    mode = get_probtrackx_mode_for_wildcards(wildcards)
    if mode == "competitive":
        seed_file = get_probtrackx_output_seeds_file(wildcards, tr_type)
        return [seed_file for _ in get_configured_compartments()]
    return [
        os.path.join(
            get_probtrackx_run_dir(wildcards, tr_type, compartment=comp),
            "output_seeds.txt",
        )
        for comp in get_configured_compartments()
    ]


def get_compartment_raw_path(wildcards, tr_type, compartment):
    """Path to per-compartment raw probtrackx score map."""
    return os.path.join(
        get_probtrackx_results_dir(wildcards, tr_type),
        "{hemisphere}_{compartment}_raw.nii.gz".format(
            hemisphere=wildcards.hemisphere,
            compartment=compartment,
        ),
    )


def get_compartment_ratio_path(wildcards, tr_type, compartment):
    """Path to per-compartment normalised ratio map."""
    return os.path.join(
        get_probtrackx_results_dir(wildcards, tr_type),
        "{hemisphere}_{compartment}_ratio.nii.gz".format(
            hemisphere=wildcards.hemisphere,
            compartment=compartment,
        ),
    )


def get_compartment_voxel_path(wildcards, tr_type, compartment):
    """Path to thresholded voxel map for one compartment."""
    return os.path.join(
        get_probtrackx_results_dir(wildcards, tr_type),
        "{hemisphere}_{compartment}_voxels.nii.gz".format(
            hemisphere=wildcards.hemisphere,
            compartment=compartment,
        ),
    )


def get_all_compartment_voxel_outputs_for_type(wildcards, tr_type):
    """Return thresholded voxel outputs for all configured compartments."""
    return [
        get_compartment_voxel_path(wildcards, tr_type, comp)
        for comp in get_configured_compartments()
    ]


def get_all_compartment_raw_outputs_for_type(wildcards, tr_type):
    """Return raw score outputs for all configured compartments."""
    return [
        get_compartment_raw_path(wildcards, tr_type, comp)
        for comp in get_configured_compartments()
    ]


def get_all_compartment_raw_outputs_ct(wildcards):
    return get_all_compartment_raw_outputs_for_type(wildcards, "ct")


def get_all_compartment_raw_outputs_st(wildcards):
    return get_all_compartment_raw_outputs_for_type(wildcards, "st")


def get_all_compartment_voxel_outputs_ct(wildcards):
    return get_all_compartment_voxel_outputs_for_type(wildcards, "ct")


def get_indexed_compartment_voxel_map(wildcards, tr_type):
    """Path to indexed compartment map (1..N by config order)."""
    return os.path.join(
        get_probtrackx_results_dir(wildcards, tr_type),
        "{hemisphere}_compartments_indexed_voxels.nii.gz".format(
            hemisphere=wildcards.hemisphere,
        ),
    )


def get_compartment_manifest_path(wildcards, tr_type):
    """Path to manifest mapping compartment names to output files."""
    return os.path.join(
        get_probtrackx_results_dir(wildcards, tr_type),
        "compartment_voxels_manifest.tsv",
    )


# MRtrix composite-target tractography helpers (prob_t_fsl_ct.smk in mrtrix/)

def get_mrtrix_tractography_mode():
    """Execution mode for MRtrix tractography: competitive or independent."""
    mode = str(config.get("mrtrix_tractography", {}).get("mode", "competitive")).strip().lower()
    if mode not in {"competitive", "independent"}:
        raise ValueError(
            f"Invalid mrtrix_tractography.mode={mode!r}. Expected 'competitive' or 'independent'."
        )
    return mode


def get_mrtrix_wta_min_ratio():
    value = float(config.get("mrtrix_tractography", {}).get("wta_min_ratio", 0.05))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("mrtrix_tractography.wta_min_ratio must be within [0, 1].")
    return value


def get_mrtrix_wta_eq_tolerance():
    """Absolute raw-density tolerance for an MRtrix WTA tie."""
    value = float(config.get("mrtrix_tractography", {}).get("wta_eq_tolerance", 1e-12))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("mrtrix_tractography.wta_eq_tolerance must be finite and > 0.")
    return value


MRTRIX_NATIVE_TARGET_STOP_PROFILE = "p3_native_union_stop"
MRTRIX_NATIVE_TARGET_STOP_TARGET_IDS = (
    "motor",
    "occipital",
    "parietal",
    "prefrontal",
    "premotor",
    "somatosensory",
    "temporal",
)


def get_mrtrix_tckgen_profile():
    """Resolve the MRtrix tracking mechanics profile."""
    profile = str(
        config.get("tckgen", {}).get("profile", "legacy_act")
    ).strip().lower()
    if profile not in {"legacy_act", MRTRIX_NATIVE_TARGET_STOP_PROFILE}:
        raise ValueError(
            "tckgen.profile must be 'legacy_act' or "
            f"'{MRTRIX_NATIVE_TARGET_STOP_PROFILE}', got {profile!r}."
        )
    return profile


def mrtrix_native_target_stop_enabled():
    return get_mrtrix_tckgen_profile() == MRTRIX_NATIVE_TARGET_STOP_PROFILE


def validate_mrtrix_native_target_stop_config():
    """Fail closed if the thalamus P3 mechanics drift from validation."""
    if not mrtrix_native_target_stop_enabled():
        return
    tckgen = config.get("tckgen", {}) or {}
    expected = {
        "algorithm": "iFOD2",
        "spv": 5000,
        "threads": 18,
        "step": 0.5,
        "angle": 45,
        "minlength": 10,
        "maxlength": 200,
        "cutoff": 0.05,
    }
    deviations = {
        key: {"observed": tckgen.get(key), "expected": value}
        for key, value in expected.items()
        if tckgen.get(key) != value
    }
    for override_key in ("spv_single_target", "spv_composite"):
        if override_key in tckgen and tckgen.get(override_key) != expected["spv"]:
            deviations[override_key] = {
                "observed": tckgen.get(override_key),
                "expected": expected["spv"],
            }
    if deviations:
        raise ValueError(
            "The p3_native_union_stop profile differs from the validated "
            f"contract: {deviations}"
        )


def _mrtrix_native_target_stop_id(row):
    target_id = str(row["comparison_target_id"])
    if target_id.startswith("mask_"):
        target_id = target_id[len("mask_"):]
    return target_id


def get_mrtrix_native_target_stop_rows(wc, tr_type="st"):
    """Return validated single targets or ordered composite compartments."""
    validate_mrtrix_native_target_stop_config()
    if tr_type == "st":
        rows = get_target_parcellation_rows(wc)
        observed = tuple(_mrtrix_native_target_stop_id(row) for row in rows)
        if observed != MRTRIX_NATIVE_TARGET_STOP_TARGET_IDS:
            raise ValueError(
                "p3_native_union_stop single-target mode requires the frozen "
                f"target order {MRTRIX_NATIVE_TARGET_STOP_TARGET_IDS}, got "
                f"{observed}."
            )
        return rows
    if tr_type == "ct":
        compartments = get_configured_compartments()
        if len(compartments) < 1:
            raise ValueError(
                "P3 composite connectivity requires at least one configured "
                "compartments."
            )
        return [
            {
                "compartment": compartment,
                "source_target_id": compartment,
                "comparison_target_id": compartment,
                "source_mask_path": (
                    f"{wc.output_path}/{wc.subject}/masks_dwi/"
                    f"target_{wc.hemisphere}/{wc.hemisphere}_{compartment}_"
                    f"{wc.alg}_composite_target.nii.gz"
                ),
            }
            for compartment in compartments
        ]
    raise ValueError(f"Unsupported P3 target type: {tr_type!r}")


def get_mrtrix_native_target_stop_niftis(wc, tr_type="st"):
    rows = get_mrtrix_native_target_stop_rows(wc, tr_type)
    if tr_type == "ct":
        return [row["source_mask_path"] for row in rows]
    return [
        (
            "{output_path}/{subject}/masks_dwi/target_{hemisphere}/"
            "{compartment}/{source_target_id}_from_mni_in_DWI_{alg}_thr.nii.gz"
        ).format(
            output_path=wc.output_path,
            subject=wc.subject,
            hemisphere=wc.hemisphere,
            compartment=row["compartment"],
            source_target_id=row["source_target_id"],
            alg=wc.alg,
        )
        for row in rows
    ]


def get_mrtrix_native_target_stop_niftis_ct(wc):
    return get_mrtrix_native_target_stop_niftis(wc, "ct")


def get_mrtrix_native_target_stop_cli_targets(wc, tr_type="st"):
    rows = get_mrtrix_native_target_stop_rows(wc, tr_type)
    paths = get_mrtrix_native_target_stop_niftis(wc, tr_type)
    return " ".join(
        f"--target {shlex.quote(target_id + '=' + path)}"
        for target_id, path in zip(
            (_mrtrix_native_target_stop_id(row) for row in rows),
            paths,
        )
    )


def get_mrtrix_native_target_stop_cli_targets_ct(wc):
    return get_mrtrix_native_target_stop_cli_targets(wc, "ct")


def get_mrtrix_native_target_stop_postanalysis_dir(wc, tr_type="st"):
    return os.path.join(
        get_mrtrix_competitive_shared_dir(wc, tr_type),
        "p3_postanalysis",
    )


def require_mrtrix_native_target_stop_profile():
    """Require, rather than conditionally validate, the current P3 profile."""
    if not mrtrix_native_target_stop_enabled():
        raise ValueError(
            "Current P3 bundle provenance requires "
            f"tckgen.profile: {MRTRIX_NATIVE_TARGET_STOP_PROFILE}."
        )
    validate_mrtrix_native_target_stop_config()


def get_mrtrix_p3_implementation_root():
    return str(Path(workflow.basedir).resolve() / "lib")


def get_mrtrix_p3_bundle_seal_path(wc, tr_type="st"):
    return os.path.join(
        get_mrtrix_competitive_shared_dir(wc, tr_type),
        "p3_bundle_seal.json",
    )


def get_mrtrix_p3_tckgen_attestation_path(wc, tr_type="st"):
    return os.path.join(
        get_mrtrix_competitive_shared_dir(wc, tr_type),
        "p3_tckgen_attestation.json",
    )


def get_mrtrix_p3_postanalysis_attestation_paths(wc, tr_type="st"):
    shared_dir = get_mrtrix_competitive_shared_dir(wc, tr_type)
    return {
        "pre": os.path.join(shared_dir, "p3_postanalysis_pre_attestation.json"),
        "final": os.path.join(shared_dir, "p3_postanalysis_attestation.json"),
    }


def get_mrtrix_p3_stochastic_record(wc, tr_type="st"):
    stage = (
        "tckgen_single_target_mrtrix_st_competitive_weighted"
        if tr_type == "st"
        else "tckgen_composite_mrtrix_ct_competitive_weighted"
    )
    return mrtrix_rng_record(
        config,
        stage,
        _mrtrix_stochastic_context(wc),
        threads=P3_TCKGEN_PARAMETERS["threads"],
    )


def get_mrtrix_p3_audit_paths(wc, tr_type="st"):
    shared_dir = get_mrtrix_competitive_shared_dir(wc, tr_type)
    return {
        "union_violations": os.path.join(
            shared_dir, "native-union-violations.tck"
        ),
        "midline_violations": os.path.join(
            shared_dir, "native-midline-violations.tck"
        ),
        "union_info": os.path.join(
            shared_dir, "native-union-violations.tckinfo.txt"
        ),
        "midline_info": os.path.join(
            shared_dir, "native-midline-violations.tckinfo.txt"
        ),
    }


def get_mrtrix_p3_target_ids(wc, tr_type="st"):
    return [
        _mrtrix_native_target_stop_id(row)
        for row in get_mrtrix_native_target_stop_rows(wc, tr_type)
    ]


def get_mrtrix_p3_source_role_path_pairs(wc, tr_type="st"):
    require_mrtrix_native_target_stop_profile()
    if get_mrtrix_mode_for_wildcards(wc) != "competitive":
        raise ValueError("Current P3 provenance requires competitive MRtrix mode.")
    shared_dir = get_mrtrix_competitive_shared_dir(wc, tr_type)
    union_target = (
        get_mrtrix_competitive_st_target_union(wc)
        if tr_type == "st"
        else get_mrtrix_competitive_ct_target_union(wc)
    )
    target_ids = get_mrtrix_p3_target_ids(wc, tr_type)
    target_paths = get_mrtrix_native_target_stop_niftis(wc, tr_type)
    pairs = [
        ("fod", f"{wc.output_path}/{wc.subject}/fod/wm_fod_norm.mif"),
        (
            "seed_mif",
            f"{wc.output_path}/{wc.subject}/masks_dwi/seed_masks/"
            f"seed_{wc.hemisphere}_from_mni_in_DWI_{wc.alg}_corrected.mif",
        ),
        (
            "seed_mask_nifti",
            f"{wc.output_path}/{wc.subject}/masks_dwi/seed_masks/"
            f"seed_{wc.hemisphere}_from_mni_in_DWI_{wc.alg}_corrected.nii.gz",
        ),
        ("union_target_mif", union_target),
        (
            "midline_mif",
            f"{wc.output_path}/{wc.subject}/masks_dwi/exclusion_masks/"
            f"midline_exclude_{wc.alg}.mif",
        ),
        ("midline_nifti", get_midline_exclusion_source_nifti(wc)),
        ("tck", os.path.join(shared_dir, f"{wc.hemisphere}_all.tck")),
        (
            "tck_stats",
            os.path.join(shared_dir, f"{wc.hemisphere}_all_stats.txt"),
        ),
        (
            "output_seeds",
            os.path.join(shared_dir, f"{wc.hemisphere}_all_seeds.csv"),
        ),
        (
            "producer_attestation",
            get_mrtrix_p3_tckgen_attestation_path(wc, tr_type),
        ),
        (
            "postanalysis_attestation",
            get_mrtrix_p3_postanalysis_attestation_paths(wc, tr_type)["final"],
        ),
    ]
    pairs.extend(
        (f"target:{target_id}", target_path)
        for target_id, target_path in zip(target_ids, target_paths)
    )
    return pairs


def get_mrtrix_p3_source_roles(wc, tr_type="st"):
    return [role for role, _ in get_mrtrix_p3_source_role_path_pairs(wc, tr_type)]


def get_mrtrix_p3_source_paths(wc, tr_type="st"):
    return [path for _, path in get_mrtrix_p3_source_role_path_pairs(wc, tr_type)]


def get_mrtrix_p3_postanalysis_attestation_command(wc, tr_type, phase):
    pairs = dict(get_mrtrix_p3_source_role_path_pairs(wc, tr_type))
    target_ids = get_mrtrix_p3_target_ids(wc, tr_type)
    selected_roles = [
        "tck",
        "output_seeds",
        "seed_mask_nifti",
        "midline_nifti",
        "union_target_mif",
        "midline_mif",
        "producer_attestation",
        *(f"target:{target_id}" for target_id in target_ids),
    ]
    receipt_paths = get_mrtrix_p3_postanalysis_attestation_paths(wc, tr_type)
    command = [
        "/opt/fsl/bin/fslpython",
        str(PROJECT_ROOT / "workflow/scripts/record_p3_postanalysis_attestation.py"),
        "--phase",
        phase,
        "--output",
        receipt_paths[phase],
        "--implementation-root",
        get_mrtrix_p3_implementation_root(),
    ]
    for role in selected_roles:
        command.extend(("--selected-input", f"{role}={pairs[role]}"))
    if phase == "final":
        audits = get_mrtrix_p3_audit_paths(wc, tr_type)
        command.extend(
            (
                "--pre-attestation",
                receipt_paths["pre"],
                "--bundle",
                get_mrtrix_native_target_stop_postanalysis_dir(wc, tr_type),
            )
        )
        for name, path in (
            ("union_violations_tck", audits["union_violations"]),
            ("union_info", audits["union_info"]),
            ("midline_violations_tck", audits["midline_violations"]),
            ("midline_info", audits["midline_info"]),
        ):
            command.extend(("--audit-file", f"{name}={path}"))
    elif phase != "pre":
        raise ValueError(f"Unsupported P3 postanalysis attestation phase: {phase}")
    return " ".join(shlex.quote(str(token)) for token in command)


def get_mrtrix_p3_producer_contract(wc, tr_type="st"):
    pairs = get_mrtrix_p3_source_role_path_pairs(wc, tr_type)
    paths = dict(pairs)
    weighting = get_connectivity_weighting_for_wildcards(wc)
    if weighting not in {"unit", "path_length"}:
        raise ValueError(
            "Current P3 provenance requires explicit unit or path_length weighting."
        )
    mode_suffix = get_mode_suffix_for_wildcards(wc)
    audit_threads = get_resource(
        f"postanalysis_native_target_stop_mrtrix_{tr_type}_competitive",
        "threads",
        "default",
        4,
    )
    tckgen_argv = [
        "tckgen",
        paths["fod"],
        paths["tck"],
        "-algorithm",
        str(P3_TCKGEN_PARAMETERS["algorithm"]),
        "-seed_random_per_voxel",
        paths["seed_mif"],
        str(P3_TCKGEN_PARAMETERS["spv"]),
        "-output_seeds",
        paths["output_seeds"],
        "-step",
        str(P3_TCKGEN_PARAMETERS["step"]),
        "-angle",
        str(P3_TCKGEN_PARAMETERS["angle"]),
        "-minlength",
        str(P3_TCKGEN_PARAMETERS["minlength"]),
        "-maxlength",
        str(P3_TCKGEN_PARAMETERS["maxlength"]),
        "-cutoff",
        str(P3_TCKGEN_PARAMETERS["cutoff"]),
        "-nthreads",
        str(P3_TCKGEN_PARAMETERS["threads"]),
        "-config",
        "TckgenEarlyExit",
        "0",
        "-seed_unidirectional",
        "-include",
        paths["union_target_mif"],
        "-stop",
        "-exclude",
        paths["midline_mif"],
        "-force",
    ]
    audits = get_mrtrix_p3_audit_paths(wc, tr_type)
    audit_argv = {
        "union_traversal": [
            "tckedit",
            paths["tck"],
            audits["union_violations"],
            "-exclude",
            paths["union_target_mif"],
            "-nthreads",
            str(audit_threads),
            "-force",
        ],
        "midline_avoidance": [
            "tckedit",
            paths["tck"],
            audits["midline_violations"],
            "-include",
            paths["midline_mif"],
            "-nthreads",
            str(audit_threads),
            "-force",
        ],
    }
    return {
        "profile": "p3_native_union_stop",
        "policy": "P3-native-union-stop-unidirectional",
        "mode": "competitive",
        "mode_suffix": mode_suffix,
        "command_cwd": str(Path.cwd().resolve()),
        "artifact_identity": {
            "subject": str(wc.subject),
            "hemisphere": str(wc.hemisphere),
            "registration_backend": str(wc.alg),
        },
        "tractography_type": tr_type,
        "target_contract": "frozen-thalamus" if tr_type == "st" else "dynamic",
        "target_ids": get_mrtrix_p3_target_ids(wc, tr_type),
        "connectivity_weighting": weighting,
        "tckgen_parameters": dict(P3_TCKGEN_PARAMETERS),
        "tckgen_mechanics": dict(P3_TCKGEN_MECHANICS),
        "stochastic_control": get_mrtrix_p3_stochastic_record(wc, tr_type),
        "native_audit_threads": audit_threads,
        "expected_tckgen_argv": tckgen_argv,
        "expected_native_audit_argv": audit_argv,
    }


def get_mrtrix_tckgen_policy_flags(wc, tr_type):
    """Build the mutually exclusive legacy or native target-stop flags."""
    if tr_type == "st":
        union = (
            get_mrtrix_competitive_st_target_union(wc)
            if get_mrtrix_mode_for_wildcards(wc) == "competitive"
            else None
        )
    elif tr_type == "ct":
        union = (
            get_mrtrix_competitive_ct_target_union(wc)
            if get_mrtrix_mode_for_wildcards(wc) == "competitive"
            else None
        )
    else:
        raise ValueError(f"Unsupported MRtrix tractography type: {tr_type!r}")
    if union is None:
        raise ValueError(
            "Native target-stop policy flags currently require competitive mode."
        )
    midline = (
        f"{wc.output_path}/{wc.subject}/masks_dwi/exclusion_masks/"
        f"midline_exclude_{wc.alg}.mif"
    )
    if mrtrix_native_target_stop_enabled():
        if get_connectivity_weighting_for_wildcards(wc) not in {
            "unit",
            "path_length",
        }:
            raise ValueError(
                "p3_native_union_stop execution requires an explicit weighted "
                "artifact namespace; unweighted v1/v2 bundles are read-only."
            )
        validate_mrtrix_native_target_stop_config()
        flags = [
            "-config",
            "TckgenEarlyExit",
            "0",
            "-seed_unidirectional",
            "-include",
            union,
            "-stop",
            "-exclude",
            midline,
        ]
    else:
        act = f"{wc.output_path}/{wc.subject}/fod/5TT_dwi.mif"
        flags = [
            "-include",
            union,
            "-exclude",
            midline,
            "-act",
            act,
            "-backtrack",
        ]
    return " ".join(shlex.quote(str(token)) for token in flags)


def get_mrtrix_nifti_export():
    """Optional: also emit .nii.gz copies of the MRtrix competitive .mif maps
    (so they can be viewed in standard NIfTI viewers, not only mrview).
    Top-level config flag `mrtrix_nifti_export`, default off."""
    return bool(config.get("mrtrix_nifti_export", False))


def get_mrtrix_competitive_shared_dir(wc, tr_type):
    mode_suffix = get_mode_suffix_for_wildcards(wc)
    return "{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{alg}{mode_suffix}".format(
        output_path=wc.output_path,
        subject=wc.subject,
        tr_type=tr_type,
        hemisphere=wc.hemisphere,
        alg=wc.alg,
        mode_suffix=mode_suffix,
    )


def get_mrtrix_competitive_results_dir(wc, tr_type):
    mode_suffix = get_mode_suffix_for_wildcards(wc)
    return "{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{alg}{mode_suffix}_results".format(
        output_path=wc.output_path,
        subject=wc.subject,
        tr_type=tr_type,
        hemisphere=wc.hemisphere,
        alg=wc.alg,
        mode_suffix=mode_suffix,
    )


def get_mrtrix_independent_dir(wc, tr_type, compartment=None):
    comp = compartment if compartment is not None else getattr(wc, "compartment", None)
    if not comp:
        raise ValueError("Compartment is required for independent MRtrix mode.")
    mode_suffix = get_mode_suffix_for_wildcards(wc)
    return "{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{compartment}_{alg}{mode_suffix}".format(
        output_path=wc.output_path,
        subject=wc.subject,
        tr_type=tr_type,
        hemisphere=wc.hemisphere,
        compartment=comp,
        alg=wc.alg,
        mode_suffix=mode_suffix,
    )


def get_mrtrix_competitive_compartment_raw_path(wc, tr_type, compartment):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        f"{wc.hemisphere}_{compartment}_raw.mif",
    )


def get_mrtrix_competitive_compartment_ratio_path(wc, tr_type, compartment):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        f"{wc.hemisphere}_{compartment}_ratio.mif",
    )


def get_mrtrix_competitive_compartment_voxels_path(wc, tr_type, compartment):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        f"{wc.hemisphere}_{compartment}_voxels.mif",
    )


def get_mrtrix_competitive_compartment_raw_paths_for_type(wc, tr_type):
    return [
        get_mrtrix_competitive_compartment_raw_path(wc, tr_type, comp)
        for comp in get_configured_compartments()
    ]


def get_mrtrix_competitive_compartment_raw_paths_ct(wc):
    return get_mrtrix_competitive_compartment_raw_paths_for_type(wc, "ct")


def get_mrtrix_competitive_manifest_path(wc, tr_type):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        "compartment_voxels_manifest.tsv",
    )


def get_mrtrix_competitive_indexed_voxels_path(wc, tr_type):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        f"{wc.hemisphere}_compartments_indexed_voxels.mif",
    )


def get_mrtrix_competitive_dominant_ratio_path(wc, tr_type):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        "dominant_ratio.mif",
    )


def get_mrtrix_competitive_density_total_path(wc, tr_type):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        "density_total.mif",
    )


def get_mrtrix_competitive_wta_max_path(wc, tr_type):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, tr_type),
        "wta_max_final.mif",
    )


def get_mrtrix_target_names_for_compartment(hemisphere, compartment):
    mask_dir = Path(config["masks"]["path"]) / Path(
        config["masks"][hemisphere]["target_mask_dir"][compartment]["path"]
    )
    return sorted([x.split(".nii.gz")[0] for x in os.listdir(str(mask_dir)) if x.endswith(".nii.gz")])


def get_mrtrix_target_mifs_for_compartment(wc, compartment):
    names = get_mrtrix_target_names_for_compartment(wc.hemisphere, compartment)
    return expand(
        "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_{alg}_thr.mif",
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        compartment=compartment,
        alg=wc.alg,
        name=names,
    )


def get_all_mrtrix_target_pairs(wc):
    rows = []
    for comp in get_configured_compartments():
        for target_path in get_mrtrix_target_mifs_for_compartment(wc, comp):
            name = Path(target_path).name.replace(f"_from_mni_in_DWI_{wc.alg}_thr.mif", "")
            rows.append((comp, name, target_path))
    return rows


def get_all_mrtrix_target_mifs(wc):
    return [path for _, _, path in get_all_mrtrix_target_pairs(wc)]


def get_all_mrtrix_composite_target_mifs(wc):
    return [
        "{output_path}/{subject}/masks_dwi/target_{hemisphere}/{hemisphere}_{compartment}_{alg}_composite_target.mif".format(
            output_path=wc.output_path,
            subject=wc.subject,
            hemisphere=wc.hemisphere,
            compartment=comp,
            alg=wc.alg,
        )
        for comp in get_configured_compartments()
    ]


def get_mrtrix_competitive_ct_target_union(wc):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, "ct"),
        f"{wc.hemisphere}_ct_competitive_union_target.mif",
    )


def get_mrtrix_competitive_st_target_union(wc):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, "st"),
        f"{wc.hemisphere}_st_competitive_union_target.mif",
    )


def get_mrtrix_competitive_ct_target_map(wc):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, "ct"),
        "ct_target_compartment_map.tsv",
    )


def get_mrtrix_competitive_st_target_map(wc):
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, "st"),
        "st_target_compartment_map.tsv",
    )

def get_target_names_for_mrtrix(wc):
    """Return sorted list of cortical target name stems from the source mask directory."""
    mask_dir = (
        Path(config["masks"]["path"])
        / Path(config["masks"][wc.hemisphere]["target_mask_dir"][wc.compartment]["path"])
    )
    return sorted([x.split(".nii.gz")[0] for x in os.listdir(str(mask_dir)) if x.endswith(".nii.gz")])


def get_target_names_for_mrtrix_for_type(wc, tr_type):
    """Return sorted target names for ct/st MRtrix pipelines."""
    # Unused: accepted so ct and st call sites share one signature.
    _ = tr_type
    return get_target_names_for_mrtrix(wc)


def get_mrtrix_density_compartment_mifs_for_type(wc, tr_type):
    """Return per-target compartment-masked density .mif outputs for ct/st pipelines."""
    names = get_target_names_for_mrtrix_for_type(wc, tr_type)
    out_dir = get_mrtrix_independent_dir(wc, tr_type)
    return expand(
        "{out_dir}/density_{name}_{compartment}.mif",
        out_dir=out_dir,
        name=names,
        compartment=wc.compartment,
    )


def get_mrtrix_density_compartment_mifs_ct(wc):
    return get_mrtrix_density_compartment_mifs_for_type(wc, "ct")


def get_mrtrix_density_compartment_mifs_st(wc):
    return get_mrtrix_density_compartment_mifs_for_type(wc, "st")


def get_midline_exclusion_source_nifti(wc):
    """
    Resolve source NIfTI for midline exclusion.
    Modes:
      - supplied_dwi: use provided DWI-space mask directly
      - existing/generated: use transformed DWI-space exclusion by configured name
    """
    settings = get_midline_exclusion_settings()
    if settings["source"] == "supplied_dwi":
        if not settings["path"]:
            raise ValueError(
                "midline_exclusion.source='supplied_dwi' requires midline_exclusion.path "
                "(absolute or relative to masks.path)."
            )
        return settings["path"]

    name = settings["name"]
    if settings["source"] == "existing" and not settings["path"]:
        available = get_exclusion_mask_names()
        if name not in available:
            raise ValueError(
                f"midline_exclusion.source='existing' expects an existing exclusion mask named "
                f"{name!r}. It was not found in masks.exclusion_mask_dir.path. "
                "Set midline_exclusion.source='generated' or provide midline_exclusion.path."
            )

    if getattr(wc, "alg", "") == "fsl":
        return "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fsl_thr.nii.gz".format(
            output_path=wc.output_path,
            subject=wc.subject,
            name=name,
        )
    if getattr(wc, "alg", "") == "fs":
        return "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fs_thr.nii.gz".format(
            output_path=wc.output_path,
            subject=wc.subject,
            name=name,
        )

    return "{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_in_DWI_{alg}_thr.nii.gz".format(
        output_path=wc.output_path,
        subject=wc.subject,
        name=name,
        alg=wc.alg,
    )


# compartment_quant: Waugh-inspired quantitative stage (PMID 34800665); not a claim
# of anatomical or protocol equivalence.
# An absent or empty compartment_quant block adds no targets.
# Compartment index convention: 1=striosome, 2=matrix (order of pipeline_settings.compartments).

_CQ_FEATURES = (
    "classification",
    "equal_volume_masks",
    "ratio_qc",
    "microstructure",
    "reverse_tract",
)
_CQ_DEFAULT_ON = {"ratio_qc"}
_CQ_RESOLVED_CACHE_KEY = "_compartment_quant_resolved"


def get_compartment_quant_cfg():
    cfg = config.get("compartment_quant")
    return cfg if isinstance(cfg, dict) else {}


def cq_feature_enabled(feature):
    resolved = config.get(_CQ_RESOLVED_CACHE_KEY)
    if isinstance(resolved, dict):
        return feature in resolved.get("resolved_features", [])
    block = get_compartment_quant_cfg().get(feature)
    if not isinstance(block, dict):
        return feature in _CQ_DEFAULT_ON and bool(get_compartment_quant_cfg())
    return bool(block.get("enabled", feature in _CQ_DEFAULT_ON))


def cq_feature_engines(feature):
    resolved = config.get(_CQ_RESOLVED_CACHE_KEY)
    if isinstance(resolved, dict):
        return list(resolved.get("feature_engines", {}).get(feature, []))
    block = get_compartment_quant_cfg().get(feature, {})
    engines = block.get("engines", ["fsl", "mrtrix"]) if isinstance(block, dict) else []
    out = []
    for e in engines:
        token = str(e).strip().lower()
        if token in {"fsl", "mrtrix"} and token not in out:
            out.append(token)
    return out


def get_cq_classification_params():
    b = get_compartment_quant_cfg().get("classification", {})
    b = b if isinstance(b, dict) else {}
    return {
        "threshold_mode": str(b.get("threshold_mode", "absolute")).strip().lower(),
        "absolute_threshold": float(b.get("absolute_threshold", 0.87)),
        "sd_above_mean": float(b.get("sd_above_mean", 1.5)),
        "min_probability_floor": float(b.get("min_probability_floor", 0.55)),
    }


def get_cq_equalvol_params():
    b = get_compartment_quant_cfg().get("equal_volume_masks", {})
    b = b if isinstance(b, dict) else {}
    vol = b.get("volume", {}) if isinstance(b.get("volume"), dict) else {}
    return {
        "min_probability_floor": float(b.get("min_probability_floor", 0.55)),
        "mode": str(vol.get("mode", "fixed")).strip().lower(),
        "target_voxels": int(vol.get("target_voxels", 76)),
        "tie_tolerance": int(vol.get("tie_tolerance", 2)),
    }


def get_cq_ratio_qc_params():
    b = get_compartment_quant_cfg().get("ratio_qc", {})
    b = b if isinstance(b, dict) else {}
    return {
        "source": str(b.get("source", "wta")).strip().lower(),
        "matrix_fraction": float(b.get("matrix_fraction", 0.85)),
        "striosome_fraction": float(b.get("striosome_fraction", 0.15)),
        "tolerance": float(b.get("tolerance", 0.10)),
    }


def get_tensor_fit_cfg():
    cfg = config.get("tensor_fit", {})
    return cfg if isinstance(cfg, dict) else {}


def get_tensor_fit_max_bval():
    """Ceiling (as a shell-ready string) on the b-values a tensor fit may use.

    The tensor model assumes mono-exponential decay and only holds at low b, so
    the default excludes high-b shells. `null` reproduces the legacy all-shell
    fit and is a research/back-compat override, not a recommended setting.
    Returned as a string because it is passed straight to the selection script.
    """
    cfg = get_tensor_fit_cfg()
    if "max_bval" not in cfg:
        return "1000"
    value = cfg["max_bval"]
    if value is None:
        return "null"
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"tensor_fit.max_bval must be a number or null; got {value!r}."
        )
    if parsed <= 0:
        raise ValueError(
            f"tensor_fit.max_bval must be positive; got {value!r}. "
            "Use null for the legacy all-shell fit."
        )
    return f"{parsed:g}"


def get_cq_microstructure_params():
    b = get_compartment_quant_cfg().get("microstructure", {})
    b = b if isinstance(b, dict) else {}
    return {"tensor_backend": str(b.get("tensor_backend", "mrtrix")).strip().lower()}


def cq_tensor_map(w, name):
    """Path of one tensor map from the backend microstructure is configured to read.

    `tensor_backend` selects which tensor_fit rule's output is consumed; it does
    not configure the fit itself. Requesting it pulls that backend's tensor_fit
    rule into the DAG, so the standalone `tensor_fit` stage need not be enabled.
    """
    backend = get_cq_microstructure_params()["tensor_backend"]
    return f"{w.output_path}/{w.subject}/dti/{backend}/{name}.nii.gz"


def get_cq_reverse_params():
    b = get_compartment_quant_cfg().get("reverse_tract", {})
    b = b if isinstance(b, dict) else {}
    return {"bait_subtract": bool(b.get("bait_subtract", True))}


def validate_compartment_quant_cfg():
    resolved = validate_and_resolve_compartment_quant(
        config.get("compartment_quant"),
        compartments=get_configured_compartments(),
        wta_specs=get_wta_tractography_specs(),
        connectivity_weighting=get_connectivity_weighting(),
    )
    config[_CQ_RESOLVED_CACHE_KEY] = resolved


def _cq_competitive_ct_specs():
    """WTA specs limited to the competitive composite-target path we support."""
    return [
        spec
        for spec in _iter_wta_specs(tr_type="ct")
        if spec["mode"] == "competitive"
    ]


def _cq_ct_results_dir(engine, w):
    if engine == "fsl":
        return (f"{w.output_path}/{w.subject}/fsl_tract/"
                f"tractography_ct_{w.hemisphere}_{w.alg}{w.mode_suffix}_results")
    return (f"{w.output_path}/{w.subject}/mrtrix_tract_ct/"
            f"{w.hemisphere}_{w.alg}{w.mode_suffix}_results")


def _cq_indexed_ext(engine):
    """Engine-native indexed-map extension (FSL writes NIfTI, MRtrix writes MIF)."""
    return "nii.gz" if engine == "fsl" else "mif"


def get_cq_indexed_map(engine, w, variant):
    """Path to a compartment indexed-voxels map. variant: 'wta' | 'tail'."""
    suffix = "" if variant == "wta" else "_tail"
    return (f"{_cq_ct_results_dir(engine, w)}/"
            f"{w.hemisphere}_compartments_indexed_voxels{suffix}.{_cq_indexed_ext(engine)}")


def get_cq_ratio_qc_source_map(engine, w):
    return get_cq_indexed_map(engine, w, get_cq_ratio_qc_params()["source"])


def _cq_fsl_has_explicit_weighting(w):
    return get_connectivity_weighting_for_wildcards(w) in {
        "unit",
        "path_length",
    }


def _cq_fsl_weighted_ratio_inputs(w):
    if not _cq_fsl_has_explicit_weighting(w):
        return []
    return [
        get_compartment_ratio_path(w, "ct", compartment)
        for compartment in get_configured_compartments()
    ]


def _cq_fsl_weighted_voxel_inputs(w):
    if not _cq_fsl_has_explicit_weighting(w):
        return []
    return get_all_compartment_voxel_outputs_ct(w)


def _cq_fsl_weighted_indexed_input(w):
    if not _cq_fsl_has_explicit_weighting(w):
        return []
    return get_indexed_compartment_voxel_map(w, "ct")


def _cq_fsl_weighted_manifest(w):
    if not _cq_fsl_has_explicit_weighting(w):
        return []
    return get_compartment_manifest_path(w, "ct")


def _cq_fsl_weighted_bundle(w):
    if not _cq_fsl_has_explicit_weighting(w):
        return []
    return os.path.join(
        get_probtrackx_results_dir(w, "ct"),
        "fsl_compartment_bundle.json",
    )


def _cq_fsl_weighted_receipts(w):
    if not _cq_fsl_has_explicit_weighting(w):
        return []
    result_dir = get_probtrackx_results_dir(w, "ct")
    mode = get_probtrackx_mode_for_wildcards(w)
    if mode == "competitive":
        return [os.path.join(result_dir, "fsl_probtrackx_receipt.json")]
    return [
        os.path.join(result_dir, f"fsl_probtrackx_receipt_{compartment}.json")
        for compartment in get_configured_compartments()
    ]


def _cq_fsl_weighted_raw_receipts(w):
    if not _cq_fsl_has_explicit_weighting(w):
        return []
    result_dir = get_probtrackx_results_dir(w, "ct")
    return [
        os.path.join(
            result_dir,
            f"{w.hemisphere}_{compartment}_raw_derivation.json",
        )
        for compartment in get_configured_compartments()
    ]


def _cq_fsl_expected_identity(w, connectivity_weighting):
    mode = get_probtrackx_mode_for_wildcards(w)
    return build_fsl_identity(
        subject=str(w.subject),
        hemisphere=str(w.hemisphere),
        registration_backend=str(w.alg),
        tractography_type="ct",
        mode=mode,
        mode_suffix=build_weighted_mode_suffix(mode, connectivity_weighting),
        connectivity_weighting=connectivity_weighting,
        raw_unit=raw_unit_id("fsl", connectivity_weighting),
    )


def _validate_cq_fsl_weighted_sources(
    bundle_path,
    receipt_paths,
    raw_derivation_receipt_paths,
    raw_maps,
    ratio_maps,
    voxel_maps,
    indexed_map,
    manifest_path,
    compartments,
    connectivity_weighting,
    w,
):
    """Authenticate every declared FSL compartment input before CQ use."""
    verified = verify_fsl_compartment_bundle(
        bundle_path,
        expected_identity=_cq_fsl_expected_identity(
            w, connectivity_weighting
        ),
        expected_compartments=compartments,
        expected_random_seed=config["random_seed"],
        artifact_root=Path(w.output_path) / w.subject,
        expected_raw_derivation_receipt_paths=raw_derivation_receipt_paths,
        expected_raw_paths=raw_maps,
        expected_ratio_paths=ratio_maps,
        expected_voxel_paths=voxel_maps,
        expected_indexed_voxels_path=indexed_map,
        expected_manifest_path=manifest_path,
        rehash_sources=False,
    )
    expected_receipts = tuple(Path(path).resolve(strict=True) for path in receipt_paths)
    if verified.receipt_paths != expected_receipts:
        raise ValueError(
            "FSL compartment bundle receipts differ from declared DAG inputs"
        )
    expected_raw_receipts = tuple(
        Path(path).resolve(strict=True) for path in raw_derivation_receipt_paths
    )
    if verified.raw_derivation_receipt_paths != expected_raw_receipts:
        raise ValueError(
            "FSL raw derivation receipts differ from declared DAG inputs"
        )
    raw_hashes = {
        compartment: fsl_sha256_file(path)
        for compartment, path in zip(
            verified.configured_compartments, verified.raw_paths, strict=True
        )
    }
    result_hashes = {
        **{
            f"raw:{compartment}": fsl_sha256_file(path)
            for compartment, path in zip(
                verified.configured_compartments, verified.raw_paths, strict=True
            )
        },
        **{
            f"ratio:{compartment}": fsl_sha256_file(path)
            for compartment, path in zip(
                verified.configured_compartments, verified.ratio_paths, strict=True
            )
        },
        **{
            f"voxels:{compartment}": fsl_sha256_file(path)
            for compartment, path in zip(
                verified.configured_compartments, verified.voxel_paths, strict=True
            )
        },
        "indexed_voxels": fsl_sha256_file(verified.indexed_voxels_path),
        "manifest": fsl_sha256_file(verified.manifest_path),
        **{
            f"raw_derivation_receipt:{compartment}": fsl_sha256_file(path)
            for compartment, path in zip(
                verified.configured_compartments,
                verified.raw_derivation_receipt_paths,
                strict=True,
            )
        },
    }
    return {
        "kind": "fsl_compartment_bundle",
        "schema_version": FSL_COMPARTMENT_BUNDLE_SCHEMA,
        "bundle_path": os.path.basename(str(bundle_path)),
        "bundle_sha256": fsl_sha256_file(bundle_path),
        "source_map_ledger_sha256": verified.source_map_ledger_sha256,
        "connectivity_weighting": verified.identity["connectivity_weighting"],
        "raw_unit": verified.identity["raw_unit"],
        "random_seed": verified.random_seed,
        "raw_sha256_by_compartment": raw_hashes,
        "result_sha256_by_role": result_hashes,
    }


def _validate_cq_fsl_rule_inputs(inputs, compartments, weighting, w):
    if weighting not in {"unit", "path_length"}:
        return None
    return _validate_cq_fsl_weighted_sources(
        str(inputs.source_bundle),
        list(inputs.source_receipts),
        list(inputs.source_raw_receipts),
        list(inputs.raw_maps),
        list(inputs.source_ratio_maps),
        list(inputs.source_voxel_maps),
        str(inputs.source_indexed),
        str(inputs.source_manifest),
        compartments,
        weighting,
        w,
    )


def _count_label_voxels(shell, indexed_path, idx, engine, tmp_dir, tag):
    """Count voxels whose value == idx, engine-appropriately. Returns int."""
    if engine == "fsl":
        out = rule_shell(
            f'fslstats "{indexed_path}" -l {idx - 0.5} -u {idx + 0.5} -V',
            read=True,
        ).strip().split()
        return int(out[0])
    eq = os.path.join(tmp_dir, f"{tag}_eq_{idx}.mif")
    rule_shell(f'mrcalc "{indexed_path}" {idx} -eq "{eq}" -force')
    count = rule_shell(f'mrstats "{eq}" -output count -ignorezero', read=True).strip().split()[0]
    rule_shell(f'rm -f "{eq}"')
    return int(float(count))


def _cq_p3_source_fields(source_identity, compartment=None):
    """Return portable, reportable identity fields for a verified P3 source."""
    if isinstance(source_identity, dict) and source_identity.get("kind") == (
        "fsl_compartment_bundle"
    ):
        if compartment is None:
            raw_hash = json.dumps(
                source_identity["raw_sha256_by_compartment"],
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            raw_hash = source_identity["raw_sha256_by_compartment"][compartment]
        result_hashes = json.dumps(
            source_identity["result_sha256_by_role"],
            sort_keys=True,
            separators=(",", ":"),
        )
        return source_identity["schema_version"], "", "", raw_hash, result_hashes
    if source_identity is None or not source_identity.is_current:
        return "", "", "", "", ""
    if compartment is None:
        raw_hash = json.dumps(
            source_identity.raw_sha256_by_compartment,
            sort_keys=True,
            separators=(",", ":"),
        )
    else:
        raw_hash = source_identity.raw_sha256_by_compartment[compartment]
    result_hashes = json.dumps(
        source_identity.result_sha256_by_role,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        source_identity.schema_version,
        source_identity.p3_seal_path,
        source_identity.p3_seal_sha256,
        raw_hash,
        result_hashes,
    )


def _cq_fsl_bundle_fields(source_identity):
    if not isinstance(source_identity, dict) or source_identity.get("kind") != (
        "fsl_compartment_bundle"
    ):
        return "", "", "", ""
    return (
        source_identity["schema_version"],
        source_identity["bundle_path"],
        source_identity["bundle_sha256"],
        source_identity["source_map_ledger_sha256"],
    )


def _cq_fsl_random_seed(source_identity):
    if not isinstance(source_identity, dict) or source_identity.get("kind") != (
        "fsl_compartment_bundle"
    ):
        return ""
    return source_identity["random_seed"]


def _write_ratio_qc(
    shell, indexed_path, tsv_path, qc, w, engine, *, source_identity=None
):
    out_dir = os.path.dirname(str(tsv_path))
    os.makedirs(out_dir, exist_ok=True)
    s = _count_label_voxels(shell, indexed_path, 1, engine, out_dir, f"{w.hemisphere}_ratioqc")
    m = _count_label_voxels(shell, indexed_path, 2, engine, out_dir, f"{w.hemisphere}_ratioqc")
    total = s + m
    matrix_fraction = (m / total) if total else 0.0
    lo = qc["matrix_fraction"] - qc["tolerance"]
    hi = qc["matrix_fraction"] + qc["tolerance"]
    within = "yes" if (lo <= matrix_fraction <= hi) else "no"
    mode, weighting, raw_unit = _cq_connectivity_identity(engine, w)
    source_schema, seal_path, seal_sha256, raw_sha256, result_sha256 = (
        _cq_p3_source_fields(source_identity)
    )
    bundle_schema, bundle_path, bundle_sha256, source_map_ledger_sha256 = (
        _cq_fsl_bundle_fields(source_identity)
    )
    with open(str(tsv_path), "w") as fh:
        fh.write(
            "subject\themisphere\tengine\talg\tmode\tconnectivity_weighting\t"
            "raw_unit\tsource_manifest_schema_version\tp3_seal_path\t"
            "p3_seal_sha256\tfsl_bundle_schema_version\tfsl_bundle_path\t"
            "fsl_bundle_sha256\tfsl_source_map_ledger_sha256\tfsl_random_seed\t"
            "source_raw_sha256\tsource_result_sha256\t"
            "striosome_voxels\t"
            "matrix_voxels\tmatrix_fraction\t"
            "within_expected\texpected_matrix\ttolerance\n"
        )
        fh.write(
            f"{w.subject}\t{w.hemisphere}\t{engine}\t{w.alg}\t{mode}\t"
            f"{weighting}\t{raw_unit}\t{source_schema}\t{seal_path}\t"
            f"{seal_sha256}\t{bundle_schema}\t{bundle_path}\t{bundle_sha256}\t"
            f"{source_map_ledger_sha256}\t{_cq_fsl_random_seed(source_identity)}\t"
            f"{raw_sha256}\t{result_sha256}\t{s}\t{m}\t"
            f"{matrix_fraction:.4f}\t"
            f"{within}\t{qc['matrix_fraction']}\t{qc['tolerance']}\n"
        )


def add_cq_ratio_qc_targets(all_targets):
    if not cq_feature_enabled("ratio_qc"):
        return
    engines = cq_feature_engines("ratio_qc")
    for spec in _cq_competitive_ct_specs():
        if spec["engine"] not in engines:
            continue
        subdir = ("fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results"
                  if spec["engine"] == "fsl"
                  else "mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results")
        base = "{output_path}/{subject}/" + subdir + "/compartment_ratio_qc.tsv"
        all_targets += expand(
            base, output_path=output_path, subject=samples,
            hemisphere=hemispheres, alg=[spec["mask_alg"]],
            mode_suffix=[spec["mode_suffix"]],
        )


# --- probability-tail classification (Waugh 2022) --------------------------
# A voxel is labelled matrix-like/striosome-like only if its connectivity ratio
# ("probability of connection", 0..1) is in the confident tail: absolute >=
# threshold, or >= mean + k*SD of the seed's ratio distribution. Writes a
# PARALLEL `_tail` indexed map; the WTA map is never touched. Unambiguous by
# construction (a voxel keeps a compartment only if it both passes the tail
# threshold AND is that voxel's argmax compartment).

_CQ_EQ_TOL = 1e-6  # |ratio - rowmax| < tol  => this compartment is the winner


def _cq_connectivity_identity(engine, w):
    """Return semantic mode, weighting, and raw unit for quant sidecars."""
    mode = _resolve_mode_from_suffix(
        getattr(w, "mode_suffix", ""), default_mode="competitive"
    )
    return (
        mode,
        get_manifest_weighting_for_wildcards(engine, w),
        get_connectivity_raw_unit_for_wildcards(engine, w),
    )


def _fsl_ratio_maps(shell, raw_maps, out_dir, hemi):
    """From per-compartment raw maps build ratio = raw/sum(raw) (masked to nonzero
    total) plus the row-wise max ratio map. Returns (ratio_paths, max_map, tmp_prefix)."""
    total = os.path.join(out_dir, f"{hemi}_tail_total_tmp.nii.gz")
    nz = os.path.join(out_dir, f"{hemi}_tail_nz_tmp.nii.gz")
    cmd = f'fslmaths "{raw_maps[0]}"'
    for p in raw_maps[1:]:
        cmd += f' -add "{p}"'
    cmd += f' "{total}"'
    rule_shell(cmd)
    rule_shell(f'fslmaths "{total}" -thr 0 -bin "{nz}"')
    ratios = []
    for i, raw in enumerate(raw_maps):
        r = os.path.join(out_dir, f"{hemi}_tail_ratio_{i}_tmp.nii.gz")
        rule_shell(f'fslmaths "{raw}" -div "{total}" -mas "{nz}" "{r}"')
        ratios.append(r)
    max_map = os.path.join(out_dir, f"{hemi}_tail_max_tmp.nii.gz")
    cmd = f'fslmaths "{ratios[0]}"'
    for r in ratios[1:]:
        cmd += f' -max "{r}"'
    cmd += f' "{max_map}"'
    rule_shell(cmd)
    return ratios, max_map, f"{hemi}_tail_"


def _cq_tail_threshold(shell, max_map, p, engine):
    """One shared tail threshold for all compartments.

    Waugh's "0.87 (> 1.5 SD above the mean)" is a cutoff on the *winning*
    connection-probability distribution — here the row-max ratio (max_map) — not
    a per-compartment recompute (which is degenerate for the majority
    compartment, whose ratio distribution sits near 1.0). Absolute mode is what
    the published method used; sd mode derives mean+k*SD from the max_map.
    """
    return resolve_tail_threshold(shell, max_map, p, engine)


def _write_tail_manifest(
    manifest_path,
    compartments,
    p,
    w,
    engine,
    effective_threshold,
    threshold_state,
    *,
    source_identity=None,
):
    mode, weighting, raw_unit = _cq_connectivity_identity(engine, w)
    with open(str(manifest_path), "w") as fh:
        fh.write(
            "compartment\tindex\tmode\tconnectivity_weighting\traw_unit\t"
            "source_manifest_schema_version\tp3_seal_path\tp3_seal_sha256\t"
            "fsl_bundle_schema_version\tfsl_bundle_path\tfsl_bundle_sha256\t"
            "fsl_source_map_ledger_sha256\tfsl_random_seed\t"
            "source_raw_sha256\tsource_result_sha256\t"
            "threshold_mode\tthreshold_spec\tthreshold_comparison\tmin_floor\t"
            "effective_threshold\teffective_threshold_state\ttie_policy\t"
            "tie_tolerance\ttie_comparison\tpositive_total_threshold\t"
            "positive_total_comparison\tassignment_contract_version\n"
        )
        for idx, comp in enumerate(compartments, start=1):
            source_schema, seal_path, seal_sha256, raw_sha256, result_sha256 = (
                _cq_p3_source_fields(source_identity, comp)
            )
            bundle_schema, bundle_path, bundle_sha256, source_map_ledger_sha256 = (
                _cq_fsl_bundle_fields(source_identity)
            )
            spec = (p["absolute_threshold"] if p["threshold_mode"] == "absolute"
                    else f"mean+{p['sd_above_mean']}sd")
            fh.write(
                f"{comp}\t{idx}\t{mode}\t{weighting}\t{raw_unit}\t"
                f"{source_schema}\t{seal_path}\t{seal_sha256}\t"
                f"{bundle_schema}\t{bundle_path}\t{bundle_sha256}\t"
                f"{source_map_ledger_sha256}\t"
                f"{_cq_fsl_random_seed(source_identity)}\t{raw_sha256}\t"
                f"{result_sha256}\t"
                f"{p['threshold_mode']}\t{spec}\tinclusive\t"
                f"{p['min_probability_floor']}\t{effective_threshold}\t"
                f"{threshold_state}\tunassigned\t{_CQ_EQ_TOL}\texclusive\t"
                "0\texclusive\tneurosnake-categorical-assignment-v1\n"
            )


def _classify_tail_fsl(
    shell,
    raw_maps,
    compartments,
    p,
    w,
    output,
    *,
    source_manifest="",
    connectivity_weighting="",
    source_identity=None,
):
    if len(raw_maps) != len(compartments):
        raise ValueError("classify_tail_fsl: raw map / compartment count mismatch")
    if connectivity_weighting in {"unit", "path_length"} and source_identity is None:
        raise ValueError("Weighted FSL classify-tail requires a verified bundle")
    out_dir = os.path.dirname(str(output.indexed))
    os.makedirs(out_dir, exist_ok=True)
    ratios, max_map, _ = _fsl_ratio_maps(shell, raw_maps, out_dir, w.hemisphere)
    eff_thr, threshold_state = _cq_tail_threshold(shell, max_map, p, "fsl")
    rule_shell(f'fslmaths "{raw_maps[0]}" -mul 0 "{output.indexed}"')
    winner_count = os.path.join(out_dir, f"{w.hemisphere}_tail_winner_count_tmp.nii.gz")
    unique_winner = os.path.join(out_dir, f"{w.hemisphere}_tail_unique_winner_tmp.nii.gz")
    rule_shell(f'fslmaths "{raw_maps[0]}" -mul 0 "{winner_count}"')
    for idx, (comp, ratio) in enumerate(zip(compartments, ratios), start=1):
        passing = os.path.join(out_dir, f"{w.hemisphere}_tail_pass_{idx}.nii.gz")
        is_max = os.path.join(out_dir, f"{w.hemisphere}_tail_ismax_{idx}.nii.gz")
        keep = os.path.join(out_dir, f"{w.hemisphere}_tail_keep_{idx}.nii.gz")
        rule_shell(f'fslmaths "{ratio}" -thr {eff_thr} -bin "{passing}"')
        rule_shell(f'fslmaths "{ratio}" -sub "{max_map}" -abs -thr {_CQ_EQ_TOL} -binv "{is_max}"')
        rule_shell(f'fslmaths "{passing}" -mul "{is_max}" "{keep}"')
        rule_shell(f'fslmaths "{winner_count}" -add "{keep}" "{winner_count}"')
        rule_shell(f'fslmaths "{keep}" -mul {idx} -add "{output.indexed}" "{output.indexed}"')
    rule_shell(f'fslmaths "{winner_count}" -uthr 1 -bin "{unique_winner}"')
    rule_shell(f'fslmaths "{output.indexed}" -mul "{unique_winner}" "{output.indexed}"')
    rule_shell(f'rm -f {out_dir}/{w.hemisphere}_tail_*.nii.gz')
    _write_tail_manifest(
        output.manifest,
        compartments,
        p,
        w,
        "fsl",
        eff_thr,
        threshold_state,
        source_identity=source_identity,
    )


def _validate_cq_mrtrix_weighted_sources(
    manifest_path,
    raw_maps,
    derived_maps,
    compartments,
    connectivity_weighting,
    artifact_identity,
):
    """Validate the combined P3 compartment maps consumed by quant rules."""
    if connectivity_weighting not in {"unit", "path_length"}:
        raise ValueError(
            "Weighted MRtrix compartment quant requires unit or path_length."
        )
    if len(raw_maps) != len(compartments):
        raise ValueError(
            "Weighted MRtrix compartment quant raw map / compartment count mismatch."
        )
    return verify_mrtrix_ct_compartment_manifest(
        manifest_path,
        expected_weighting=connectivity_weighting,
        expected_raw_maps=raw_maps,
        expected_derived_maps=derived_maps,
        expected_compartments=compartments,
        expected_artifact_identity=artifact_identity,
        allow_legacy=False,
    )


def _cq_p3_artifact_identity(w):
    return {
        "subject": str(w.subject),
        "hemisphere": str(w.hemisphere),
        "registration_backend": str(w.alg),
    }


def _classify_tail_mrtrix(
    shell,
    target_map_path,
    density_seeded,
    seed_mif,
    compartments,
    p,
    w,
    output,
    *,
    raw_maps=None,
    derived_maps=None,
    source_manifest="",
    connectivity_weighting="",
):
    out_dir = os.path.dirname(str(output.indexed))
    os.makedirs(out_dir, exist_ok=True)
    raw_maps = list(raw_maps or [])
    derived_maps = list(derived_maps or [])
    source_identity = None
    if connectivity_weighting:
        source_identity = _validate_cq_mrtrix_weighted_sources(
            source_manifest,
            raw_maps,
            derived_maps,
            compartments,
            connectivity_weighting,
            _cq_p3_artifact_identity(w),
        )
        comp_sum = dict(zip(compartments, raw_maps))
    else:
        # Historical omitted-weighting route: group SIFT2 endpoint densities by
        # compartment through the target map, exactly as before.
        comp_to_density = {c: [] for c in compartments}
        with open(str(target_map_path)) as fh:
            fh.readline()
            for line in fh:
                parts = line.strip().split("\t")
                if len(parts) >= 2 and parts[0] in comp_to_density:
                    comp_to_density[parts[0]].append(parts[1])
        shared = os.path.dirname(density_seeded[0]) if density_seeded else out_dir
        for c in compartments:
            if not comp_to_density[c]:
                raise ValueError(
                    f"classify_tail_mrtrix: no density maps for compartment {c!r}"
                )

        comp_sum = {}
        for c in compartments:
            s = os.path.join(out_dir, f"{w.hemisphere}_tail_sum_{c}.mif")
            maps = [
                f"{shared}/density_{c}_{name}_seeded.mif"
                for name in comp_to_density[c]
            ]
            rule_shell(f'mrconvert "{maps[0]}" "{s}" -force')
            for m in maps[1:]:
                rule_shell(
                    f'mrcalc "{s}" "{m}" -add "{s}.t.mif" -force && '
                    f'mv "{s}.t.mif" "{s}"'
                )
            comp_sum[c] = s

    # per-compartment sum and total; weighted inputs are already combined.
    total = os.path.join(out_dir, f"{w.hemisphere}_tail_total.mif")
    rule_shell(f'mrconvert "{comp_sum[compartments[0]]}" "{total}" -force')
    for c in compartments[1:]:
        rule_shell(f'mrcalc "{total}" "{comp_sum[c]}" -add "{total}.t.mif" -force && mv "{total}.t.mif" "{total}"')
    positive_total = os.path.join(out_dir, f"{w.hemisphere}_tail_positive_total.mif")
    rule_shell(f'mrcalc "{total}" 0 -gt "{seed_mif}" -mult "{positive_total}" -force')

    # ratio per compartment (0 where total==0), plus row-max
    ratios = {}
    for c in compartments:
        r = os.path.join(out_dir, f"{w.hemisphere}_tail_ratio_{c}.mif")
        rule_shell(f'mrcalc "{positive_total}" "{comp_sum[c]}" "{total}" -divide 0 -if "{r}" -force')
        ratios[c] = r
    max_map = os.path.join(out_dir, f"{w.hemisphere}_tail_max.mif")
    rule_shell(f'mrconvert "{ratios[compartments[0]]}" "{max_map}" -force')
    for c in compartments[1:]:
        rule_shell(f'mrcalc "{max_map}" "{ratios[c]}" -max "{max_map}.t.mif" -force && mv "{max_map}.t.mif" "{max_map}"')

    eff_thr, threshold_state = _cq_tail_threshold(shell, max_map, p, "mrtrix")
    indexed = os.path.join(out_dir, f"{w.hemisphere}_tail_indexed.mif")
    rule_shell(f'mrcalc "{total}" 0 -mult "{indexed}" -force')
    winner_count = os.path.join(out_dir, f"{w.hemisphere}_tail_winner_count.mif")
    unique_winner = os.path.join(out_dir, f"{w.hemisphere}_tail_unique_winner.mif")
    rule_shell(f'mrcalc "{total}" 0 -mult "{winner_count}" -force')
    for idx, c in enumerate(compartments, start=1):
        # keep = (ratio >= eff_thr) AND (ratio == rowmax)
        keep = os.path.join(out_dir, f"{w.hemisphere}_tail_keep_{c}.mif")
        rule_shell(f'mrcalc "{ratios[c]}" {eff_thr} -ge "{ratios[c]}" "{max_map}" -sub -abs '
              f'{_CQ_EQ_TOL} -lt -mult "{positive_total}" -mult "{keep}" -force')
        rule_shell(f'mrcalc "{winner_count}" "{keep}" -add "{winner_count}.t.mif" -force && mv "{winner_count}.t.mif" "{winner_count}"')
        rule_shell(f'mrcalc "{keep}" {idx} -mult "{indexed}" -add "{indexed}.t.mif" -force && mv "{indexed}.t.mif" "{indexed}"')
    rule_shell(f'mrcalc "{winner_count}" 1 -eq "{unique_winner}" -force')
    rule_shell(f'mrcalc "{indexed}" "{unique_winner}" -mult "{indexed}.t.mif" -force && mv "{indexed}.t.mif" "{indexed}"')
    rule_shell(f'mrconvert "{indexed}" "{output.indexed}" -force')
    rule_shell(f'rm -f {out_dir}/{w.hemisphere}_tail_*.mif')
    _write_tail_manifest(
        output.manifest,
        compartments,
        p,
        w,
        "mrtrix",
        eff_thr,
        threshold_state,
        source_identity=source_identity,
    )


def add_cq_classification_targets(all_targets):
    if not cq_feature_enabled("classification"):
        return
    engines = cq_feature_engines("classification")
    for spec in _cq_competitive_ct_specs():
        if spec["engine"] not in engines:
            continue
        if spec["engine"] == "fsl":
            base = ("{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/"
                    "{hemisphere}_compartments_indexed_voxels_tail.nii.gz")
        else:
            base = ("{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/"
                    "{hemisphere}_compartments_indexed_voxels_tail.mif")
        all_targets += expand(
            base, output_path=output_path, subject=samples,
            hemisphere=hemispheres, alg=[spec["mask_alg"]],
            mode_suffix=[spec["mode_suffix"]],
        )


# --- equal-volume compartment masks (Waugh 2022) ---------------------------
# probtrackx is biased by target size, so quantitative comparisons need
# striosome/matrix masks of ~equal volume. Per compartment: among voxels whose
# connection probability clears the floor, keep the top-N by probability
# (default 76, tie tolerance 2). Falls back to all candidates when fewer than N
# exist (recorded in the info sidecar), matching the published method.

def _write_equalvol_info(
    info_path,
    comp,
    requested,
    achieved,
    candidates,
    floor,
    fallback,
    *,
    source_identity=None,
):
    source_schema, seal_path, seal_sha256, raw_sha256, result_sha256 = (
        _cq_p3_source_fields(source_identity, comp)
    )
    bundle_schema, bundle_path, bundle_sha256, source_map_ledger_sha256 = (
        _cq_fsl_bundle_fields(source_identity)
    )
    if isinstance(source_identity, dict) and source_identity.get("kind") == (
        "fsl_compartment_bundle"
    ):
        weighting = source_identity["connectivity_weighting"]
        raw_unit = source_identity["raw_unit"]
    else:
        weighting = (
            source_identity.connectivity_weighting
            if source_identity is not None and source_identity.is_current
            else ""
        )
        raw_unit = (
            source_identity.raw_unit
            if source_identity is not None and source_identity.is_current
            else ""
        )
    with open(str(info_path), "w") as fh:
        fh.write(
            "compartment\tconnectivity_weighting\traw_unit\t"
            "source_manifest_schema_version\tp3_seal_path\t"
            "p3_seal_sha256\tfsl_bundle_schema_version\tfsl_bundle_path\t"
            "fsl_bundle_sha256\tfsl_source_map_ledger_sha256\tfsl_random_seed\t"
            "source_raw_sha256\tsource_result_sha256\t"
            "requested_voxels\t"
            "achieved_voxels\tcandidate_voxels\tmin_floor\tfallback_all\n"
        )
        fh.write(
            f"{comp}\t{weighting}\t{raw_unit}\t{source_schema}\t"
            f"{seal_path}\t{seal_sha256}\t"
            f"{bundle_schema}\t{bundle_path}\t{bundle_sha256}\t"
            f"{source_map_ledger_sha256}\t{_cq_fsl_random_seed(source_identity)}\t"
            f"{raw_sha256}\t{result_sha256}\t{requested}\t{achieved}\t"
            f"{candidates}\t"
            f"{floor}\t{fallback}\n"
        )


def _mrtrix_compartment_sums(
    shell,
    target_map_path,
    density_seeded,
    compartments,
    out_dir,
    hemi,
    tag,
    *,
    raw_maps=None,
    derived_maps=None,
    source_manifest="",
    connectivity_weighting="",
    artifact_identity=None,
):
    """Return compartment raw maps and their total for MRtrix quantification."""
    raw_maps = list(raw_maps or [])
    derived_maps = list(derived_maps or [])
    source_identity = None
    if connectivity_weighting:
        source_identity = _validate_cq_mrtrix_weighted_sources(
            source_manifest,
            raw_maps,
            derived_maps,
            compartments,
            connectivity_weighting,
            artifact_identity,
        )
        comp_sum = dict(zip(compartments, raw_maps))
    else:
        comp_to_density = {c: [] for c in compartments}
        with open(str(target_map_path)) as fh:
            fh.readline()
            for line in fh:
                parts = line.strip().split("\t")
                if len(parts) >= 2 and parts[0] in comp_to_density:
                    comp_to_density[parts[0]].append(parts[1])
        shared = os.path.dirname(density_seeded[0]) if density_seeded else out_dir
        comp_sum = {}
        for c in compartments:
            if not comp_to_density[c]:
                raise ValueError(
                    f"equal_volume/mrtrix: no density maps for compartment {c!r}"
                )
            s = os.path.join(out_dir, f"{hemi}_{tag}_sum_{c}.mif")
            maps = [
                f"{shared}/density_{c}_{name}_seeded.mif"
                for name in comp_to_density[c]
            ]
            rule_shell(f'mrconvert "{maps[0]}" "{s}" -force')
            for m in maps[1:]:
                rule_shell(
                    f'mrcalc "{s}" "{m}" -add "{s}.t.mif" -force && '
                    f'mv "{s}.t.mif" "{s}"'
                )
            comp_sum[c] = s
    total = os.path.join(out_dir, f"{hemi}_{tag}_total.mif")
    rule_shell(f'mrconvert "{comp_sum[compartments[0]]}" "{total}" -force')
    for c in compartments[1:]:
        rule_shell(f'mrcalc "{total}" "{comp_sum[c]}" -add "{total}.t.mif" -force && mv "{total}.t.mif" "{total}"')
    return comp_sum, total, source_identity


def _equal_volume_mask_fsl(
    shell,
    raw_maps,
    compartments,
    comp,
    ev,
    w,
    output,
    *,
    source_manifest="",
    connectivity_weighting="",
    source_identity=None,
):
    if connectivity_weighting in {"unit", "path_length"} and source_identity is None:
        raise ValueError("Weighted FSL equal-volume mask requires a verified bundle")
    idx = compartments.index(comp)
    out_dir = os.path.dirname(str(output.mask))
    os.makedirs(out_dir, exist_ok=True)
    total = os.path.join(out_dir, f"{w.hemisphere}_{comp}_ev_total.nii.gz")
    nz = os.path.join(out_dir, f"{w.hemisphere}_{comp}_ev_nz.nii.gz")
    cmd = f'fslmaths "{raw_maps[0]}"'
    for p in raw_maps[1:]:
        cmd += f' -add "{p}"'
    cmd += f' "{total}"'
    rule_shell(cmd)
    rule_shell(f'fslmaths "{total}" -thr 0 -bin "{nz}"')
    ratio = os.path.join(out_dir, f"{w.hemisphere}_{comp}_ev_ratio.nii.gz")
    rule_shell(f'fslmaths "{raw_maps[idx]}" -div "{total}" -mas "{nz}" "{ratio}"')
    floor = ev["min_probability_floor"]
    # Candidate = voxels biased to this compartment (ratio >= floor). Rank them
    # by the *raw* connectivity (continuous) rather than the ratio, which
    # saturates at 1.0 for exclusively-connected voxels and cannot break ties.
    candidate = os.path.join(out_dir, f"{w.hemisphere}_{comp}_ev_cand.nii.gz")
    masked = os.path.join(out_dir, f"{w.hemisphere}_{comp}_ev_masked.nii.gz")
    rule_shell(f'fslmaths "{ratio}" -thr {floor} -bin "{candidate}"')
    rule_shell(f'fslmaths "{raw_maps[idx]}" -mas "{candidate}" "{masked}"')
    nvox = int(rule_shell(f'fslstats "{candidate}" -V', read=True).strip().split()[0])
    target, tol = ev["target_voxels"], ev["tie_tolerance"]
    if nvox <= target + tol:
        rule_shell(f'fslmaths "{candidate}" -bin "{output.mask}"')
        achieved, fallback = nvox, "yes"
    else:
        pct = 100.0 * (1.0 - float(target) / float(nvox))
        thr = float(rule_shell(f'fslstats "{masked}" -l 1e-9 -p {pct:.4f}', read=True).strip())
        rule_shell(f'fslmaths "{masked}" -thr {thr} -bin "{output.mask}"')
        achieved = int(rule_shell(f'fslstats "{output.mask}" -V', read=True).strip().split()[0])
        fallback = "no"
    _write_equalvol_info(
        output.info,
        comp,
        target,
        achieved,
        nvox,
        floor,
        fallback,
        source_identity=source_identity,
    )
    rule_shell(f'rm -f {out_dir}/{w.hemisphere}_{comp}_ev_*.nii.gz')


def _equal_volume_mask_mrtrix(
    shell,
    target_map_path,
    density_seeded,
    compartments,
    comp,
    ev,
    w,
    output,
    *,
    raw_maps=None,
    derived_maps=None,
    source_manifest="",
    connectivity_weighting="",
):
    out_dir = os.path.dirname(str(output.mask))
    os.makedirs(out_dir, exist_ok=True)
    comp_sum, total, source_identity = _mrtrix_compartment_sums(
        shell,
        target_map_path,
        density_seeded,
        compartments,
        out_dir,
        w.hemisphere,
        f"ev_{comp}",
        raw_maps=raw_maps,
        derived_maps=derived_maps,
        source_manifest=source_manifest,
        connectivity_weighting=connectivity_weighting,
        artifact_identity=_cq_p3_artifact_identity(w),
    )
    ratio = os.path.join(out_dir, f"{w.hemisphere}_ev_{comp}_ratio.mif")
    rule_shell(f'mrcalc "{total}" 0 -gt "{comp_sum[comp]}" "{total}" -divide 0 -if "{ratio}" -force')
    floor = ev["min_probability_floor"]
    # Candidate = ratio >= floor; rank by the *raw* density (continuous), not the
    # ratio, which saturates at 1.0 and makes mrthreshold -top over-include ties.
    candidate = os.path.join(out_dir, f"{w.hemisphere}_ev_{comp}_cand.mif")
    masked = os.path.join(out_dir, f"{w.hemisphere}_ev_{comp}_masked.mif")
    rule_shell(f'mrcalc "{ratio}" {floor} -ge "{candidate}" -force')
    rule_shell(f'mrcalc "{comp_sum[comp]}" "{candidate}" -mult "{masked}" -force')
    nvox = int(float(rule_shell(f'mrstats "{candidate}" -output count -ignorezero', read=True).strip().split()[0]))
    target, tol = ev["target_voxels"], ev["tie_tolerance"]
    if nvox <= target + tol:
        rule_shell(f'mrcalc "{candidate}" 0 -gt "{output.mask}" -force')
        achieved, fallback = nvox, "yes"
    else:
        rule_shell(f'mrthreshold "{masked}" -top {target} "{output.mask}" -force')
        achieved = int(float(rule_shell(f'mrstats "{output.mask}" -output count -ignorezero', read=True).strip().split()[0]))
        fallback = "no"
    _write_equalvol_info(
        output.info,
        comp,
        target,
        achieved,
        nvox,
        floor,
        fallback,
        source_identity=source_identity,
    )
    rule_shell(f'rm -f {out_dir}/{w.hemisphere}_ev_{comp}_*.mif {out_dir}/{w.hemisphere}_ev_{comp}_sum_*.mif {out_dir}/{w.hemisphere}_ev_{comp}_total.mif')


def _cq_equalvol_mask_template(engine):
    ext = "nii.gz" if engine == "fsl" else "mif"
    if engine == "fsl":
        d = ("{output_path}/{subject}/fsl_tract/"
             "tractography_ct_{hemisphere}_{alg}{mode_suffix}_equalvol")
    else:
        d = ("{output_path}/{subject}/mrtrix_tract_ct/"
             "{hemisphere}_{alg}{mode_suffix}_equalvol")
    return d + "/{hemisphere}_{compartment}_{alg}{mode_suffix}_equalvol_mask." + ext


def add_cq_equalvol_targets(all_targets):
    if not cq_feature_enabled("equal_volume_masks"):
        return
    engines = cq_feature_engines("equal_volume_masks")
    for spec in _cq_competitive_ct_specs():
        if spec["engine"] not in engines:
            continue
        all_targets += expand(
            _cq_equalvol_mask_template(spec["engine"]),
            output_path=output_path, subject=samples,
            hemisphere=hemispheres, compartment=get_configured_compartments(),
            alg=[spec["mask_alg"]], mode_suffix=[spec["mode_suffix"]],
        )


# --- FA/MD microstructure within equal-volume masks (Waugh 2022) -----------
# Connectivity-independent evidence that the two compartments are distinct
# tissue. Reads the FA/MD tensor maps from the tensor_fit backend named by
# `microstructure.tensor_backend` and reports the mean within each compartment's
# equal-volume mask. Uses mrstats (present in the fsl-enabled mrtrix container)
# so it handles both NIfTI and MIF masks uniformly.

def cq_equalvol_masks_for_wildcards(engine, w):
    tmpl = _cq_equalvol_mask_template(engine)
    return [
        tmpl.format(output_path=w.output_path, subject=w.subject,
                    hemisphere=w.hemisphere, compartment=c,
                    alg=w.alg, mode_suffix=w.mode_suffix)
        for c in get_configured_compartments()
    ]


def _mrstats_scalar(shell, image, mask, field):
    return rule_shell(f'mrstats "{image}" -mask "{mask}" -output {field} -ignorezero',
                 read=True).strip().split()[0]


def _write_microstructure(
    shell,
    fa,
    md,
    masks,
    compartments,
    w,
    engine,
    tsv_path,
    *,
    source_identity=None,
):
    out_dir = os.path.dirname(str(tsv_path))
    os.makedirs(out_dir, exist_ok=True)
    mode, weighting, raw_unit = _cq_connectivity_identity(engine, w)
    with open(str(tsv_path), "w") as fh:
        fh.write(
            "subject\themisphere\tengine\talg\tmode\tconnectivity_weighting\t"
            "raw_unit\tcompartment\tsource_manifest_schema_version\t"
            "p3_seal_path\tp3_seal_sha256\tsource_raw_sha256\t"
            "source_result_sha256\tfsl_bundle_schema_version\t"
            "fsl_bundle_path\tfsl_bundle_sha256\t"
            "fsl_source_map_ledger_sha256\tfsl_random_seed\tmean_FA\t"
            "mean_MD\tn_voxels\n"
        )
        for comp, mask in zip(compartments, masks):
            source_schema, seal_path, seal_sha256, raw_sha256, result_sha256 = (
                _cq_p3_source_fields(source_identity, comp)
            )
            bundle_schema, bundle_path, bundle_sha256, source_map_ledger_sha256 = (
                _cq_fsl_bundle_fields(source_identity)
            )
            n = int(float(rule_shell(f'mrstats "{mask}" -output count -ignorezero',
                                read=True).strip().split()[0]))
            if n > 0:
                mean_fa = _mrstats_scalar(shell, fa, mask, "mean")
                mean_md = _mrstats_scalar(shell, md, mask, "mean")
            else:
                mean_fa = mean_md = "NA"
            fh.write(
                f"{w.subject}\t{w.hemisphere}\t{engine}\t{w.alg}\t{mode}\t"
                f"{weighting}\t{raw_unit}\t{comp}\t{source_schema}\t"
                f"{seal_path}\t{seal_sha256}\t{raw_sha256}\t{result_sha256}\t"
                f"{bundle_schema}\t{bundle_path}\t{bundle_sha256}\t"
                f"{source_map_ledger_sha256}\t"
                f"{_cq_fsl_random_seed(source_identity)}\t"
                f"{mean_fa}\t"
                f"{mean_md}\t{n}\n"
            )


def _cq_microstructure_tsv_template(engine):
    if engine == "fsl":
        d = ("{output_path}/{subject}/fsl_tract/"
             "tractography_ct_{hemisphere}_{alg}{mode_suffix}_equalvol")
    else:
        d = ("{output_path}/{subject}/mrtrix_tract_ct/"
             "{hemisphere}_{alg}{mode_suffix}_equalvol")
    return d + "/compartment_microstructure.tsv"


def add_cq_microstructure_targets(all_targets):
    if not cq_feature_enabled("microstructure"):
        return
    engines = cq_feature_engines("microstructure")
    for spec in _cq_competitive_ct_specs():
        if spec["engine"] not in engines:
            continue
        all_targets += expand(
            _cq_microstructure_tsv_template(spec["engine"]),
            output_path=output_path, subject=samples,
            hemisphere=hemispheres, alg=[spec["mask_alg"]],
            mode_suffix=[spec["mode_suffix"]],
        )


# --- reverse quantitative tractography + N-1 (Waugh 2022) ------------------
# Cortex -> compartment: seed the extrastriate grey matter (5TT cortical GM,
# already in DWI space) and target the equal-volume compartment masks. The seed
# excludes the striatum and (N-1) the bait cortical composites, so a region is
# never used to both define and measure a compartment. Off by default (heavy).

def cq_extrastriate_gm_path(output_path_, subject, hemisphere, alg):
    return (f"{output_path_}/{subject}/masks_dwi/extrastriate_gm/"
            f"{hemisphere}_{alg}_extrastriate_gm.nii.gz")


def _cq_reverse_tsv_template(engine):
    return ("{output_path}/{subject}/reverse_quant/"
            + engine + "_{hemisphere}_{alg}{mode_suffix}_connectivity.tsv")


def _write_reverse_connectivity(
    shell,
    comp_to_strength,
    w,
    engine,
    tsv_path,
    *,
    source_identity=None,
):
    out_dir = os.path.dirname(str(tsv_path))
    os.makedirs(out_dir, exist_ok=True)
    mode = _resolve_mode_from_suffix(
        getattr(w, "mode_suffix", ""), default_mode="competitive"
    )
    if engine == "fsl":
        weighting = get_manifest_weighting_for_wildcards("fsl", w)
        raw_unit = get_connectivity_raw_unit_for_wildcards("fsl", w)
    else:
        weighting = "legacy_sift2"
        raw_unit = "sift2_streamline_weight_sum"
    total = sum(v for v in comp_to_strength.values() if v is not None) or 0.0
    with open(str(tsv_path), "w") as fh:
        fh.write("subject\themisphere\tengine\talg\tmode\tconnectivity_weighting\t"
                 "raw_unit\tcompartment\t"
                 "source_manifest_schema_version\tp3_seal_path\t"
                 "p3_seal_sha256\tfsl_bundle_schema_version\t"
                 "fsl_bundle_path\tfsl_bundle_sha256\t"
                 "fsl_source_map_ledger_sha256\tfsl_random_seed\t"
                 "source_raw_sha256\t"
                 "source_result_sha256\t"
                 "connection_strength\tfraction\n")
        for comp, strength in comp_to_strength.items():
            frac = (strength / total) if (total and strength is not None) else 0.0
            source_schema, seal_path, seal_sha256, raw_sha256, result_sha256 = (
                _cq_p3_source_fields(source_identity, comp)
            )
            bundle_schema, bundle_path, bundle_sha256, source_map_ledger_sha256 = (
                _cq_fsl_bundle_fields(source_identity)
            )
            fh.write(f"{w.subject}\t{w.hemisphere}\t{engine}\t{w.alg}\t{mode}\t"
                     f"{weighting}\t{raw_unit}\t"
                     f"{comp}\t{source_schema}\t{seal_path}\t{seal_sha256}\t"
                     f"{bundle_schema}\t{bundle_path}\t{bundle_sha256}\t"
                     f"{source_map_ledger_sha256}\t"
                     f"{_cq_fsl_random_seed(source_identity)}\t{raw_sha256}\t"
                     f"{result_sha256}\t{strength}\t{frac:.4f}\n")


def add_cq_reverse_targets(all_targets):
    if not cq_feature_enabled("reverse_tract"):
        return
    engines = cq_feature_engines("reverse_tract")
    for spec in _cq_competitive_ct_specs():
        if spec["engine"] not in engines:
            continue
        all_targets += expand(
            _cq_reverse_tsv_template(spec["engine"]),
            output_path=output_path, subject=samples,
            hemisphere=hemispheres, alg=[spec["mask_alg"]],
            mode_suffix=[spec["mode_suffix"]],
        )
