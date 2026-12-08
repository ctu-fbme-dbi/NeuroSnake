"""Mandatory provider-neutral subject QC report and decision gate."""

from pathlib import Path
from types import SimpleNamespace

from neurosnake.stage_qc import STAGE_ORDER, build_stage_evidence, enforce_stop_on_fail
from neurosnake.subject_qc import (
    build_qc_plan,
    build_subject_qc_report,
    gate_subject_qc,
    write_qc_plan,
)


def _subject_qc_filter_paths(values, subject):
    subject_root = (Path(output_path) / str(subject)).resolve()
    result = []
    for value in values:
        candidate = Path(str(value)).resolve()
        try:
            candidate.relative_to(subject_root)
        except ValueError:
            continue
        if str(candidate) not in result:
            result.append(str(candidate))
    return result


def _subject_qc_selected_targets(wc):
    return _subject_qc_filter_paths(SCIENTIFIC_EXECUTION_TARGETS, wc.subject)


def _subject_qc_active_mask_algorithms():
    boundary = str(EXECUTION_SCOPE_RECORD.get("boundary", "configured_outputs"))
    if boundary in {"configured_outputs", "registered_masks"}:
        return None
    if boundary == "preprocessed_dwi":
        return set()
    return {
        str(spec["mask_alg"])
        for spec in get_execution_tractography_specs()
        if spec.get("mask_alg") in {"ants", "fsl", "fs"}
    }


def _subject_qc_role_catalog(wc):
    role_catalog = {"configured_output": CONFIGURED_TARGETS, **TARGETS_BY_ARTIFACT_ROLE}
    active_algorithms = _subject_qc_active_mask_algorithms()
    filtered = {}
    for role, paths in role_catalog.items():
        subject_paths = _subject_qc_filter_paths(paths, wc.subject)
        if active_algorithms is not None and role in {
            "registered_seed_masks",
            "registered_target_masks",
            "registered_exclusion_masks",
        }:
            subject_paths = [
                path
                for path in subject_paths
                if any(
                    re.search(rf"(?:_DWI_|_in_DWI_){algorithm}(?:_|\.)", path)
                    for algorithm in active_algorithms
                )
            ]
        filtered[role] = subject_paths
    return filtered


def _subject_qc_expected_roles(wc):
    return _subject_qc_role_catalog(wc)


def _subject_qc_route_evidence(wc):
    root = f"{wc.output_path}/{wc.subject}"
    evidence = []
    role_catalog = _subject_qc_role_catalog(wc)
    boundary = str(EXECUTION_SCOPE_RECORD.get("boundary", "configured_outputs"))
    boundary_levels = {
        "preprocessed_dwi": 0,
        "registered_masks": 1,
        "tractography_inputs": 2,
        "tractography_outputs": 3,
        "parcellation_outputs": 4,
        "evaluation_outputs": 5,
    }

    def includes(level):
        return boundary == "configured_outputs" or boundary_levels.get(boundary, 5) >= level

    preprocessed = role_catalog.get("preprocessed_dwi", [])
    if includes(0) and preprocessed and not uses_hcp_preprocessed_input():
        for phase_value in get_dwi_phase_pair():
            phase = get_dwi_phase_label(phase_value)
            evidence.extend(
                [
                    f"{root}/denoising/{phase}_denoised.mif",
                    f"{root}/denoising/{phase}_noise.mif",
                    f"{root}/degibbs/{phase}_degibbs.mif",
                ]
            )
        evidence.append(f"{root}/qc/eddy")

    registered = role_catalog.get("registered_seed_masks", []) + role_catalog.get(
        "registered_target_masks", []
    )
    fsl_model = role_catalog.get("fsl_tractography_model", [])
    mrtrix_model = role_catalog.get("mrtrix_tractography_model", [])
    fsl_aux = role_catalog.get("fsl_tractography_aux_inputs", [])
    fsl_model_applicable = bool(fsl_model) or bool(
        ENABLED.intersection({"bedpostx_cpu", "bedpostx_gpu"})
    )
    mrtrix_model_applicable = bool(mrtrix_model) or bool(
        ENABLED.intersection(
            {"5tt_mrtrix", "multishell_fod_mrtrix", "singleshell_fod_mrtrix"}
        )
    )
    downstream_models_within_scope = includes(2)
    reuse_hcp_bedpostx = uses_hcp_preprocessed_input() and bool(
        config.get("input_data", {})
        .get("hcp_preprocessed", {})
        .get("reuse_bedpostx", False)
    )
    t1_brain_applicable = (
        bool(registered)
        or "t1_brain_ants" in ENABLED
        or (mrtrix_model_applicable and downstream_models_within_scope)
    )
    if includes(1) and registered:
        evidence.extend(
            [
                f"{root}/masks/mean_b0.nii.gz",
                f"{root}/masks/T1_debiased.nii.gz",
            ]
        )
    if includes(1) and t1_brain_applicable:
        evidence.append(f"{root}/masks/T1_BE_BrainExtractionMask.nii.gz")

    dwi_brain_consumers = downstream_models_within_scope and (
        (fsl_model_applicable and not reuse_hcp_bedpostx) or bool(fsl_aux)
    )
    if includes(1) and dwi_brain_consumers:
        provider_cfg = config.get("pipeline_settings", {}).get(
            "dwi_brain_mask", "fsl"
        )
        providers = set()
        if isinstance(provider_cfg, str):
            providers.add(provider_cfg)
        else:
            if fsl_model_applicable and not reuse_hcp_bedpostx:
                providers.add(
                    str(
                        provider_cfg.get("bedpostx")
                        or provider_cfg.get("default")
                        or "ants"
                    )
                )
            if fsl_aux:
                providers.add(
                    str(
                        provider_cfg.get("fsl_tractography")
                        or provider_cfg.get("default")
                        or "fsl"
                    )
                )
        evidence.append(f"{root}/masks/mean_b0.nii.gz")
        evidence.extend(
            f"{root}/masks/mean_b0_brain_mask_{provider}.nii.gz"
            for provider in sorted(providers)
        )
    if includes(1) and uses_hcp_preprocessed_input() and preprocessed:
        evidence.append(f"{root}/masks/mean_b0_brain_mask_fsl.nii.gz")
    if includes(1) and "synthstrip_validation" in ENABLED:
        evidence.extend(
            f"{root}/synthstrip/{relpath}_mask.nii.gz"
            for relpath in get_synthstrip_validation_relpaths()
        )
    registered_text = "\n".join(registered)
    if includes(1) and "_DWI_ants" in registered_text:
        evidence.extend(
            [
                f"{root}/masks/MNI2T1_ants_1Warp.nii.gz",
                f"{root}/masks/MNI2T1_ants_0GenericAffine.mat",
                f"{root}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
                f"{root}/masks_dwi/T12DWI_ants_Warped.nii.gz",
                f"{root}/masks_dwi/T12DWI_ants_InverseWarped.nii.gz",
            ]
        )
        if "seed_" in registered_text:
            evidence.append(f"{root}/masks/Atropos_CSF_selection.json")
    if includes(1) and "_DWI_fsl" in registered_text:
        evidence.extend(
            [
                f"{root}/masks/MNI2T1_warp_fsl.nii.gz",
                f"{root}/masks_dwi/T12DWI_fsl.mat",
                f"{root}/masks_dwi/DWI2T1_fsl.nii.gz",
            ]
        )
    if includes(1) and "_DWI_fs" in registered_text:
        fs_registration = config.get("mask_registration_fs", {})
        fs_model = fs_registration.get("model", "affine")
        fs_mni_transform = (
            "MNI2T1_fs.lta"
            if fs_model in {"rigid", "affine"}
            else "MNI2T1_fs_warp.nii.gz"
        )
        evidence.extend(
            [
                f"{root}/masks/{fs_mni_transform}",
                f"{root}/masks/MNI_in_T1_fs.nii.gz",
            ]
        )
        fs_t12_backend = fs_registration.get("t1_to_dwi_backend", "fsl")
        evidence.extend(
            {
                "fsl": [
                    f"{root}/masks_dwi/T12DWI_fsl.mat",
                    f"{root}/masks_dwi/DWI2T1_fsl.nii.gz",
                ],
                "ants": [
                    f"{root}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
                    f"{root}/masks_dwi/T12DWI_ants_Warped.nii.gz",
                    f"{root}/masks_dwi/T12DWI_ants_InverseWarped.nii.gz",
                ],
                "fs": [
                    f"{root}/masks_dwi/T12DWI_fs.lta",
                    f"{root}/masks_dwi/T1_in_DWI_fs.nii.gz",
                ],
            }[fs_t12_backend]
        )

    if includes(2) and mrtrix_model_applicable:
        evidence.append(f"{root}/fod/5TT_dwi.nii.gz")
        if "5tt_mrtrix" in ENABLED:
            evidence.extend(
                [f"{root}/fod/5TT_dwi.mif", f"{root}/fod/gmwmSeed.mif"]
            )
        if "multishell_fod_mrtrix" in ENABLED:
            evidence.extend(
                [
                    f"{root}/fod/wm_fod_norm.mif",
                    f"{root}/fod/gm_fod_norm.mif",
                    f"{root}/fod/csf_fod_norm.mif",
                ]
            )
        if "singleshell_fod_mrtrix" in ENABLED:
            evidence.append(f"{root}/fod/wm_fod_norm.mif")
    return list(dict.fromkeys(evidence))


_QC_BOUNDARY_LEVELS = {
    "preprocessed_dwi": 0,
    "registered_masks": 1,
    "tractography_inputs": 2,
    "tractography_outputs": 3,
    "parcellation_outputs": 4,
    "evaluation_outputs": 5,
}


def _qc_includes(level):
    boundary = str(EXECUTION_SCOPE_RECORD.get("boundary", "configured_outputs"))
    return boundary == "configured_outputs" or _QC_BOUNDARY_LEVELS.get(boundary, 5) >= level


def _qc_tdi_path(root, tck):
    relative = Path(tck).relative_to(Path(root).resolve())
    return f"{root}/qc/stages/tdi/{relative.parent.as_posix()}/{relative.name[:-4]}_tdi.nii.gz"


_QC_STAGE_INPUT_CACHE = {}
_QC_PLAN_CACHE = {}


def _qc_stage_inputs_all(wc):
    """Planned inputs of every visual QC stage for one subject (memoised).

    DAG construction evaluates this for every QC job; the cache keeps a large
    cohort from re-resolving the full role catalogue per job.
    """

    key = (str(wc.output_path), str(wc.subject))
    if key not in _QC_STAGE_INPUT_CACHE:
        _QC_STAGE_INPUT_CACHE[key] = _qc_compute_stage_inputs(wc)
    return _QC_STAGE_INPUT_CACHE[key]


def _qc_compute_stage_inputs(wc):
    """Planned inputs of every visual QC stage for one subject.

    Only products that the current execution scope builds anyway are used, so
    the stage jobs never widen a partial boundary.  A stage with no inputs is
    not applicable (``input_gradients`` always runs).
    """

    root = f"{wc.output_path}/{wc.subject}"
    evidence = _subject_qc_route_evidence(wc)
    roles = _subject_qc_role_catalog(wc)
    selected = _subject_qc_selected_targets(wc)
    raw_route = not uses_hcp_preprocessed_input()
    phases = [get_dwi_phase_label(value) for value in get_dwi_phase_pair()] if raw_route else []

    def having(*keys):
        return [path for path in evidence if any(key in path for key in keys)]

    preprocessing = f"{root}/qc/eddy" in evidence
    mean_b0 = f"{root}/masks/mean_b0.nii.gz"
    # Role catalogues list everything a configuration *could* build; only the
    # products this invocation builds anyway may become QC inputs.
    planned = set(selected) | set(evidence)

    def built(paths):
        return [path for path in paths if path in planned]

    background = [path for path in evidence if path == mean_b0 or path.endswith("/masks/mean_b0.nii.gz")]
    stages = {stage: [] for stage in STAGE_ORDER}
    if preprocessing and raw_route:
        stages["input_gradients"] = [f"{root}/mifs/{phase}.mif" for phase in phases]
        stages["denoise_gibbs"] = having("/denoising/", "/degibbs/") + [
            f"{root}/mifs/{phase}.mif" for phase in phases
        ]
        stages["topup_eddy"] = [f"{root}/qc/eddy"] + background + [
            f"{root}/topup/mean_b0_{phase}.mif" for phase in phases
        ]
        stages["bias_correction"] = [
            f"{root}/eddy/dwi_corrected.mif",
            f"{root}/eddy/dwi_unbiased.mif",
        ]
    stages["brain_extraction"] = having(
        "BrainExtractionMask", "mean_b0_brain_mask_", "/synthstrip/"
    )
    registration = having(
        "T12DWI_ants_Warped", "DWI2T1_fsl.nii.gz", "MNI_in_T1_fs", "T1_in_DWI_fs"
    )
    if registration:
        stages["registration"] = registration + having("masks/mean_b0.nii.gz", "T1_debiased")
    if _qc_includes(1):
        seeds = built(roles.get("registered_seed_masks", []))
        masks = seeds + built(roles.get("registered_target_masks", []))
        if masks:
            stages["registered_masks"] = (
                masks + built(roles.get("registered_exclusion_masks", [])) + background
            )
        if seeds:
            # The thresholded seed is a sibling output of the corrected seed's rule.
            stages["ventricle_correction"] = seeds + [
                path.replace("_corrected.nii.gz", "_thr.nii.gz") for path in seeds
            ] + background
    stages["tensor_fit"] = [
        path for path in selected if re.search(r"/dti/(fsl|mrtrix)/(FA|MD|V1)\.nii\.gz$", path)
    ]
    if _qc_includes(2):
        stages["fod_5tt"] = having("/fod/")
        stages["bedpostx"] = built(roles.get("fsl_tractography_model", []))
    if _qc_includes(3):
        all_runs = list(roles.get("tractography_runs", []))
        # Planned tractography products; everything upstream of them (fdt_paths,
        # receipts, tractograms) exists before this stage job runs.
        runs = list(dict.fromkeys(built(all_runs) + [
            path for path in planned
            if "/fsl_tract/tractography_" in path or "/mrtrix_tract_" in path
        ]))
        # A tractogram is built anyway when other planned products of its run
        # directory (or its _results directory) are.
        tck = [
            path for path in all_runs
            if path.endswith(".tck") and "violations" not in Path(path).name
            and "/mrtrix_tract_" in path
            and any(
                item != path
                and item.startswith((str(Path(path).parent) + "/", str(Path(path).parent) + "_results/"))
                for item in runs
            )
        ]
        if runs:
            tdi = [_qc_tdi_path(root, path) for path in tck] if background else []
            stages["tractography"] = runs + tdi + background
    if _qc_includes(4):
        wta = built(roles.get("wta_parcellations", []))
        if wta:
            # The stage also draws the target-level label maps; wait for the
            # ones this invocation builds, or a panel can be lost to a race.
            stages["wta_segmentation"] = (
                wta + built(roles.get("target_parcellation_evaluation", [])) + background
            )
    shell_table = f"{root}/dwi_summary/shells.tsv"
    if shell_table in planned:
        stages["dwi_shell_summary"] = [shell_table]
    return {stage: list(dict.fromkeys(paths)) for stage, paths in stages.items()}


def _qc_applicable_stages(wc):
    inputs = _qc_stage_inputs_all(wc)
    return [stage for stage in STAGE_ORDER if inputs[stage] or stage == "input_gradients"]


def _qc_stage_json_targets(wc):
    return [
        f"{wc.output_path}/{wc.subject}/qc/stages/{stage}.json"
        for stage in _qc_applicable_stages(wc)
    ]


def _qc_plan(wc):
    key = (str(wc.output_path), str(wc.subject))
    if key not in _QC_PLAN_CACHE:
        _QC_PLAN_CACHE[key] = _qc_compute_plan(wc)
    return _QC_PLAN_CACHE[key]


def _qc_compute_plan(wc):
    return build_qc_plan(
        subject=str(wc.subject),
        subject_root=Path(str(wc.output_path)) / str(wc.subject),
        config=config,
        input_manifest=INPUT_COHORT_MANIFEST.subject(wc.subject).as_dict(),
        expected_by_role=_subject_qc_expected_roles(wc),
        selected_targets=_subject_qc_selected_targets(wc),
        execution_scope=dict(EXECUTION_SCOPE_RECORD),
        stage_inputs={
            stage: paths
            for stage, paths in _qc_stage_inputs_all(wc).items()
            if paths or stage == "input_gradients"
        },
    )


onstart:
    # Persist each subject's QC plan before any job runs, so `neurosnake run`
    # can rebuild a complete report even when the workflow stops part-way.
    for _qc_subject in samples:
        try:
            write_qc_plan(_qc_plan(SimpleNamespace(output_path=output_path, subject=_qc_subject)))
        except Exception as _qc_error:  # never block execution on report bookkeeping
            print(f"NEUROSNAKE_QC_PLAN_WARNING: {type(_qc_error).__name__}: {_qc_error}")


rule qc_stage:
    """Visual and numeric QC evidence for one finished processing stage."""
    input:
        lambda wc: _qc_stage_inputs_all(wc)[wc.qc_stage],
    output:
        record="{output_path}/{subject}/qc/stages/{qc_stage}.json",
    wildcard_constraints:
        subject=r"[^/]+",
        qc_stage="|".join(STAGE_ORDER),
    params:
        plan=_qc_plan,
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource("qc_stage", "mem_mb", "medium", 8000) * attempt,
        runtime=lambda w, attempt: get_resource("qc_stage", "runtime", "medium", 60),
    run:
        record = build_stage_evidence(
            str(wildcards.qc_stage),
            subject_root=Path(str(wildcards.output_path)) / str(wildcards.subject),
            plan=params.plan,
            output=output.record,
        )
        enforce_stop_on_fail(record, config)


rule qc_tdi_mrtrix:
    """Additive streamline track-density image for the QC report (tckmap).

    Reads the sealed tractogram only; tractography producers are unchanged.
    """
    input:
        tck="{output_path}/{subject}/{tract_dir}/{tck_name}.tck",
        template="{output_path}/{subject}/masks/mean_b0.nii.gz",
    output:
        tdi="{output_path}/{subject}/qc/stages/tdi/{tract_dir}/{tck_name}_tdi.nii.gz",
    wildcard_constraints:
        subject=r"[^/]+",
        tract_dir=r"mrtrix_tract_(?:ct|st)/[^/]+",
        tck_name=r"[A-Za-z0-9_.-]+",
    params:
        env_file_setter=lambda w: config["singularity"].get("env_file_setter", ""),
    threads: lambda w: get_resource("qc_tdi_mrtrix", "threads", "medium", 4)
    resources:
        mem_mb=lambda w, attempt: get_resource("qc_tdi_mrtrix", "mem_mb", "medium", 8000) * attempt,
        runtime=lambda w, attempt: get_resource("qc_tdi_mrtrix", "runtime", "medium", 120),
    container: config["singularity"].get("mrtrix")
    shell:
        """
        source {params.env_file_setter} {threads}
        tckmap "{input.tck}" "{output.tdi}" -template "{input.template}" \
            -contrast tdi -nthreads {threads} -force
        """


rule build_subject_qc_report:
    input:
        selected=_subject_qc_selected_targets,
        route_evidence=_subject_qc_route_evidence,
        stage_evidence=_qc_stage_json_targets,
    output:
        report="{output_path}/{subject}/qc/subject-report/report.json",
        html="{output_path}/{subject}/qc/subject-report/index.html",
    params:
        expected_roles=_subject_qc_expected_roles,
        input_manifest=lambda w: INPUT_COHORT_MANIFEST.subject(w.subject).as_dict(),
        execution_scope=lambda w: dict(EXECUTION_SCOPE_RECORD),
        plan=_qc_plan,
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource("build_subject_qc_report", "mem_mb", "medium", 8000),
        runtime=lambda w, attempt: get_resource("build_subject_qc_report", "runtime", "medium", 60),
    run:
        build_subject_qc_report(
            subject=str(wildcards.subject),
            subject_root=Path(str(wildcards.output_path)) / str(wildcards.subject),
            config=config,
            input_manifest=params.input_manifest,
            expected_by_role=params.expected_roles,
            selected_targets=list(input.selected),
            execution_scope=params.execution_scope,
            report_json=output.report,
            report_html=output.html,
            plan=params.plan,
        )


rule gate_subject_qc:
    input:
        report="{output_path}/{subject}/qc/subject-report/report.json",
        html="{output_path}/{subject}/qc/subject-report/index.html",
    output:
        accepted="{output_path}/{subject}/qc/subject-report/qc.accepted.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("gate_subject_qc", "mem_mb", "light", 1000),
        runtime=lambda w: get_resource("gate_subject_qc", "runtime", "light", 5),
    run:
        gate_subject_qc(input.report, output.accepted)
