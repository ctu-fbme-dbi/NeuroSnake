"""Shared target-resolved parcellation outputs for FSL and MRtrix."""

from neurosnake.p3_maps import require_mrtrix_p3_competitive_mode
from neurosnake.fsl_provenance import resolve_probtrackx_map_inventory


def _fsl_target_parcellation_raw_maps(wc):
    selected_checkpoint = (
        checkpoints.run_weighted_single_target_prob_tractography_fsl_competitive
        if get_connectivity_weighting_for_wildcards(wc) is not None
        else checkpoints.run_single_target_prob_tractography_fsl_competitive
    )
    checkpoint_job = selected_checkpoint.get(
        output_path=wc.output_path,
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        alg=wc.alg,
        mode_suffix=wc.mode_suffix,
    )
    output_manifest = str(checkpoint_job.output.outputfiles)
    if not os.path.exists(output_manifest):
        # Snakemake's touch executor deliberately does not create missing
        # checkpoint outputs. During TOUCH_THEN_RUN reconciliation it still
        # marks that checkpoint as finished and immediately re-evaluates this
        # dynamic input function. Returning no dynamic maps lets the touch
        # pass skip the also-missing downstream directory; the following real
        # execution pass must produce and read the manifest normally.
        if workflow.touch:
            return []
        raise FileNotFoundError(output_manifest)

    return [
        str(path)
        for path in resolve_probtrackx_map_inventory(
            output_manifest,
            get_st_target_file_competitive(wc),
            os.path.dirname(output_manifest),
        )
    ]


def _target_parcellation_raw_maps(wc):
    if wc.engine == "fsl":
        return _fsl_target_parcellation_raw_maps(wc)
    if wc.engine == "mrtrix":
        if mrtrix_native_target_stop_enabled():
            if get_connectivity_weighting_for_wildcards(wc) not in {
                "unit",
                "path_length",
            }:
                raise ValueError(
                    "New MRtrix P3 target parcellation requires explicit "
                    "connectivity_weighting; historical v2 bundles are read-only."
                )
            require_mrtrix_p3_competitive_mode(
                get_mrtrix_mode_for_wildcards(wc)
            )
            return [get_mrtrix_native_target_stop_postanalysis_dir(wc, "st")]
        return get_mrtrix_target_nifti_paths(wc)
    raise ValueError(f"Unsupported target-parcellation engine: {wc.engine}")


def _target_parcellation_uses_current_p3(wc):
    return (
        wc.engine == "mrtrix"
        and mrtrix_native_target_stop_enabled()
        and get_connectivity_weighting_for_wildcards(wc)
        in {"unit", "path_length"}
    )


def _target_parcellation_p3_input(wc, value):
    if not _target_parcellation_uses_current_p3(wc):
        return []
    if value == "seal":
        return [get_mrtrix_p3_bundle_seal_path(wc, "st")]
    if value == "sources":
        return get_mrtrix_p3_source_paths(wc, "st")
    return [get_mrtrix_p3_audit_paths(wc, "st")[value]]


def _target_parcellation_p3_param(wc, value):
    if not _target_parcellation_uses_current_p3(wc):
        return [] if value == "roles" else {}
    if value == "roles":
        return get_mrtrix_p3_source_roles(wc, "st")
    if value == "contract":
        return get_mrtrix_p3_producer_contract(wc, "st")
    raise ValueError(f"Unsupported target-parcellation P3 parameter: {value}")


def _target_parcellation_fsl_receipts(wc):
    if wc.engine != "fsl":
        return []
    weighting = get_connectivity_weighting_for_wildcards(wc)
    if weighting not in {"unit", "path_length"}:
        return []
    mode = get_probtrackx_mode_for_wildcards(wc)
    if mode != "competitive":
        raise ValueError(
            "The current target-parcellation DAG supports only competitive FSL "
            "producer receipts."
        )
    return [_fsl_st_receipt_path(wc)]


def _target_parcellation_fsl_receipt_roles(wc):
    if not _target_parcellation_fsl_receipts(wc):
        return []
    return ["upstream:fsl_producer_receipt"]


rule convert_mrtrix_target_density_to_nifti:
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        density=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/"
            "density_{compartment}_{target_name}_seeded.mif"
        )
    output:
        nifti=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/target_nifti/"
            "{compartment}/{target_name}.nii.gz"
        )
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('convert_mrtrix_target_density_to_nifti', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('convert_mrtrix_target_density_to_nifti', 'runtime', 'light', 30)
    container: config['singularity'].get('mrtrix')
    shell:
        """
        source {params.env_file_setter} {threads}
        mkdir -p "$(dirname {output.nifti})"
        mrconvert {input.density} {output.nifti} -force -quiet
        """


rule build_connectivity_target_parcellation:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        raw_maps=_target_parcellation_raw_maps,
        seed=(
            "{output_path}/{subject}/masks_dwi/seed_masks/"
            "seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz"
        ),
        p3_seal=lambda w: _target_parcellation_p3_input(w, "seal"),
        p3_sources=lambda w: _target_parcellation_p3_input(w, "sources"),
        p3_union_violations=lambda w: _target_parcellation_p3_input(w, "union_violations"),
        p3_midline_violations=lambda w: _target_parcellation_p3_input(w, "midline_violations"),
        p3_union_info=lambda w: _target_parcellation_p3_input(w, "union_info"),
        p3_midline_info=lambda w: _target_parcellation_p3_input(w, "midline_info"),
        upstream_receipts=_target_parcellation_fsl_receipts,
    output:
        out_dir=directory(
            "{output_path}/{subject}/target_parcellation/"
            "{engine}/{hemisphere}_{alg}{mode_suffix}"
        )
    params:
        target_rows=get_target_parcellation_rows,
        mode=lambda w: _resolve_mode_from_suffix(w.mode_suffix),
        connectivity_weighting=lambda w: get_target_parcellation_weighting_for_wildcards(w.engine, w),
        raw_unit=lambda w: get_target_parcellation_raw_unit_for_wildcards(w.engine, w),
        random_seed=lambda w: config['random_seed'],
        p3_source_roles=lambda w: _target_parcellation_p3_param(w, "roles"),
        p3_producer_contract=lambda w: _target_parcellation_p3_param(w, "contract"),
        p3_implementation_root=lambda w: get_mrtrix_p3_implementation_root(),
        upstream_receipt_roles=_target_parcellation_fsl_receipt_roles,
        minimum_total_connectivity=lambda w: get_connectivity_parcellation_cfg().get("assignment", {}).get("minimum_total_connectivity", 0),
        minimum_dominant_probability=lambda w: get_connectivity_parcellation_cfg().get("assignment", {}).get("minimum_dominant_probability"),
        minimum_margin=lambda w: get_connectivity_parcellation_cfg().get("assignment", {}).get("minimum_margin"),
        tie_tolerance=lambda w: get_connectivity_parcellation_cfg().get("assignment", {}).get("tie_tolerance", 1e-7),
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('build_connectivity_target_parcellation', 'mem_mb', 'medium', 8000) * attempt,
        runtime=lambda w: get_resource('build_connectivity_target_parcellation', 'runtime', 'medium', 60)
    script:
        "../../scripts/build_target_parcellation.py"
