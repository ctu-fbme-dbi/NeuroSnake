# compartment_quant / microstructure — mean FA/MD per equal-volume compartment.
#
# Additive: reads the FA/MD tensor maps (tensor_fit) and each compartment's
# equal-volume mask, writes one TSV per method. Runs in the fsl-enabled mrtrix
# container so mrstats can read NIfTI (FSL-engine) or MIF (MRtrix-engine) masks.

rule compartment_microstructure_fsl_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        fa=lambda w: cq_tensor_map(w, "FA"),
        md=lambda w: cq_tensor_map(w, "MD"),
        masks=lambda w: cq_equalvol_masks_for_wildcards("fsl", w),
        raw_maps=get_all_compartment_raw_outputs_ct,
        source_ratio_maps=_cq_fsl_weighted_ratio_inputs,
        source_voxel_maps=_cq_fsl_weighted_voxel_inputs,
        source_indexed=_cq_fsl_weighted_indexed_input,
        source_manifest=_cq_fsl_weighted_manifest,
        source_bundle=_cq_fsl_weighted_bundle,
        source_receipts=_cq_fsl_weighted_receipts,
        source_raw_receipts=_cq_fsl_weighted_raw_receipts,
    params:
        compartments=lambda w: get_configured_compartments(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        tsv="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_equalvol/compartment_microstructure.tsv",
    threads: lambda w: get_resource('compartment_microstructure', 'threads', 'light', 2)
    container: config['singularity'].get('mrtrix')
    run:
        source_identity = _validate_cq_fsl_rule_inputs(
            input,
            params.compartments,
            params.connectivity_weighting,
            wildcards,
        )
        _write_microstructure(
            shell,
            str(input.fa),
            str(input.md),
            list(input.masks),
            params.compartments,
            wildcards,
            "fsl",
            output.tsv,
            source_identity=source_identity,
        )


rule compartment_microstructure_mrtrix_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        fa=lambda w: cq_tensor_map(w, "FA"),
        md=lambda w: cq_tensor_map(w, "MD"),
        masks=lambda w: cq_equalvol_masks_for_wildcards("mrtrix", w),
        raw_maps=_cq_mrtrix_weighted_raw_inputs,
        derived_maps=_cq_mrtrix_weighted_derived_inputs,
        source_seal=_cq_mrtrix_weighted_seal,
        source_manifest=_cq_mrtrix_weighted_manifest,
    params:
        compartments=lambda w: get_configured_compartments(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        tsv="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_equalvol/compartment_microstructure.tsv",
    threads: lambda w: get_resource('compartment_microstructure', 'threads', 'light', 2)
    container: config['singularity'].get('mrtrix')
    run:
        source_identity = None
        if params.connectivity_weighting:
            source_identity = _validate_cq_mrtrix_weighted_sources(
                str(input.source_manifest),
                list(input.raw_maps),
                list(input.derived_maps),
                params.compartments,
                params.connectivity_weighting,
                _cq_p3_artifact_identity(wildcards),
            )
        _write_microstructure(
            shell,
            str(input.fa),
            str(input.md),
            list(input.masks),
            params.compartments,
            wildcards,
            "mrtrix",
            output.tsv,
            source_identity=source_identity,
        )
