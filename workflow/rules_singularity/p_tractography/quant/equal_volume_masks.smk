# compartment_quant / equal_volume_masks — Waugh 2022 (PMID 34800665).
#
# Per compartment, among voxels whose connection probability clears the floor,
# keep the top-N by probability so striosome and matrix masks are ~equal volume
# (removing probtrackx's target-size bias for any downstream quantitative
# comparison). Additive; consumes existing declared tractography outputs and
# writes new masks under a parallel *_equalvol/ directory.

rule equal_volume_mask_fsl_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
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
        ev=lambda w: get_cq_equalvol_params(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        mask="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_equalvol/{hemisphere}_{compartment}_{alg}{mode_suffix}_equalvol_mask.nii.gz",
        info="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_equalvol/{hemisphere}_{compartment}_{alg}{mode_suffix}_equalvol_info.tsv",
    threads: lambda w: get_resource('equal_volume_masks', 'threads', 'light', 4)
    container: config['singularity'].get('fsl')
    run:
        source_identity = _validate_cq_fsl_rule_inputs(
            input,
            params.compartments,
            params.connectivity_weighting,
            wildcards,
        )
        _equal_volume_mask_fsl(
            shell,
            list(input.raw_maps),
            params.compartments,
            wildcards.compartment,
            params.ev,
            wildcards,
            output,
            source_manifest=str(input.source_manifest),
            connectivity_weighting=params.connectivity_weighting,
            source_identity=source_identity,
        )


rule equal_volume_mask_mrtrix_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        target_map=_cq_mrtrix_legacy_target_map,
        density_seeded=_cq_mrtrix_legacy_density_inputs,
        raw_maps=_cq_mrtrix_weighted_raw_inputs,
        derived_maps=_cq_mrtrix_weighted_derived_inputs,
        source_seal=_cq_mrtrix_weighted_seal,
        source_manifest=_cq_mrtrix_weighted_manifest,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    params:
        compartments=lambda w: get_configured_compartments(),
        ev=lambda w: get_cq_equalvol_params(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        mask="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_equalvol/{hemisphere}_{compartment}_{alg}{mode_suffix}_equalvol_mask.mif",
        info="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_equalvol/{hemisphere}_{compartment}_{alg}{mode_suffix}_equalvol_info.tsv",
    threads: lambda w: get_resource('equal_volume_masks', 'threads', 'light', 4)
    container: config['singularity'].get('mrtrix')
    run:
        _equal_volume_mask_mrtrix(
            shell,
            str(input.target_map),
            list(input.density_seeded),
            params.compartments,
            wildcards.compartment,
            params.ev,
            wildcards,
            output,
            raw_maps=list(input.raw_maps),
            derived_maps=list(input.derived_maps),
            source_manifest=str(input.source_manifest),
            connectivity_weighting=params.connectivity_weighting,
        )
