# compartment_quant / classify_tail — Waugh 2022 (PMID 34800665) classifier.
#
# Alternative to the pipeline's competitive winner-take-all: keep only voxels
# whose connectivity ratio to a compartment ("probability of connection") is in
# the confident tail (absolute >= threshold, or >= mean + k*SD of the seed's
# ratio distribution). Writes a PARALLEL `_tail` indexed map alongside the
# untouched WTA map, so both classifications coexist for comparison.
#
# Additive: consumes only declared outputs of the existing tractography rules.
# FSL always supplies its per-compartment raw maps. Explicitly weighted MRtrix
# supplies the combined P3 compartment raw maps and their manifest; omitted-key
# legacy runs retain per-target SIFT2 density aggregation. Index 1 = striosome,
# 2 = matrix.


def _cq_mrtrix_has_explicit_weighting(wc):
    return get_connectivity_weighting_for_wildcards(wc) in {
        "unit",
        "path_length",
    }


def _cq_mrtrix_legacy_target_map(wc):
    return [] if _cq_mrtrix_has_explicit_weighting(wc) else get_mrtrix_competitive_ct_target_map(wc)


def _cq_mrtrix_legacy_density_inputs(wc):
    return [] if _cq_mrtrix_has_explicit_weighting(wc) else _get_competitive_ct_density_seeded_inputs(wc)


def _cq_mrtrix_weighted_raw_inputs(wc):
    return get_mrtrix_competitive_compartment_raw_paths_ct(wc) if _cq_mrtrix_has_explicit_weighting(wc) else []


def _cq_mrtrix_weighted_derived_inputs(wc):
    if not _cq_mrtrix_has_explicit_weighting(wc):
        return []
    paths = []
    for compartment in get_configured_compartments():
        paths.extend(
            (
                get_mrtrix_competitive_compartment_ratio_path(
                    wc, "ct", compartment
                ),
                get_mrtrix_competitive_compartment_voxels_path(
                    wc, "ct", compartment
                ),
            )
        )
    paths.extend(
        (
            get_mrtrix_competitive_indexed_voxels_path(wc, "ct"),
            get_mrtrix_competitive_density_total_path(wc, "ct"),
            get_mrtrix_competitive_dominant_ratio_path(wc, "ct"),
            get_mrtrix_competitive_wta_max_path(wc, "ct"),
        )
    )
    return paths


def _cq_mrtrix_weighted_seal(wc):
    if not _cq_mrtrix_has_explicit_weighting(wc):
        return []
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, "ct"),
        P3_BUNDLE_SEAL_FILENAME,
    )


def _cq_mrtrix_weighted_manifest(wc):
    return get_mrtrix_competitive_manifest_path(wc, "ct") if _cq_mrtrix_has_explicit_weighting(wc) else []

rule classify_tail_fsl_ct:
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
        p=lambda w: get_cq_classification_params(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        indexed="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_compartments_indexed_voxels_tail.nii.gz",
        manifest="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest_tail.tsv",
    threads: lambda w: get_resource('classify_tail', 'threads', 'light', 4)
    container: config['singularity'].get('fsl')
    run:
        source_identity = _validate_cq_fsl_rule_inputs(
            input,
            params.compartments,
            params.connectivity_weighting,
            wildcards,
        )
        _classify_tail_fsl(
            shell,
            list(input.raw_maps),
            params.compartments,
            params.p,
            wildcards,
            output,
            source_manifest=str(input.source_manifest),
            connectivity_weighting=params.connectivity_weighting,
            source_identity=source_identity,
        )


rule classify_tail_mrtrix_ct:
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
        p=lambda w: get_cq_classification_params(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        indexed="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_compartments_indexed_voxels_tail.mif",
        manifest="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest_tail.tsv",
    threads: lambda w: get_resource('classify_tail', 'threads', 'light', 4)
    container: config['singularity'].get('mrtrix')
    run:
        _classify_tail_mrtrix(
            shell,
            str(input.target_map),
            list(input.density_seeded),
            str(input.seed_mif),
            params.compartments,
            params.p,
            wildcards,
            output,
            raw_maps=list(input.raw_maps),
            derived_maps=list(input.derived_maps),
            source_manifest=str(input.source_manifest),
            connectivity_weighting=params.connectivity_weighting,
        )
