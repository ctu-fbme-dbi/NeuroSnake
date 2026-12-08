# compartment_quant / ratio_qc — Waugh 2022 (PMID 34800665) sanity gate.
#
# Computes the matrix:striosome voxel-count ratio of a compartment indexed-voxels
# map and compares it to the ~85:15 histological expectation. An implausibly
# large striosome means the parcellation is noise/registration-driven, not
# connectivity-driven — this turns that silent failure into a visible QC row.
#
# Additive: reads an already-produced indexed map (WTA by default, or the _tail
# map from classify_tail when source: tail) and writes only a new TSV.
# Index convention: 1 = striosome, 2 = matrix.

rule compartment_ratio_qc_fsl_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        indexed=lambda w: get_cq_ratio_qc_source_map("fsl", w),
        raw_maps=get_all_compartment_raw_outputs_ct,
        source_ratio_maps=_cq_fsl_weighted_ratio_inputs,
        source_voxel_maps=_cq_fsl_weighted_voxel_inputs,
        source_indexed=_cq_fsl_weighted_indexed_input,
        source_manifest=_cq_fsl_weighted_manifest,
        source_bundle=_cq_fsl_weighted_bundle,
        source_receipts=_cq_fsl_weighted_receipts,
        source_raw_receipts=_cq_fsl_weighted_raw_receipts,
    params:
        qc=lambda w: get_cq_ratio_qc_params(),
        compartments=lambda w: get_configured_compartments(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        tsv="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/compartment_ratio_qc.tsv",
    threads: lambda w: get_resource('compartment_ratio_qc', 'threads', 'light', 2)
    container: config['singularity'].get('fsl')
    run:
        source_identity = _validate_cq_fsl_rule_inputs(
            input,
            params.compartments,
            params.connectivity_weighting,
            wildcards,
        )
        _write_ratio_qc(
            shell,
            str(input.indexed),
            str(output.tsv),
            params.qc,
            wildcards,
            "fsl",
            source_identity=source_identity,
        )


rule compartment_ratio_qc_mrtrix_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        indexed=lambda w: get_cq_ratio_qc_source_map("mrtrix", w),
        raw_maps=_cq_mrtrix_weighted_raw_inputs,
        derived_maps=_cq_mrtrix_weighted_derived_inputs,
        source_seal=_cq_mrtrix_weighted_seal,
        source_manifest=_cq_mrtrix_weighted_manifest,
    params:
        qc=lambda w: get_cq_ratio_qc_params(),
        compartments=lambda w: get_configured_compartments(),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
    output:
        tsv="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/compartment_ratio_qc.tsv",
    threads: lambda w: get_resource('compartment_ratio_qc', 'threads', 'light', 2)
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
        _write_ratio_qc(
            shell,
            str(input.indexed),
            str(output.tsv),
            params.qc,
            wildcards,
            "mrtrix",
            source_identity=source_identity,
        )
