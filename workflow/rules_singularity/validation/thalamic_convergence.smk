"""Independent FreeSurfer/connectivity convergence analysis in native DWI space."""


def _mapped_thalamic_reference_input(wc):
    return (
        f"{wc.output_path}/{wc.subject}/validation/thalamic_nuclei/"
        f"common_space/dwi/{wc.alg}/thalamic_nuclei_labels.nii.gz"
    )


def _thalamic_convergence_result_dirs(wc):
    return [
        (
            f"{wc.output_path}/{wc.subject}/validation/thalamic_nuclei/"
            f"convergence/{spec['engine']}/{hemisphere}_{spec['mask_alg']}"
            f"{spec['mode_suffix']}"
        )
        for spec in get_wta_tractography_specs()
        if spec["engine"] in get_thalamic_convergence_engines()
        and spec["mask_alg"] in get_thalamic_convergence_backends()
        and spec["target_type"] == "single"
        and spec["mode"] == "competitive"
        for hemisphere in config["pipeline_settings"].get(
            "hemispheres", ["left", "right"]
        )
    ]


def _thalamic_target_parcellation_dirs(wc):
    return [
        (
            f"{wc.output_path}/{wc.subject}/target_parcellation/"
            f"{spec['engine']}/{hemisphere}_{spec['mask_alg']}"
            f"{spec['mode_suffix']}"
        )
        for spec in get_wta_tractography_specs()
        if spec["engine"] in get_thalamic_convergence_engines()
        and spec["mask_alg"] in get_thalamic_convergence_backends()
        and spec["target_type"] == "single"
        and spec["mode"] == "competitive"
        for hemisphere in config["pipeline_settings"].get(
            "hemispheres", ["left", "right"]
        )
    ]


rule resample_thalamic_reference_to_pipeline_t1:
    input:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/freesurfer_t1/"
            "thalamic_nuclei_labels_fsvoxel.nii.gz"
        ),
        reference="{output_path}/{subject}/masks/T1_debiased.nii.gz",
    output:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/common_space/t1/"
            "thalamic_nuclei_labels.nii.gz"
        )
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('resample_thalamic_reference_to_pipeline_t1', 'mem_mb', 'medium', 8000) * attempt,
        runtime=lambda w: get_resource('resample_thalamic_reference_to_pipeline_t1', 'runtime', 'medium', 30)
    script:
        "../../scripts/resample_thalamic_reference.py"


rule map_thalamic_reference_t1_to_dwi_ants:
    input:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/common_space/t1/"
            "thalamic_nuclei_labels.nii.gz"
        ),
        reference="{output_path}/{subject}/masks/mean_b0.nii.gz",
        transform="{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
    output:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/common_space/dwi/ants/"
            "thalamic_nuclei_labels.nii.gz"
        )
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('map_thalamic_reference_t1_to_dwi_ants', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('map_thalamic_reference_t1_to_dwi_ants', 'runtime', 'light', 30)
    container: config['singularity'].get('ants')
    shell:
        """
        mkdir -p "$(dirname {output.labels})"
        antsApplyTransforms -d 3 -i {input.labels} -r {input.reference} \
          -o {output.labels} --interpolation GenericLabel -t {input.transform}
        """


rule map_thalamic_reference_t1_to_dwi_fsl:
    input:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/common_space/t1/"
            "thalamic_nuclei_labels.nii.gz"
        ),
        reference="{output_path}/{subject}/masks/mean_b0.nii.gz",
        transform="{output_path}/{subject}/masks_dwi/T12DWI_fsl.mat",
    output:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/common_space/dwi/fsl/"
            "thalamic_nuclei_labels.nii.gz"
        )
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('map_thalamic_reference_t1_to_dwi_fsl', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('map_thalamic_reference_t1_to_dwi_fsl', 'runtime', 'light', 30)
    container: config['singularity'].get('fsl')
    shell:
        """
        mkdir -p "$(dirname {output.labels})"
        flirt -in {input.labels} -ref {input.reference} -applyxfm \
          -init {input.transform} -interp nearestneighbour -out {output.labels}
        """


rule map_thalamic_reference_t1_to_dwi_fs:
    input:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/common_space/t1/"
            "thalamic_nuclei_labels.nii.gz"
        ),
        transform="{output_path}/{subject}/masks_dwi/T12DWI_fs.lta",
    output:
        labels=(
            "{output_path}/{subject}/validation/thalamic_nuclei/common_space/dwi/fs/"
            "thalamic_nuclei_labels.nii.gz"
        )
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('map_thalamic_reference_t1_to_dwi_fs', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('map_thalamic_reference_t1_to_dwi_fs', 'runtime', 'light', 30)
    container: config['singularity'].get('freesurfer_fsl_ants')
    shell:
        """
        mkdir -p "$(dirname {output.labels})"
        mri_synthmorph apply -m nearest {input.transform} {input.labels} {output.labels}
        """


rule analyze_thalamic_freesurfer_convergence:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        reference_labels=_mapped_thalamic_reference_input,
        reference_manifest=(
            "{output_path}/{subject}/validation/thalamic_nuclei/freesurfer_t1/"
            "thalamic_nuclei_label_manifest.tsv"
        ),
        target_parcellation=(
            "{output_path}/{subject}/target_parcellation/{engine}/"
            "{hemisphere}_{alg}{mode_suffix}"
        ),
        mapping=lambda w: get_thalamic_convergence_mapping_file(),
    output:
        out_dir=directory(
            "{output_path}/{subject}/validation/thalamic_nuclei/convergence/{engine}/"
            "{hemisphere}_{alg}{mode_suffix}"
        )
    params:
        mode=lambda w: _resolve_mode_from_suffix(w.mode_suffix),
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w),
        minimum_nucleus_voxels=lambda w: get_thalamic_convergence_cfg().get("minimum_nucleus_voxels", 10),
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('analyze_thalamic_freesurfer_convergence', 'mem_mb', 'medium', 8000) * attempt,
        runtime=lambda w: get_resource('analyze_thalamic_freesurfer_convergence', 'runtime', 'medium', 60)
    script:
        "../../scripts/analyze_thalamic_convergence.py"


rule build_thalamic_validation_bundle:
    input:
        reference=(
            "{output_path}/{subject}/validation/thalamic_nuclei/freesurfer_t1"
        ),
        convergence=_thalamic_convergence_result_dirs,
        target_parcellations=_thalamic_target_parcellation_dirs,
        underlays=[
            "{output_path}/{subject}/masks/T1_debiased.nii.gz",
            "{output_path}/{subject}/masks/mean_b0.nii.gz",
        ],
    output:
        out_dir=directory(
            "{output_path}/{subject}/validation/thalamic_nuclei/reduced_bundle"
        )
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('build_thalamic_validation_bundle', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('build_thalamic_validation_bundle', 'runtime', 'medium', 120)
    script:
        "../../scripts/build_thalamic_validation_bundle.py"
