# merge_exclusions_ants takes precedence when output matches exclusion_in_DWI_ants.nii.gz
ruleorder: merge_exclusions_ants > mni2dwi_exclusion_ants


def _atropos_csf_selection_value(name, default):
    settings = config.get("pipeline_settings", {}).get("atropos_csf_selection", {})
    if settings is None:
        return default
    if not isinstance(settings, dict):
        raise ValueError(
            "pipeline_settings.atropos_csf_selection must be a mapping when set"
        )
    return settings.get(name, default)


def _atropos_ventricle_mask():
    value = _atropos_csf_selection_value("ventricle_mask", "interior_csf")
    if value not in ("interior_csf", "largest_component"):
        raise ValueError(
            "pipeline_settings.atropos_csf_selection.ventricle_mask must be "
            f"interior_csf or largest_component, not {value!r}"
        )
    return value

rule mni_to_t1_ants:
    input:
        t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
    params:
        mni2t1="{output_path}/{subject}/masks/MNI2T1_ants_",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter',''),
        fsl_masks_dir=config['fsl_templates']
    output:
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_ants_1Warp.nii.gz",
        mni2t1_i_warp="{output_path}/{subject}/masks/MNI2T1_ants_InverseWarped.nii.gz",
        mni2t1_affine="{output_path}/{subject}/masks/MNI2T1_ants_0GenericAffine.mat"
    threads: lambda w: get_resource('mni_to_t1_ants', 'threads', 'heavy', 20)
    resources:
        mem_mb=lambda w, attempt: get_resource('mni_to_t1_ants', 'mem_mb', 'heavy', 32000) * attempt,
        runtime=lambda w: get_resource('mni_to_t1_ants', 'runtime', 'heavy', 480)
    container: config['singularity'].get('ants')
    shell:
        """
            source {params.env_file_setter} {threads}
            antsRegistrationSyN.sh -d 3 -f {input.t1}\
             -m "{params.fsl_masks_dir}/MNI152_T1_1mm.nii.gz"\
             -o {params.mni2t1} -t s -n {threads} -e 42
        """

rule rigid_t1_2dwi_ants:
    input:
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
    params:
        warp_prefix="{output_path}/{subject}/masks_dwi/T12DWI_ants_",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        t12dwi_warp="{output_path}/{subject}/masks_dwi/T12DWI_ants_Warped.nii.gz",
        t12dwi_i_warp="{output_path}/{subject}/masks_dwi/T12DWI_ants_InverseWarped.nii.gz",
        t12dwi_affine="{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat"
    threads: lambda w: get_resource('rigid_t1_2dwi_ants', 'threads', 'medium', 12)
    resources:
        mem_mb=lambda w, attempt: get_resource('rigid_t1_2dwi_ants', 'mem_mb', 'medium', 24000) * attempt,
        runtime=lambda w: get_resource('rigid_t1_2dwi_ants', 'runtime', 'medium', 240)
    container: config['singularity'].get('ants')
    shell:
        """
            source {params.env_file_setter} {threads}
            antsRegistrationSyNQuick.sh -d 3\
             -f {input.mean_b0_nifti}\
             -m {input.t1}\
             -o {params.warp_prefix}\
             -t r -n {threads} -e 42
        """

rule segment_t1_atropos_ants:
    input:
        t1_n4="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        t1_extraction_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
    params:
        output_prefix="{output_path}/{subject}/masks/post",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        segmentation="{output_path}/{subject}/masks/seg_ants.nii.gz",
        posterior01="{output_path}/{subject}/masks/post01.nii.gz",
        posterior02="{output_path}/{subject}/masks/post02.nii.gz",
        posterior03="{output_path}/{subject}/masks/post03.nii.gz",
    container: config['singularity'].get('ants')
    threads: lambda w: get_resource('remove_ventricular_atrophy_ants', 'threads', 'default', 10)
    resources:
        mem_mb=lambda w, attempt: get_resource('remove_ventricular_atrophy_ants', 'mem_mb', 'default', 20000) * attempt,
        runtime=lambda w: get_resource('remove_ventricular_atrophy_ants', 'runtime', 'default', 300)
    shell:
        """
            source {params.env_file_setter} {threads}
            Atropos -d 3 -a {input.t1_n4} -x {input.t1_extraction_mask}\
             -i Kmeans[3] -c [5,0.0001] -m [0.2,1x1x1] -o [{output.segmentation},{params.output_prefix}%02d.nii.gz]
        """


rule remove_ventricular_atrophy_ants:
    input:
        t1_n4="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        t1_extraction_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
        posterior01="{output_path}/{subject}/masks/post01.nii.gz",
        posterior02="{output_path}/{subject}/masks/post02.nii.gz",
        posterior03="{output_path}/{subject}/masks/post03.nii.gz",
    params:
        python=sys.executable,
        selector=str(PROJECT_ROOT / "workflow/scripts/select_atropos_csf.py"),
        ventricle_mask=lambda w: _atropos_ventricle_mask(),
        posterior_threshold=lambda w: _atropos_csf_selection_value("posterior_threshold", 0.55),
        intensity_tie_fraction=lambda w: _atropos_csf_selection_value("intensity_tie_fraction", 0.03),
        warn_min_intensity_separation_fraction=lambda w: _atropos_csf_selection_value("warn_min_intensity_separation_fraction", 0.05),
        warn_min_csf_fraction=lambda w: _atropos_csf_selection_value("warn_min_csf_fraction", 0.005),
        warn_max_csf_fraction=lambda w: _atropos_csf_selection_value("warn_max_csf_fraction", 0.50),
        warn_max_component_fraction=lambda w: _atropos_csf_selection_value("warn_max_component_fraction", 0.20),
        fail_min_class_voxels=lambda w: _atropos_csf_selection_value("fail_min_class_voxels", 32),
        fail_min_ventricle_voxels=lambda w: _atropos_csf_selection_value("fail_min_ventricle_voxels", 8),
        fail_min_spatial_score_margin=lambda w: _atropos_csf_selection_value("fail_min_spatial_score_margin", 0.02),
    output:
        csf_posterior="{output_path}/{subject}/masks/CSF_posterior_ants.nii.gz",
        thresholded_csf="{output_path}/{subject}/masks/CSF_bin.nii.gz",
        brain_interior="{output_path}/{subject}/masks/brain_interior.nii.gz",
        csf_interior="{output_path}/{subject}/masks/CSF_interior.nii.gz",
        vent_T1="{output_path}/{subject}/masks/vent_T1.nii.gz",
        qc="{output_path}/{subject}/masks/Atropos_CSF_selection.json",
    log:
        "{output_path}/{subject}/masks/Atropos_CSF_selection.log"
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('select_atropos_csf_ants', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('select_atropos_csf_ants', 'runtime', 'light', 30)
    shell:
        """
            {params.python:q} {params.selector:q} \
                --t1 {input.t1_n4:q} \
                --brain-mask {input.t1_extraction_mask:q} \
                --posteriors {input.posterior01:q} {input.posterior02:q} {input.posterior03:q} \
                --csf-posterior-output {output.csf_posterior:q} \
                --csf-binary-output {output.thresholded_csf:q} \
                --brain-interior-output {output.brain_interior:q} \
                --csf-interior-output {output.csf_interior:q} \
                --ventricle-output {output.vent_T1:q} \
                --qc-output {output.qc:q} \
                --ventricle-mask {params.ventricle_mask:q} \
                --posterior-threshold {params.posterior_threshold} \
                --intensity-tie-fraction {params.intensity_tie_fraction} \
                --warn-min-intensity-separation-fraction {params.warn_min_intensity_separation_fraction} \
                --warn-min-csf-fraction {params.warn_min_csf_fraction} \
                --warn-max-csf-fraction {params.warn_max_csf_fraction} \
                --warn-max-component-fraction {params.warn_max_component_fraction} \
                --fail-min-class-voxels {params.fail_min_class_voxels} \
                --fail-min-ventricle-voxels {params.fail_min_ventricle_voxels} \
                --fail-min-spatial-score-margin {params.fail_min_spatial_score_margin} \
                > {log:q} 2>&1
        """


rule vent_atrophy_T12DWI_ants:
    input:
        vent_T1="{output_path}/{subject}/masks/vent_T1.nii.gz",
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        t1_to_dwi_affine="{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        vent_in_dwi="{output_path}/{subject}/masks_dwi/vent_in_DWI_ants.nii.gz",
    container: config['singularity'].get('ants')
    threads: lambda w: get_resource('vent_atrophy_T12DWI_ants', 'threads', 'light', 2)
    shell:
        """
            source {params.env_file_setter} {threads}
            antsApplyTransforms -d 3 \
            -i {input.vent_T1} \
            -r {input.mean_b0_nifti} \
            -o {output.vent_in_dwi} \
            --interpolation NearestNeighbor \
            -t {input.t1_to_dwi_affine}
        """

rule vent_atrophy_T12DWI_ants_threshold:
    input:
        vent_in_dwi="{output_path}/{subject}/masks_dwi/vent_in_DWI_ants.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        vent_in_dwi_thr="{output_path}/{subject}/masks_dwi/vent_in_DWI_ants_thr.nii.gz"
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('vent_atrophy_T12DWI_ants_threshold', 'threads', 'light', 1)
    shell:
        """
            source {params.env_file_setter} {threads}
            fslmaths {input.vent_in_dwi} -thr 0.5 -bin {output.vent_in_dwi_thr}
        """

rule mni2dwi_seeds_ants:
    input:
        seed= lambda wildcards: get_mask_path(config['masks']['path'],path=config['masks'][wildcards.hemisphere]['seed_mask']['path']),
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t1_to_dwi_affine="{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
        vent_in_dwi_thr="{output_path}/{subject}/masks_dwi/vent_in_DWI_ants_thr.nii.gz",
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_ants_1Warp.nii.gz",
        mni2t1_affine="{output_path}/{subject}/masks/MNI2T1_ants_0GenericAffine.mat"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        registered="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_ants.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_ants_thr.nii.gz",
        inverse="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_ants_prep.nii.gz", # for multiplication
        corrected="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_ants_corrected.nii.gz"
    container: config['singularity'].get('ants')
    threads: lambda w: get_resource('seed_mni2dwi_ants', 'threads', 'light', 2)
    shell:
        """
            source {params.env_file_setter} {threads}
            antsApplyTransforms -d 3 \
                -i {input.seed} \
                -r {input.mean_b0_nifti} \
                -o {output.registered} \
                -n NearestNeighbor \
                -t {input.t1_to_dwi_affine} \
                -t {input.mni2t1_warp} \
                -t {input.mni2t1_affine}

            ThresholdImage 3 {output.registered} {output.thresholded} 0.5 1 1 0
            ThresholdImage 3 {input.vent_in_dwi_thr} {output.inverse} 0 0 1 0
            ImageMath 3 {output.corrected} m {output.thresholded} {output.inverse}
        """

rule mni2dwi_targets_ants:
    input:
        target= lambda wildcards: get_mask_path(config['masks']['path'],path=config['masks'][wildcards.hemisphere]['target_mask_dir'][wildcards.compartment]['path'],
             filename=wildcards.name+".nii.gz"),
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t1_to_dwi_affine="{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_ants_1Warp.nii.gz",
        mni2t1_affine="{output_path}/{subject}/masks/MNI2T1_ants_0GenericAffine.mat",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        registered="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_ants.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_ants_thr.nii.gz",
    container: config['singularity'].get('ants')
    threads: lambda w: get_resource('target_to_DWI_ants', 'threads', 'light', 2)
    shell:
        """
            source {params.env_file_setter} {threads}
            antsApplyTransforms -d 3 \
                -i {input.target} \
                -r {input.mean_b0_nifti} \
                -o {output.registered} \
                -n NearestNeighbor \
                -t {input.t1_to_dwi_affine} \
                -t {input.mni2t1_warp} \
                -t {input.mni2t1_affine}

            ThresholdImage 3 {output.registered} {output.thresholded} 0.5 1 1 0
        """

rule mni2dwi_exclusion_ants:
    input:
        exclusion=get_exclusion_source_nifti_for_registration,
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t1_to_dwi_affine="{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_ants_1Warp.nii.gz",
        mni2t1_affine="{output_path}/{subject}/masks/MNI2T1_ants_0GenericAffine.mat",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        registered="{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_in_DWI_ants.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_in_DWI_ants_thr.nii.gz",
    container: config['singularity'].get('ants')
    threads: lambda w: get_resource('exclusion_to_DWI_ants', 'threads', 'light', 2)
    shell:
        """
            antsApplyTransforms -d 3 \
                -i {input.exclusion} \
                -r {input.mean_b0_nifti} \
                -o {output.registered} \
                -n NearestNeighbor \
                -t {input.t1_to_dwi_affine} \
                -t {input.mni2t1_warp} \
                -t {input.mni2t1_affine}

            ThresholdImage 3 {output.registered} {output.thresholded} 0.5 1 1 0
        """

rule merge_exclusions_ants:
    input:
        masks=lambda wc: find_exclusion_masks(wc, alg_override="ants"),  # registered + thresholded masks
        reference=get_exclusion_zero_reference
    output:
        merged="{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_ants.nii.gz"
    container: config['singularity'].get('fsl')
    threads: 1
    shell:
        '''
            set -e
            shopt -s nullglob
            mkdir -p "$(dirname "{output.merged}")"
            files=({input.masks})
            N=${{#files[@]}}
            if [ "$N" -eq 0 ]; then
                fslmaths {input.reference} -mul 0 {output.merged}
            elif [ "$N" -eq 1 ]; then
                imcp "${{files[0]}}" {output.merged}
            else
                tmp="{output.merged}.tmp.nii.gz"
                first="${{files[0]}}"
                cmd=(fslmaths "$first")
                for ((i=1;i<N;i++)); do cmd+=(-add "${{files[i]}}"); done
                cmd+=("$tmp"); "${{cmd[@]}}"
                fslmaths "$tmp" -bin {output.merged}
                imrm "$tmp" || true
            fi
        '''

rule b0_brain_mask_ants:
    input:
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t1_brain_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
        t1_to_dwi_affine="{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        mean_b0_brain_mask="{output_path}/{subject}/masks/mean_b0_brain_mask_ants.nii.gz",
    container: config['singularity'].get('ants')
    threads: lambda w: get_resource('b0_brain_mask_ants', 'threads', 'light', 2)
    shell:
        """
            source {params.env_file_setter} {threads}
            antsApplyTransforms -d 3 \
                -i {input.t1_brain_mask} \
                -r {input.mean_b0_nifti} \
                -o {output.mean_b0_brain_mask} \
                -n NearestNeighbor \
                -t {input.t1_to_dwi_affine}
        """
