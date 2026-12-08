def get_t1_brain_extraction_method():
    """
    Select T1 brain-extraction backend used for T1_BE_* products.
    Options: ants | synthstrip | fsl | provided
    """
    method = str(
        config.get("pipeline_settings", {}).get("t1_brain_extraction", "ants")
    ).strip().lower()
    if method not in {"ants", "synthstrip", "fsl", "provided"}:
        raise ValueError(
            f"Invalid pipeline_settings.t1_brain_extraction={method!r}. "
            "Expected ants, synthstrip, fsl, or provided."
        )
    return method


def get_synthstrip_container():
    return config.get("singularity", {}).get(
        "synthstrip",
        "docker://freesurfer/synthstrip:latest",
    )


rule t1_mif_to_nifti_mri3:
    input:
        t1_mif="{output_path}/{subject}/mifs/T1.mif",
    output:
        t1_nifti="{output_path}/{subject}/masks/T1.nii.gz"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('mrtrix')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mrconvert {input.t1_mif} {output.t1_nifti} -force
        """

rule t1_brain_extraction_fsl:
    input:
        t1_nifti="{output_path}/{subject}/masks/T1.nii.gz",
    output:
        t1_brain="{output_path}/{subject}/masks/T1_brain_fsl.nii.gz",
        t1_brain_mask="{output_path}/{subject}/masks/T1_brain_fsl_mask.nii.gz"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('fsl')
    threads: 5
    shell:
        """
            source {params.env_file_setter} {threads}
            bet {input.t1_nifti} {output.t1_brain} -f 0.3 -m -B -R
        """

rule t1_ventriculars_fsl:
    input:
        t1_brain_seg="{output_path}/{subject}/masks/T1_fsl_brain_seg_0.nii.gz",
        t12dwi_mat = "{output_path}/{subject}/masks_dwi/T12DWI_fsl.mat",
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        t1_flirted="{output_path}/{subject}/masks_dwi/T1_fsl_brain_seg_0_in_DWI_fsl.nii.gz",
        t1_flirted_thr="{output_path}/{subject}/masks_dwi/ventriculars_in_DWI_fsl_thr.nii.gz",
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('remove_ventricular_atrophy_fsl', 'threads', 'heavy', 15)
    resources:
        mem_mb=lambda w, attempt: get_resource('remove_ventricular_atrophy_fsl', 'mem_mb', 'heavy', 20000) * attempt,
        runtime=lambda w: get_resource('remove_ventricular_atrophy_fsl', 'runtime', 'heavy', 240)
    shell:
        """
            source {params.env_file_setter} {threads}
            flirt -in {input.t1_brain_seg}\
             -applyxfm -init {input.t12dwi_mat}\
             -ref {input.mean_b0_nifti} -interp nearestneighbour\
             -out {output.t1_flirted}

            fslmaths {output.t1_flirted} -thr 0.5 -bin {output.t1_flirted_thr}
        """


rule t1_bias_correction_ants:
    input:
        t1_nifti="{output_path}/{subject}/masks/T1.nii.gz",
    output:
        t1_unbiased_nifti="{output_path}/{subject}/masks/T1_deb.nii.gz"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('ants')
    threads: 8
    shell:
        """
            source {params.env_file_setter} {threads}
            N4BiasFieldCorrection -d 3 -i {input.t1_nifti} -o {output.t1_unbiased_nifti}
        """

if get_t1_brain_extraction_method() == "ants":
    rule t1_brain_extraction_ants:
        input:
            t1_unbiased_nifti="{output_path}/{subject}/masks/T1_deb.nii.gz",
            brain_template_mask=Path(config['oasis_brain_masks_ants']) / Path("T_template0.nii.gz"),
            brain_template_prob_mask=Path(config['oasis_brain_masks_ants']) / Path("T_template0_BrainCerebellumProbabilityMask.nii.gz"),
        params:
            brain_extraction_prefix="{output_path}/{subject}/masks/T1_BE_",
            env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
        output:
            t1_brain_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
            t1_brain="{output_path}/{subject}/masks/T1_BE_BrainExtractionBrain.nii.gz"
        container: config['singularity'].get('ants')
        threads: 20
        shell:
            """
                antsBrainExtraction.sh -d 3\
                 -a {input.t1_unbiased_nifti}\
                 -e {input.brain_template_mask}\
                 -m {input.brain_template_prob_mask}\
                 -o {params.brain_extraction_prefix}
            """

elif get_t1_brain_extraction_method() == "provided":
    # `t1_brain_extraction: provided` uses an existing binary brain mask on the
    # input T1 grid instead of a brain-extraction tool. The demo phantom uses it:
    # antsBrainExtraction.sh gives a different mask on its synthetic T1 from run
    # to run, which moved the registered seed. fslmaths refuses a mask whose
    # dimensions differ from the T1. The other options leave this rule
    # undefined, so their job graphs do not change.
    rule t1_brain_extraction_ants:
        input:
            t1_unbiased_nifti="{output_path}/{subject}/masks/T1_deb.nii.gz",
            provided_mask=config["pipeline_settings"]["t1_brain_mask"],
        params:
            env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
        output:
            t1_brain_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
            t1_brain="{output_path}/{subject}/masks/T1_BE_BrainExtractionBrain.nii.gz"
        container: config['singularity'].get('fsl')
        threads: 1
        shell:
            """
                source {params.env_file_setter} {threads}
                fslmaths {input.provided_mask} -bin {output.t1_brain_mask} -odt char
                fslmaths {input.t1_unbiased_nifti} -mas {output.t1_brain_mask} {output.t1_brain}
            """

elif get_t1_brain_extraction_method() == "synthstrip":
    rule t1_brain_extraction_ants:
        input:
            t1_unbiased_nifti="{output_path}/{subject}/masks/T1_deb.nii.gz",
        params:
            env_file_setter=lambda w: config['singularity'].get('env_file_setter',''),
            synthstrip_opts=lambda w: str(config.get('pipeline_settings', {}).get('synthstrip_opts', '')).strip(),
        output:
            t1_brain_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
            t1_brain="{output_path}/{subject}/masks/T1_BE_BrainExtractionBrain.nii.gz"
        container: get_synthstrip_container()
        threads: 8
        shell:
            """
                source {params.env_file_setter} {threads}
                mri_synthstrip \
                  -i {input.t1_unbiased_nifti} \
                  -o {output.t1_brain} \
                  -m {output.t1_brain_mask} \
                  -t {threads} \
                  {params.synthstrip_opts}
            """

else:
    rule t1_brain_extraction_ants:
        input:
            t1_unbiased_nifti="{output_path}/{subject}/masks/T1_deb.nii.gz",
        params:
            env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
        output:
            t1_brain_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
            t1_brain="{output_path}/{subject}/masks/T1_BE_BrainExtractionBrain.nii.gz"
        container: config['singularity'].get('fsl')
        threads: 8
        shell:
            """
                source {params.env_file_setter} {threads}
                bet {input.t1_unbiased_nifti} {output.t1_brain} -m -B -R -f 0.3
            """


rule synthstrip_brain_mask_generic:
    """
    Utility rule for validating SynthStrip on any subject-level NIfTI generated by the pipeline.
    Use relpath without extension, e.g.:
      masks/T1
      masks/mean_b0
      eddy/dwi_unbiased
    """
    wildcard_constraints:
        relpath=".+"
    input:
        image="{output_path}/{subject}/{relpath}.nii.gz",
    output:
        brain="{output_path}/{subject}/synthstrip/{relpath}_brain.nii.gz",
        mask="{output_path}/{subject}/synthstrip/{relpath}_mask.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter',''),
        synthstrip_opts=lambda w: str(config.get('pipeline_settings', {}).get('synthstrip_opts', '')).strip(),
    container: get_synthstrip_container()
    threads: 4
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.brain})"
            mkdir -p "$(dirname {output.mask})"
            mri_synthstrip \
              -i {input.image} \
              -o {output.brain} \
              -m {output.mask} \
              -t {threads} \
              {params.synthstrip_opts}
        """


rule b0_brain_mask_synthstrip:
    """Extract a diffusion-space brain mask directly from the corrected mean b0."""
    input:
        mean_b0="{output_path}/{subject}/masks/mean_b0.nii.gz",
    output:
        brain="{output_path}/{subject}/masks/mean_b0_brain_synthstrip.nii.gz",
        mask="{output_path}/{subject}/masks/mean_b0_brain_mask_synthstrip.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        synthstrip_opts=lambda w: str(config.get('pipeline_settings', {}).get('synthstrip_opts', '')).strip(),
    container: get_synthstrip_container()
    threads: lambda w: get_resource('b0_brain_mask_synthstrip', 'threads', 'light', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('b0_brain_mask_synthstrip', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('b0_brain_mask_synthstrip', 'runtime', 'light', 30)
    shell:
        """
            set -euo pipefail
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.mask})"
            mri_synthstrip \
              -i {input.mean_b0} \
              -o {output.brain} \
              -m {output.mask} \
              -t {threads} \
              {params.synthstrip_opts}
        """


rule t1_brain_correction_with_mask_ants:
    input:
        t1_nifti="{output_path}/{subject}/masks/T1.nii.gz",
        t1_brain_mask="{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
    output:
        t1_unbiased="{output_path}/{subject}/masks/T1_debiased.nii.gz"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    threads: 8
    container: config['singularity'].get('ants')
    shell:
        """
            N4BiasFieldCorrection -d 3 -i {input.t1_nifti} -x {input.t1_brain_mask} -o {output.t1_unbiased}
        """

rule merge_exclusions:
    input:
        masks = find_exclusion_masks,  # may be []
        reference = get_exclusion_zero_reference
    output:
        merged = "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_fsl.nii.gz"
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
