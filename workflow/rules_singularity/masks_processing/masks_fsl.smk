def get_fsl_brain_files():
    """Get brain file paths based on fsl_brain_extraction config setting"""
    brain_method = config.get('pipeline_settings', {}).get('fsl_brain_extraction', 'fsl')

    if brain_method == 'ants':
        return {
            'brain': "{output_path}/{subject}/masks/T1_BE_BrainExtractionBrain.nii.gz",
            'mask': "{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz"
        }
    else:  # 'fsl'
        return {
            'brain': "{output_path}/{subject}/masks/T1_brain_fsl.nii.gz",
            'mask': "{output_path}/{subject}/masks/T1_brain_fsl_mask.nii.gz"
        }

rule t1_segmentation_fsl:
    input:
        t1_brain=lambda w: get_fsl_brain_files()['brain'].format(output_path=w.output_path, subject=w.subject),
    params:
        t1_seg_prefix="{output_path}/{subject}/masks/T1_fsl_brain",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        t1_brain_seg_csf="{output_path}/{subject}/masks/T1_fsl_brain_seg_0.nii.gz",
        t1_brain_seg_gm="{output_path}/{subject}/masks/T1_fsl_brain_seg_1.nii.gz",
        t1_brain_seg_wm="{output_path}/{subject}/masks/T1_fsl_brain_seg_2.nii.gz"
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('fast_segmentation', 'threads', 'medium', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('fast_segmentation', 'mem_mb', 'medium', 8000) * attempt,
        runtime=lambda w: get_resource('fast_segmentation', 'runtime', 'medium', 60)
    shell:
        """
            source {params.env_file_setter} {threads}
            fast -t 1 -n 3 -g -I 5 -B -g -o {params.t1_seg_prefix} {input.t1_brain}
        """

rule t1_2dwi_fsl:
    input:
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        t1_brain=lambda w: get_fsl_brain_files()['brain'].format(output_path=w.output_path, subject=w.subject),
    params:
        epireg_prefix="{output_path}/{subject}/masks_dwi/DWI2T1_fsl",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        dwi2t1_mat = "{output_path}/{subject}/masks_dwi/DWI2T1_fsl.mat",
        t12dwi_mat = "{output_path}/{subject}/masks_dwi/T12DWI_fsl.mat",
        dwi_in_t1 = "{output_path}/{subject}/masks_dwi/DWI2T1_fsl.nii.gz"
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('flirt_affine_t1_2dwi', 'threads', 'medium', 12)
    resources:
        mem_mb=lambda w, attempt: get_resource('flirt_affine_t1_2dwi', 'mem_mb', 'medium', 16000) * attempt,
        runtime=lambda w: get_resource('flirt_affine_t1_2dwi', 'runtime', 'medium', 120)
    shell:
        """
            source {params.env_file_setter} {threads}
            epi_reg --epi={input.mean_b0_nifti} --t1={input.t1}\
             --t1brain={input.t1_brain} --out={params.epireg_prefix}
            convert_xfm -inverse {output.dwi2t1_mat} -omat {output.t12dwi_mat}
        """

rule t12mni_nonlinear_fsl:
    input:
        t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        t1_brain_mask=lambda w: get_fsl_brain_files()['mask'].format(output_path=w.output_path, subject=w.subject),
        t12mni_affine="{output_path}/{subject}/masks/T12MNI_affine_fsl.mat",
    params:
        fsl_masks_dir = config['fsl_templates'],
        mni_template="MNI152_T1_1mm.nii.gz",
        mni_ref_mask="MNI152_T1_1mm_brain_mask_dil.nii.gz",
        mni2t1_prefix="{output_path}/{subject}/masks/MNI2T1_",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        t1_in_mni="{output_path}/{subject}/masks/T1_in_MNI_fsl.nii.gz",
        t12mni_warp="{output_path}/{subject}/masks/T12MNI_warp_fsl.nii.gz",
        mni_to_t1="{output_path}/{subject}/masks/MNI2T1_warp_fsl.nii.gz",
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('fnirt_mni_to_t1', 'threads', 'heavy', 20)
    resources:
        mem_mb=lambda w, attempt: get_resource('fnirt_mni_to_t1', 'mem_mb', 'heavy', 32000) * attempt,
        runtime=lambda w: get_resource('fnirt_mni_to_t1', 'runtime', 'heavy', 360)
    shell:
        """
            source {params.env_file_setter} {threads}
            fnirt --in={input.t1}\
                --aff={input.t12mni_affine}\
                --config=T1_2_MNI152_2mm.cnf\
                --ref={params.fsl_masks_dir}/{params.mni_template}\
                --inmask={input.t1_brain_mask}\
                --refmask={params.fsl_masks_dir}/{params.mni_ref_mask}\
                --warpres=4,4,4\
                --iout={output.t1_in_mni}\
                --fout={output.t12mni_warp}

            invwarp --ref={input.t1}\
                --warp={output.t12mni_warp}\
                --out={output.mni_to_t1}
        """

rule t1_to_mni_affine_fsl:
    input:
        t1_brain=lambda w: get_fsl_brain_files()['brain'].format(output_path=w.output_path, subject=w.subject),
    params:
        mni_brain="MNI152_T1_1mm_brain.nii.gz",
        fsl_masks_dir = config['fsl_templates'],
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        t12mni="{output_path}/{subject}/masks/T12MNI_affine_fsl.mat",
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('flirt_rigid_t1_2dwi', 'threads', 'medium', 12)
    resources:
        mem_mb=lambda w, attempt: get_resource('flirt_rigid_t1_2dwi', 'mem_mb', 'medium', 16000) * attempt,
        runtime=lambda w: get_resource('flirt_rigid_t1_2dwi', 'runtime', 'medium', 120)
    shell:
        """
            source {params.env_file_setter} {threads}
            flirt -in {input.t1_brain} -ref {params.fsl_masks_dir}/{params.mni_brain}\
             -omat {output.t12mni} -dof 12
        """

rule prepare_MNI_T1_warp:
    input:
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        MNI2T1_warp_fsl="{output_path}/{subject}/masks/MNI2T1_warp_fsl.nii.gz",
        postmat="{output_path}/{subject}/masks_dwi/T12DWI_fsl.mat",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        mni_2_dwi_warp="{output_path}/{subject}/masks_dwi/MNI2DWI_fsl_warp.nii.gz",
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('convertwarp_fsl', 'threads', 'light', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('convertwarp_fsl', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('convertwarp_fsl', 'runtime', 'light', 30)
    shell:
        """
            source {params.env_file_setter} {threads}

            convertwarp --ref={input.mean_b0_nifti} \
            --warp1={input.MNI2T1_warp_fsl} \
            --postmat={input.postmat} \
            --out={output.mni_2_dwi_warp}
        """

rule t1_2dwi_seeds_fsl:
    input:
        seed=  lambda wildcards: get_mask_path(config['masks']['path'],path=config['masks'][wildcards.hemisphere]['seed_mask']['path']),
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        warp="{output_path}/{subject}/masks_dwi/MNI2DWI_fsl_warp.nii.gz",
        ventriculars="{output_path}/{subject}/masks_dwi/ventriculars_in_DWI_fsl_thr.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        registered_mask="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fsl.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fsl_thr.nii.gz",
        corrected="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fsl_corrected.nii.gz"
    container: config['singularity'].get('fsl')
    threads: 4
    shell:
        """
            applywarp --in={input.seed}\
             --ref={input.mean_b0_nifti}\
             --warp={input.warp}\
             --interp=nn\
             --out={output.registered_mask}

            fslmaths {output.registered_mask} -thr 0.55 -bin {output.thresholded}
            fslmaths {output.thresholded} -sub {input.ventriculars} -thr 0 -bin {output.corrected}
        """

rule t1_2dwi_targets_fsl:
    input:
        target= lambda wildcards:  get_mask_path(config['masks']['path'],path=config['masks'][wildcards.hemisphere]['target_mask_dir'][wildcards.compartment]['path'],
            filename=wildcards.name+".nii.gz"),
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        warp="{output_path}/{subject}/masks_dwi/MNI2DWI_fsl_warp.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        registered_mask="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_fsl.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_fsl_thr.nii.gz",
    container: config['singularity'].get('fsl')
    threads: 4
    shell:
        """
            source {params.env_file_setter} {threads}
            applywarp --in={input.target}\
             --ref={input.mean_b0_nifti}\
             --warp={input.warp}\
             --interp=nn\
             --out={output.registered_mask}

            fslmaths {output.registered_mask} -thr 0.55 -bin {output.thresholded}
        """

rule mni2dwi_exclusion_fsl:
    input:
        exclusion=get_exclusion_source_nifti_for_registration,
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        warp="{output_path}/{subject}/masks_dwi/MNI2DWI_fsl_warp.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        registered_mask="{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fsl.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fsl_thr.nii.gz",
    container: config['singularity'].get('fsl')
    threads: 4
    shell:
        """
            source {params.env_file_setter} {threads}
            applywarp --in={input.exclusion}\
             --ref={input.mean_b0_nifti}\
             --warp={input.warp}\
             --interp=nn\
             --out={output.registered_mask}

            fslmaths {output.registered_mask} -thr 0.55 -bin {output.thresholded}
        """
