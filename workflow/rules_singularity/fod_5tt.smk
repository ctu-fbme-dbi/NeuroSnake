rule tt5_mrtrix:
    input:
        t1_nifti = "{output_path}/{subject}/masks/T1_debiased.nii.gz",
        t1_brain_mask = "{output_path}/{subject}/masks/T1_BE_BrainExtractionMask.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        tt5_t1 = "{output_path}/{subject}/fod/5TT_t1.mif",
    threads: lambda w: get_resource('generate_5tt', 'threads', 'medium', 12)
    resources:
        mem_mb=lambda w, attempt: get_resource('generate_5tt', 'mem_mb', 'medium', 16000) * attempt,
        runtime=lambda w: get_resource('generate_5tt', 'runtime', 'medium', 180)
    container: config['singularity'].get('mrtrix')
    shell:
        r"""
            source {params.env_file_setter} {threads}
        5ttgen fsl {input.t1_nifti} {output.tt5_t1} \
            -mask {input.t1_brain_mask} -nthreads {threads} -force
        """

# `five_tt.source: provided` replaces `5ttgen fsl` with a 5TT image that already
# exists on the input T1 grid: it is converted and checked with `5ttcheck`. The
# demo phantom uses it because FSL FIRST cannot segment its synthetic T1. Without
# the block (or with `source: fsl`) this rule is not defined and tt5_mrtrix runs.
if (config.get("five_tt") or {}).get("source", "fsl") == "provided":
    rule tt5_mrtrix_provided:
        input:
            provided_5tt = config["five_tt"]["path"],
        params:
            env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
        output:
            tt5_t1 = "{output_path}/{subject}/fod/5TT_t1.mif",
        threads: 1
        resources:
            mem_mb=lambda w, attempt: get_resource('generate_5tt', 'mem_mb', 'medium', 16000) * attempt,
            runtime=lambda w: get_resource('generate_5tt', 'runtime', 'medium', 180)
        container: config['singularity'].get('mrtrix')
        shell:
            r"""
            source {params.env_file_setter} {threads}
            mrconvert {input.provided_5tt} {output.tt5_t1} -datatype float32 -force
            5ttcheck {output.tt5_t1}
            """

    ruleorder: tt5_mrtrix_provided > tt5_mrtrix

rule gmwmi_mrtrix_ants:
    input:
        t12dwi_affine = "{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat",
        mean_b0_nifti = "{output_path}/{subject}/masks/mean_b0.nii.gz",
        tt5_t1        = "{output_path}/{subject}/fod/5TT_t1.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        tt5_dwi_nifti = "{output_path}/{subject}/fod/5TT_dwi.nii.gz",
        tt5_dwi_mif = "{output_path}/{subject}/fod/5TT_dwi.mif",
        tt5_nifti = "{output_path}/{subject}/fod/5TT_t1.nii.gz",
        gmwmi         = "{output_path}/{subject}/fod/gmwmSeed.mif",
    threads: lambda w: get_resource('gmwmi_mrtrix_ants', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('gmwmi_mrtrix_ants', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w: get_resource('gmwmi_mrtrix_ants', 'runtime', 'default', 60)
    container: config['singularity'].get('mrtrix_ants')
    shell:
        r"""
            source {params.env_file_setter} {threads}
            mrconvert {input.tt5_t1} {output.tt5_nifti} -force

            antsApplyTransforms -d 3 -e 3\
             -i {output.tt5_nifti}\
             -r {input.mean_b0_nifti}\
             -o {output.tt5_dwi_nifti}\
             -n Linear\
             -t {input.t12dwi_affine}\
             -v

            mrconvert {output.tt5_dwi_nifti} {output.tt5_dwi_mif} -force
            5tt2gmwmi {output.tt5_dwi_mif} {output.gmwmi} -nthreads {threads} -force
        """

rule fod_mrtrix_ms:
    input:
        dwi_unbiased = "{output_path}/{subject}/mifs/dwi_unbiased.mif",
        mean_b0_nifti  = "{output_path}/{subject}/masks/mean_b0.nii.gz",
        gmwmi        = "{output_path}/{subject}/fod/gmwmSeed.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        mean_b0_mif_mask  = "{output_path}/{subject}/mifs/mean_b0_mask.mif",
        rf_wm="{output_path}/{subject}/fod/rf_wm.txt",
        rf_gm="{output_path}/{subject}/fod/rf_gm.txt",
        rf_csf="{output_path}/{subject}/fod/rf_csf.txt",
        wm_fod       = "{output_path}/{subject}/fod/wm_fod.mif",
        gm_fod       = "{output_path}/{subject}/fod/gm_fod.mif",
        csf_fod      = "{output_path}/{subject}/fod/csf_fod.mif",
        wm_fod_norm = "{output_path}/{subject}/fod/wm_fod_norm.mif",
        gm_fod_norm = "{output_path}/{subject}/fod/gm_fod_norm.mif",
        csf_fod_norm = "{output_path}/{subject}/fod/csf_fod_norm.mif",
    threads: lambda w: get_resource('fod_estimation_multishell', 'threads', 'heavy', 16)
    resources:
        mem_mb=lambda w, attempt: get_resource('fod_estimation_multishell', 'mem_mb', 'heavy', 20000) * attempt,
        runtime=lambda w: get_resource('fod_estimation_multishell', 'runtime', 'heavy', 240)
    container: config['singularity'].get('mrtrix')
    shell:
        r"""
            source {params.env_file_setter} {threads}
            dwi2mask {input.dwi_unbiased} {output.mean_b0_mif_mask} -force

            dwi2response dhollander {input.dwi_unbiased}\
                {output.rf_wm} {output.rf_gm} {output.rf_csf} \
                -mask {output.mean_b0_mif_mask} -nthreads {threads} -force

            dwi2fod msmt_csd {input.dwi_unbiased} \
                {output.rf_wm} {output.wm_fod} \
                {output.rf_gm} {output.gm_fod} \
                {output.rf_csf} {output.csf_fod} \
                -mask {output.mean_b0_mif_mask} -nthreads {threads} -force

            mtnormalise {output.wm_fod} {output.wm_fod_norm} \
                {output.gm_fod} {output.gm_fod_norm} \
                {output.csf_fod} {output.csf_fod_norm} \
                -mask {output.mean_b0_mif_mask} -nthreads {threads} -force
        """

rule fod_mrtrix_ss:
    input:
        dwi_unbiased = "{output_path}/{subject}/mifs/dwi_unbiased.mif",
        mean_b0_nifti  = "{output_path}/{subject}/masks/mean_b0.nii.gz",
        # Ordering-only input (not read by the shell). Dropped when the MRtrix
        # traversal route is enabled, so its FOD does not pull in 5TT/ACT.
        gmwmi        = get_fod_mrtrix_ss_gmwmi_input,
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter',''),
        dwi_normalised="{output_path}/{subject}/fod/dwi_unbiased_normalised.mif",
    output:
        mean_b0_mif_mask  = "{output_path}/{subject}/mifs/mean_b0_mask.mif",
        rf_wm="{output_path}/{subject}/fod/rf_wm.txt",
        wm_fod       = "{output_path}/{subject}/fod/wm_fod.mif",
        wm_fod_norm = "{output_path}/{subject}/fod/wm_fod_norm.mif",
    threads: lambda w: get_resource('fod_estimation_singleshell', 'threads', 'heavy', 16)
    resources:
        mem_mb=lambda w, attempt: get_resource('fod_estimation_singleshell', 'mem_mb', 'heavy', 20000) * attempt,
        runtime=lambda w: get_resource('fod_estimation_singleshell', 'runtime', 'heavy', 240)
    container: config['singularity'].get('mrtrix')
    shell:
        # `dwinormalise individual` normalises a DWI series against a mask. It
        # does not operate on FOD images, so it runs on the DWI before `dwi2fod`.
        # Normalising the DWI before dwi2response and dwi2fod makes the FODs
        # comparable across subjects (Raffelt et al. 2012, NeuroImage 59:3976-3994).
        r"""
            source {params.env_file_setter} {threads}
            dwi2mask {input.dwi_unbiased} {output.mean_b0_mif_mask} -force

            dwinormalise individual {input.dwi_unbiased} {output.mean_b0_mif_mask}\
             {params.dwi_normalised} -nthreads {threads} -force

            dwi2response tournier {params.dwi_normalised}\
             {output.rf_wm} \
             -mask {output.mean_b0_mif_mask} -nthreads {threads} -force

            dwi2fod csd {params.dwi_normalised}\
             {output.rf_wm} {output.wm_fod}\
             -mask {output.mean_b0_mif_mask} -lmax 8 -nthreads {threads} -force

            mrconvert {output.wm_fod} {output.wm_fod_norm} -force
        """


# Both FOD rules emit wm_fod_norm.mif. Select the intended producer from the
# resolved shell family. ``multishell`` is set by NeuroSnake.smk from either the
# explicit config value or b-value auto-detection before this file is included.
if multishell:
    ruleorder: fod_mrtrix_ms > fod_mrtrix_ss
else:
    ruleorder: fod_mrtrix_ss > fod_mrtrix_ms
