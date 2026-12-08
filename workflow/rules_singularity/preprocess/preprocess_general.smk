
rule conversion_mri3:
    input:
        first_bvec=get_input_first_dwi_bvec,
        first_bval=get_input_first_dwi_bval,
        first_nifti=get_input_first_dwi_nifti,
        reverse_bvec=get_input_reverse_dwi_bvec,
        reverse_bval=get_input_reverse_dwi_bval,
        reverse_nifti=get_input_reverse_dwi_nifti,
        t1=get_input_t1_nifti,
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter',''),
        recorder=str(PROJECT_ROOT / "workflow/scripts/record_hcp_preprocessed_import.py"),
        source=lambda w: get_raw_input_metadata(w, "source", "raw diffusion input"),
        source_uri=lambda w: get_raw_input_metadata(w, "source_uri", ""),
        coordinate_space=lambda w: get_raw_input_metadata(
            w, "coordinate_space", "acquisition_native_DWI"
        ),
        gradient_geometry=lambda w: get_raw_input_metadata(
            w, "gradient_geometry_correction", "not_recorded"
        ),
        gradient_modeling=lambda w: get_raw_input_metadata(
            w, "gradient_deviation_modeling", "not_recorded"
        ),
    output:
        first_mif="{output_path}/{subject}/mifs/" + get_dwi_first_phase_label() + ".mif",
        reverse_mif="{output_path}/{subject}/mifs/" + get_dwi_reverse_phase_label() + ".mif",
        t1_mif="{output_path}/{subject}/mifs/T1.mif",
        provenance="{output_path}/{subject}/provenance/raw_input.json",
    container: config['singularity'].get('mrtrix')
    threads: lambda w: get_resource('conversion_mri3', 'threads', 'light', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('conversion_mri3', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('conversion_mri3', 'runtime', 'light', 30)
    shell:
        r"""
            source {params.env_file_setter} {threads}
            mkdir -p {output_path}/{wildcards.subject}
            mrconvert -fslgrad {input.first_bvec} {input.first_bval} {input.first_nifti} {output.first_mif} -force
            mrconvert -fslgrad {input.reverse_bvec} {input.reverse_bval} {input.reverse_nifti} {output.reverse_mif} -force
            mrconvert {input.t1} {output.t1_mif} -force
            python3 {params.recorder} \
              --kind raw_dwi --subject {wildcards.subject} \
              --output {output.provenance} \
              --file first_data={input.first_nifti} \
              --file first_bvals={input.first_bval} \
              --file first_bvecs={input.first_bvec} \
              --file reverse_data={input.reverse_nifti} \
              --file reverse_bvals={input.reverse_bval} \
              --file reverse_bvecs={input.reverse_bvec} \
              --file t1={input.t1} \
              --source 'source={params.source}' \
              --source 'source_uri={params.source_uri}' \
              --detail processing_level=raw \
              --detail coordinate_space={params.coordinate_space} \
              --detail gradient_geometry_correction={params.gradient_geometry} \
              --detail gradient_deviation_modeling={params.gradient_modeling} \
              --detail neurosnake_preprocessing=topup_eddy_bias_correction
        """

rule denoise_mri3:
    input:
        first_mif="{output_path}/{subject}/mifs/" + get_dwi_first_phase_label() + ".mif",
        reverse_mif="{output_path}/{subject}/mifs/" + get_dwi_reverse_phase_label() + ".mif"
    output:
        first_denoised="{output_path}/{subject}/denoising/" + get_dwi_first_phase_label() + "_denoised.mif",
        reverse_denoised="{output_path}/{subject}/denoising/" + get_dwi_reverse_phase_label() + "_denoised.mif",
        first_noise="{output_path}/{subject}/denoising/" + get_dwi_first_phase_label() + "_noise.mif",
        reverse_noise="{output_path}/{subject}/denoising/" + get_dwi_reverse_phase_label() + "_noise.mif"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('mrtrix')
    threads: lambda w: get_resource('denoise_mri3', 'threads', 'medium', 12)
    resources:
        mem_mb=lambda w, attempt: get_resource('denoise_mri3', 'mem_mb', 'medium', 16000) * attempt,
        runtime=lambda w: get_resource('denoise_mri3', 'runtime', 'medium', 120)
    shell:
        """
            source {params.env_file_setter} {threads}
            dwidenoise {input.first_mif} {output.first_denoised} -noise {output.first_noise} -nthreads {threads} -force
            dwidenoise {input.reverse_mif} {output.reverse_denoised} -noise {output.reverse_noise} -nthreads {threads} -force
        """

rule degibbs_mri3:
    input:
        first_denoised="{output_path}/{subject}/denoising/" + get_dwi_first_phase_label() + "_denoised.mif",
        reverse_denoised="{output_path}/{subject}/denoising/" + get_dwi_reverse_phase_label() + "_denoised.mif"
    output:
        first_degibbs="{output_path}/{subject}/degibbs/" + get_dwi_first_phase_label() + "_degibbs.mif",
        reverse_degibbs="{output_path}/{subject}/degibbs/" + get_dwi_reverse_phase_label() + "_degibbs.mif"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('mrtrix')
    threads: lambda w: get_resource('degibbs_mri3', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('degibbs_mri3', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w: get_resource('degibbs_mri3', 'runtime', 'default', 60)
    shell:
        """
            source {params.env_file_setter} {threads}
            mrdegibbs {input.first_denoised} {output.first_degibbs} -force
            mrdegibbs {input.reverse_denoised} {output.reverse_degibbs} -force
        """

rule prepare_B0s_mri3:
    input:
        first_degibbs="{output_path}/{subject}/degibbs/" + get_dwi_first_phase_label() + "_degibbs.mif",
        reverse_degibbs="{output_path}/{subject}/degibbs/" + get_dwi_reverse_phase_label() + "_degibbs.mif",
        first_bvec=get_input_first_dwi_bvec,
        first_bval=get_input_first_dwi_bval,
        reverse_bvec=get_input_reverse_dwi_bvec,
        reverse_bval=get_input_reverse_dwi_bval,
    output:
        b0_first_extracted="{output_path}/{subject}/topup/b0_" + get_dwi_first_phase_label() + "_extracted.mif",
        b0_reverse_extracted="{output_path}/{subject}/topup/b0_" + get_dwi_reverse_phase_label() + "_extracted.mif",
        mean_b0_first="{output_path}/{subject}/topup/mean_b0_" + get_dwi_first_phase_label() + ".mif",
        mean_b0_reverse="{output_path}/{subject}/topup/mean_b0_" + get_dwi_reverse_phase_label() + ".mif",
        mean_b0="{output_path}/{subject}/topup/mean_b0_pair.mif",
        mean_b0_nifti="{output_path}/{subject}/topup/mean_b0_pair.nii.gz",
        dwi_combined="{output_path}/{subject}/topup/dwi_combined.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('mrtrix')
    threads: lambda w: get_resource('prepare_B0s_mri3', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('prepare_B0s_mri3', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w: get_resource('prepare_B0s_mri3', 'runtime', 'default', 60)
    shell:
        """
            source {params.env_file_setter} {threads}

            # Extract and average all b0 volumes from the first phase direction.
            dwiextract {input.first_degibbs} {output.b0_first_extracted} -bzero -fslgrad {input.first_bvec} {input.first_bval} -force
            mrmath {output.b0_first_extracted} mean {output.mean_b0_first} -axis 3 -force

            # Extract and average all b0 volumes from the reverse phase direction.
            dwiextract {input.reverse_degibbs} {output.b0_reverse_extracted} -bzero -fslgrad {input.reverse_bvec} {input.reverse_bval} -force
            mrmath {output.b0_reverse_extracted} mean {output.mean_b0_reverse} -axis 3 -force

            # Concatenate mean b0s for topup
            mrcat {output.mean_b0_first} {output.mean_b0_reverse} -axis 3 {output.mean_b0} -force

            # Convert to nifti for FSL
            mrconvert {output.mean_b0} {output.mean_b0_nifti} -force

            # Concatenate all DWI data
            mrcat {input.first_degibbs} {input.reverse_degibbs} -axis 3 {output.dwi_combined} -force
        """

rule b0_brain_mask_fsl:
    input:
        meanb0_nifti="{output_path}/{subject}/topup/mean_b0_pair.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter',''),
        bet_generated_mask=lambda w: (
            f"{w.output_path}/{w.subject}/masks/mean_b0_brain_fsl_mask.nii.gz"
        ),
    output:
        mean_b0_brain="{output_path}/{subject}/masks/mean_b0_brain_fsl.nii.gz",
        mean_b0_brain_mask="{output_path}/{subject}/masks/mean_b0_brain_mask_fsl.nii.gz",
    container: config['singularity'].get('fsl')
    threads: lambda w: get_resource('b0_brain_mask_fsl', 'threads', 'light', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('b0_brain_mask_fsl', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('b0_brain_mask_fsl', 'runtime', 'light', 30)
    shell:
        """
            source {params.env_file_setter} {threads}
            bet {input.meanb0_nifti} "{output.mean_b0_brain}" -m -f 0.3 -R
            mv "{params.bet_generated_mask}" "{output.mean_b0_brain_mask}"
        """


rule bias_correction_mri3:
    input:
        eddy_corrected="{output_path}/{subject}/eddy/dwi_corrected.mif"
    output:
        eddy_corrected_bias="{output_path}/{subject}/eddy/dwi_unbiased.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('mrtrix_ants')
    threads: lambda w: get_resource('bias_correction_mri3', 'threads', 'medium', 12)
    resources:
        mem_mb=lambda w, attempt: get_resource('bias_correction_mri3', 'mem_mb', 'medium', 16000) * attempt,
        runtime=lambda w: get_resource('bias_correction_mri3', 'runtime', 'medium', 120)
    shell:
        """
            source {params.env_file_setter} {threads}
            dwibiascorrect ants {input.eddy_corrected} {output.eddy_corrected_bias} -force
        """

rule mask_preparation_mri3:
    input:
        dwi_unbiased="{output_path}/{subject}/eddy/dwi_unbiased.mif",
    output:
        b0_extracted="{output_path}/{subject}/masks/b0_extracted.mif",
        mean_b0="{output_path}/{subject}/masks/mean_b0.mif",
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('mrtrix')
    threads: lambda w: get_resource('mask_preparation_mri3', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('mask_preparation_mri3', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w: get_resource('mask_preparation_mri3', 'runtime', 'default', 60)
    shell:
        """
            source {params.env_file_setter} {threads}

            # Extract all b0 volumes
            dwiextract {input.dwi_unbiased} {output.b0_extracted} -bzero -force
            # Average all b0 volumes
            mrmath {output.b0_extracted} mean {output.mean_b0} -axis 3 -force
            # Convert to nifti
            mrconvert {output.mean_b0} {output.mean_b0_nifti} -force
        """

rule bias_correction_to_nifti:
    input:
        eddy_corrected_bias="{output_path}/{subject}/eddy/dwi_unbiased.mif",
    output:
        eddy_corrected_bias_nifti="{output_path}/{subject}/eddy/dwi_unbiased.nii.gz",
        eddy_bvecs="{output_path}/{subject}/eddy/dwi_unbiased.bvecs",
        eddy_bvals="{output_path}/{subject}/eddy/dwi_unbiased.bval",
        eddy_corrected_bias_cp="{output_path}/{subject}/mifs/dwi_unbiased.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    container: config['singularity'].get('mrtrix')
    threads: lambda w: get_resource('bias_correction_to_nifti', 'threads', 'light', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('bias_correction_to_nifti', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w: get_resource('bias_correction_to_nifti', 'runtime', 'light', 30)
    shell:
        """
            source {params.env_file_setter} {threads}
            mrconvert {input.eddy_corrected_bias} {output.eddy_corrected_bias_nifti}\
            -export_grad_fsl {output.eddy_bvecs} {output.eddy_bvals} -force
            cp {input.eddy_corrected_bias} {output.eddy_corrected_bias_cp}
        """


rule nifti_to_mif_generic:
    """
    Generic NIfTI->MIF converter.
    Output is written under subject-local mif_converted/ to avoid conflicts
    with dedicated pipeline outputs.
    """
    wildcard_constraints:
        relpath=".+"
    input:
        nifti="{output_path}/{subject}/{relpath}.nii.gz"
    output:
        mif="{output_path}/{subject}/mif_converted/{relpath}.mif"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    container: config['singularity'].get('mrtrix')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.mif})"
            mrconvert {input.nifti} {output.mif} -force
        """


rule mif_to_nifti_generic:
    """
    Generic MIF->NIfTI converter for Step 7-style exports.
    Output is written under subject-local nifti_converted/ to avoid conflicts
    with dedicated pipeline outputs.
    """
    wildcard_constraints:
        relpath=".+"
    input:
        mif="{output_path}/{subject}/{relpath}.mif"
    output:
        nifti="{output_path}/{subject}/nifti_converted/{relpath}.nii.gz"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    container: config['singularity'].get('mrtrix')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.nifti})"
            mrconvert {input.mif} {output.nifti} -force
        """
