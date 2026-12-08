rule bedpostx_prep_fsl:  # Prepare BedpostX gradient and mask inputs.
    input:
        dwi_unbiased="{output_path}/{subject}/eddy/dwi_unbiased.nii.gz",
        bvecs="{output_path}/{subject}/eddy/dwi_unbiased.bvecs",
        bvals="{output_path}/{subject}/eddy/dwi_unbiased.bval",
        brain_mask=lambda w: get_dwi_brain_mask_input(w, "bedpostx"),
    output:
        bedpostx_prep_dir=directory("{output_path}/{subject}/bedpostx_prep"),
        bvecs_out="{output_path}/{subject}/bedpostx_prep/bvecs",
        bvals_out="{output_path}/{subject}/bedpostx_prep/bvals",
        brain_mask_out="{output_path}/{subject}/bedpostx_prep/nodif_brain_mask.nii.gz",
        dwi_out="{output_path}/{subject}/bedpostx_prep/data.nii.gz",
    container: config['singularity'].get('bash_python')
    shell:
        """
            mkdir -p {output.bedpostx_prep_dir}
            cp {input.dwi_unbiased} {output.bedpostx_prep_dir}/data.nii.gz
            cp {input.bvecs} {output.bedpostx_prep_dir}/bvecs
            cp {input.bvals} {output.bedpostx_prep_dir}/bvals
            cp {input.brain_mask} {output.bedpostx_prep_dir}/nodif_brain_mask.nii.gz
        """

rule bedpostx_cpu_fsl:
    input:
        bedpostx_dir="{output_path}/{subject}/bedpostx_prep",
        bvecs_out="{output_path}/{subject}/bedpostx_prep/bvecs",
        bvals_out="{output_path}/{subject}/bedpostx_prep/bvals",
        brain_mask_out="{output_path}/{subject}/bedpostx_prep/nodif_brain_mask.nii.gz",
        dwi_out="{output_path}/{subject}/bedpostx_prep/data.nii.gz",
    params:
        rnd=config['random_seed'],
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        directory("{output_path}/{subject}/bedpostx_cpu")
    threads: lambda w: get_resource('bedpostx_cpu_fsl', 'threads', 'gpu', 15)
    resources:
        mem_mb=lambda w, attempt: get_resource('bedpostx_cpu_fsl', 'mem_mb', 'gpu', 20000) * attempt,
        runtime=lambda w: get_resource('bedpostx_cpu_fsl', 'runtime', 'gpu', 1440)
    container: config['singularity'].get('fsl')
    shell:
        """
            source {params.env_file_setter} {threads}
            bedpostx {input.bedpostx_dir} --seed={params.rnd}
            mv {input.bedpostx_dir}.bedpostX {output}
        """


rule bedpostx_gpu_fsl:
    input:
        bedpostx_dir="{output_path}/{subject}/bedpostx_prep",
        bvecs_out="{output_path}/{subject}/bedpostx_prep/bvecs",
        bvals_out="{output_path}/{subject}/bedpostx_prep/bvals",
        brain_mask_out="{output_path}/{subject}/bedpostx_prep/nodif_brain_mask.nii.gz",
        dwi_out="{output_path}/{subject}/bedpostx_prep/data.nii.gz",
    params:
        rnd=config['random_seed'],
        env_file_setter=lambda w: config['singularity'].get('env_file_setter','')
    output:
        directory("{output_path}/{subject}/bedpostx_gpu"),
    threads: lambda w: get_resource('bedpostx_gpu_fsl', 'threads', 'gpu', 15)
    container: config['singularity'].get('fsl')
    resources:
        mem_mb=lambda w, attempt: get_resource('bedpostx_gpu_fsl', 'mem_mb', 'gpu', 24000) * attempt,
        runtime=lambda w: get_resource('bedpostx_gpu_fsl', 'runtime', 'gpu', 720),
        gpu=1,
        gpu_slots=1  # Takes 1 GPU slot (limit concurrent GPU jobs)
    shell:
        """
            source {params.env_file_setter} {threads}
            bedpostx_gpu {input.bedpostx_dir} --seed={params.rnd}
            mv {input.bedpostx_dir}.bedpostX {output}
        """
