# Multi-shell dwifslpreproc (topup + eddy)
rule eddy_and_topup_multishell:
    input:
        dwi_combined="{output_path}/{subject}/topup/dwi_combined.mif",
    params:
        readout_time=get_dwi_readout_time,
        rpe_option=lambda wildcards: get_dwi_rpe_option(),
        pe_dir=lambda wildcards: get_dwi_pe_dir(),
        random_seed=config['random_seed'],
        env_file_setter=lambda w: config['singularity'].get('env_file_setter',''),
        eddy_script=str(PROJECT_ROOT / "workflow/scripts/eddy_preproc.sh"),
        eddy_options=lambda w: get_eddy_options(" --slm=linear --data_is_shelled"),
    output:
        eddy_corrected="{output_path}/{subject}/eddy/dwi_corrected.mif",
        eddy_qc=directory("{output_path}/{subject}/qc/eddy"),
    threads: lambda w: get_resource('eddy_and_topup_multishell', 'threads', 'gpu', 15)
    resources:
        # Merged HCP has ~3x the volumes of one acquisition and eddy's host-RAM
        # use scales accordingly. Dataset overlays can raise these two hints
        # without inflating clinical or single-acquisition runs.
        mem_mb=lambda w, attempt: get_eddy_mem_mb(
            'eddy_and_topup_multishell', 'gpu', 24000, attempt
        ),
        runtime=lambda w: int(config.get('dwi_preprocessing', {}).get(
            'eddy_runtime_min', get_resource('eddy_and_topup_multishell', 'runtime', 'gpu', 480)
        )),
        gpu=lambda w: get_eddy_gpu_slots(),
        gpu_slots=lambda w: get_eddy_gpu_slots()
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}
            bash {params.eddy_script} {input.dwi_combined} {output.eddy_corrected} \
            {output.eddy_qc} {threads} -- \
            {params.rpe_option} -pe_dir {params.pe_dir} \
            -readout_time {params.readout_time} \
            -topup_options " --nthr={threads}" \
            -eddy_options "{params.eddy_options}"
        """
