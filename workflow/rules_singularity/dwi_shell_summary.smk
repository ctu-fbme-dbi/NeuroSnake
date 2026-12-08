# Worked example of an optional stage (`dwi_shell_summary`, default off).
#
# Host Python through `script:`, so no container is declared. The rule reads the
# b-values that go with the preprocessed series, which both the raw and the
# HCP-preprocessed routes write to eddy/dwi_unbiased.bval. Its outputs are
# targets only when the stage is listed in enabled_stages (NeuroSnake.smk).


rule dwi_shell_summary:
    input:
        bvals="{output_path}/{subject}/eddy/dwi_unbiased.bval",
    output:
        tsv="{output_path}/{subject}/dwi_summary/shells.tsv",
        json="{output_path}/{subject}/dwi_summary/shells.json",
    threads: lambda w: get_resource("dwi_shell_summary", "threads", "light", 1)
    resources:
        mem_mb=lambda w, attempt: get_resource("dwi_shell_summary", "mem_mb", "light", 1000) * attempt,
        runtime=lambda w, attempt: get_resource("dwi_shell_summary", "runtime", "light", 5) * attempt,
    script:
        "../scripts/dwi_shell_summary.py"
