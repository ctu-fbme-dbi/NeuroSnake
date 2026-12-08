"""Reuse official HCP BedpostX outputs as the FSL tractography model."""


rule import_hcp_bedpostx:
    input:
        source=lambda w: get_hcp_preprocessed_input(w, "bedpostx"),
        source_manifest=lambda w: get_hcp_preprocessed_input(w, "manifest"),
    output:
        bedpostx=directory("{output_path}/{subject}/bedpostx_gpu"),
        provenance="{output_path}/{subject}/provenance/hcp_bedpostx_reuse.json",
    params:
        recorder=str(PROJECT_ROOT / "workflow/scripts/record_hcp_preprocessed_import.py"),
        source_dir=lambda w: str(Path(get_hcp_preprocessed_input(w, "data")).parent),
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('import_hcp_bedpostx', 'mem_mb', 'medium', 8000) * attempt,
        runtime=lambda w: get_resource('import_hcp_bedpostx', 'runtime', 'medium', 60)
    container: config['singularity'].get('bash_python')
    shell:
        r"""
        set -euo pipefail
        for name in \
          merged_th1samples.nii.gz merged_ph1samples.nii.gz merged_f1samples.nii.gz \
          merged_th2samples.nii.gz merged_ph2samples.nii.gz merged_f2samples.nii.gz \
          merged_th3samples.nii.gz merged_ph3samples.nii.gz merged_f3samples.nii.gz \
          nodif_brain_mask.nii.gz; do
          [[ -f "{input.source}/$name" ]] || {{
            echo "Missing required HCP BedpostX file: {input.source}/$name" >&2
            exit 1
          }}
        done
        mkdir -p {output.bedpostx} "$(dirname {output.provenance})"
        cp -a {input.source}/. {output.bedpostx}/
        optional_files=()
        if [[ -f "{input.source}/commands.txt" ]]; then
          optional_files+=(--file "commands={input.source}/commands.txt")
        fi
        if [[ -f "{params.source_dir}/grad_dev.nii.gz" ]]; then
          optional_files+=(--file "grad_dev={params.source_dir}/grad_dev.nii.gz")
        fi
        python3 {params.recorder} \
          --kind hcp_bedpostx --subject {wildcards.subject} \
          --source-manifest {input.source_manifest} --output {output.provenance} \
          --file merged_th1samples={input.source}/merged_th1samples.nii.gz \
          --file merged_ph1samples={input.source}/merged_ph1samples.nii.gz \
          --file merged_f1samples={input.source}/merged_f1samples.nii.gz \
          --file merged_th2samples={input.source}/merged_th2samples.nii.gz \
          --file merged_ph2samples={input.source}/merged_ph2samples.nii.gz \
          --file merged_f2samples={input.source}/merged_f2samples.nii.gz \
          --file merged_th3samples={input.source}/merged_th3samples.nii.gz \
          --file merged_ph3samples={input.source}/merged_ph3samples.nii.gz \
          --file merged_f3samples={input.source}/merged_f3samples.nii.gz \
          --file nodif_brain_mask={input.source}/nodif_brain_mask.nii.gz \
          --file mean_f1samples={input.source}/mean_f1samples.nii.gz \
          --file dyads1={input.source}/dyads1.nii.gz \
          "${{optional_files[@]}}" \
          --detail model=official_HCP_BedpostX --detail neurosnake_bedpostx=skipped
        """
