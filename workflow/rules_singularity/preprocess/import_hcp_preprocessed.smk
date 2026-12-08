"""Import official HCP minimally preprocessed DWI into NeuroSnake contracts."""


rule import_hcp_preprocessed_dwi:
    input:
        data=lambda w: get_hcp_preprocessed_input(w, "data"),
        bvals=lambda w: get_hcp_preprocessed_input(w, "bvals"),
        bvecs=lambda w: get_hcp_preprocessed_input(w, "bvecs"),
        brain_mask=lambda w: get_hcp_preprocessed_input(w, "brain_mask"),
        source_manifest=lambda w: get_hcp_preprocessed_input(w, "manifest"),
        t1=get_input_t1_nifti,
    output:
        dwi_mif="{output_path}/{subject}/eddy/dwi_unbiased.mif",
        dwi_nifti="{output_path}/{subject}/eddy/dwi_unbiased.nii.gz",
        bvecs="{output_path}/{subject}/eddy/dwi_unbiased.bvecs",
        bvals="{output_path}/{subject}/eddy/dwi_unbiased.bval",
        dwi_mif_copy="{output_path}/{subject}/mifs/dwi_unbiased.mif",
        t1_mif="{output_path}/{subject}/mifs/T1.mif",
        b0_extracted="{output_path}/{subject}/masks/b0_extracted.mif",
        mean_b0_mif="{output_path}/{subject}/masks/mean_b0.mif",
        mean_b0_nifti="{output_path}/{subject}/masks/mean_b0.nii.gz",
        brain_mask="{output_path}/{subject}/masks/mean_b0_brain_mask_fsl.nii.gz",
        metadata=directory("{output_path}/{subject}/hcp_source_metadata"),
        provenance="{output_path}/{subject}/provenance/hcp_preprocessed_input.json",
    params:
        source_dir=lambda w: str(Path(get_hcp_preprocessed_input(w, "data")).parent),
        recorder=str(PROJECT_ROOT / "workflow/scripts/record_hcp_preprocessed_import.py"),
    threads: lambda w: get_resource('import_hcp_preprocessed_dwi', 'threads', 'light', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('import_hcp_preprocessed_dwi', 'mem_mb', 'medium', 8000) * attempt,
        runtime=lambda w: get_resource('import_hcp_preprocessed_dwi', 'runtime', 'medium', 60)
    container: config['singularity'].get('mrtrix')
    shell:
        r"""
        set -euo pipefail
        mkdir -p "$(dirname {output.dwi_mif})" "$(dirname {output.dwi_mif_copy})" \
          "$(dirname {output.t1_mif})" "$(dirname {output.mean_b0_mif})" \
          "$(dirname {output.provenance})" {output.metadata}
        mrconvert {input.data} {output.dwi_mif} \
          -fslgrad {input.bvecs} {input.bvals} -force
        cp -p {input.data} {output.dwi_nifti}
        cp -p {input.bvecs} {output.bvecs}
        cp -p {input.bvals} {output.bvals}
        cp -p {output.dwi_mif} {output.dwi_mif_copy}
        mrconvert {input.t1} {output.t1_mif} -force
        dwiextract {output.dwi_mif} {output.b0_extracted} -bzero -force
        mrmath {output.b0_extracted} mean {output.mean_b0_mif} -axis 3 -force
        mrconvert {output.mean_b0_mif} {output.mean_b0_nifti} -force
        cp -p {input.brain_mask} {output.brain_mask}
        cp -p {input.source_manifest} {output.metadata}/import_manifest.json
        for item in grad_dev.nii.gz eddylogs QUAD structural; do
          if [[ -e "{params.source_dir}/$item" ]]; then
            cp -a "{params.source_dir}/$item" {output.metadata}/
          fi
        done
        optional_files=()
        if [[ -f "{params.source_dir}/grad_dev.nii.gz" ]]; then
          optional_files+=(--file "grad_dev={params.source_dir}/grad_dev.nii.gz")
        fi
        python3 {params.recorder} \
          --kind hcp_preprocessed_dwi --subject {wildcards.subject} \
          --source-manifest {input.source_manifest} --output {output.provenance} \
          --file data={input.data} --file bvals={input.bvals} \
          --file bvecs={input.bvecs} --file brain_mask={input.brain_mask} \
          --file t1={input.t1} \
          "${{optional_files[@]}}" \
          --detail artifact_correction=HCP_minimal_preprocessing \
          --detail gradient_geometry_correction=inherited_HCP_minimal_preprocessing \
          --detail gradient_deviation_modeling=not_applied_by_NeuroSnake_recomputed_models \
          --detail neurosnake_preprocessing=skipped \
          --detail coordinate_space=HCP_native_T1w
        """
