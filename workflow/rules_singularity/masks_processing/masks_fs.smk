from pathlib import Path


def _fs_backend_t12dwi_fsl_input(wc):
    return (
        "{output_path}/{subject}/masks_dwi/T12DWI_fsl.mat".format(
            output_path=wc.output_path,
            subject=wc.subject,
        )
        if get_mask_registration_fs_t1_to_dwi_backend() == "fsl"
        else []
    )


def _fs_backend_t12dwi_ants_input(wc):
    return (
        "{output_path}/{subject}/masks_dwi/T12DWI_ants_0GenericAffine.mat".format(
            output_path=wc.output_path,
            subject=wc.subject,
        )
        if get_mask_registration_fs_t1_to_dwi_backend() == "ants"
        else []
    )


def _fs_backend_t12dwi_fs_input(wc):
    return (
        "{output_path}/{subject}/masks_dwi/T12DWI_fs.lta".format(
            output_path=wc.output_path,
            subject=wc.subject,
        )
        if get_mask_registration_fs_t1_to_dwi_backend() == "fs"
        else []
    )


rule mni_to_t1_synthmorph_fs:
    """
    Register MNI template (moving) to subject T1 (fixed) using SynthMorph.
    Produces both linear and warp transform paths; one is a placeholder
    depending on selected model.
    """
    input:
        moving=Path(config['fsl_templates']) / Path("MNI152_T1_1mm.nii.gz"),
        fixed="{output_path}/{subject}/masks/T1_debiased.nii.gz",
    output:
        moved="{output_path}/{subject}/masks/MNI_in_T1_fs.nii.gz",
        mni2t1_lta="{output_path}/{subject}/masks/MNI2T1_fs.lta",
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_fs_warp.nii.gz",
    params:
        model=lambda w: get_mask_registration_fs_model(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('synthmorph')
    threads: lambda w: get_resource('mni_to_t1_synthmorph_fs', 'threads', 'medium', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('mni_to_t1_synthmorph_fs', 'mem_mb', 'medium', 12000) * attempt,
        runtime=lambda w, attempt: get_resource('mni_to_t1_synthmorph_fs', 'runtime', 'medium', 120) * attempt
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.moved})"

            if [ "{params.model}" = "rigid" ] || [ "{params.model}" = "affine" ]; then
                mri_synthmorph register -m {params.model} \
                    -o {output.moved} \
                    -t {output.mni2t1_lta} \
                    {input.moving} {input.fixed}
                : > {output.mni2t1_warp}
            else
                mri_synthmorph register -m {params.model} \
                    -o {output.moved} \
                    -t {output.mni2t1_warp} \
                    {input.moving} {input.fixed}
                : > {output.mni2t1_lta}
            fi
        """


rule t1_to_dwi_synthmorph_fs:
    """
    Optional FS backend for T1->DWI mapping.
    """
    input:
        moving_t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        fixed_b0="{output_path}/{subject}/masks/mean_b0.nii.gz",
    output:
        moved="{output_path}/{subject}/masks_dwi/T1_in_DWI_fs.nii.gz",
        t12dwi_lta="{output_path}/{subject}/masks_dwi/T12DWI_fs.lta",
    params:
        model=lambda w: get_mask_registration_fs_t1_to_dwi_fs_mode(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('freesurfer_fsl_ants')
    threads: lambda w: get_resource('t1_to_dwi_synthmorph_fs', 'threads', 'medium', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('t1_to_dwi_synthmorph_fs', 'mem_mb', 'medium', 12000) * attempt,
        runtime=lambda w, attempt: get_resource('t1_to_dwi_synthmorph_fs', 'runtime', 'medium', 120) * attempt
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.moved})"
            mri_synthmorph register -m {params.model} \
                -o {output.moved} \
                -t {output.t12dwi_lta} \
                {input.moving_t1} {input.fixed_b0}
        """


rule mni2t1_seed_fs:
    """
    Apply FS MNI->T1 transform to seed masks.
    """
    input:
        seed=lambda wc: get_mask_path(config['masks']['path'], path=config['masks'][wc.hemisphere]['seed_mask']['path']),
        fixed_t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        mni2t1_lta="{output_path}/{subject}/masks/MNI2T1_fs.lta",
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_fs_warp.nii.gz",
    output:
        seed_t1="{output_path}/{subject}/masks/seed_masks_t1/seed_{hemisphere}_from_mni_in_T1_fs.nii.gz",
    params:
        model=lambda w: get_mask_registration_fs_model(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('synthmorph')
    threads: 2
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.seed_t1})"

            # Apply via mri_synthmorph (license-free) for every model: it accepts
            # both an affine .lta and a nonlinear warp as the transform.
            if [ "{params.model}" = "rigid" ] || [ "{params.model}" = "affine" ]; then
                mri_synthmorph apply -m nearest {input.mni2t1_lta} {input.seed} {output.seed_t1}
            else
                mri_synthmorph apply -m nearest {input.mni2t1_warp} {input.seed} {output.seed_t1}
            fi
        """


rule t1_2dwi_seed_fs:
    """
    Map seed mask from T1 space to DWI using selected backend (fs|fsl|ants).
    """
    input:
        seed_t1="{output_path}/{subject}/masks/seed_masks_t1/seed_{hemisphere}_from_mni_in_T1_fs.nii.gz",
        mean_b0="{output_path}/{subject}/masks/mean_b0.nii.gz",
        ventriculars="{output_path}/{subject}/masks_dwi/ventriculars_in_DWI_fsl_thr.nii.gz",
        t12dwi_fsl=_fs_backend_t12dwi_fsl_input,
        t12dwi_ants=_fs_backend_t12dwi_ants_input,
        t12dwi_fs=_fs_backend_t12dwi_fs_input,
    output:
        registered="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fs.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fs_thr.nii.gz",
        corrected="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_fs_corrected.nii.gz",
    params:
        backend=lambda w: get_mask_registration_fs_t1_to_dwi_backend(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('freesurfer_fsl_ants')
    threads: 2
    run:
        shell("source {params.env_file_setter} {threads}")

        if params.backend == "fsl":
            shell(
                "flirt -in {input.seed_t1} -ref {input.mean_b0} "
                "-applyxfm -init {input.t12dwi_fsl} -interp nearestneighbour "
                "-out {output.registered}"
            )
        elif params.backend == "ants":
            shell(
                "antsApplyTransforms -d 3 -i {input.seed_t1} -r {input.mean_b0} "
                "-o {output.registered} -n NearestNeighbor -t {input.t12dwi_ants}"
            )
        elif params.backend == "fs":
            shell(
                "mri_vol2vol --mov {input.seed_t1} --targ {input.mean_b0} "
                "--lta {input.t12dwi_fs} --interp nearest --o {output.registered}"
            )
        else:
            raise ValueError(f"Unknown mask_registration_fs.t1_to_dwi_backend={params.backend!r}")

        shell("fslmaths {output.registered} -thr 0.55 -bin {output.thresholded}")
        shell("fslmaths {output.thresholded} -sub {input.ventriculars} -thr 0 -bin {output.corrected}")


rule mni2t1_targets_fs:
    """
    Apply FS MNI->T1 transform to target masks.
    """
    input:
        target=lambda wc: get_mask_path(
            config['masks']['path'],
            path=config['masks'][wc.hemisphere]['target_mask_dir'][wc.compartment]['path'],
            filename=wc.name + ".nii.gz",
        ),
        fixed_t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        mni2t1_lta="{output_path}/{subject}/masks/MNI2T1_fs.lta",
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_fs_warp.nii.gz",
    output:
        target_t1="{output_path}/{subject}/masks/targets_t1/target_{hemisphere}/{compartment}/{name}_from_mni_in_T1_fs.nii.gz",
    params:
        model=lambda w: get_mask_registration_fs_model(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('synthmorph')
    threads: 2
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.target_t1})"

            # Apply via mri_synthmorph (license-free) for every model: it accepts
            # both an affine .lta and a nonlinear warp as the transform.
            if [ "{params.model}" = "rigid" ] || [ "{params.model}" = "affine" ]; then
                mri_synthmorph apply -m nearest {input.mni2t1_lta} {input.target} {output.target_t1}
            else
                mri_synthmorph apply -m nearest {input.mni2t1_warp} {input.target} {output.target_t1}
            fi
        """


rule t1_2dwi_targets_fs:
    """
    Map target masks from T1 space to DWI using selected backend (fs|fsl|ants).
    """
    input:
        target_t1="{output_path}/{subject}/masks/targets_t1/target_{hemisphere}/{compartment}/{name}_from_mni_in_T1_fs.nii.gz",
        mean_b0="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t12dwi_fsl=_fs_backend_t12dwi_fsl_input,
        t12dwi_ants=_fs_backend_t12dwi_ants_input,
        t12dwi_fs=_fs_backend_t12dwi_fs_input,
    output:
        registered="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_fs.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_fs_thr.nii.gz",
    params:
        backend=lambda w: get_mask_registration_fs_t1_to_dwi_backend(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('freesurfer_fsl_ants')
    threads: 2
    run:
        shell("source {params.env_file_setter} {threads}")

        if params.backend == "fsl":
            shell(
                "flirt -in {input.target_t1} -ref {input.mean_b0} "
                "-applyxfm -init {input.t12dwi_fsl} -interp nearestneighbour "
                "-out {output.registered}"
            )
        elif params.backend == "ants":
            shell(
                "antsApplyTransforms -d 3 -i {input.target_t1} -r {input.mean_b0} "
                "-o {output.registered} -n NearestNeighbor -t {input.t12dwi_ants}"
            )
        elif params.backend == "fs":
            shell(
                "mri_vol2vol --mov {input.target_t1} --targ {input.mean_b0} "
                "--lta {input.t12dwi_fs} --interp nearest --o {output.registered}"
            )
        else:
            raise ValueError(f"Unknown mask_registration_fs.t1_to_dwi_backend={params.backend!r}")

        shell("fslmaths {output.registered} -thr 0.55 -bin {output.thresholded}")


rule mni2t1_exclusion_fs:
    """
    Apply FS MNI->T1 transform to exclusion masks.
    """
    input:
        exclusion=get_exclusion_source_nifti_for_registration,
        fixed_t1="{output_path}/{subject}/masks/T1_debiased.nii.gz",
        mni2t1_lta="{output_path}/{subject}/masks/MNI2T1_fs.lta",
        mni2t1_warp="{output_path}/{subject}/masks/MNI2T1_fs_warp.nii.gz",
    output:
        exclusion_t1="{output_path}/{subject}/masks/exclusion_t1/{name}_from_mni_in_T1_fs.nii.gz",
    params:
        model=lambda w: get_mask_registration_fs_model(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('synthmorph')
    threads: 2
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.exclusion_t1})"

            # Apply via mri_synthmorph (license-free) for every model: it accepts
            # both an affine .lta and a nonlinear warp as the transform.
            if [ "{params.model}" = "rigid" ] || [ "{params.model}" = "affine" ]; then
                mri_synthmorph apply -m nearest {input.mni2t1_lta} {input.exclusion} {output.exclusion_t1}
            else
                mri_synthmorph apply -m nearest {input.mni2t1_warp} {input.exclusion} {output.exclusion_t1}
            fi
        """


rule t1_2dwi_exclusion_fs:
    """
    Map exclusion masks from T1 space to DWI using selected backend (fs|fsl|ants).
    """
    input:
        exclusion_t1="{output_path}/{subject}/masks/exclusion_t1/{name}_from_mni_in_T1_fs.nii.gz",
        mean_b0="{output_path}/{subject}/masks/mean_b0.nii.gz",
        t12dwi_fsl=_fs_backend_t12dwi_fsl_input,
        t12dwi_ants=_fs_backend_t12dwi_ants_input,
        t12dwi_fs=_fs_backend_t12dwi_fs_input,
    output:
        registered="{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fs.nii.gz",
        thresholded="{output_path}/{subject}/masks_dwi/exclusion_masks/{name}_from_mni_in_DWI_fs_thr.nii.gz",
    params:
        backend=lambda w: get_mask_registration_fs_t1_to_dwi_backend(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('freesurfer_fsl_ants')
    threads: 2
    run:
        shell("source {params.env_file_setter} {threads}")

        if params.backend == "fsl":
            shell(
                "flirt -in {input.exclusion_t1} -ref {input.mean_b0} "
                "-applyxfm -init {input.t12dwi_fsl} -interp nearestneighbour "
                "-out {output.registered}"
            )
        elif params.backend == "ants":
            shell(
                "antsApplyTransforms -d 3 -i {input.exclusion_t1} -r {input.mean_b0} "
                "-o {output.registered} -n NearestNeighbor -t {input.t12dwi_ants}"
            )
        elif params.backend == "fs":
            shell(
                "mri_vol2vol --mov {input.exclusion_t1} --targ {input.mean_b0} "
                "--lta {input.t12dwi_fs} --interp nearest --o {output.registered}"
            )
        else:
            raise ValueError(f"Unknown mask_registration_fs.t1_to_dwi_backend={params.backend!r}")

        shell("fslmaths {output.registered} -thr 0.55 -bin {output.thresholded}")


rule merge_exclusions_fs:
    input:
        masks=lambda wc: find_exclusion_masks(wc, alg_override="fs"),
        reference=get_exclusion_zero_reference
    output:
        merged="{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_fs.nii.gz"
    container: config['singularity'].get('freesurfer_fsl_ants')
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
