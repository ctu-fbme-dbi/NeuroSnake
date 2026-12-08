# compartment_quant / reverse_tract — Waugh 2022 reverse stage (off by default).
#
# Cortex -> compartment quantitative tractography. Seed = extrastriate cortical
# grey matter (5TT vol 0, already in DWI space), excluding the striatal seed and
# (N-1) the bait cortical composites so no region both defines and measures a
# compartment. Targets = the equal-volume compartment masks. Reports per-
# compartment connection strength. Compute-heavy; enabled only on request.

rule extrastriate_gm_seed_cq:
    input:
        tt5="{output_path}/{subject}/fod/5TT_dwi.nii.gz",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        composites=get_all_composite_target_masks_for_hemisphere,
    params:
        bait_subtract=lambda w: get_cq_reverse_params()["bait_subtract"],
        out_dir="{output_path}/{subject}/masks_dwi/extrastriate_gm",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        gm="{output_path}/{subject}/masks_dwi/extrastriate_gm/{hemisphere}_{alg}_extrastriate_gm.nii.gz",
    threads: lambda w: get_resource('extrastriate_gm_seed', 'threads', 'light', 4)
    container: config['singularity'].get('mrtrix')
    run:
        import os

        os.makedirs(params.out_dir, exist_ok=True)
        gm0 = os.path.join(params.out_dir, f"{wildcards.hemisphere}_{wildcards.alg}_gm0_tmp.nii.gz")
        # 5TT volume 0 = cortical grey matter.
        shell(f'fslroi "{input.tt5}" "{gm0}" 0 1')
        shell(f'fslmaths "{gm0}" -bin -sub "{input.seed}" -thr 0 "{output.gm}"')
        if params.bait_subtract:
            for comp_mask in input.composites:
                shell(f'fslmaths "{output.gm}" -sub "{comp_mask}" -thr 0 "{output.gm}"')
        shell(f'fslmaths "{output.gm}" -bin "{output.gm}"')
        shell(f'rm -f "{gm0}"')


rule reverse_tract_fsl_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        gm=lambda w: cq_extrastriate_gm_path(w.output_path, w.subject, w.hemisphere, w.alg),
        targets=lambda w: cq_equalvol_masks_for_wildcards("fsl", w),
        bedpostx=get_bedpostx_folder,
        brain=lambda w: get_dwi_brain_mask_input(w, "quant"),
        avoid="{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_{alg}.nii.gz",
        raw_maps=get_all_compartment_raw_outputs_ct,
        source_ratio_maps=_cq_fsl_weighted_ratio_inputs,
        source_voxel_maps=_cq_fsl_weighted_voxel_inputs,
        source_indexed=_cq_fsl_weighted_indexed_input,
        source_manifest=_cq_fsl_weighted_manifest,
        source_bundle=_cq_fsl_weighted_bundle,
        source_receipts=_cq_fsl_weighted_receipts,
        source_raw_receipts=_cq_fsl_weighted_raw_receipts,
    params:
        compartments=lambda w: get_configured_compartments(),
        r_seed=config['random_seed'],
        probtrackx_bin=lambda w: get_probtrackx_executable(),
        tool_options=lambda w: get_probtrackx_tool_options("reverse_tract"),
        weighting_flag=get_probtrackx_weighting_flag,
        connectivity_weighting=lambda w: get_connectivity_weighting_for_wildcards(w) or "",
        out_dir="{output_path}/{subject}/reverse_quant/fsl_{hemisphere}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        tsv="{output_path}/{subject}/reverse_quant/fsl_{hemisphere}_{alg}{mode_suffix}_connectivity.tsv",
    threads: lambda w: get_probtrackx_resource('threads', 15)
    resources:
        mem_mb=lambda w, attempt: get_probtrackx_resource('mem_mb', 24000) * attempt,
        runtime=lambda w: get_probtrackx_resource('runtime', 720),
        gpu=lambda w: get_probtrackx_gpu_slots(),
        gpu_slots=lambda w: get_probtrackx_gpu_slots()
    container: config['singularity'].get('fsl')
    run:
        import os

        source_identity = _validate_cq_fsl_rule_inputs(
            input,
            params.compartments,
            params.connectivity_weighting,
            wildcards,
        )
        os.makedirs(params.out_dir, exist_ok=True)
        target_list = os.path.join(params.out_dir, "reverse_targets.txt")
        masks = list(input.targets)
        with open(target_list, "w") as fh:
            for m in masks:
                fh.write(str(m) + "\n")
        shell(
            f'{params.probtrackx_bin} --rseed={params.r_seed}'
            f' --samples="{input.bedpostx}/merged" --mask="{input.brain}"'
            f' --seed="{input.gm}" --avoid="{input.avoid}"'
            f' --targetmasks="{target_list}" --dir="{params.out_dir}"'
            f' --loopcheck --cthr=0.2 --onewaycondition --nsamples=5000'
            f' --sampvox=0.0 --nsteps=2000 --steplength=0.5 --forcedir --opd --os2t'
            f' {params.weighting_flag}'
            f' {params.tool_options}'
        )
        comp_to_strength = {}
        for comp, mask in zip(params.compartments, masks):
            base = os.path.basename(str(mask)).split(".nii.gz")[0]
            seeds_to = os.path.join(params.out_dir, f"seeds_to_{base}.nii.gz")
            if os.path.isfile(seeds_to):
                parts = shell(f'fslstats "{seeds_to}" -M -V', read=True).strip().split()
                comp_to_strength[comp] = float(parts[0]) * int(parts[1])
            else:
                comp_to_strength[comp] = 0.0
        _write_reverse_connectivity(
            shell,
            comp_to_strength,
            wildcards,
            "fsl",
            output.tsv,
            source_identity=source_identity,
        )


rule reverse_tract_mrtrix_ct:
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
        gm=lambda w: cq_extrastriate_gm_path(w.output_path, w.subject, w.hemisphere, w.alg),
        targets=lambda w: cq_equalvol_masks_for_wildcards("mrtrix", w),
        midline="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
    params:
        compartments=lambda w: get_configured_compartments(),
        seeds=lambda w: config.get('tckgen', {}).get('reverse_seeds', 1000000),
        step=lambda w: config.get('tckgen', {}).get('step', 0.75),
        angle=lambda w: config.get('tckgen', {}).get('angle', 45),
        minlength=lambda w: config.get('tckgen', {}).get('minlength', 10),
        maxlength=lambda w: config.get('tckgen', {}).get('maxlength', 250),
        cutoff=lambda w: config.get('tckgen', {}).get('cutoff', 0.06),
        out_dir="{output_path}/{subject}/reverse_quant/mrtrix_{hemisphere}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        tsv="{output_path}/{subject}/reverse_quant/mrtrix_{hemisphere}_{alg}{mode_suffix}_connectivity.tsv",
    threads: lambda w: get_resource('tckgen_mrtrix', 'threads', 'heavy', 20)
    resources:
        mem_mb=lambda w, attempt: get_resource('tckgen_mrtrix', 'mem_mb', 'heavy', 20000) * attempt,
        runtime=lambda w, attempt: get_resource('tckgen_mrtrix', 'runtime', 'heavy', 480) * attempt
    container: config['singularity'].get('mrtrix')
    run:
        import os

        os.makedirs(params.out_dir, exist_ok=True)
        masks = list(input.targets)
        union = os.path.join(params.out_dir, "union_targets.mif")
        shell(f'mrconvert "{masks[0]}" "{union}" -force')
        for m in masks[1:]:
            shell(f'mrcalc "{union}" "{m}" -max "{union}.t.mif" -force && mv "{union}.t.mif" "{union}"')
        tck = os.path.join(params.out_dir, "reverse.tck")
        weights = os.path.join(params.out_dir, "reverse_sift2.txt")
        shell(
            f'tckgen "{input.fod}" "{tck}" -algorithm iFOD2'
            f' -seed_image "{input.gm}" -include "{union}" -exclude "{input.midline}"'
            f' -act "{input.t55}" -backtrack -seeds {params.seeds}'
            f' -step {params.step} -angle {params.angle}'
            f' -minlength {params.minlength} -maxlength {params.maxlength}'
            f' -cutoff {params.cutoff} -nthreads {threads} -force'
        )
        shell(f'tcksift2 "{tck}" "{input.fod}" "{weights}" -act "{input.t55}" -nthreads {threads} -force')
        comp_to_strength = {}
        for comp, mask in zip(params.compartments, masks):
            sub = os.path.join(params.out_dir, f"to_{comp}.tck")
            subw = os.path.join(params.out_dir, f"to_{comp}_weights.txt")
            shell(f'tckedit "{tck}" -include "{mask}" "{sub}" '
                  f'-tck_weights_in "{weights}" -tck_weights_out "{subw}" -force')
            strength = 0.0
            if os.path.isfile(subw):
                with open(subw) as fh:
                    strength = sum(float(x) for x in fh.read().split() if x)
            comp_to_strength[comp] = strength
        _write_reverse_connectivity(shell, comp_to_strength, wildcards, "mrtrix", output.tsv)
        shell(f'rm -f "{tck}" "{union}"')
