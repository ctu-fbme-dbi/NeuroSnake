"""
MRtrix3 single-target compartment tractography (ST) with weighted WTA outputs.

Adapted from the same template logic as CT, but STEP 1b is per-target tckgen.
Implemented flow:
  1a. convert individual targets to .mif (shared rules)
  1b. per-target tckgen run seed -> target
  3.  per-target tcksift2 weighting
  4.  per-target weighted endpoint density maps
  5.  winner-takes-all parcellation
  6.  dominant connectivity ratio map

Step 7 (NIfTI export) is intentionally moved to generic converters in
preprocess_general.smk.
"""

import os


rule tckgen_single_target_mrtrix_st:
    """
    STEP 1b (ST variant): Per-target tckgen run from seed to one target.
    """
    wildcard_constraints:
        target_name="[^/]+",
        mode_suffix="(?:_independent)?"
    input:
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        target_mif="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{target_name}_from_mni_in_DWI_{alg}_thr.mif",
        midline="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
    params:
        tckgen_algo=lambda w: config.get('tckgen', {}).get('algorithm', 'iFOD2'),
        spv=lambda w: config.get('tckgen', {}).get('spv_single_target', config.get('tckgen', {}).get('spv', 3000)),
        step=lambda w: config.get('tckgen', {}).get('step', 0.75),
        angle=lambda w: config.get('tckgen', {}).get('angle', 45),
        minlength=lambda w: config.get('tckgen', {}).get('minlength', 10),
        maxlength=lambda w: config.get('tckgen', {}).get('maxlength', 250),
        cutoff=lambda w: config.get('tckgen', {}).get('cutoff', 0.06),
        tool_options=lambda w: get_tool_options_shell("mrtrix", "tckgen", "single_target"),
        out_dir="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        rng_prefix=lambda w: get_mrtrix_rng_shell_prefix(
            w, "tckgen_single_target_mrtrix_st"
        ),
        rng_record_command=lambda w, threads: get_mrtrix_rng_record_shell_command(
            w,
            "tckgen_single_target_mrtrix_st",
            threads,
            f"{w.output_path}/{w.subject}/mrtrix_tract_st/"
            f"{w.hemisphere}_{w.compartment}_{w.alg}{w.mode_suffix}/"
            f"to_{w.target_name}_rng.json",
        ),
    output:
        tck_target="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/to_{target_name}.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/to_{target_name}_seeds.csv",
        tck_stats="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/to_{target_name}_stats.txt",
    threads: lambda w: get_resource('tckgen_mrtrix', 'threads', 'heavy', 20)
    resources:
        mem_mb=lambda w, attempt: get_resource('tckgen_mrtrix', 'mem_mb', 'heavy', 20000) * attempt,
        runtime=lambda w, attempt: get_resource('tckgen_mrtrix', 'runtime', 'heavy', 480) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p {params.out_dir}

            {params.rng_prefix} tckgen {input.fod} {output.tck_target} \
                -algorithm {params.tckgen_algo} \
                -seed_random_per_voxel {input.seed} {params.spv} \
                -output_seeds {output.seeds} \
                -include {input.target_mif} \
                -exclude {input.midline} \
                -act {input.t55} \
                -backtrack \
                -step {params.step} \
                -angle {params.angle} \
                -minlength {params.minlength} \
                -maxlength {params.maxlength} \
                -cutoff {params.cutoff} \
                -nthreads {threads} \
                {params.tool_options} \
                -force

            tckinfo {output.tck_target} -count > {output.tck_stats}
            {params.rng_record_command}
        """


rule sift2_weighting_single_target_mrtrix_st:
    """
    STEP 3 (ST variant): Compute SIFT2 weights for each target-specific tractogram.
    """
    wildcard_constraints:
        target_name="[^/]+",
        mode_suffix="(?:_independent)?"
    input:
        tck_target="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/to_{target_name}.tck",
        semantic_validation="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/artifact_validation.json",
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        sift2_weights="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/weights_{target_name}.txt",
        sift2_mu="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/mu_{target_name}.txt",
    threads: lambda w: get_resource('sift2_weighting_single_target_mrtrix_st', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('sift2_weighting_single_target_mrtrix_st', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('sift2_weighting_single_target_mrtrix_st', 'runtime', 'default', 120) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}
            tcksift2 {input.tck_target} {input.fod} {output.sift2_weights} \
                -act {input.t55} \
                -out_mu {output.sift2_mu} \
                -nthreads {threads} \
                -force
        """


rule weighted_density_single_target_mrtrix_st:
    """
    STEP 4 (ST variant): Build weighted endpoint density map for each target.
    """
    wildcard_constraints:
        target_name="[^/]+",
        mode_suffix="(?:_independent)?"
    input:
        tck_target="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/to_{target_name}.tck",
        weights_target="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/weights_{target_name}.txt",
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        density="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/density_{target_name}.mif",
        density_compartment="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/density_{target_name}_{compartment}.mif",
    threads: lambda w: get_resource('weighted_density_single_target_mrtrix_st', 'threads', 'default', 6)
    resources:
        mem_mb=lambda w, attempt: get_resource('weighted_density_single_target_mrtrix_st', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('weighted_density_single_target_mrtrix_st', 'runtime', 'default', 120) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}

            if [ "$(wc -w < {input.weights_target})" -gt 0 ]; then
                tckmap {input.tck_target} {output.density} \
                    -template {input.seed_mif} \
                    -contrast tdi \
                    -ends_only \
                    -tck_weights_in {input.weights_target} \
                    -force
            else
                echo "[weighted_density] empty weights for {input.tck_target}; writing zero density map" >&2
                mrcalc {input.seed_mif} 0 -mult {output.density} -datatype float32 -force
            fi

            mrcalc {output.density} {input.seed_mif} -mult {output.density_compartment} -force
        """


rule wta_parcellation_mrtrix_st:
    """
    STEP 5: Winner-takes-all compartment parcellation over all cortical targets.
    """
    wildcard_constraints:
        mode_suffix="(?:_independent)?"
    input:
        density_compartment_mifs=get_mrtrix_density_compartment_mifs_st,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    output:
        parcellation="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_parcellation.mif",
        wta_max_final="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/wta_max_final.mif",
    container: config['singularity'].get('mrtrix')
    run:
        out_dir = os.path.dirname(str(output.parcellation))
        density_mifs = list(input.density_compartment_mifs)
        n = len(density_mifs)

        if n == 0:
            raise ValueError(
                f"[wta_parcellation_mrtrix_st] No density maps found for "
                f"{wildcards.hemisphere}/{wildcards.compartment}/{wildcards.alg}"
            )

        if n == 1:
            shell(f"mrcalc {input.seed_mif} 0 -gt 1 -mult {output.parcellation} -force")
            shell(f"mrconvert {density_mifs[0]} {output.wta_max_final} -force")
            return

        wta_max = f"{out_dir}/wta_max_0.mif"
        wta_label = f"{out_dir}/wta_label_0.mif"
        shell(f"mrcalc {density_mifs[0]} {wta_max} -force")
        shell(f"mrcalc {input.seed_mif} 0 -gt 1 -mult {wta_label} -force")

        for idx in range(1, n):
            label = idx + 1
            d = density_mifs[idx]
            next_max = f"{out_dir}/wta_max_{idx}.mif"
            next_label = f"{out_dir}/wta_label_{idx}.mif"
            is_winner = f"{out_dir}/wta_is_winner.mif"

            shell(f"mrcalc {d} {wta_max} -gt {is_winner} -force")
            shell(
                f"mrcalc {is_winner} {label} -mult "
                f"1 {is_winner} -subtract {wta_label} -mult "
                f"-add {next_label} -force"
            )
            shell(f"mrcalc {d} {wta_max} -max {next_max} -force")

            wta_max = next_max
            wta_label = next_label

        shell(
            f"mrcalc {wta_label} {wta_max} 0 -gt -mult "
            f"{output.parcellation} -force"
        )
        shell(f"mrconvert {wta_max} {output.wta_max_final} -force")


rule connectivity_ratio_map_mrtrix_st:
    """
    STEP 6: Dominant connectivity ratio map (max / total) and total density.
    """
    wildcard_constraints:
        mode_suffix="(?:_independent)?"
    input:
        density_compartment_mifs=get_mrtrix_density_compartment_mifs_st,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        wta_max_final="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/wta_max_final.mif",
    output:
        density_total="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/density_total.mif",
        dominant_ratio="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/dominant_ratio.mif",
    container: config['singularity'].get('mrtrix')
    run:
        density_mifs = list(input.density_compartment_mifs)
        if not density_mifs:
            raise ValueError(
                f"[connectivity_ratio_map_mrtrix_st] No density maps found for "
                f"{wildcards.hemisphere}/{wildcards.compartment}/{wildcards.alg}"
            )

        shell(f"mrcalc {density_mifs[0]} {output.density_total} -force")
        for d in density_mifs[1:]:
            shell(f"mrcalc {output.density_total} {d} -add {output.density_total} -force")

        shell(
            f"mrcalc {input.wta_max_final} {output.density_total} -divide "
            f"{input.seed_mif} -mult {output.dominant_ratio} -force"
        )


rule prepare_competitive_targets_mrtrix_st:
    """
    Competitive mode prep: build hemisphere union target and target->compartment map (ST).
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        target_mifs=get_all_mrtrix_target_mifs,
    output:
        union_target="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_st_competitive_union_target.mif",
        target_map="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/st_target_compartment_map.tsv",
    params:
        mode=lambda w: get_mrtrix_mode_for_wildcards(w),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('mrtrix')
    threads: 1
    run:
        import os

        if params.mode != "competitive":
            raise ValueError("prepare_competitive_targets_mrtrix_st is only valid in competitive mode.")

        shell("source {params.env_file_setter} {threads}")
        out_dir = os.path.dirname(str(output.union_target))
        os.makedirs(out_dir, exist_ok=True)

        targets = list(input.target_mifs)
        if not targets:
            raise ValueError("No per-target .mif files found for competitive ST mode.")

        if len(targets) == 1:
            shell(f"mrcalc {targets[0]} 0 -gt {output.union_target} -force")
        else:
            cmd = f"mrcalc {targets[0]}"
            for t in targets[1:]:
                cmd += f" {t} -add"
            cmd += f" 0 -gt {output.union_target} -force"
            shell(cmd)

        rows = get_all_mrtrix_target_pairs(wildcards)
        with open(output.target_map, "w") as f:
            f.write("compartment\ttarget_name\ttarget_mif\n")
            for comp, name, path in rows:
                f.write(f"{comp}\t{name}\t{path}\n")


rule tckgen_single_target_mrtrix_st_competitive:
    """
    Competitive mode ST: one hemisphere-level tckgen run for all targets.

    The ``p3_native_union_stop`` profile uses the validated probtrackX2-like
    mechanics: unidirectional seed starts, native stopping at the first union
    target, no ACT/backtracking, and an exact accepted-seed ledger.
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        union_target=get_mrtrix_competitive_st_target_union,
        midline="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
    params:
        tckgen_algo=lambda w: config.get('tckgen', {}).get('algorithm', 'iFOD2'),
        spv=lambda w: config.get('tckgen', {}).get('spv_single_target', config.get('tckgen', {}).get('spv', 3000)),
        step=lambda w: config.get('tckgen', {}).get('step', 0.75),
        angle=lambda w: config.get('tckgen', {}).get('angle', 45),
        minlength=lambda w: config.get('tckgen', {}).get('minlength', 10),
        maxlength=lambda w: config.get('tckgen', {}).get('maxlength', 250),
        cutoff=lambda w: config.get('tckgen', {}).get('cutoff', 0.06),
        tool_options=lambda w: get_tool_options_shell("mrtrix", "tckgen", "single_target"),
        policy_flags=lambda w: get_mrtrix_tckgen_policy_flags(w, "st"),
        out_dir="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        rng_prefix=lambda w: get_mrtrix_rng_shell_prefix(
            w, "tckgen_single_target_mrtrix_st_competitive"
        ),
        rng_record_command=lambda w, threads: get_mrtrix_rng_record_shell_command(
            w,
            "tckgen_single_target_mrtrix_st_competitive",
            threads,
            f"{w.output_path}/{w.subject}/mrtrix_tract_st/"
            f"{w.hemisphere}_{w.alg}{w.mode_suffix}/"
            f"{w.hemisphere}_all_rng.json",
        ),
    output:
        tck_all="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        tck_stats="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_stats.txt",
    threads: lambda w: int(config.get('tckgen', {}).get('threads', get_resource('tckgen_mrtrix', 'threads', 'heavy', 20)))
    resources:
        mem_mb=lambda w, attempt: get_resource('tckgen_mrtrix', 'mem_mb', 'heavy', 20000) * attempt,
        runtime=lambda w, attempt: get_resource('tckgen_mrtrix', 'runtime', 'heavy', 480) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p {params.out_dir}

            {params.rng_prefix} tckgen {input.fod} {output.tck_all} \
                -algorithm {params.tckgen_algo} \
                -seed_random_per_voxel {input.seed} {params.spv} \
                -output_seeds {output.seeds} \
                -step {params.step} \
                -angle {params.angle} \
                -minlength {params.minlength} \
                -maxlength {params.maxlength} \
                -cutoff {params.cutoff} \
                -nthreads {threads} \
                {params.policy_flags} \
                {params.tool_options} \
                -force

            tckinfo {output.tck_all} -count > {output.tck_stats}
            {params.rng_record_command}
        """


rule tckgen_single_target_mrtrix_st_competitive_weighted:
    """Explicitly weighted ST producer for native-union-stop P3 outputs."""
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        union_target=get_mrtrix_competitive_st_target_union,
        midline="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
    params:
        tckgen_algo=lambda w: p3_tckgen_argv_token('algorithm', config.get('tckgen', {}).get('algorithm')),
        spv=lambda w: p3_tckgen_argv_token('spv', config.get('tckgen', {}).get('spv_single_target', config.get('tckgen', {}).get('spv'))),
        step=lambda w: p3_tckgen_argv_token('step', config.get('tckgen', {}).get('step')),
        angle=lambda w: p3_tckgen_argv_token('angle', config.get('tckgen', {}).get('angle')),
        minlength=lambda w: p3_tckgen_argv_token('minlength', config.get('tckgen', {}).get('minlength')),
        maxlength=lambda w: p3_tckgen_argv_token('maxlength', config.get('tckgen', {}).get('maxlength')),
        cutoff=lambda w: p3_tckgen_argv_token('cutoff', config.get('tckgen', {}).get('cutoff')),
        tool_options=lambda w: get_tool_options_shell("mrtrix", "tckgen", "single_target"),
        policy_flags=lambda w: get_mrtrix_tckgen_policy_flags(w, "st"),
        out_dir="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        rng_prefix=lambda w: get_mrtrix_rng_shell_prefix(
            w, "tckgen_single_target_mrtrix_st_competitive_weighted"
        ),
        rng_record_command=lambda w, threads: get_mrtrix_rng_record_shell_command(
            w,
            "tckgen_single_target_mrtrix_st_competitive_weighted",
            threads,
            f"{w.output_path}/{w.subject}/mrtrix_tract_st/"
            f"{w.hemisphere}_{w.alg}{w.mode_suffix}/"
            f"{w.hemisphere}_all_rng.json",
        ),
        p3_attester=str(PROJECT_ROOT / "workflow/scripts/record_p3_tckgen_attestation.py"),
        p3_command_cwd=lambda w: shlex.quote(str(Path.cwd().resolve())),
        p3_stochastic_record=lambda w: shlex.quote(json.dumps(get_mrtrix_p3_stochastic_record(w, "st"), sort_keys=True, separators=(",", ":"))),
        p3_thread_guard=p3_tckgen_thread_guard(),
    output:
        tck_all="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        tck_stats="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_stats.txt",
        producer_pre_attestation="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/p3_tckgen_pre_attestation.json",
        producer_attestation="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/p3_tckgen_attestation.json",
    threads: lambda w: int(config.get('tckgen', {}).get('threads', get_resource('tckgen_mrtrix', 'threads', 'heavy', 20)))
    resources:
        mem_mb=lambda w, attempt: get_resource('tckgen_mrtrix', 'mem_mb', 'heavy', 20000) * attempt,
        runtime=lambda w, attempt: get_resource('tckgen_mrtrix', 'runtime', 'heavy', 480) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            p3_granted_threads={threads}
            {params.p3_thread_guard}
            source {params.env_file_setter} {threads}
            mkdir -p {params.out_dir}

            /opt/fsl/bin/fslpython {params.p3_attester} \
                --phase pre --output {output.producer_pre_attestation} \
                --command-cwd {params.p3_command_cwd} \
                --stochastic-record-json {params.p3_stochastic_record} \
                --causal-input "fod={input.fod}" \
                --causal-input "seed_mif={input.seed}" \
                --causal-input "union_target_mif={input.union_target}" \
                --causal-input "midline_mif={input.midline}"

            {params.rng_prefix} tckgen {input.fod} {output.tck_all} \
                -algorithm {params.tckgen_algo} \
                -seed_random_per_voxel {input.seed} {params.spv} \
                -output_seeds {output.seeds} \
                -step {params.step} \
                -angle {params.angle} \
                -minlength {params.minlength} \
                -maxlength {params.maxlength} \
                -cutoff {params.cutoff} \
                -nthreads {threads} \
                {params.policy_flags} \
                {params.tool_options} \
                -force

            tckinfo {output.tck_all} -count > {output.tck_stats}
            {params.rng_record_command}
            /opt/fsl/bin/fslpython {params.p3_attester} \
                --phase final --pre-attestation {output.producer_pre_attestation} \
                --output {output.producer_attestation} \
                --command-cwd {params.p3_command_cwd} \
                --stochastic-record-json {params.p3_stochastic_record} \
                --causal-input "fod={input.fod}" \
                --causal-input "seed_mif={input.seed}" \
                --causal-input "union_target_mif={input.union_target}" \
                --causal-input "midline_mif={input.midline}" \
                --result-file "tck={output.tck_all}" \
                --result-file "output_seeds={output.seeds}" \
                --result-file "tck_stats={output.tck_stats}"
        """


rule postanalysis_native_target_stop_mrtrix_st_competitive:
    """
    Convert a native target-stop TCK and its accepted-seed ledger into
    probtrackX2-like per-seed first-hit maps, then independently audit the
    native union-stop and midline contracts.
    """
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        semantic_validation="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
        seed_nifti="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        midline_nifti=get_midline_exclusion_source_nifti,
        midline_mif="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
        union_target=get_mrtrix_competitive_st_target_union,
        target_niftis=get_mrtrix_native_target_stop_niftis,
        producer_attestation=lambda w: get_mrtrix_p3_tckgen_attestation_path(w, "st"),
    output:
        postanalysis=directory(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/p3_postanalysis"
        ),
        union_violations=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/native-union-violations.tck"
        ),
        midline_violations=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/native-midline-violations.tck"
        ),
        union_info=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/native-union-violations.tckinfo.txt"
        ),
        midline_info=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/native-midline-violations.tckinfo.txt"
        ),
        pre_attestation=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/p3_postanalysis_pre_attestation.json"
        ),
        attestation=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/p3_postanalysis_attestation.json"
        ),
    params:
        enabled=lambda w: str(mrtrix_native_target_stop_enabled()).lower(),
        target_args=get_mrtrix_native_target_stop_cli_targets,
        p3_stage=get_mrtrix_p3_implementation_root(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        p3_pre_attestation_command=lambda w: get_mrtrix_p3_postanalysis_attestation_command(w, "st", "pre"),
        p3_final_attestation_command=lambda w: get_mrtrix_p3_postanalysis_attestation_command(w, "st", "final"),
    threads: lambda w: get_resource('postanalysis_native_target_stop_mrtrix_st_competitive', 'threads', 'default', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('postanalysis_native_target_stop_mrtrix_st_competitive', 'mem_mb', 'heavy', 32000) * attempt,
        runtime=lambda w, attempt: get_resource('postanalysis_native_target_stop_mrtrix_st_competitive', 'runtime', 'heavy', 480) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        r"""
            source {params.env_file_setter} {threads}
            test "{params.enabled}" = "true"
            test ! -e {output.postanalysis}
            {params.p3_pre_attestation_command}

            PYTHONPATH="{params.p3_stage}" \
                /opt/fsl/bin/fslpython -m p3prod.cli \
                --tck {input.tck_all} \
                --seeds {input.seeds} \
                --seed-mask {input.seed_nifti} \
                --midline-mask {input.midline_nifti} \
                {params.target_args} \
                --length-histogram-edges-mm 0,1,2,5,10,20,50,100,200 \
                --output-dir {output.postanalysis} \
                --max-voxel-step 0.25 \
                --tracking-step-mm 0.5 \
                --seed-vertex-tolerance-mm 0.001 \
                --core-tie-tolerance-mm 1e-09

            tckedit {input.tck_all} {output.union_violations} \
                -exclude {input.union_target} -nthreads {threads} -force
            tckedit {input.tck_all} {output.midline_violations} \
                -include {input.midline_mif} -nthreads {threads} -force
            tckinfo {output.union_violations} -count > {output.union_info}
            tckinfo {output.midline_violations} -count > {output.midline_info}
            awk '$1 == "count:" {{ found=1; count=$2 }} END {{ exit !(found && count == 0) }}' \
                {output.union_info}
            awk '$1 == "count:" {{ found=1; count=$2 }} END {{ exit !(found && count == 0) }}' \
                {output.midline_info}
            {params.p3_final_attestation_command}
        """


rule seal_p3_bundle_mrtrix_st_competitive:
    """Seal a frozen-target ST P3 bundle against exact source evidence."""
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        postanalysis=lambda w: get_mrtrix_native_target_stop_postanalysis_dir(w, "st"),
        provenance_sources=lambda w: get_mrtrix_p3_source_paths(w, "st"),
        union_violations=lambda w: get_mrtrix_p3_audit_paths(w, "st")["union_violations"],
        midline_violations=lambda w: get_mrtrix_p3_audit_paths(w, "st")["midline_violations"],
        union_info=lambda w: get_mrtrix_p3_audit_paths(w, "st")["union_info"],
        midline_info=lambda w: get_mrtrix_p3_audit_paths(w, "st")["midline_info"],
    output:
        seal=(
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}/p3_bundle_seal.json"
        ),
    params:
        source_roles=lambda w: get_mrtrix_p3_source_roles(w, "st"),
        producer_contract=lambda w: get_mrtrix_p3_producer_contract(w, "st"),
        implementation_root=lambda w: get_mrtrix_p3_implementation_root(),
    threads: 1
    resources:
        mem_mb=1000,
        runtime=10,
    script:
        "../../../scripts/seal_p3_bundle.py"


rule sift2_weighting_single_target_mrtrix_st_competitive:
    """
    Competitive mode ST: one SIFT2 weighting for the hemisphere-level tractogram.
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        semantic_validation="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        sift2_weights="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/sift2_weights.txt",
        sift2_mu="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/sift2_mu.txt",
    threads: lambda w: get_resource('sift2_weighting_single_target_mrtrix_st', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('sift2_weighting_single_target_mrtrix_st', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('sift2_weighting_single_target_mrtrix_st', 'runtime', 'default', 120) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}
            tcksift2 {input.tck_all} {input.fod} {output.sift2_weights} \
                -act {input.t55} \
                -out_mu {output.sift2_mu} \
                -nthreads {threads} \
                -force
        """


rule weighted_density_per_target_mrtrix_st_competitive:
    """
    Competitive mode ST: per-target weighted density from the shared tractogram.
    """
    wildcard_constraints:
        target_name="[^/]+",
        mode_suffix="(?:_competitive)?"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        weights_all="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/sift2_weights.txt",
        target_mif="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{target_name}_from_mni_in_DWI_{alg}_thr.mif",
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        tck_target="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/to_{compartment}_{target_name}.tck",
        weights_target="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/weights_{compartment}_{target_name}.txt",
        density="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/density_{compartment}_{target_name}.mif",
        density_compartment="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/density_{compartment}_{target_name}_seeded.mif",
    threads: lambda w: get_resource('weighted_density_single_target_mrtrix_st', 'threads', 'default', 6)
    resources:
        mem_mb=lambda w, attempt: get_resource('weighted_density_single_target_mrtrix_st', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('weighted_density_single_target_mrtrix_st', 'runtime', 'default', 120) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}

            tckedit {input.tck_all} -include {input.target_mif} {output.tck_target} \
                -tck_weights_in {input.weights_all} \
                -tck_weights_out {output.weights_target} \
                -force

            if [ "$(wc -w < {output.weights_target})" -gt 0 ]; then
                tckmap {output.tck_target} {output.density} \
                    -template {input.seed_mif} \
                    -contrast tdi \
                    -ends_only \
                    -tck_weights_in {output.weights_target} \
                    -force
            else
                echo "[weighted_density] 0 streamlines reached {output.tck_target}; writing zero density map" >&2
                mrcalc {input.seed_mif} 0 -mult {output.density} -datatype float32 -force
            fi

            mrcalc {output.density} {input.seed_mif} -mult {output.density_compartment} -force
        """


def _get_competitive_st_density_seeded_inputs(wc):
    base = get_mrtrix_competitive_shared_dir(wc, "st")
    return [
        f"{base}/density_{comp}_{name}_seeded.mif"
        for comp, name, _ in get_all_mrtrix_target_pairs(wc)
    ]


rule combine_competitive_compartments_mrtrix_st:
    """
    Competitive mode ST: aggregate per-target maps to compartments and compute WTA outputs.
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        target_map=get_mrtrix_competitive_st_target_map,
        density_seeded=_get_competitive_st_density_seeded_inputs,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    params:
        wta_min_ratio=lambda w: get_mrtrix_wta_min_ratio(),
        wta_eq_tolerance=lambda w: get_mrtrix_wta_eq_tolerance(),
        compartments=lambda w: get_configured_compartments(),
        mode=lambda w: get_mrtrix_mode_for_wildcards(w),
        connectivity_weighting=lambda w: get_manifest_weighting_for_wildcards("mrtrix", w),
        raw_unit=lambda w: get_connectivity_raw_unit_for_wildcards("mrtrix", w),
    output:
        indexed_voxels="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_compartments_indexed_voxels.mif",
        raw_maps=[
            "{output_path}/{subject}/mrtrix_tract_st/"
            "{hemisphere}_{alg}{mode_suffix}_results/"
            f"{{hemisphere}}_{compartment}_raw.mif"
            for compartment in get_configured_compartments()
        ],
        density_total="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/density_total.mif",
        dominant_ratio="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/dominant_ratio.mif",
        wta_max="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/wta_max_final.mif",
        manifest="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest.tsv",
    container: config['singularity'].get('mrtrix')
    run:
        import os

        if params.mode != "competitive":
            raise ValueError("combine_competitive_compartments_mrtrix_st is only valid in competitive mode.")
        if mrtrix_native_target_stop_enabled():
            raise ValueError(
                "P3 single-target outputs must be consumed from p3_postanalysis; "
                "the SIFT2 compartment combine is a legacy-only route."
            )

        out_dir = os.path.dirname(str(output.manifest))
        os.makedirs(out_dir, exist_ok=True)

        rows = []
        with open(input.target_map) as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    rows.append((parts[0], parts[1], parts[2]))
        if not rows:
            raise ValueError(f"No target rows found in {input.target_map}")

        shared_dir = get_mrtrix_competitive_shared_dir(wildcards, "st")
        comp_to_density = {}
        for comp, name, _ in rows:
            p = f"{shared_dir}/density_{comp}_{name}_seeded.mif"
            comp_to_density.setdefault(comp, []).append(p)

        if len(output.raw_maps) != len(params.compartments):
            raise ValueError(
                "Configured compartments differ from declared ST raw-map outputs."
            )
        raw_paths = dict(zip(params.compartments, map(str, output.raw_maps)))
        ratio_paths = {}
        vox_paths = {}
        for comp in params.compartments:
            ratio_paths[comp] = get_mrtrix_competitive_compartment_ratio_path(wildcards, "st", comp)
            vox_paths[comp] = get_mrtrix_competitive_compartment_voxels_path(wildcards, "st", comp)

        shell(f"mrcalc {input.seed_mif} 0 -mult {output.indexed_voxels} -force")

        for comp in params.compartments:
            dens = comp_to_density.get(comp, [])
            if not dens:
                raise ValueError(f"No competitive density inputs for compartment={comp}")
            raw = raw_paths[comp]
            if len(dens) == 1:
                shell(f"mrconvert {dens[0]} {raw} -force")
            else:
                cmd = f"mrcalc {dens[0]}"
                for d in dens[1:]:
                    cmd += f" {d} -add"
                cmd += f" {raw} -force"
                shell(cmd)

        first = raw_paths[params.compartments[0]]
        shell(f"mrconvert {first} {output.density_total} -force")
        shell(f"mrconvert {first} {output.wta_max} -force")

        for comp in params.compartments[1:]:
            shell(f"mrcalc {output.density_total} {raw_paths[comp]} -add {output.density_total} -force")
            shell(f"mrcalc {output.wta_max} {raw_paths[comp]} -max {output.wta_max} -force")

        positive_total = os.path.join(out_dir, f"{wildcards.hemisphere}_positive_total_tmp.mif")
        winner_count = os.path.join(out_dir, f"{wildcards.hemisphere}_winner_count_tmp.mif")
        unique_winner = os.path.join(out_dir, f"{wildcards.hemisphere}_unique_winner_tmp.mif")
        shell(f"mrcalc {output.density_total} 0 -gt {input.seed_mif} -mult {positive_total} -force")
        shell(f"mrcalc {input.seed_mif} 0 -mult {winner_count} -force")

        for idx, comp in enumerate(params.compartments, start=1):
            raw = raw_paths[comp]
            ratio = ratio_paths[comp]
            vox = vox_paths[comp]
            eq = os.path.join(out_dir, f"{wildcards.hemisphere}_{comp}_eq.mif")
            thr = os.path.join(out_dir, f"{wildcards.hemisphere}_{comp}_thr.mif")
            shell(f"mrcalc {positive_total} {raw} {output.density_total} -divide 0 -if {ratio} -force")
            shell(f"mrcalc {raw} {output.wta_max} -subtract -abs {params.wta_eq_tolerance} -lt {eq} -force")
            shell(f"mrcalc {ratio} {params.wta_min_ratio} -ge {thr} -force")
            shell(f"mrcalc {eq} {thr} -mult {positive_total} -mult {vox} -force")
            shell(f"mrcalc {winner_count} {vox} -add {winner_count} -force")

        shell(f"mrcalc {winner_count} 1 -eq {unique_winner} -force")
        for idx, comp in enumerate(params.compartments, start=1):
            vox = vox_paths[comp]
            shell(f"mrcalc {vox} {unique_winner} -mult {vox} -force")
            shell(f"mrcalc {vox} {idx} -mult {output.indexed_voxels} -add {output.indexed_voxels} -force")

        shell(f"mrcalc {positive_total} {output.wta_max} {output.density_total} -divide 0 -if {output.dominant_ratio} -force")
        shell(f"rm -f {positive_total} {winner_count} {unique_winner}")

        with open(output.manifest, "w") as f:
            f.write("compartment\tindex\traw_path\tratio_path\tvoxels_path\tmode\tconnectivity_weighting\traw_unit\ttie_policy\ttie_tolerance\ttie_comparison\tpositive_total_threshold\tpositive_total_comparison\tassignment_contract_version\n")
            for idx, comp in enumerate(params.compartments, start=1):
                f.write(f"{comp}\t{idx}\t{raw_paths[comp]}\t{ratio_paths[comp]}\t{vox_paths[comp]}\tcompetitive\t{params.connectivity_weighting}\t{params.raw_unit}\tunassigned\t{params.wta_eq_tolerance}\texclusive\t0\texclusive\tneurosnake-categorical-assignment-v1\n")
