"""MRtrix3 composite-target tractography and competitive WTA outputs.

Legacy profiles retain the historical ACT/SIFT2 endpoint-density route.  The
``p3_native_union_stop`` profile instead analyzes the accepted-seed ledger and
selects either first-hit unit contribution or first-hit arc length, as declared
by ``connectivity_weighting``.  The two routes have distinct output identities.
"""

import os
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from neurosnake.p3_maps import (
    P3_BUNDLE_SEAL_FILENAME,
    normalize_snakemake_path_inputs,
    resolve_p3_target_maps_from_input,
    sha256_file,
    verify_current_p3_bundle_seal,
    verify_p3_selected_maps_against_seal,
)


rule tckgen_composite_mrtrix_ct:
    """
    STEP 1b: Single tckgen run from seed to composite target.
    """
    wildcard_constraints:
        mode_suffix="(?:_independent)?"
    input:
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        composite="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{hemisphere}_{compartment}_{alg}_composite_target.mif",
        midline="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
    params:
        tckgen_algo=lambda w: config.get('tckgen', {}).get('algorithm', 'iFOD2'),
        spv=lambda w: config.get('tckgen', {}).get('spv_composite', config.get('tckgen', {}).get('spv', 3000)),
        step=lambda w: config.get('tckgen', {}).get('step', 0.75),
        angle=lambda w: config.get('tckgen', {}).get('angle', 45),
        minlength=lambda w: config.get('tckgen', {}).get('minlength', 10),
        maxlength=lambda w: config.get('tckgen', {}).get('maxlength', 250),
        cutoff=lambda w: config.get('tckgen', {}).get('cutoff', 0.06),
        tool_options=lambda w: get_tool_options_shell("mrtrix", "tckgen", "composite_target"),
        out_dir="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        rng_prefix=lambda w: get_mrtrix_rng_shell_prefix(
            w, "tckgen_composite_mrtrix_ct"
        ),
        rng_record_command=lambda w, threads: get_mrtrix_rng_record_shell_command(
            w,
            "tckgen_composite_mrtrix_ct",
            threads,
            f"{w.output_path}/{w.subject}/mrtrix_tract_ct/"
            f"{w.hemisphere}_{w.compartment}_{w.alg}{w.mode_suffix}/"
            f"{w.compartment}_all_rng.json",
        ),
    output:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all_seeds.csv",
        tck_stats="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all_stats.txt",
    threads: lambda w: get_resource('tckgen_mrtrix', 'threads', 'heavy', 20)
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
                -include {input.composite} \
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

            tckinfo {output.tck_all} -count > {output.tck_stats}
            {params.rng_record_command}
        """


rule sift2_weighting_mrtrix_ct:
    """
    STEP 3: Compute SIFT2 weights for the composite tractogram.
    """
    wildcard_constraints:
        mode_suffix="(?:_independent)?"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all.tck",
        semantic_validation="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/artifact_validation.json",
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        sift2_weights="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/sift2_weights.txt",
        sift2_mu="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/sift2_mu.txt",
    threads: lambda w: get_resource('sift2_weighting_mrtrix_ct', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('sift2_weighting_mrtrix_ct', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('sift2_weighting_mrtrix_ct', 'runtime', 'default', 120) * attempt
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


rule weighted_density_per_target_mrtrix_ct:
    """
    STEP 4: Filter streamlines per target and create SIFT2-weighted density maps.
    """
    wildcard_constraints:
        target_name="[^/]+",
        mode_suffix="(?:_independent)?"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all.tck",
        sift2_weights="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/sift2_weights.txt",
        target_mif="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{target_name}_from_mni_in_DWI_{alg}_thr.mif",
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        tck_target="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/to_{target_name}.tck",
        weights_target="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/weights_{target_name}.txt",
        density="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/density_{target_name}.mif",
        density_compartment="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/density_{target_name}_{compartment}.mif",
    threads: lambda w: get_resource('weighted_density_per_target_mrtrix_ct', 'threads', 'default', 6)
    resources:
        mem_mb=lambda w, attempt: get_resource('weighted_density_per_target_mrtrix_ct', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('weighted_density_per_target_mrtrix_ct', 'runtime', 'default', 120) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}

            tckedit {input.tck_all} -include {input.target_mif} {output.tck_target} \
                -tck_weights_in {input.sift2_weights} \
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


rule wta_parcellation_mrtrix_ct:
    """
    STEP 5: Winner-takes-all compartment parcellation over all cortical targets.
    """
    wildcard_constraints:
        mode_suffix="(?:_independent)?"
    input:
        density_compartment_mifs=get_mrtrix_density_compartment_mifs_ct,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    output:
        parcellation="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_parcellation.mif",
        wta_max_final="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/wta_max_final.mif",
    container: config['singularity'].get('mrtrix')
    run:
        out_dir = os.path.dirname(str(output.parcellation))
        density_mifs = list(input.density_compartment_mifs)
        n = len(density_mifs)

        if n == 0:
            raise ValueError(
                f"[wta_parcellation_mrtrix_ct] No density maps found for "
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


rule connectivity_ratio_map_mrtrix_ct:
    """
    STEP 6: Dominant connectivity ratio map (max / total) and total density.
    """
    wildcard_constraints:
        mode_suffix="(?:_independent)?"
    input:
        density_compartment_mifs=get_mrtrix_density_compartment_mifs_ct,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        wta_max_final="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/wta_max_final.mif",
    output:
        density_total="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/density_total.mif",
        dominant_ratio="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/dominant_ratio.mif",
    container: config['singularity'].get('mrtrix')
    run:
        density_mifs = list(input.density_compartment_mifs)
        if not density_mifs:
            raise ValueError(
                f"[connectivity_ratio_map_mrtrix_ct] No density maps found for "
                f"{wildcards.hemisphere}/{wildcards.compartment}/{wildcards.alg}"
            )

        shell(f"mrcalc {density_mifs[0]} {output.density_total} -force")
        for d in density_mifs[1:]:
            shell(f"mrcalc {output.density_total} {d} -add {output.density_total} -force")

        shell(
            f"mrcalc {input.wta_max_final} {output.density_total} -divide "
            f"{input.seed_mif} -mult {output.dominant_ratio} -force"
        )


rule prepare_competitive_targets_mrtrix_ct:
    """
    Competitive mode prep: build hemisphere union target and target->compartment map.
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        composite_mifs=get_all_mrtrix_composite_target_mifs,
        target_mifs=get_all_mrtrix_target_mifs,
    output:
        union_target="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_ct_competitive_union_target.mif",
        target_map="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/ct_target_compartment_map.tsv",
    params:
        mode=lambda w: get_mrtrix_mode_for_wildcards(w),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('mrtrix')
    threads: 1
    run:
        import os

        if params.mode != "competitive":
            raise ValueError("prepare_competitive_targets_mrtrix_ct is only valid in competitive mode.")

        shell("source {params.env_file_setter} {threads}")
        out_dir = os.path.dirname(str(output.union_target))
        os.makedirs(out_dir, exist_ok=True)

        composites = list(input.composite_mifs)
        if not composites:
            raise ValueError("No composite target .mif files found for competitive CT mode.")

        if len(composites) == 1:
            shell(f"mrcalc {composites[0]} 0 -gt {output.union_target} -force")
        else:
            cmd = f"mrcalc {composites[0]}"
            for c in composites[1:]:
                cmd += f" {c} -add"
            cmd += f" 0 -gt {output.union_target} -force"
            shell(cmd)

        rows = get_all_mrtrix_target_pairs(wildcards)
        with open(output.target_map, "w") as f:
            f.write("compartment\ttarget_name\ttarget_mif\n")
            for comp, name, path in rows:
                f.write(f"{comp}\t{name}\t{path}\n")


rule tckgen_composite_mrtrix_ct_competitive:
    """
    Legacy competitive CT: preserve the historical ACT/backtracking command.
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        union_target=get_mrtrix_competitive_ct_target_union,
        midline="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
    params:
        tckgen_algo=lambda w: config.get('tckgen', {}).get('algorithm', 'iFOD2'),
        spv=lambda w: config.get('tckgen', {}).get('spv_composite', config.get('tckgen', {}).get('spv', 3000)),
        step=lambda w: config.get('tckgen', {}).get('step', 0.75),
        angle=lambda w: config.get('tckgen', {}).get('angle', 45),
        minlength=lambda w: config.get('tckgen', {}).get('minlength', 10),
        maxlength=lambda w: config.get('tckgen', {}).get('maxlength', 250),
        cutoff=lambda w: config.get('tckgen', {}).get('cutoff', 0.06),
        tool_options=lambda w: get_tool_options_shell("mrtrix", "tckgen", "composite_target"),
        out_dir="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        rng_prefix=lambda w: get_mrtrix_rng_shell_prefix(
            w, "tckgen_composite_mrtrix_ct_competitive"
        ),
        rng_record_command=lambda w, threads: get_mrtrix_rng_record_shell_command(
            w,
            "tckgen_composite_mrtrix_ct_competitive",
            threads,
            f"{w.output_path}/{w.subject}/mrtrix_tract_ct/"
            f"{w.hemisphere}_{w.alg}{w.mode_suffix}/"
            f"{w.hemisphere}_all_rng.json",
        ),
    output:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        tck_stats="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_stats.txt",
    threads: lambda w: get_resource('tckgen_mrtrix', 'threads', 'heavy', 20)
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
                -include {input.union_target} \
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

            tckinfo {output.tck_all} -count > {output.tck_stats}
            {params.rng_record_command}
        """


rule tckgen_composite_mrtrix_ct_competitive_weighted:
    """
    Explicitly weighted competitive CT for the P3 native-union-stop route.

    This producer is deliberately separate from the legacy competitive rule:
    unit and path-length maps both require the accepted-seed ledger, while the
    historical ACT/SIFT2 command must remain unchanged.
    """
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        union_target=get_mrtrix_competitive_ct_target_union,
        midline="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
    params:
        tckgen_algo=lambda w: p3_tckgen_argv_token('algorithm', config.get('tckgen', {}).get('algorithm')),
        spv=lambda w: p3_tckgen_argv_token('spv', config.get('tckgen', {}).get('spv_composite', config.get('tckgen', {}).get('spv'))),
        step=lambda w: p3_tckgen_argv_token('step', config.get('tckgen', {}).get('step')),
        angle=lambda w: p3_tckgen_argv_token('angle', config.get('tckgen', {}).get('angle')),
        minlength=lambda w: p3_tckgen_argv_token('minlength', config.get('tckgen', {}).get('minlength')),
        maxlength=lambda w: p3_tckgen_argv_token('maxlength', config.get('tckgen', {}).get('maxlength')),
        cutoff=lambda w: p3_tckgen_argv_token('cutoff', config.get('tckgen', {}).get('cutoff')),
        tool_options=lambda w: get_tool_options_shell("mrtrix", "tckgen", "composite_target"),
        policy_flags=lambda w: get_mrtrix_tckgen_policy_flags(w, "ct"),
        out_dir="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        rng_prefix=lambda w: get_mrtrix_rng_shell_prefix(
            w, "tckgen_composite_mrtrix_ct_competitive_weighted"
        ),
        rng_record_command=lambda w, threads: get_mrtrix_rng_record_shell_command(
            w,
            "tckgen_composite_mrtrix_ct_competitive_weighted",
            threads,
            f"{w.output_path}/{w.subject}/mrtrix_tract_ct/"
            f"{w.hemisphere}_{w.alg}{w.mode_suffix}/"
            f"{w.hemisphere}_all_rng.json",
        ),
        p3_attester=str(PROJECT_ROOT / "workflow/scripts/record_p3_tckgen_attestation.py"),
        p3_command_cwd=lambda w: shlex.quote(str(Path.cwd().resolve())),
        p3_stochastic_record=lambda w: shlex.quote(json.dumps(get_mrtrix_p3_stochastic_record(w, "ct"), sort_keys=True, separators=(",", ":"))),
        p3_thread_guard=p3_tckgen_thread_guard(),
    output:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        tck_stats="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_stats.txt",
        producer_pre_attestation="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/p3_tckgen_pre_attestation.json",
        producer_attestation="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/p3_tckgen_attestation.json",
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


rule postanalysis_native_target_stop_mrtrix_ct_competitive:
    """Analyze composite compartments as explicit dynamic P3 channels."""
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        seeds="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        semantic_validation="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
        seed_nifti="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        midline_nifti=get_midline_exclusion_source_nifti,
        midline_mif="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif",
        union_target=get_mrtrix_competitive_ct_target_union,
        target_niftis=get_mrtrix_native_target_stop_niftis_ct,
        producer_attestation=lambda w: get_mrtrix_p3_tckgen_attestation_path(w, "ct"),
    output:
        postanalysis=directory(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/p3_postanalysis"
        ),
        union_violations=(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/native-union-violations.tck"
        ),
        midline_violations=(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/native-midline-violations.tck"
        ),
        union_info=(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/native-union-violations.tckinfo.txt"
        ),
        midline_info=(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/native-midline-violations.tckinfo.txt"
        ),
        pre_attestation=(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/p3_postanalysis_pre_attestation.json"
        ),
        attestation=(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/p3_postanalysis_attestation.json"
        ),
    params:
        enabled=lambda w: str(mrtrix_native_target_stop_enabled()).lower(),
        target_args=get_mrtrix_native_target_stop_cli_targets_ct,
        p3_stage=get_mrtrix_p3_implementation_root(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        p3_pre_attestation_command=lambda w: get_mrtrix_p3_postanalysis_attestation_command(w, "ct", "pre"),
        p3_final_attestation_command=lambda w: get_mrtrix_p3_postanalysis_attestation_command(w, "ct", "final"),
    threads: lambda w: get_resource('postanalysis_native_target_stop_mrtrix_ct_competitive', 'threads', 'default', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('postanalysis_native_target_stop_mrtrix_ct_competitive', 'mem_mb', 'heavy', 32000) * attempt,
        runtime=lambda w, attempt: get_resource('postanalysis_native_target_stop_mrtrix_ct_competitive', 'runtime', 'heavy', 480) * attempt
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
                --target-contract dynamic \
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


rule seal_p3_bundle_mrtrix_ct_competitive:
    """Seal a dynamic CT P3 bundle against exact source and audit evidence."""
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        postanalysis=lambda w: get_mrtrix_native_target_stop_postanalysis_dir(w, "ct"),
        provenance_sources=lambda w: get_mrtrix_p3_source_paths(w, "ct"),
        union_violations=lambda w: get_mrtrix_p3_audit_paths(w, "ct")["union_violations"],
        midline_violations=lambda w: get_mrtrix_p3_audit_paths(w, "ct")["midline_violations"],
        union_info=lambda w: get_mrtrix_p3_audit_paths(w, "ct")["union_info"],
        midline_info=lambda w: get_mrtrix_p3_audit_paths(w, "ct")["midline_info"],
    output:
        seal=(
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}/p3_bundle_seal.json"
        ),
    params:
        source_roles=lambda w: get_mrtrix_p3_source_roles(w, "ct"),
        producer_contract=lambda w: get_mrtrix_p3_producer_contract(w, "ct"),
        implementation_root=lambda w: get_mrtrix_p3_implementation_root(),
    threads: 1
    resources:
        mem_mb=1000,
        runtime=10,
    script:
        "../../../scripts/seal_p3_bundle.py"


rule sift2_weighting_mrtrix_ct_competitive:
    """
    Competitive mode CT: one SIFT2 weighting for the hemisphere-level tractogram.
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        semantic_validation="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
        fod="{output_path}/{subject}/fod/wm_fod_norm.mif",
        t55="{output_path}/{subject}/fod/5TT_dwi.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        sift2_weights="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/sift2_weights.txt",
        sift2_mu="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/sift2_mu.txt",
    threads: lambda w: get_resource('sift2_weighting_mrtrix_ct', 'threads', 'default', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('sift2_weighting_mrtrix_ct', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('sift2_weighting_mrtrix_ct', 'runtime', 'default', 120) * attempt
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


rule weighted_density_per_target_mrtrix_ct_competitive:
    """
    Competitive mode CT: per-target weighted density from the shared tractogram.
    """
    wildcard_constraints:
        target_name="[^/]+",
        mode_suffix="(?:_competitive)?"
    input:
        tck_all="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        sift2_weights="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/sift2_weights.txt",
        target_mif="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{target_name}_from_mni_in_DWI_{alg}_thr.mif",
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        tck_target="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/to_{compartment}_{target_name}.tck",
        weights_target="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/weights_{compartment}_{target_name}.txt",
        density="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/density_{compartment}_{target_name}.mif",
        density_compartment="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/density_{compartment}_{target_name}_seeded.mif",
    threads: lambda w: get_resource('weighted_density_per_target_mrtrix_ct', 'threads', 'default', 6)
    resources:
        mem_mb=lambda w, attempt: get_resource('weighted_density_per_target_mrtrix_ct', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('weighted_density_per_target_mrtrix_ct', 'runtime', 'default', 120) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        """
            source {params.env_file_setter} {threads}

            tckedit {input.tck_all} -include {input.target_mif} {output.tck_target} \
                -tck_weights_in {input.sift2_weights} \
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


def _get_competitive_ct_density_seeded_inputs(wc):
    base = get_mrtrix_competitive_shared_dir(wc, "ct")
    return [
        f"{base}/density_{comp}_{name}_seeded.mif"
        for comp, name, _ in get_all_mrtrix_target_pairs(wc)
    ]


rule combine_competitive_compartments_mrtrix_ct:
    """
    Competitive mode CT: aggregate per-target maps to compartments and compute WTA outputs.
    """
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        target_map=get_mrtrix_competitive_ct_target_map,
        density_seeded=_get_competitive_ct_density_seeded_inputs,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
    params:
        wta_min_ratio=lambda w: get_mrtrix_wta_min_ratio(),
        wta_eq_tolerance=lambda w: get_mrtrix_wta_eq_tolerance(),
        compartments=lambda w: get_configured_compartments(),
        mode=lambda w: get_mrtrix_mode_for_wildcards(w),
    output:
        indexed_voxels="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_compartments_indexed_voxels.mif",
        density_total="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/density_total.mif",
        dominant_ratio="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/dominant_ratio.mif",
        wta_max="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/wta_max_final.mif",
        manifest="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest.tsv",
    container: config['singularity'].get('mrtrix')
    run:
        import os

        if params.mode != "competitive":
            raise ValueError("combine_competitive_compartments_mrtrix_ct is only valid in competitive mode.")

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

        comp_to_density = {}
        shared_dir = get_mrtrix_competitive_shared_dir(wildcards, "ct")
        for comp, name, _ in rows:
            p = f"{shared_dir}/density_{comp}_{name}_seeded.mif"
            comp_to_density.setdefault(comp, []).append(p)

        raw_paths = {}
        ratio_paths = {}
        vox_paths = {}
        for comp in params.compartments:
            raw_paths[comp] = get_mrtrix_competitive_compartment_raw_path(wildcards, "ct", comp)
            ratio_paths[comp] = get_mrtrix_competitive_compartment_ratio_path(wildcards, "ct", comp)
            vox_paths[comp] = get_mrtrix_competitive_compartment_voxels_path(wildcards, "ct", comp)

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
            f.write("compartment\tindex\traw_path\tratio_path\tvoxels_path\tmode\ttie_policy\ttie_tolerance\ttie_comparison\tpositive_total_threshold\tpositive_total_comparison\tassignment_contract_version\n")
            for idx, comp in enumerate(params.compartments, start=1):
                f.write(f"{comp}\t{idx}\t{raw_paths[comp]}\t{ratio_paths[comp]}\t{vox_paths[comp]}\tcompetitive\tunassigned\t{params.wta_eq_tolerance}\texclusive\t0\texclusive\tneurosnake-categorical-assignment-v1\n")


def _get_competitive_ct_connectivity_inputs(wc):
    if get_connectivity_weighting_for_wildcards(wc) in {"unit", "path_length"}:
        return [get_mrtrix_native_target_stop_postanalysis_dir(wc, "ct")]
    return _get_competitive_ct_density_seeded_inputs(wc)


def _get_competitive_ct_p3_input(wc, value):
    if get_connectivity_weighting_for_wildcards(wc) not in {"unit", "path_length"}:
        return []
    if value == "seal":
        return [get_mrtrix_p3_bundle_seal_path(wc, "ct")]
    if value == "sources":
        return get_mrtrix_p3_source_paths(wc, "ct")
    return [get_mrtrix_p3_audit_paths(wc, "ct")[value]]


def _get_competitive_ct_p3_param(wc, value):
    if get_connectivity_weighting_for_wildcards(wc) not in {"unit", "path_length"}:
        return [] if value == "roles" else {}
    if value == "roles":
        return get_mrtrix_p3_source_roles(wc, "ct")
    if value == "contract":
        return get_mrtrix_p3_producer_contract(wc, "ct")
    raise ValueError(f"Unsupported CT P3 parameter selector: {value}")


rule combine_competitive_compartments_mrtrix_ct_weighted:
    """
    Competitive mode CT: aggregate per-target maps to compartments and compute WTA outputs.
    """
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        target_map=get_mrtrix_competitive_ct_target_map,
        raw_inputs=_get_competitive_ct_connectivity_inputs,
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif",
        p3_seal=lambda w: _get_competitive_ct_p3_input(w, "seal"),
        p3_sources=lambda w: _get_competitive_ct_p3_input(w, "sources"),
        p3_union_violations=lambda w: _get_competitive_ct_p3_input(w, "union_violations"),
        p3_midline_violations=lambda w: _get_competitive_ct_p3_input(w, "midline_violations"),
        p3_union_info=lambda w: _get_competitive_ct_p3_input(w, "union_info"),
        p3_midline_info=lambda w: _get_competitive_ct_p3_input(w, "midline_info"),
    params:
        wta_min_ratio=lambda w: get_mrtrix_wta_min_ratio(),
        wta_eq_tolerance=lambda w: get_mrtrix_wta_eq_tolerance(),
        compartments=lambda w: get_configured_compartments(),
        mode=lambda w: get_mrtrix_mode_for_wildcards(w),
        connectivity_weighting=lambda w: get_manifest_weighting_for_wildcards("mrtrix", w),
        raw_unit=lambda w: get_connectivity_raw_unit_for_wildcards("mrtrix", w),
        p3_source_roles=lambda w: _get_competitive_ct_p3_param(w, "roles"),
        p3_producer_contract=lambda w: _get_competitive_ct_p3_param(w, "contract"),
        p3_implementation_root=lambda w: get_mrtrix_p3_implementation_root(),
    output:
        indexed_voxels="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_compartments_indexed_voxels.mif",
        raw_maps=[
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}_results/"
            f"{{hemisphere}}_{compartment}_raw.mif"
            for compartment in get_configured_compartments()
        ],
        ratio_maps=[
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}_results/"
            f"{{hemisphere}}_{compartment}_ratio.mif"
            for compartment in get_configured_compartments()
        ],
        voxels_maps=[
            "{output_path}/{subject}/mrtrix_tract_ct/"
            "{hemisphere}_{alg}{mode_suffix}_results/"
            f"{{hemisphere}}_{compartment}_voxels.mif"
            for compartment in get_configured_compartments()
        ],
        density_total="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/density_total.mif",
        dominant_ratio="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/dominant_ratio.mif",
        wta_max="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/wta_max_final.mif",
        p3_seal="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/p3_bundle_seal.json",
        manifest="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest.tsv",
    container: config['singularity'].get('mrtrix')
    run:
        import os

        if params.mode != "competitive":
            raise ValueError("combine_competitive_compartments_mrtrix_ct_weighted is only valid in competitive mode.")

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

        if any(
            len(paths) != len(params.compartments)
            for paths in (output.raw_maps, output.ratio_maps, output.voxels_maps)
        ):
            raise ValueError(
                "Configured compartments differ from declared weighted CT outputs."
            )
        raw_paths = dict(zip(params.compartments, map(str, output.raw_maps)))
        ratio_paths = dict(zip(params.compartments, map(str, output.ratio_maps)))
        vox_paths = dict(zip(params.compartments, map(str, output.voxels_maps)))

        if params.connectivity_weighting in {"unit", "path_length"}:
            bundles = normalize_snakemake_path_inputs(
                input.raw_inputs, context="CT P3 postanalysis input"
            )
            seals = normalize_snakemake_path_inputs(
                input.p3_seal, context="CT P3 seal input"
            )
            if len(bundles) != 1 or len(seals) != 1:
                raise ValueError("Current CT P3 consumption requires one bundle and seal.")
            seal = verify_current_p3_bundle_seal(
                seal_path=seals[0],
                bundle_dir=bundles[0],
                source_roles=list(params.p3_source_roles),
                source_paths=normalize_snakemake_path_inputs(
                    input.p3_sources, context="CT P3 provenance sources"
                ),
                expected_producer_contract=dict(params.p3_producer_contract),
                implementation_root=str(params.p3_implementation_root),
                union_audit_tck=str(input.p3_union_violations),
                union_audit_info=str(input.p3_union_info),
                midline_audit_tck=str(input.p3_midline_violations),
                midline_audit_info=str(input.p3_midline_info),
            )
            selected_maps = resolve_p3_target_maps_from_input(
                input.raw_inputs,
                params.compartments,
                params.connectivity_weighting,
                require_dynamic=True,
            )
            verify_p3_selected_maps_against_seal(bundles[0], selected_maps, seal)
            bundle_root = Path(bundles[0]).resolve(strict=True)
            source_relative_paths = {
                comp: Path(source).resolve(strict=True).relative_to(bundle_root).as_posix()
                for comp, source in zip(params.compartments, selected_maps)
            }

            def source_input_records():
                values = [
                    ("seed_mif", str(input.seed_mif)),
                    ("p3_seal", seals[0]),
                    *(
                        (f"source_map:{comp}", str(source))
                        for comp, source in zip(params.compartments, selected_maps)
                    ),
                ]
                return [
                    {
                        "role": role,
                        "path": (
                            source_relative_paths[role.split(":", 1)[1]]
                            if role.startswith("source_map:")
                            else Path(path).name
                        ),
                        "size_bytes": Path(path).stat().st_size,
                        "sha256": sha256_file(path),
                    }
                    for role, path in values
                ]

            source_inputs_pre = source_input_records()
            source_input_ledger_sha256_pre = hashlib.sha256(
                json.dumps(
                    source_inputs_pre,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                ).encode("utf-8")
            ).hexdigest()
            shell(f"mrcalc {input.seed_mif} 0 -mult {output.indexed_voxels} -force")
            for comp, source in zip(params.compartments, selected_maps):
                shell(f'mrconvert "{source}" "{raw_paths[comp]}" -force')
            shutil.copyfile(seals[0], output.p3_seal)
            copied_seal_sha256 = sha256_file(output.p3_seal)
        else:
            comp_to_density = {}
            shared_dir = get_mrtrix_competitive_shared_dir(wildcards, "ct")
            for comp, name, _ in rows:
                p = f"{shared_dir}/density_{comp}_{name}_seeded.mif"
                comp_to_density.setdefault(comp, []).append(p)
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

        verify_p3_selected_maps_against_seal(bundles[0], selected_maps, seal)
        source_inputs_post = source_input_records()
        if source_inputs_post != source_inputs_pre:
            raise ValueError("Weighted CT source inputs changed during derivation.")
        source_input_ledger_sha256_post = hashlib.sha256(
            json.dumps(
                source_inputs_post,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        if source_input_ledger_sha256_post != source_input_ledger_sha256_pre:
            raise ValueError("Weighted CT source-input ledger changed during derivation.")

        selected_by_compartment = dict(zip(params.compartments, selected_maps))
        source_hashes = {
            comp: sha256_file(path)
            for comp, path in selected_by_compartment.items()
        }
        raw_hashes = {
            comp: sha256_file(path) for comp, path in raw_paths.items()
        }
        ratio_hashes = {
            comp: sha256_file(path) for comp, path in ratio_paths.items()
        }
        voxels_hashes = {
            comp: sha256_file(path) for comp, path in vox_paths.items()
        }
        shared_results = {
            "indexed_voxels": str(output.indexed_voxels),
            "density_total": str(output.density_total),
            "dominant_ratio": str(output.dominant_ratio),
            "wta_max": str(output.wta_max),
        }
        shared_hashes = {
            name: sha256_file(path) for name, path in shared_results.items()
        }
        seed_mif_sha256 = sha256_file(input.seed_mif)
        artifact_identity = seal["producer_contract"]["artifact_identity"]

        fields = [
            "manifest_schema_version",
            "compartment",
            "index",
            "subject",
            "hemisphere",
            "registration_backend",
            "mode",
            "mode_suffix",
            "connectivity_weighting",
            "raw_unit",
            "source_map_path",
            "source_map_sha256",
            "raw_path",
            "raw_sha256",
            "ratio_path",
            "ratio_sha256",
            "voxels_path",
            "voxels_sha256",
            "indexed_voxels_path",
            "indexed_voxels_sha256",
            "density_total_path",
            "density_total_sha256",
            "dominant_ratio_path",
            "dominant_ratio_sha256",
            "wta_max_path",
            "wta_max_sha256",
            "seed_mif_path",
            "seed_mif_sha256",
            "source_input_ledger_sha256_pre",
            "source_input_ledger_sha256_post",
            "source_inputs_stable",
            "derivation_contract_version",
            "wta_min_ratio",
            "tie_policy",
            "tie_tolerance",
            "tie_comparison",
            "positive_total_threshold",
            "positive_total_comparison",
            "assignment_contract_version",
            "p3_seal_path",
            "p3_seal_sha256",
        ]
        manifest_tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                prefix=".compartment_voxels_manifest.",
                suffix=".tmp",
                dir=out_dir,
                delete=False,
            ) as f:
                manifest_tmp = f.name
                f.write("\t".join(fields) + "\n")
                for idx, comp in enumerate(params.compartments, start=1):
                    row = {
                        "manifest_schema_version": "neurosnake-compartment-manifest-v3",
                        "compartment": comp,
                        "index": idx,
                        "subject": artifact_identity["subject"],
                        "hemisphere": artifact_identity["hemisphere"],
                        "registration_backend": artifact_identity["registration_backend"],
                        "mode": "competitive",
                        "mode_suffix": str(wildcards.mode_suffix),
                        "connectivity_weighting": params.connectivity_weighting,
                        "raw_unit": params.raw_unit,
                        "source_map_path": source_relative_paths[comp],
                        "source_map_sha256": source_hashes[comp],
                        "raw_path": Path(raw_paths[comp]).name,
                        "raw_sha256": raw_hashes[comp],
                        "ratio_path": Path(ratio_paths[comp]).name,
                        "ratio_sha256": ratio_hashes[comp],
                        "voxels_path": Path(vox_paths[comp]).name,
                        "voxels_sha256": voxels_hashes[comp],
                        "indexed_voxels_path": Path(shared_results["indexed_voxels"]).name,
                        "indexed_voxels_sha256": shared_hashes["indexed_voxels"],
                        "density_total_path": Path(shared_results["density_total"]).name,
                        "density_total_sha256": shared_hashes["density_total"],
                        "dominant_ratio_path": Path(shared_results["dominant_ratio"]).name,
                        "dominant_ratio_sha256": shared_hashes["dominant_ratio"],
                        "wta_max_path": Path(shared_results["wta_max"]).name,
                        "wta_max_sha256": shared_hashes["wta_max"],
                        "seed_mif_path": Path(str(input.seed_mif)).name,
                        "seed_mif_sha256": seed_mif_sha256,
                        "source_input_ledger_sha256_pre": source_input_ledger_sha256_pre,
                        "source_input_ledger_sha256_post": source_input_ledger_sha256_post,
                        "source_inputs_stable": "true",
                        "derivation_contract_version": "neurosnake-mrtrix-ct-derived-v1",
                        "wta_min_ratio": params.wta_min_ratio,
                        "tie_policy": "unassigned",
                        "tie_tolerance": params.wta_eq_tolerance,
                        "tie_comparison": "exclusive",
                        "positive_total_threshold": 0,
                        "positive_total_comparison": "exclusive",
                        "assignment_contract_version": "neurosnake-categorical-assignment-v1",
                        "p3_seal_path": P3_BUNDLE_SEAL_FILENAME,
                        "p3_seal_sha256": copied_seal_sha256,
                    }
                    f.write("\t".join(str(row[field]) for field in fields) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(manifest_tmp, str(output.manifest))
            manifest_tmp = None
        finally:
            if manifest_tmp is not None:
                try:
                    os.unlink(manifest_tmp)
                except FileNotFoundError:
                    pass
