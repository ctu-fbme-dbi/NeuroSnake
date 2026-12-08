from pathlib import Path as _FSLCTPath
from shlex import quote as _FSLCTShellQuote

from neurosnake.fsl_provenance import (
    build_fsl_compartment_derivation_contract,
    build_fsl_identity,
    build_fsl_probtrackx_argv,
    capture_fsl_probtrackx_input_state,
    capture_fsl_raw_compartment_source_state,
    create_fsl_raw_compartment_candidate,
    resolve_probtrackx_map_inventory,
    resolve_target_mask_inventory,
    seal_fsl_compartment_bundle,
    verify_fsl_probtrackx_receipt,
    verify_fsl_raw_compartment_receipt,
    write_fsl_compartment_manifest,
    write_fsl_probtrackx_output_inventory,
    write_fsl_probtrackx_receipt,
    write_fsl_raw_compartment_receipt,
)


def _fsl_ct_artifact_root(wc):
    return _FSLCTPath(wc.output_path) / wc.subject


def _fsl_ct_identity(wc, *, compartment_scope=None):
    weighting = get_connectivity_weighting_for_wildcards(wc)
    if weighting is None:
        raise ValueError("Weighted FSL CT provenance requires explicit weighting")
    return build_fsl_identity(
        subject=wc.subject,
        hemisphere=wc.hemisphere,
        registration_backend=wc.alg,
        tractography_type="ct",
        mode=get_probtrackx_mode_for_wildcards(wc),
        mode_suffix=get_mode_suffix_for_wildcards(wc),
        connectivity_weighting=weighting,
        raw_unit=get_connectivity_raw_unit_for_wildcards("fsl", wc),
        compartment_scope=compartment_scope,
    )


def _fsl_ct_checkpoint_result(wc):
    values = {
        "output_path": wc.output_path,
        "subject": wc.subject,
        "hemisphere": wc.hemisphere,
        "alg": wc.alg,
        "mode_suffix": get_mode_suffix_for_wildcards(wc),
    }
    weighted = get_connectivity_weighting_for_wildcards(wc) is not None
    if get_probtrackx_mode_for_wildcards(wc) == "competitive":
        if weighted:
            return checkpoints.run_weighted_composite_target_prob_tractography_fsl_competitive.get(
                **values
            )
        return checkpoints.run_composite_target_prob_tractography_fsl_competitive.get(
            **values
        )
    values["compartment"] = wc.compartment
    if weighted:
        return checkpoints.run_weighted_composite_target_prob_tractography_fsl_independent.get(
            **values
        )
    return checkpoints.run_composite_target_prob_tractography_fsl_independent.get(
        **values
    )


def _fsl_ct_target_list(wc):
    if get_probtrackx_mode_for_wildcards(wc) == "competitive":
        return get_ct_target_file_competitive(wc)
    return get_ct_target_file_independent(wc)


def _fsl_ct_output_seeds(wc):
    return str(_fsl_ct_checkpoint_result(wc).output.outputfiles)


def _fsl_ct_checkpoint_outputs_absent(result):
    output_seeds = str(result.output.outputfiles)
    if os.path.isfile(output_seeds):
        return False
    # Snakemake's touch executor marks a checkpoint finished without creating
    # its missing outputs (a resume whose seed omits fsl_tract) and then
    # re-evaluates this input function. Declare no dynamic files so the touch
    # pass continues; the real run produces and reads them normally.
    if workflow.touch:
        return True
    raise FileNotFoundError(output_seeds)


def _fsl_ct_declared_maps(wc):
    result = _fsl_ct_checkpoint_result(wc)
    if _fsl_ct_checkpoint_outputs_absent(result):
        return []
    return [
        str(path)
        for path in resolve_probtrackx_map_inventory(
            result.output.outputfiles,
            _fsl_ct_target_list(wc),
            result.output.dir_,
        )
    ]


def _fsl_ct_receipt_path(wc, compartment=None):
    result_dir = get_probtrackx_results_dir(wc, "ct")
    if get_probtrackx_mode_for_wildcards(wc) == "competitive":
        return os.path.join(result_dir, "fsl_probtrackx_receipt.json")
    selected = compartment or getattr(wc, "compartment", None)
    if not selected:
        raise ValueError("Independent FSL CT receipt requires a compartment")
    return os.path.join(result_dir, f"fsl_probtrackx_receipt_{selected}.json")


def _fsl_ct_receipt_input(wc):
    return _fsl_ct_receipt_path(wc)


def _fsl_ct_semantic_receipt(wc):
    result_dir = get_probtrackx_results_dir(wc, "ct")
    if get_probtrackx_mode_for_wildcards(wc) == "competitive":
        return os.path.join(result_dir, "artifact_validation.json")
    return os.path.join(
        result_dir, f"artifact_validation_{wc.compartment}.json"
    )


def _fsl_ct_all_receipt_inputs(wc):
    if get_probtrackx_mode_for_wildcards(wc) == "competitive":
        return [_fsl_ct_receipt_path(wc)]
    return [
        _fsl_ct_receipt_path(wc, compartment)
        for compartment in get_configured_compartments()
    ]


def _fsl_ct_raw_receipt_path(wc, compartment=None):
    selected = compartment or getattr(wc, "compartment", None)
    if not selected:
        raise ValueError("Weighted FSL CT raw receipt requires a compartment")
    return os.path.join(
        get_probtrackx_results_dir(wc, "ct"),
        f"{wc.hemisphere}_{selected}_raw_derivation.json",
    )


def _fsl_ct_all_raw_receipt_inputs(wc):
    return [
        _fsl_ct_raw_receipt_path(wc, compartment)
        for compartment in get_configured_compartments()
    ]


def _fsl_ct_paths(value):
    if isinstance(value, (str, os.PathLike)):
        return [str(value)]
    return [str(path) for path in value]


def _run_weighted_fsl_ct_producer(
    wc,
    input_,
    output_,
    params_,
    threads_,
    *,
    compartment_scope,
):
    """Execute and seal one weighted CT producer as a single DAG transaction."""

    root = _fsl_ct_artifact_root(wc)
    run_dir = _FSLCTPath(str(output_.dir_))
    run_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = _FSLCTPath(str(output_.receipt))
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.unlink(missing_ok=True)

    weighting = get_connectivity_weighting_for_wildcards(wc)
    probtrackx_argv = build_fsl_probtrackx_argv(
        artifact_root=root,
        random_seed=params_.r_seed,
        weighting=weighting,
        executable=get_probtrackx_executable(),
        run_dir=run_dir,
        target_list_path=input_.target,
        seed_path=input_.seed,
        avoid_path=input_.avoid,
        brain_mask_path=input_.brain_mask,
        bedpostx_path=input_.bedpostx_folder,
    )
    source_state_pre = capture_fsl_probtrackx_input_state(
        artifact_root=root,
        target_list_path=input_.target,
        seed_path=input_.seed,
        avoid_path=input_.avoid,
        brain_mask_path=input_.brain_mask,
        bedpostx_path=input_.bedpostx_folder,
    )
    command = (
        f"source {params_.env_file_setter} {threads_}\n"
        f"cd {_FSLCTShellQuote(str(root.resolve(strict=True)))}\n"
        + " ".join(_FSLCTShellQuote(token) for token in probtrackx_argv)
    )
    rule_shell(command)
    produced_maps = write_fsl_probtrackx_output_inventory(
        output_.outputfiles,
        run_dir=run_dir,
        target_list_path=input_.target,
    )
    write_fsl_probtrackx_receipt(
        receipt_path,
        artifact_root=root,
        identity=_fsl_ct_identity(wc, compartment_scope=compartment_scope),
        configured_compartments=get_configured_compartments(),
        random_seed=params_.r_seed,
        run_dir=run_dir,
        output_seeds_path=output_.outputfiles,
        target_list_path=input_.target,
        map_paths=produced_maps,
        seed_path=input_.seed,
        avoid_path=input_.avoid,
        brain_mask_path=input_.brain_mask,
        bedpostx_path=input_.bedpostx_folder,
        source_state_pre=source_state_pre,
        probtrackx_argv=probtrackx_argv,
    )


rule create_composite_targets:
    input:
        targets=find_target_masks
    output:
        created_composite_mask="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{hemisphere}_{compartment}_{alg}_composite_target.nii.gz"
    threads: lambda w: get_resource('create_composite_targets', 'threads', 'light', 4)
    container: config['singularity'].get('fsl')
    run:
        tmp = [str(p) for p in input.targets]
        out = str(output.created_composite_mask)
        if len(tmp) == 1:
            shell(f'fslmaths "{tmp[0]}" -bin "{out}"')
        else:
            cmd = f'fslmaths "{tmp[0]}" ' + " ".join(f'-add "{p}"' for p in tmp[1:]) + f' -bin "{out}"'
            shell(cmd)


rule prepare_composite_targets_independent:
    """Build one composite-target list file per compartment (independent mode input)."""
    input:
        targets=get_composite_target_masks
    output:
        output_f="{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_composite_target.txt"
    threads: lambda w: get_resource('prepare_composite_targets_independent', 'threads', 'light', 4)
    container: config['singularity'].get('bash_python')
    run:
        import os

        os.makedirs(os.path.dirname(output.output_f), exist_ok=True)
        with open(output.output_f, "w") as fh:
            for p in input.targets:
                fh.write(p + "\n")


rule prepare_composite_targets_competitive:
    """Build one hemisphere-level composite-target list file across all compartments."""
    input:
        targets=get_all_composite_target_masks_for_hemisphere
    output:
        output_f="{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_ct_competitive_targets.txt"
    threads: lambda w: get_resource('prepare_composite_targets_competitive', 'threads', 'light', 4)
    container: config['singularity'].get('bash_python')
    run:
        import os

        os.makedirs(os.path.dirname(output.output_f), exist_ok=True)
        with open(output.output_f, "w") as fh:
            for p in input.targets:
                fh.write(p + "\n")


checkpoint run_composite_target_prob_tractography_fsl_independent:
    wildcard_constraints:
        mode_suffix="(?:_independent)?"
    input:
        target="{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_composite_target.txt",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        avoid="{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_{alg}.nii.gz",
        bedpostx_folder=get_bedpostx_folder,
        brain_mask=lambda w: get_dwi_brain_mask_input(w, "fsl_tractography"),
    params:
        r_seed=config['random_seed'],
        probtrackx_bin=lambda w: get_probtrackx_executable(),
        tool_options=lambda w: get_probtrackx_tool_options("composite_target"),
        weighting_flag=get_probtrackx_weighting_flag,
        output_dir="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        name_pattern="seeds_to_*.nii.gz"
    output:
        dir_=directory("{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/"),
        outputfiles="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/output_seeds.txt",
        fdt_paths="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/fdt_paths.nii.gz",
        waytotals="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/waytotal"
    threads: lambda w: get_probtrackx_resource('threads', 15)
    resources:
        mem_mb=lambda w, attempt: get_probtrackx_resource('mem_mb', 24000) * attempt,
        runtime=lambda w: get_probtrackx_resource('runtime', 720),
        gpu=lambda w: get_probtrackx_gpu_slots(),
        gpu_slots=lambda w: get_probtrackx_gpu_slots()
    container: config['singularity'].get('fsl')
    shell:
        """
            source {params.env_file_setter} {threads}
            {params.probtrackx_bin} --rseed={params.r_seed} \
             --samples={input.bedpostx_folder}/merged \
             --mask={input.brain_mask} \
             --seed={input.seed} \
             --avoid={input.avoid} \
             --targetmasks={input.target} \
             --dir={params.output_dir} \
             --loopcheck \
             --cthr=0.2 \
             --onewaycondition \
             --nsamples=5000 \
             --sampvox=0.0 \
             --nsteps=2000 \
             --steplength=0.5 \
             --forcedir \
             --opd \
             --sampvox=0.0 \
             --forcedir \
             --os2t \
             {params.weighting_flag} \
             {params.tool_options} \
             --rseed={params.r_seed}

            mkdir -p "{params.output_dir}"
            find "{params.output_dir}" -type f -name "{params.name_pattern}" -print | sort > "{output.outputfiles}"
        """


checkpoint run_composite_target_prob_tractography_fsl_competitive:
    wildcard_constraints:
        mode_suffix="(?:_competitive)?"
    input:
        target="{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_ct_competitive_targets.txt",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        avoid="{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_{alg}.nii.gz",
        bedpostx_folder=get_bedpostx_folder,
        brain_mask=lambda w: get_dwi_brain_mask_input(w, "fsl_tractography"),
    params:
        r_seed=config['random_seed'],
        probtrackx_bin=lambda w: get_probtrackx_executable(),
        tool_options=lambda w: get_probtrackx_tool_options("composite_target"),
        weighting_flag=get_probtrackx_weighting_flag,
        output_dir="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        name_pattern="seeds_to_*.nii.gz"
    output:
        dir_=directory("{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/"),
        outputfiles="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/output_seeds.txt",
        fdt_paths="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/fdt_paths.nii.gz",
        waytotals="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/waytotal"
    threads: lambda w: get_probtrackx_resource('threads', 15)
    resources:
        mem_mb=lambda w, attempt: get_probtrackx_resource('mem_mb', 24000) * attempt,
        runtime=lambda w: get_probtrackx_resource('runtime', 720),
        gpu=lambda w: get_probtrackx_gpu_slots(),
        gpu_slots=lambda w: get_probtrackx_gpu_slots()
    container: config['singularity'].get('fsl')
    shell:
        """
            source {params.env_file_setter} {threads}
            {params.probtrackx_bin} --rseed={params.r_seed} \
             --samples={input.bedpostx_folder}/merged \
             --mask={input.brain_mask} \
             --seed={input.seed} \
             --avoid={input.avoid} \
             --targetmasks={input.target} \
             --dir={params.output_dir} \
             --loopcheck \
             --cthr=0.2 \
             --onewaycondition \
             --nsamples=5000 \
             --sampvox=0.0 \
             --nsteps=2000 \
             --steplength=0.5 \
             --forcedir \
             --opd \
             --sampvox=0.0 \
             --forcedir \
             --os2t \
             {params.weighting_flag} \
             {params.tool_options} \
             --rseed={params.r_seed}

            mkdir -p "{params.output_dir}"
            find "{params.output_dir}" -type f -name "{params.name_pattern}" -print | sort > "{output.outputfiles}"
        """


checkpoint run_weighted_composite_target_prob_tractography_fsl_independent:
    """Run and receipt one weighted independent CT producer transaction."""
    wildcard_constraints:
        mode_suffix="_independent_weight-(?:unit|path_length)"
    input:
        target="{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{compartment}_{alg}_composite_target.txt",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        avoid="{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_{alg}.nii.gz",
        bedpostx_folder=get_bedpostx_folder,
        brain_mask=lambda w: get_dwi_brain_mask_input(w, "fsl_tractography"),
    params:
        r_seed=config['random_seed'],
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    output:
        dir_=directory("{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/"),
        outputfiles="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/output_seeds.txt",
        fdt_paths="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/fdt_paths.nii.gz",
        waytotals="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{compartment}_{alg}{mode_suffix}/waytotal",
        receipt="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/fsl_probtrackx_receipt_{compartment}.json"
    threads: lambda w: get_probtrackx_resource('threads', 15)
    resources:
        mem_mb=lambda w, attempt: get_probtrackx_resource('mem_mb', 24000) * attempt,
        runtime=lambda w: get_probtrackx_resource('runtime', 720),
        gpu=lambda w: get_probtrackx_gpu_slots(),
        gpu_slots=lambda w: get_probtrackx_gpu_slots()
    container: config['singularity'].get('fsl')
    run:
        _run_weighted_fsl_ct_producer(
            wildcards,
            input,
            output,
            params,
            threads,
            compartment_scope=wildcards.compartment,
        )


checkpoint run_weighted_composite_target_prob_tractography_fsl_competitive:
    """Run and receipt one weighted competitive CT producer transaction."""
    wildcard_constraints:
        mode_suffix="_competitive_weight-(?:unit|path_length)"
    input:
        target="{output_path}/{subject}/fsl_tract/targets/{hemisphere}_{alg}_ct_competitive_targets.txt",
        seed="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        avoid="{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_{alg}.nii.gz",
        bedpostx_folder=get_bedpostx_folder,
        brain_mask=lambda w: get_dwi_brain_mask_input(w, "fsl_tractography"),
    params:
        r_seed=config['random_seed'],
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    output:
        dir_=directory("{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/"),
        outputfiles="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/output_seeds.txt",
        fdt_paths="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/fdt_paths.nii.gz",
        waytotals="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}/waytotal",
        receipt="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/fsl_probtrackx_receipt.json"
    threads: lambda w: get_probtrackx_resource('threads', 15)
    resources:
        mem_mb=lambda w, attempt: get_probtrackx_resource('mem_mb', 24000) * attempt,
        runtime=lambda w: get_probtrackx_resource('runtime', 720),
        gpu=lambda w: get_probtrackx_gpu_slots(),
        gpu_slots=lambda w: get_probtrackx_gpu_slots()
    container: config['singularity'].get('fsl')
    run:
        _run_weighted_fsl_ct_producer(
            wildcards,
            input,
            output,
            params,
            threads,
            compartment_scope="all",
        )


rule collect_probtrackx_ct_raw_compartment:
    """Create one raw per-compartment score map from mode-specific probtrackx outputs."""
    wildcard_constraints:
        mode_suffix="(?:_(?:competitive|independent))?"
    input:
        seed_file=get_probtrackx_output_seeds_file_ct,
        semantic_validation=_fsl_ct_semantic_receipt,
    params:
        mode=lambda w: get_probtrackx_mode_for_wildcards(w),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    output:
        raw="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_{compartment}_raw.nii.gz"
    threads: lambda w: get_resource('collect_probtrackx_ct_raw_compartment', 'threads', 'light', 4)
    container: config['singularity'].get('fsl')
    run:
        import os

        shell("source {params.env_file_setter} {threads}")
        out_dir = os.path.dirname(str(output.raw))
        os.makedirs(out_dir, exist_ok=True)

        with open(input.seed_file) as f:
            tract_files = [line.strip() for line in f if line.strip()]

        if not tract_files:
            raise ValueError(f"No tract files listed in {input.seed_file}")

        if params.mode == "competitive":
            expected_base = f"seeds_to_{wildcards.hemisphere}_{wildcards.compartment}_{wildcards.alg}_composite_target.nii.gz"
            selected = [p for p in tract_files if os.path.basename(p) == expected_base]
            if not selected:
                selected = [p for p in tract_files if f"_{wildcards.compartment}_{wildcards.alg}_composite_target" in os.path.basename(p)]
            if not selected:
                raise ValueError(
                    f"No competitive CT map for compartment={wildcards.compartment} in {input.seed_file}. "
                    f"Expected basename like {expected_base}"
                )
        else:
            selected = list(tract_files)

        if len(selected) == 1:
            shell(f'cp "{selected[0]}" "{output.raw}"')
        else:
            cmd = f'fslmaths "{selected[0]}"'
            for p in selected[1:]:
                cmd += f' -add "{p}"'
            cmd += f' "{output.raw}"'
            shell(cmd)


rule combine_probtrackx_ct_compartments:
    """Build ratio maps, exclusive WTA masks, indexed map, and manifest for CT."""
    wildcard_constraints:
        mode_suffix="(?:_(?:competitive|independent))?"
    input:
        raw_maps=get_all_compartment_raw_outputs_ct
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        compartments=lambda w: get_configured_compartments(),
        mode=lambda w: get_probtrackx_mode_for_wildcards(w),
        connectivity_weighting=lambda w: get_manifest_weighting_for_wildcards("fsl", w),
        raw_unit=lambda w: get_connectivity_raw_unit_for_wildcards("fsl", w),
        wta_min_ratio=lambda w: get_probtrackx_wta_min_ratio(),
        wta_eq_tolerance=lambda w: get_probtrackx_wta_eq_tolerance(),
        single_map_max_fraction=lambda w: get_probtrackx_single_map_max_fraction(),
    output:
        indexed_voxels="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_compartments_indexed_voxels.nii.gz",
        manifest="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest.tsv"
    threads: lambda w: get_resource('combine_probtrackx_ct_compartments', 'threads', 'light', 4)
    container: config['singularity'].get('fsl')
    run:
        import os

        shell("source {params.env_file_setter} {threads}")

        out_dir = os.path.dirname(str(output.manifest))
        os.makedirs(out_dir, exist_ok=True)

        if len(input.raw_maps) != len(params.compartments):
            raise ValueError("Mismatch between configured compartments and produced CT raw maps")

        ratio_paths = {
            comp: get_compartment_ratio_path(wildcards, "ct", comp)
            for comp in params.compartments
        }
        voxel_paths = {
            comp: get_compartment_voxel_path(wildcards, "ct", comp)
            for comp in params.compartments
        }

        for p in list(ratio_paths.values()) + list(voxel_paths.values()):
            os.makedirs(os.path.dirname(p), exist_ok=True)

        total_map = os.path.join(out_dir, f"{wildcards.hemisphere}_ct_total_raw_tmp.nii.gz")
        max_map = os.path.join(out_dir, f"{wildcards.hemisphere}_ct_max_raw_tmp.nii.gz")
        nonzero_total = os.path.join(out_dir, f"{wildcards.hemisphere}_ct_total_nonzero_tmp.nii.gz")
        winner_count = os.path.join(out_dir, f"{wildcards.hemisphere}_ct_winner_count_tmp.nii.gz")
        unique_winner = os.path.join(out_dir, f"{wildcards.hemisphere}_ct_unique_winner_tmp.nii.gz")

        shell(f'fslmaths "{input.raw_maps[0]}" -mul 0 "{output.indexed_voxels}"')

        if len(params.compartments) == 1:
            comp = params.compartments[0]
            raw = input.raw_maps[0]
            ratio = ratio_paths[comp]
            voxels = voxel_paths[comp]

            shell(f'fslmaths "{raw}" -bin "{ratio}"')
            max_v = float(
                shell(f'fslstats "{raw}" -R', read=True).strip().split()[1]
            )
            thr_v = max_v * float(params.single_map_max_fraction)
            shell(f'fslmaths "{raw}" -thr {thr_v} -bin "{voxels}"')
            shell(f'fslmaths "{voxels}" -mul 1 "{output.indexed_voxels}"')
        else:
            cmd_total = f'fslmaths "{input.raw_maps[0]}"'
            for p in input.raw_maps[1:]:
                cmd_total += f' -add "{p}"'
            cmd_total += f' "{total_map}"'
            shell(cmd_total)

            cmd_max = f'fslmaths "{input.raw_maps[0]}"'
            for p in input.raw_maps[1:]:
                cmd_max += f' -max "{p}"'
            cmd_max += f' "{max_map}"'
            shell(cmd_max)

            shell(f'fslmaths "{total_map}" -thr 0 -bin "{nonzero_total}"')
            shell(f'fslmaths "{input.raw_maps[0]}" -mul 0 "{winner_count}"')

            for idx, comp in enumerate(params.compartments, start=1):
                raw = input.raw_maps[idx - 1]
                ratio = ratio_paths[comp]
                voxels = voxel_paths[comp]

                eq = os.path.join(out_dir, f"{wildcards.hemisphere}_ct_{comp}_eq_tmp.nii.gz")
                thr = os.path.join(out_dir, f"{wildcards.hemisphere}_ct_{comp}_thr_tmp.nii.gz")
                shell(f'fslmaths "{raw}" -div "{total_map}" -mas "{nonzero_total}" "{ratio}"')
                shell(
                    f'fslmaths "{raw}" -sub "{max_map}" -abs '
                    f'-thr {params.wta_eq_tolerance} -binv "{eq}"'
                )
                shell(f'fslmaths "{ratio}" -thr {params.wta_min_ratio} -bin "{thr}"')
                shell(f'fslmaths "{eq}" -mul "{thr}" -mul "{nonzero_total}" "{voxels}"')
                shell(f'fslmaths "{winner_count}" -add "{voxels}" "{winner_count}"')

            shell(f'fslmaths "{winner_count}" -uthr 1 -bin "{unique_winner}"')
            for idx, comp in enumerate(params.compartments, start=1):
                voxels = voxel_paths[comp]
                shell(f'fslmaths "{voxels}" -mul "{unique_winner}" "{voxels}"')
                shell(f'fslmaths "{voxels}" -mul {idx} -add "{output.indexed_voxels}" "{output.indexed_voxels}"')

        with open(output.manifest, "w") as f:
            f.write("compartment\tindex\traw_path\tratio_path\tvoxels_path\tmode\tconnectivity_weighting\traw_unit\ttie_policy\ttie_tolerance\ttie_comparison\tpositive_total_threshold\tpositive_total_comparison\tassignment_contract_version\n")
            for idx, comp in enumerate(params.compartments, start=1):
                f.write(
                    f"{comp}\t{idx}\t{input.raw_maps[idx - 1]}\t{ratio_paths[comp]}\t{voxel_paths[comp]}\t{params.mode}\t{params.connectivity_weighting}\t{params.raw_unit}\tunassigned\t{params.wta_eq_tolerance}\texclusive\t0\texclusive\tneurosnake-categorical-assignment-v1\n"
                )


rule collect_weighted_probtrackx_ct_raw_compartment:
    """Select only the exact, receipted weighted CT map for one compartment."""
    wildcard_constraints:
        mode_suffix="_(?:competitive|independent)_weight-(?:unit|path_length)"
    input:
        maps=_fsl_ct_declared_maps,
        receipt=_fsl_ct_receipt_input,
        semantic_validation=_fsl_ct_semantic_receipt,
    params:
        mode=lambda w: get_probtrackx_mode_for_wildcards(w),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    output:
        raw="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_{compartment}_raw.nii.gz",
        raw_receipt="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_{compartment}_raw_derivation.json"
    threads: lambda w: get_resource('collect_probtrackx_ct_raw_compartment', 'threads', 'light', 4)
    container: config['singularity'].get('fsl')
    run:
        shell("source {params.env_file_setter} {threads}")
        out_dir = os.path.dirname(str(output.raw))
        os.makedirs(out_dir, exist_ok=True)

        scope = "all" if params.mode == "competitive" else wildcards.compartment
        verified = verify_fsl_probtrackx_receipt(
            input.receipt,
            expected_identity=_fsl_ct_identity(
                wildcards, compartment_scope=scope
            ),
            expected_compartments=get_configured_compartments(),
            expected_random_seed=config['random_seed'],
            artifact_root=_fsl_ct_artifact_root(wildcards),
            expected_map_paths=_fsl_ct_paths(input.maps),
        )
        selected = list(
            verified.map_paths_by_compartment.get(wildcards.compartment, ())
        )
        if not selected:
            raise ValueError(
                "Weighted CT receipt has no exact map for "
                f"compartment={wildcards.compartment}"
            )
        if params.mode == "competitive" and len(selected) != 1:
            raise ValueError(
                "Competitive weighted CT requires exactly one map per compartment"
            )
        source_state_pre = capture_fsl_raw_compartment_source_state(
            input.receipt,
            artifact_root=_fsl_ct_artifact_root(wildcards),
            verified_producer=verified,
            compartment=wildcards.compartment,
        )

        candidate, derivation_argv = create_fsl_raw_compartment_candidate(
            output.raw, selected
        )
        try:
            shell(" ".join(_FSLCTShellQuote(value) for value in derivation_argv))
            write_fsl_raw_compartment_receipt(
                output.raw_receipt,
                artifact_root=_fsl_ct_artifact_root(wildcards),
                identity=_fsl_ct_identity(wildcards),
                compartment=wildcards.compartment,
                configured_compartments=get_configured_compartments(),
                random_seed=config['random_seed'],
                producer_receipt_path=input.receipt,
                source_state_pre=source_state_pre,
                raw_candidate_path=candidate,
                derivation_argv=derivation_argv,
                raw_path=output.raw,
            )
        finally:
            candidate.unlink(missing_ok=True)


rule combine_weighted_probtrackx_ct_compartments:
    """Create and seal all weighted CT raw/ratio/voxel/indexed artifacts."""
    wildcard_constraints:
        mode_suffix="_(?:competitive|independent)_weight-(?:unit|path_length)"
    input:
        raw_maps=get_all_compartment_raw_outputs_ct,
        receipts=_fsl_ct_all_receipt_inputs,
        raw_receipts=_fsl_ct_all_raw_receipt_inputs,
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        compartments=lambda w: get_configured_compartments(),
        mode=lambda w: get_probtrackx_mode_for_wildcards(w),
        wta_min_ratio=lambda w: get_probtrackx_wta_min_ratio(),
        wta_eq_tolerance=lambda w: get_probtrackx_wta_eq_tolerance(),
        single_map_max_fraction=lambda w: get_probtrackx_single_map_max_fraction(),
    output:
        ratio_maps=[
            "{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_"
            + compartment
            + "_ratio.nii.gz"
            for compartment in get_configured_compartments()
        ],
        voxel_maps=[
            "{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_"
            + compartment
            + "_voxels.nii.gz"
            for compartment in get_configured_compartments()
        ],
        indexed_voxels="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/{hemisphere}_compartments_indexed_voxels.nii.gz",
        manifest="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/compartment_voxels_manifest.tsv",
        seal="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/fsl_compartment_bundle.json"
    threads: lambda w: get_resource('combine_probtrackx_ct_compartments', 'threads', 'light', 4)
    container: config['singularity'].get('fsl')
    run:
        shell("source {params.env_file_setter} {threads}")

        out_dir = os.path.dirname(str(output.manifest))
        os.makedirs(out_dir, exist_ok=True)
        raw_paths = _fsl_ct_paths(input.raw_maps)
        receipt_paths = _fsl_ct_paths(input.receipts)
        raw_receipt_paths = _fsl_ct_paths(input.raw_receipts)
        ratio_values = _fsl_ct_paths(output.ratio_maps)
        voxel_values = _fsl_ct_paths(output.voxel_maps)
        if not (
            len(raw_paths)
            == len(ratio_values)
            == len(voxel_values)
            == len(params.compartments)
        ):
            raise ValueError(
                "Mismatch between configured compartments and weighted CT artifacts"
            )

        receipt_scopes = (
            ["all"] if params.mode == "competitive" else list(params.compartments)
        )
        if len(receipt_paths) != len(receipt_scopes):
            raise ValueError("Weighted CT receipt count differs from mode")
        for receipt_path, scope in zip(
            receipt_paths, receipt_scopes, strict=True
        ):
            verify_fsl_probtrackx_receipt(
                receipt_path,
                expected_identity=_fsl_ct_identity(
                    wildcards, compartment_scope=scope
                ),
                expected_compartments=params.compartments,
                expected_random_seed=config['random_seed'],
                artifact_root=_fsl_ct_artifact_root(wildcards),
            )

        producer_by_compartment = (
            {compartment: receipt_paths[0] for compartment in params.compartments}
            if params.mode == "competitive"
            else dict(zip(params.compartments, receipt_paths, strict=True))
        )
        if len(raw_receipt_paths) != len(params.compartments):
            raise ValueError("Weighted CT raw receipt count differs from compartments")
        for compartment, raw_path, raw_receipt_path in zip(
            params.compartments,
            raw_paths,
            raw_receipt_paths,
            strict=True,
        ):
            verify_fsl_raw_compartment_receipt(
                raw_receipt_path,
                expected_identity=_fsl_ct_identity(wildcards),
                expected_compartment=compartment,
                expected_compartments=params.compartments,
                expected_random_seed=config['random_seed'],
                artifact_root=_fsl_ct_artifact_root(wildcards),
                expected_raw_path=raw_path,
                expected_producer_receipt_path=producer_by_compartment[compartment],
            )

        ratio_paths = dict(zip(params.compartments, ratio_values, strict=True))
        voxel_paths = dict(zip(params.compartments, voxel_values, strict=True))

        total_map = os.path.join(
            out_dir, f"{wildcards.hemisphere}_ct_total_raw_tmp.nii.gz"
        )
        max_map = os.path.join(
            out_dir, f"{wildcards.hemisphere}_ct_max_raw_tmp.nii.gz"
        )
        nonzero_total = os.path.join(
            out_dir, f"{wildcards.hemisphere}_ct_total_nonzero_tmp.nii.gz"
        )
        winner_count = os.path.join(
            out_dir, f"{wildcards.hemisphere}_ct_winner_count_tmp.nii.gz"
        )
        unique_winner = os.path.join(
            out_dir, f"{wildcards.hemisphere}_ct_unique_winner_tmp.nii.gz"
        )

        shell(f'fslmaths "{raw_paths[0]}" -mul 0 "{output.indexed_voxels}"')

        if len(params.compartments) == 1:
            compartment = params.compartments[0]
            raw = raw_paths[0]
            ratio = ratio_paths[compartment]
            voxels = voxel_paths[compartment]

            shell(f'fslmaths "{raw}" -bin "{ratio}"')
            max_value = float(
                shell(f'fslstats "{raw}" -R', read=True).strip().split()[1]
            )
            threshold = max_value * float(params.single_map_max_fraction)
            shell(f'fslmaths "{raw}" -thr {threshold} -bin "{voxels}"')
            shell(
                f'fslmaths "{voxels}" -mul 1 "{output.indexed_voxels}"'
            )
        else:
            total_command = f'fslmaths "{raw_paths[0]}"'
            for path in raw_paths[1:]:
                total_command += f' -add "{path}"'
            total_command += f' "{total_map}"'
            shell(total_command)

            max_command = f'fslmaths "{raw_paths[0]}"'
            for path in raw_paths[1:]:
                max_command += f' -max "{path}"'
            max_command += f' "{max_map}"'
            shell(max_command)

            shell(f'fslmaths "{total_map}" -thr 0 -bin "{nonzero_total}"')
            shell(f'fslmaths "{raw_paths[0]}" -mul 0 "{winner_count}"')

            for index, compartment in enumerate(params.compartments, start=1):
                raw = raw_paths[index - 1]
                ratio = ratio_paths[compartment]
                voxels = voxel_paths[compartment]
                equal_map = os.path.join(
                    out_dir,
                    f"{wildcards.hemisphere}_ct_{compartment}_eq_tmp.nii.gz",
                )
                threshold_map = os.path.join(
                    out_dir,
                    f"{wildcards.hemisphere}_ct_{compartment}_thr_tmp.nii.gz",
                )
                shell(
                    f'fslmaths "{raw}" -div "{total_map}" '
                    f'-mas "{nonzero_total}" "{ratio}"'
                )
                shell(
                    f'fslmaths "{raw}" -sub "{max_map}" -abs '
                    f'-thr {params.wta_eq_tolerance} -binv "{equal_map}"'
                )
                shell(
                    f'fslmaths "{ratio}" -thr {params.wta_min_ratio} '
                    f'-bin "{threshold_map}"'
                )
                shell(
                    f'fslmaths "{equal_map}" -mul "{threshold_map}" '
                    f'-mul "{nonzero_total}" "{voxels}"'
                )
                shell(
                    f'fslmaths "{winner_count}" -add "{voxels}" '
                    f'"{winner_count}"'
                )

            shell(f'fslmaths "{winner_count}" -uthr 1 -bin "{unique_winner}"')
            for index, compartment in enumerate(params.compartments, start=1):
                voxels = voxel_paths[compartment]
                shell(
                    f'fslmaths "{voxels}" -mul "{unique_winner}" "{voxels}"'
                )
                shell(
                    f'fslmaths "{voxels}" -mul {index} '
                    f'-add "{output.indexed_voxels}" '
                    f'"{output.indexed_voxels}"'
                )

        identity = _fsl_ct_identity(wildcards)
        derivation = build_fsl_compartment_derivation_contract(
            wta_min_ratio=params.wta_min_ratio,
            wta_eq_tolerance=params.wta_eq_tolerance,
            single_map_max_fraction=params.single_map_max_fraction,
        )
        write_fsl_compartment_manifest(
            output.manifest,
            identity=identity,
            compartments=params.compartments,
            raw_paths=raw_paths,
            ratio_paths=ratio_values,
            voxel_paths=voxel_values,
            derivation_contract=derivation,
        )
        seal_fsl_compartment_bundle(
            output.seal,
            artifact_root=_fsl_ct_artifact_root(wildcards),
            identity=identity,
            configured_compartments=params.compartments,
            random_seed=config['random_seed'],
            receipt_paths=receipt_paths,
            raw_derivation_receipt_paths=raw_receipt_paths,
            raw_paths=raw_paths,
            ratio_paths=ratio_values,
            voxel_paths=voxel_values,
            indexed_voxels_path=output.indexed_voxels,
            manifest_path=output.manifest,
            derivation_contract=derivation,
        )
