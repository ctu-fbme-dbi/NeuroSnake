"""Mandatory semantic validation gates for tractography producers."""

from neurosnake.artifact_validation import (
    validate_mrtrix_group,
    validate_probtrackx_run,
)
from neurosnake.seed_geometry import require_seed_ledger_in_mask
from p3prod.constants import DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM


def _p3_seed_mask_for_geometry_gate(wc):
    """Seed mask of a weighted (P3) competitive cell; nothing for other routes."""
    if "_weight-" not in wc.mode_suffix:
        return []
    return [
        f"{wc.output_path}/{wc.subject}/masks_dwi/seed_masks/"
        f"seed_{wc.hemisphere}_from_mni_in_DWI_{wc.alg}_corrected.nii.gz"
    ]


def _require_p3_seeds_in_mask(seed_masks, seeds_path):
    # The P3 post-analysis stops on the first recorded seed it cannot place in
    # the seed mask, hours into the cell. The same resolver answers in a minute.
    for seed_mask in seed_masks:
        summary = require_seed_ledger_in_mask(
            str(seeds_path), str(seed_mask), DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM
        )
        print(f"NEUROSNAKE_SEED_GEOMETRY={json.dumps(summary, sort_keys=True)}")


def _mrtrix_st_independent_inventory(wc, suffix):
    names = get_target_mask_names(wc.hemisphere, wc.compartment)
    root = (
        f"{wc.output_path}/{wc.subject}/mrtrix_tract_st/"
        f"{wc.hemisphere}_{wc.compartment}_{wc.alg}{wc.mode_suffix}"
    )
    return [f"{root}/to_{name}{suffix}" for name in names]


def _fsl_checkpoint_artifact(wc, tr_type, name):
    result = (
        _fsl_ct_checkpoint_result(wc)
        if tr_type == "ct"
        else _fsl_st_checkpoint_result(wc)
    )
    return str(getattr(result.output, name))


rule validate_mrtrix_ct_independent:
    wildcard_constraints:
        mode_suffix="(?:_independent(?:_weight-(?:unit|path_length))?)?"
    input:
        tck="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all.tck",
        stats="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all_stats.txt",
        seeds="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/{compartment}_all_seeds.csv",
    output:
        receipt="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{compartment}_{alg}{mode_suffix}/artifact_validation.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_mrtrix_ct_independent", "mem_mb", "light", 1000),
        runtime=lambda w: get_resource("validate_mrtrix_ct_independent", "runtime", "light", 10),
    run:
        validate_mrtrix_group(
            tck_paths=[input.tck],
            tckinfo_paths=[input.stats],
            seed_paths=[input.seeds],
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "ct",
                "mode": "independent",
                "mode_suffix": wildcards.mode_suffix,
                "compartment": wildcards.compartment,
            },
            allow_individual_zero=False,
            inventory_root=os.path.dirname(str(input.tck)),
            inventory_pattern=f"{wildcards.compartment}_all.tck",
        )


rule validate_mrtrix_ct_competitive:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        tck="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        stats="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_stats.txt",
        seeds="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        seed_mask=_p3_seed_mask_for_geometry_gate,
    output:
        receipt="{output_path}/{subject}/mrtrix_tract_ct/{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_mrtrix_ct_competitive", "mem_mb", "light", 1000),
        runtime=lambda w: get_resource("validate_mrtrix_ct_competitive", "runtime", "light", 10),
    run:
        _require_p3_seeds_in_mask(input.seed_mask, input.seeds)
        validate_mrtrix_group(
            tck_paths=[input.tck],
            tckinfo_paths=[input.stats],
            seed_paths=[input.seeds],
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "ct",
                "mode": "competitive",
                "mode_suffix": wildcards.mode_suffix,
            },
            allow_individual_zero=False,
            inventory_root=os.path.dirname(str(input.tck)),
            inventory_pattern=f"{wildcards.hemisphere}_all.tck",
        )


rule validate_mrtrix_st_independent:
    wildcard_constraints:
        mode_suffix="(?:_independent(?:_weight-(?:unit|path_length))?)?"
    input:
        tcks=lambda w: _mrtrix_st_independent_inventory(w, ".tck"),
        stats=lambda w: _mrtrix_st_independent_inventory(w, "_stats.txt"),
        seeds=lambda w: _mrtrix_st_independent_inventory(w, "_seeds.csv"),
    output:
        receipt="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{compartment}_{alg}{mode_suffix}/artifact_validation.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_mrtrix_st_independent", "mem_mb", "light", 1000),
        runtime=lambda w: get_resource("validate_mrtrix_st_independent", "runtime", "light", 10),
    run:
        validate_mrtrix_group(
            tck_paths=list(input.tcks),
            tckinfo_paths=list(input.stats),
            seed_paths=list(input.seeds),
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "st",
                "mode": "independent",
                "mode_suffix": wildcards.mode_suffix,
                "compartment": wildcards.compartment,
            },
            allow_individual_zero=True,
            inventory_root=os.path.dirname(str(output.receipt)),
            inventory_pattern="to_*.tck",
        )


rule validate_mrtrix_st_competitive:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        tck="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all.tck",
        stats="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_stats.txt",
        seeds="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}/{hemisphere}_all_seeds.csv",
        seed_mask=_p3_seed_mask_for_geometry_gate,
    output:
        receipt="{output_path}/{subject}/mrtrix_tract_st/{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_mrtrix_st_competitive", "mem_mb", "light", 1000),
        runtime=lambda w: get_resource("validate_mrtrix_st_competitive", "runtime", "light", 10),
    run:
        _require_p3_seeds_in_mask(input.seed_mask, input.seeds)
        validate_mrtrix_group(
            tck_paths=[input.tck],
            tckinfo_paths=[input.stats],
            seed_paths=[input.seeds],
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "st",
                "mode": "competitive",
                "mode_suffix": wildcards.mode_suffix,
            },
            allow_individual_zero=False,
            inventory_root=os.path.dirname(str(input.tck)),
            inventory_pattern=f"{wildcards.hemisphere}_all.tck",
        )


rule validate_probtrackx_ct_independent:
    wildcard_constraints:
        mode_suffix="(?:_independent(?:_weight-(?:unit|path_length))?)?"
    input:
        output_seeds=_fsl_ct_output_seeds,
        target_list=_fsl_ct_target_list,
        fdt_paths=lambda w: _fsl_checkpoint_artifact(w, "ct", "fdt_paths"),
        waytotal=lambda w: _fsl_checkpoint_artifact(w, "ct", "waytotals"),
    params:
        run_dir=lambda w: _fsl_checkpoint_artifact(w, "ct", "dir_"),
    output:
        receipt="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/artifact_validation_{compartment}.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_probtrackx_ct_independent", "mem_mb", "medium", 4000),
        runtime=lambda w: get_resource("validate_probtrackx_ct_independent", "runtime", "light", 15),
    run:
        validate_probtrackx_run(
            output_seeds_path=input.output_seeds,
            target_list_path=input.target_list,
            run_dir=params.run_dir,
            waytotal_path=input.waytotal,
            fdt_paths_path=input.fdt_paths,
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "ct",
                "mode": "independent",
                "mode_suffix": wildcards.mode_suffix,
                "compartment": wildcards.compartment,
            },
        )


rule validate_probtrackx_ct_competitive:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        output_seeds=_fsl_ct_output_seeds,
        target_list=_fsl_ct_target_list,
        fdt_paths=lambda w: _fsl_checkpoint_artifact(w, "ct", "fdt_paths"),
        waytotal=lambda w: _fsl_checkpoint_artifact(w, "ct", "waytotals"),
    params:
        run_dir=lambda w: _fsl_checkpoint_artifact(w, "ct", "dir_"),
    output:
        receipt="{output_path}/{subject}/fsl_tract/tractography_ct_{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_probtrackx_ct_competitive", "mem_mb", "medium", 4000),
        runtime=lambda w: get_resource("validate_probtrackx_ct_competitive", "runtime", "light", 15),
    run:
        validate_probtrackx_run(
            output_seeds_path=input.output_seeds,
            target_list_path=input.target_list,
            run_dir=params.run_dir,
            waytotal_path=input.waytotal,
            fdt_paths_path=input.fdt_paths,
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "ct",
                "mode": "competitive",
                "mode_suffix": wildcards.mode_suffix,
            },
        )


rule validate_probtrackx_st_independent:
    wildcard_constraints:
        mode_suffix="(?:_independent(?:_weight-(?:unit|path_length))?)?"
    input:
        output_seeds=_fsl_st_output_seeds,
        target_list=_fsl_st_target_list,
        fdt_paths=lambda w: _fsl_checkpoint_artifact(w, "st", "fdt_paths"),
        waytotal=lambda w: _fsl_checkpoint_artifact(w, "st", "waytotals"),
    params:
        run_dir=lambda w: _fsl_checkpoint_artifact(w, "st", "dir_"),
    output:
        receipt="{output_path}/{subject}/fsl_tract/tractography_st_{hemisphere}_{alg}{mode_suffix}_results/artifact_validation_{compartment}.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_probtrackx_st_independent", "mem_mb", "medium", 4000),
        runtime=lambda w: get_resource("validate_probtrackx_st_independent", "runtime", "light", 15),
    run:
        validate_probtrackx_run(
            output_seeds_path=input.output_seeds,
            target_list_path=input.target_list,
            run_dir=params.run_dir,
            waytotal_path=input.waytotal,
            fdt_paths_path=input.fdt_paths,
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "st",
                "mode": "independent",
                "mode_suffix": wildcards.mode_suffix,
                "compartment": wildcards.compartment,
            },
        )


rule validate_probtrackx_st_competitive:
    wildcard_constraints:
        mode_suffix="(?:_competitive(?:_weight-(?:unit|path_length))?)?"
    input:
        output_seeds=_fsl_st_output_seeds,
        target_list=_fsl_st_target_list,
        fdt_paths=lambda w: _fsl_checkpoint_artifact(w, "st", "fdt_paths"),
        waytotal=lambda w: _fsl_checkpoint_artifact(w, "st", "waytotals"),
    params:
        run_dir=lambda w: _fsl_checkpoint_artifact(w, "st", "dir_"),
    output:
        receipt="{output_path}/{subject}/fsl_tract/tractography_st_{hemisphere}_{alg}{mode_suffix}_results/artifact_validation.json",
    threads: 1
    resources:
        mem_mb=lambda w: get_resource("validate_probtrackx_st_competitive", "mem_mb", "medium", 4000),
        runtime=lambda w: get_resource("validate_probtrackx_st_competitive", "runtime", "light", 15),
    run:
        validate_probtrackx_run(
            output_seeds_path=input.output_seeds,
            target_list_path=input.target_list,
            run_dir=params.run_dir,
            waytotal_path=input.waytotal,
            fdt_paths_path=input.fdt_paths,
            receipt_path=output.receipt,
            identity={
                "subject": wildcards.subject,
                "hemisphere": wildcards.hemisphere,
                "registration_backend": wildcards.alg,
                "tractography_type": "st",
                "mode": "competitive",
                "mode_suffix": wildcards.mode_suffix,
            },
        )
