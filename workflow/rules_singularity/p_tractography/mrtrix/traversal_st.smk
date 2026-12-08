# MRtrix traversal route (opt-in via WTA_tractography.mrtrix_traversal).
#
# traversal_cell_mrtrix_st is the only place tckgen runs for a hemisphere. It
# writes one untruncated tractogram. traversal_postanalysis_mrtrix_st derives
# both the traversal and first-entry readouts from that same file and never
# rewrites it. Nothing here writes into the P3 or mrtrix_tract_st namespaces.
# Argument and path contracts live in neurosnake/traversal_route.py.
#
# Both rules run under params.python (default: the Snakemake interpreter), so
# the host needs the neurosnake environment and a container runtime. Their logs
# go under mrtrix_traversal_st/logs/, outside every declared output directory.

from pathlib import Path as _TraversalPath

TRAVERSAL_REPO_ROOT = str(_TraversalPath(workflow.basedir).resolve().parent)


# Keyword arguments are passed as dict literals: Snakemake's parser reads a
# line that starts with a directive name (threads=, container=, ...) inside a
# function body as a rule keyword and rejects it.
def _traversal_cell_argv(wc):
    settings = get_mrtrix_traversal_settings()
    paths = traversal_cell_paths(wc.output_path, wc.subject, wc.hemisphere, wc.alg)
    options = {
        "subject_dir": f"{wc.output_path}/{wc.subject}",
        "subject": wc.subject,
        "hemisphere": wc.hemisphere,
        "alg": wc.alg,
        "results": f"{paths['root']}/cell",
        "scratch": paths["scratch"],
        "container": config["singularity"]["mrtrix"],
        "runtime": get_traversal_runtime(),
        "threads": settings["threads"],
        "starts_per_voxel": settings["starts_per_voxel"],
        "campaign": settings["campaign"],
        "expected_source_commit": get_repository_head_commit(),
    }
    return build_cell_arguments(**options)


def _traversal_driver_argv(wc):
    settings = get_mrtrix_traversal_settings()
    paths = traversal_cell_paths(wc.output_path, wc.subject, wc.hemisphere, wc.alg)
    post = traversal_postanalysis_paths(wc.output_path, wc.subject, wc.hemisphere, wc.alg)
    targets = get_traversal_target_masks(wc.output_path, wc.subject, wc.hemisphere, wc.alg)
    options = {
        "subject_dir": f"{wc.output_path}/{wc.subject}",
        "cell_dir": str(Path(paths["tck"]).parent),
        "subject": wc.subject,
        "hemisphere": wc.hemisphere,
        "alg": wc.alg,
        "output_dir": post["bundle"],
        "evidence_dir": post["evidence"],
        "container": config["singularity"]["mrtrix"],
        "runtime": get_traversal_runtime(),
        "threads": settings["threads"],
        "starts_per_voxel": settings["starts_per_voxel"],
        "campaign": settings["campaign"],
        "expected_source_commit": get_repository_head_commit(),
        "expected_mrtrix_commit": settings["expected_mrtrix_commit"],
        "target_specs": ordered_target_arguments(targets),
    }
    return build_driver_arguments(**options)


rule traversal_cell_mrtrix_st:
    input:
        fod = "{output_path}/{subject}/fod/wm_fod_norm.mif",
        seed = "{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        exclude = "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_{alg}.nii.gz",
    output:
        tck = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/cell/{subject}_{hemisphere}_{alg}/{subject}_{hemisphere}_{alg}.tck",
        seeds = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/cell/{subject}_{hemisphere}_{alg}/{subject}_{hemisphere}_{alg}_seeds.csv",
        tckinfo = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/cell/{subject}_{hemisphere}_{alg}/{subject}_{hemisphere}_{alg}_stats.txt",
        artifact_validation = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/cell/{subject}_{hemisphere}_{alg}/artifact_validation.json",
        provenance = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/cell/{subject}_{hemisphere}_{alg}/cell_provenance.json",
    log:
        "{output_path}/{subject}/mrtrix_traversal_st/logs/{hemisphere}_{alg}_cell.log",
    params:
        env_file_setter = lambda wc: config['singularity'].get('env_file_setter', ''),
        python = lambda wc: get_mrtrix_traversal_python(),
        cell_script = f"{TRAVERSAL_REPO_ROOT}/{CELL_SCRIPT}",
        cell_args = lambda wc: shell_join(_traversal_cell_argv(wc)[1:]),
        scratch = lambda wc: traversal_cell_paths(wc.output_path, wc.subject, wc.hemisphere, wc.alg)["scratch"],
    threads: get_mrtrix_traversal_settings()["threads"] if mrtrix_traversal_enabled() else 1
    resources:
        mem_mb = lambda wc, attempt: get_resource('traversal_cell_mrtrix_st', 'mem_mb', 'heavy', 32000) * attempt,
        runtime = lambda wc: get_resource('traversal_cell_mrtrix_st', 'runtime', 'heavy', 2880),
    # No container directive, on purpose. run_traversal_cell.py starts
    # the MRtrix image itself (`<runtime> exec <image>`) and records the image
    # file's SHA-256. Wrapping this host-side step in Snakemake's container would nest
    # two runtimes and move the scratch and results binds the script depends on.
    shell:
        r"""
            source {params.env_file_setter} {threads}
            {params.python} {params.cell_script} {params.cell_args} > {log} 2>&1
            rm -rf {params.scratch}
        """


rule traversal_postanalysis_mrtrix_st:
    input:
        tck = rules.traversal_cell_mrtrix_st.output.tck,
        seeds = rules.traversal_cell_mrtrix_st.output.seeds,
        tckinfo = rules.traversal_cell_mrtrix_st.output.tckinfo,
        artifact_validation = rules.traversal_cell_mrtrix_st.output.artifact_validation,
        provenance = rules.traversal_cell_mrtrix_st.output.provenance,
        fod = "{output_path}/{subject}/fod/wm_fod_norm.mif",
        seed = "{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz",
        exclude = "{output_path}/{subject}/masks_dwi/exclusion_masks/exclusion_in_DWI_{alg}.nii.gz",
        targets = lambda wc: sorted(
            get_traversal_target_masks(wc.output_path, wc.subject, wc.hemisphere, wc.alg).values()
        ),
    output:
        bundle_complete = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/postanalysis/complete.json",
        bundle_summary = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/postanalysis/summary.json",
        container_validation = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/postanalysis_evidence/container-validation.tsv",
        immutability = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/postanalysis_evidence/tractogram_immutability.json",
        commit_record = "{output_path}/{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/postanalysis_evidence/mrtrix_commit.json",
    log:
        "{output_path}/{subject}/mrtrix_traversal_st/logs/{hemisphere}_{alg}_postanalysis.log",
    params:
        env_file_setter = lambda wc: config['singularity'].get('env_file_setter', ''),
        python = lambda wc: get_mrtrix_traversal_python(),
        driver_script = f"{TRAVERSAL_REPO_ROOT}/{DRIVER_SCRIPT}",
        driver_args = lambda wc: shell_join(_traversal_driver_argv(wc)[1:]),
    threads: get_mrtrix_traversal_settings()["threads"] if mrtrix_traversal_enabled() else 1
    resources:
        mem_mb = lambda wc, attempt: get_resource('traversal_postanalysis_mrtrix_st', 'mem_mb', 'heavy', 32000) * attempt,
        runtime = lambda wc: get_resource('traversal_postanalysis_mrtrix_st', 'runtime', 'heavy', 1440),
    # No container directive: the driver runs the validator and post-analysis
    # on the host interpreter, and starts the MRtrix image for its native gate.
    shell:
        r"""
            source {params.env_file_setter} {threads}
            {params.python} {params.driver_script} {params.driver_args} > {log} 2>&1
        """
