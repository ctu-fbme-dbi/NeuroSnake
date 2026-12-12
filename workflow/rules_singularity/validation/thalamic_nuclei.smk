"""Optional T1-only FreeSurfer thalamic-nuclei structural reference."""

from neurosnake.freesurfer_recon import clear_pre_created_subject_dir


rule freesurfer_thalamic_nuclei_preflight:
    output:
        report="{output_path}/{subject}/freesurfer/thalamic_nuclei_preflight.txt"
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('freesurfer_thalamic_nuclei_preflight', 'mem_mb', 'light', 2000) * attempt,
        runtime=lambda w: get_resource('freesurfer_thalamic_nuclei_preflight', 'runtime', 'light', 10)
    container: config['singularity'].get('freesurfer')
    shell:
        r"""
        set -euo pipefail
        mkdir -p "$(dirname {output.report})"
        test -n "${{FS_LICENSE:-}}"
        test -r "$FS_LICENSE"
        command -v recon-all >/dev/null
        command -v segmentThalamicNuclei.sh >/dev/null
        command -v SegmentThalamicNuclei >/dev/null
        checkMCR.sh
        {{
          recon-all -version
          echo "segmentThalamicNuclei=$(command -v segmentThalamicNuclei.sh)"
          echo "FS_LICENSE=available"
        }} > {output.report}
        """


rule prepare_freesurfer_reconstruction_for_thalamic_nuclei:
    input:
        preflight="{output_path}/{subject}/freesurfer/thalamic_nuclei_preflight.txt",
        t1=get_freesurfer_recon_t1_input,
        existing_aseg=lambda w: get_existing_freesurfer_input(w, "mri/aseg.mgz"),
        existing_norm=lambda w: get_existing_freesurfer_input(w, "mri/norm.mgz"),
        existing_wmparc=lambda w: get_existing_freesurfer_input(w, "mri/wmparc.mgz"),
        existing_talairach=lambda w: get_existing_freesurfer_input(w, "mri/transforms/talairach.xfm"),
    output:
        aseg="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/aseg.mgz",
        norm="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/norm.mgz",
        wmparc="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/wmparc.mgz",
        talairach="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/transforms/talairach.xfm",
        complete="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/reconstruction.complete",
    params:
        mode=lambda w: get_thalamic_nuclei_reconstruction_mode(),
        subjects_dir="{output_path}/{subject}/freesurfer/subjects",
    threads: lambda w: get_resource('prepare_freesurfer_reconstruction_for_thalamic_nuclei', 'threads', 'heavy', 16)
    resources:
        mem_mb=lambda w, attempt: get_resource('prepare_freesurfer_reconstruction_for_thalamic_nuclei', 'mem_mb', 'heavy', 32000) * attempt,
        runtime=lambda w: get_resource('prepare_freesurfer_reconstruction_for_thalamic_nuclei', 'runtime', 'heavy', 1440)
    container: config['singularity'].get('freesurfer')
    run:
        import os

        if params.mode == "run":
            # recon-all -i exits when the subject directory exists. Snakemake has created
            # it (empty) for the declared outputs; remove that empty tree, never a file.
            clear_pre_created_subject_dir(os.path.join(params.subjects_dir, wildcards.subject))
            shell(
                "export SUBJECTS_DIR='{params.subjects_dir}'; "
                "recon-all -sd '{params.subjects_dir}' -s '{wildcards.subject}' "
                "-i '{input.t1}' -all -parallel -openmp {threads}"
            )
        elif params.mode == "existing":
            os.makedirs(os.path.dirname(str(output.norm)), exist_ok=True)
            os.makedirs(os.path.dirname(str(output.talairach)), exist_ok=True)
            os.makedirs(os.path.join(params.subjects_dir, wildcards.subject, "stats"), exist_ok=True)
            shell("cp -p '{input.existing_aseg}' '{output.aseg}'")
            shell("cp -p '{input.existing_norm}' '{output.norm}'")
            shell("cp -p '{input.existing_wmparc}' '{output.wmparc}'")
            shell("cp -p '{input.existing_talairach}' '{output.talairach}'")
        else:
            raise ValueError(f"Unsupported FreeSurfer reconstruction mode: {params.mode}")

        os.makedirs(os.path.dirname(str(output.complete)), exist_ok=True)
        with open(output.complete, "w") as handle:
            handle.write(f"mode={params.mode}\n")


rule segment_thalamic_nuclei_t1_freesurfer:
    input:
        preflight="{output_path}/{subject}/freesurfer/thalamic_nuclei_preflight.txt",
        aseg="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/aseg.mgz",
        norm="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/norm.mgz",
        wmparc="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/wmparc.mgz",
        talairach="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/transforms/talairach.xfm",
        reconstruction="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/reconstruction.complete",
    output:
        segmentation="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/ThalamicNuclei.v13.T1.mgz",
        fsvoxel="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/ThalamicNuclei.v13.T1.FSvoxelSpace.mgz",
        volumes="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/ThalamicNuclei.v13.T1.volumes.txt",
        left_stats="{output_path}/{subject}/freesurfer/subjects/{subject}/stats/thalamic-nuclei.lh.v13.T1.stats",
        right_stats="{output_path}/{subject}/freesurfer/subjects/{subject}/stats/thalamic-nuclei.rh.v13.T1.stats",
        log="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/thalamic-nuclei-mainFreeSurferT1.log",
        lut="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/thalamic_nuclei_compression_lut.txt",
        posteriors=directory("{output_path}/{subject}/freesurfer/subjects/{subject}/mri/thalamic_nuclei_posteriors"),
        version="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/thalamic_nuclei_freesurfer_version.txt",
        command="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/thalamic_nuclei_command.txt",
    params:
        subjects_dir="{output_path}/{subject}/freesurfer/subjects",
        write_posteriors=lambda w: bool(get_thalamic_nuclei_reference_cfg().get("write_posteriors", False)),
    threads: lambda w: get_resource('segment_thalamic_nuclei_t1_freesurfer', 'threads', 'heavy', 8)
    resources:
        mem_mb=lambda w, attempt: get_resource('segment_thalamic_nuclei_t1_freesurfer', 'mem_mb', 'heavy', 16000) * attempt,
        runtime=lambda w: get_resource('segment_thalamic_nuclei_t1_freesurfer', 'runtime', 'heavy', 480)
    container: config['singularity'].get('freesurfer')
    shell:
        r"""
        set -euo pipefail
        export SUBJECTS_DIR={params.subjects_dir}
        export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS={threads}
        export MCR_CACHE_ROOT="${{TMPDIR:-/tmp}}/mcr_thalamic_{wildcards.subject}"
        mkdir -p "$MCR_CACHE_ROOT" {output.posteriors}
        if [[ "{params.write_posteriors}" == "True" ]]; then
          export WRITE_POSTERIORS=1
        else
          unset WRITE_POSTERIORS || true
        fi
        printf 'segmentThalamicNuclei.sh %s %s\n' \
          '{wildcards.subject}' '{params.subjects_dir}' > {output.command}
        recon-all -version > {output.version}
        segmentThalamicNuclei.sh '{wildcards.subject}' '{params.subjects_dir}'
        cp "$FREESURFER_HOME/average/ThalamicNuclei/atlas/compressionLookupTable.txt" {output.lut}
        find '{params.subjects_dir}/{wildcards.subject}/mri' -maxdepth 1 \
          -type f -name 'posterior_*.mgz' -exec mv {{}} {output.posteriors}/ \;
        if [[ "{params.write_posteriors}" == "True" ]] && \
           ! find {output.posteriors} -type f -name 'posterior_*.mgz' -print -quit | grep -q .; then
          echo 'WRITE_POSTERIORS was requested, but FreeSurfer emitted no posterior maps.' >&2
          exit 1
        fi
        if [[ "{params.write_posteriors}" != "True" ]]; then
          printf 'disabled\n' > {output.posteriors}/disabled.txt
        fi
        rm -rf "$MCR_CACHE_ROOT"
        """


rule export_thalamic_nuclei_t1_reference:
    input:
        segmentation="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/ThalamicNuclei.v13.T1.mgz",
        fsvoxel="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/ThalamicNuclei.v13.T1.FSvoxelSpace.mgz",
        volumes="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/ThalamicNuclei.v13.T1.volumes.txt",
        left_stats="{output_path}/{subject}/freesurfer/subjects/{subject}/stats/thalamic-nuclei.lh.v13.T1.stats",
        right_stats="{output_path}/{subject}/freesurfer/subjects/{subject}/stats/thalamic-nuclei.rh.v13.T1.stats",
        lut="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/thalamic_nuclei_compression_lut.txt",
        posteriors="{output_path}/{subject}/freesurfer/subjects/{subject}/mri/thalamic_nuclei_posteriors",
        version="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/thalamic_nuclei_freesurfer_version.txt",
        command="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/thalamic_nuclei_command.txt",
        reconstruction="{output_path}/{subject}/freesurfer/subjects/{subject}/scripts/reconstruction.complete",
    output:
        out_dir=directory("{output_path}/{subject}/validation/thalamic_nuclei/freesurfer_t1")
    params:
        atlas_version=lambda w: get_thalamic_nuclei_reference_cfg().get("atlas_version", "v13"),
        reconstruction_mode=lambda w: get_thalamic_nuclei_reconstruction_mode(),
        source_subject_dir=lambda w: (
            str(get_existing_freesurfer_subject_dir(w))
            if get_thalamic_nuclei_reconstruction_mode() == "existing"
            else f"{w.output_path}/{w.subject}/freesurfer/subjects/{w.subject}"
        ),
        container_image=lambda w: str(config.get("singularity", {}).get("freesurfer", "")),
        comparison_space=lambda w: str(get_thalamic_nuclei_reference_cfg().get("comparison_space", "t1")),
    threads: 1
    resources:
        mem_mb=lambda w, attempt: get_resource('export_thalamic_nuclei_t1_reference', 'mem_mb', 'medium', 8000) * attempt,
        runtime=lambda w: get_resource('export_thalamic_nuclei_t1_reference', 'runtime', 'medium', 60)
    script:
        "../../scripts/export_thalamic_nuclei_reference.py"
