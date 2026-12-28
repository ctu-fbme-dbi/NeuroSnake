# What is new

## 1.0.0, first public release

NeuroSnake 1.0.0 is a mask-driven, containerized Snakemake workflow for
diffusion-MRI tractography and connectivity-based parcellation. This entry lists
what the release contains and its known limitations.

### Workflow and routes

- Input providers that resolve exact stems or exact-one queries and seal a cohort
  manifest before the DAG is built: a custom folder layout, an optional BIDS
  provider and an HCP-preprocessed provider. See [Inputs and providers](inputs.md).
- Preprocessing (denoising, Gibbs removal, topup and eddy, bias correction), mask
  registration with ANTs, FSL or FreeSurfer SynthMorph, BedpostX, FOD and 5TT.
- Two tractography engines kept distinct: FSL ProbtrackX composite targets and
  MRtrix3 composite targets (`p3_native_union_stop`), each with a winner-takes-all
  result, ratios and a manifest. Explicit `connectivity_weighting` (`unit` or
  `path_length`) is part of the output identity. See
  [Target design](tractography-target-strategy.md).
- Opt-in MRtrix traversal route (`WTA_tractography.mrtrix_traversal`): one
  untruncated tractogram per subject, hemisphere and registration back end, with
  traversal and first-entry readouts (both arms of each streamline). It writes only
  to `mrtrix_traversal_st/`. It runs from an unpacked archive or a branch checkout
  and refuses a detached HEAD or a modified tree.
- Additive `compartment_quant` stage for quantitative compartment analysis. See
  [Compartment quantification](compartment-quant-stage.md).
- Thalamus mask recipe (`workflow/scripts/build_thalamus_masks.py`) that builds
  seeds and seven cortical targets from the Harvard-Oxford atlas of the user's FSL
  installation. Atlas data and derived masks are not shipped.
- Optional `five_tt` block, `provided` T1 brain mask, and the worked extension
  stage `dwi_shell_summary` (off by default). See [Extending NeuroSnake](extending.md).

### Provenance, QC and robustness

- eddy runs with `--initrand` by default, so repeated runs on the same input and
  machine give identical corrected images. `dwi_preprocessing.eddy_initrand: false`
  turns the seeding off. See [Configuration](configuration.md).
- `neurosnake {validate,plan,run,report}` with attempt records: run identity (SHA-256
  of configuration layers, images, inputs and masks), run contract, failure classes
  with stable codes, and the study-file digest.
- Visual subject QC report per subject and a cohort page, rebuilt after every attempt
  and by `neurosnake report --rebuild-qc`.
- Input audit before any compute (paired phase-encoding series, gradient tables,
  grids, sidecars, T1). It never repairs data or drops volumes. A subject that fails
  a per-subject input check is skipped with a warning and a record; the other
  subjects run. Exit status 65 reports no subject left, or a skip under
  `--fail-on-skip`. See [Design notes](design-notes.md) and
  [Clinical data risks](clinical-data-risks.md).
- Environment check before staging with bounded retries; retriable infrastructure
  faults exit with status 75.
- Snakemake resource-limit repair and a limits canary before computing runs, so the
  declared `threads`, `mem_mb` and `gpu` values limit concurrency.
- Tolerance for a system clock that steps backwards (seen on WSL2 under load). A
  finished job no longer fails with "has older modification time ... clock skew"
  when its output trails its newest input by up to 30 s: the output gets a
  modification time just after the input's and the log shows
  `NEUROSNAKE_CLOCK_SKEW_TOLERATED`. `NEUROSNAKE_CLOCK_SKEW_TOLERANCE_SECONDS`
  sets the limit; `0` restores the strict check. See
  [Troubleshooting](troubleshooting.md#output-has-older-modification-time-than-input).
- ANTs ventricle mask (`pipeline_settings.atropos_csf_selection.ventricle_mask`):
  by default all selected CSF inside the brain mask trims the seeds
  (`interior_csf`), as in the FSL and FreeSurfer routes. Development versions before
  1.0.0 kept only the largest connected CSF piece, which can miss one lateral
  ventricle; `largest_component` reproduces that rule. Output trees made before
  1.0.0 keep their old mask until that step is rerun. See
  [Masks](masks.md#ants-csf-selection).
- Seed geometry check of recorded MRtrix seeds against the seed mask right after
  `tckgen`, with a tolerance of `1e-4` mm.
- `quality_control.qform_quaternion_precision` (default `error`; the raw-HCP overlay
  sets `accept`).

### Cluster and HPC

- `cluster/submit.sh` (login node) and `cluster/job.sh` (compute node): one
  scheduler job per batch, own scratch, a site file for scheduler settings,
  `--preview`, `--plan`, `--resume-from`, `--touch-only`, `--batch-size`,
  `--random-sample`. PBS is tested; Slurm is experimental and tested only with a
  fake `sbatch`. See [Cluster execution](hpc.md).
- Per-subject data hooks ([Cluster data hooks](cluster-hooks.md)), incremental
  copy-back of finished work, a graceful stop before the wall time, and a memory
  budget derived from the requested memory.
- Selective transfer of results ([Selective transfer](data-transfer.md)).

### Demo, examples and documentation

- Synthetic phantom with fast and full demo profiles, verifier, agreement,
  repeatability, fault-injection and figure-export tools. See
  [Synthetic demo](demo.md) and [Reproducibility](reproducibility.md).
- The demo pages state the disk space it needs: at least 40 GB free for the image
  build and a `fast` run, more for `full` mode. See [Synthetic demo](demo.md).
- A worked HCP example (`examples/hcp_thalamus.yaml`), browser generators for
  commands and configuration ([Setup generators](command-builder.md)) and this
  documentation site.

### Pinned versions

Container defaults: FSL 6.0.7.22, MRtrix3 3.0.8, ANTs 2.6.5, FreeSurfer 8.1.0.
The default configuration uses two images: `neurosnake-core.sif` (FSL, MRtrix3 and
ANTs in one image) and `freesurfer_fsl_ants.sif`. The per-tool images (`fsl`,
`mrtrix_with_fsl`, `mrtrix_with_ants`, `ants`, `bash_python`, `freesurfer`) remain
available for each configuration key, and the demo runs with either set
(`CONTAINER_SET=core` or `split`). Every definition now defaults to ANTs 2.6.5.
The host environment is pinned in `environment.yaml`. SynthStrip has no default tag
and needs `SYNTHSTRIP_VERSION`. See [Reproducibility](reproducibility.md).

Image builds no longer run the FSL installer, which failed often because the FSL
download server is slow and drops connections. The FSL-bearing definitions copy FSL
6.0.7.22 from the NeuroDesk image `vnmd/fsl_6.0.7.22`, pinned by digest, and undo
NeuroDesk's two changes to it (its `eddy` launcher and eight added Python packages).
A different `FSL_VERSION` needs its own `FSL_IMAGE`; `FSL_VERSION=latest` is no longer
accepted. See [Container images](installation.md#container-images).

### Known limitations

- Container images are not distributed; they are built locally and their contents
  carry their own terms (see `THIRD_PARTY_NOTICES.md`). FSL is free for
  non-commercial use only.
- Multishell and single-shell data cannot be mixed in one run.
- The MRtrix P3 profile needs at least 18 local cores (20 for `cluster/submit.sh`).
- Multithreaded `tckgen` is not bitwise repeatable; see
  [Reproducibility](reproducibility.md#reproducing-the-synthetic-phantom-results).
- Image-based input checks (topup consistency, gradient-table orientation, mask
  coverage) are not implemented.
- Slurm support is experimental. The synthetic demo tests software wiring, not
  anatomy.
- Some configuration keys of older study files (a stage-selector alias and
  some top-level `tckgen` keys) are still accepted as deprecated aliases. New
  configurations should use the canonical keys.
