# Configuration

NeuroSnake accepts one strict YAML run specification. Unknown keys, missing
required values, contradictory stage selections, and ambiguous input roles are
errors. Validate a configuration before planning or running it:

```bash
neurosnake validate --config /data/study/neurosnake.yaml
```

The machine-readable schema can be written from the installed version:

```bash
neurosnake validate --static \
  --config /data/study/neurosnake.yaml \
  --schema-output /data/study/neurosnake.schema.json
```

## Start from a complete example

`workflow/configs/config.yaml` is the portable CPU-first example.
Copy it outside the checkout and change paths, subjects, masks, and scientific
choices for the study. Do not edit a frozen configuration after processing has
started; create a new run and output directory instead.

The smallest useful structure is:

```yaml
schema_version: "1.0.0"
input_path: /data/study/input
output_path: /data/study/results/run-01
oasis_brain_masks_ants: /data/reference/OASIS-TRT-20
fsl_templates: /data/reference/fsl

pipeline_settings:
  subjects: [sub-001]
  compartments: [thalamus]
  hemispheres: [left, right]
  t1_brain_extraction: ants
  dwi_brain_mask: ants

masks:
  path: /data/study/masks
  exclusion_mask_dir:
    path: /data/study/masks/avoid
  left:
    seed_mask: {name: thalamus, path: seeds/thalamus_left.nii.gz}
    target_mask_dir:
      thalamus: {path: targets/left}
  right:
    seed_mask: {name: thalamus, path: seeds/thalamus_right.nii.gz}
    target_mask_dir:
      thalamus: {path: targets/right}

enabled_stages:
  - preprocess
  - seed_mni2dwi: [ants]
  - target_left_to_DWI: [ants]
  - target_right_to_DWI: [ants]
  - bedpostx_cpu

probtrackx_compute: cpu
```

This fragment still needs the `singularity` image paths and a
tractography selection from the full example.

## Top-level blocks

| Block | Purpose |
|---|---|
| `input_path`, `input_layout`, `input_data` | Resolve custom, BIDS, raw, or staged preprocessed inputs |
| `output_path`, `output_layout` | Select the native result tree and optional BIDS derivatives |
| `pipeline_settings` | Subjects, compartments, hemispheres, and brain-mask providers |
| `masks` | Seed, target-directory, and exclusion-mask locations |
| `enabled_stages` | Preprocessing, registration, model, and standalone stage selection |
| `WTA_tractography` | Preferred engine/backend/target/mode matrix |
| `connectivity_parcellation` | Target discovery, normalization, and label assignment |
| `quality_control` | Mandatory integrity checks and optional study thresholds |
| `execution_scope` | Stable stopping boundary for partial runs |
| `resources` | Scheduling estimates and concurrency limits |
| `singularity` | Container images and optional FreeSurfer licence |
| `stochastic_control` | Recorded seed and replicate identity of the MRtrix composite-target routes (the traversal route uses its own fixed seed) |

See [Inputs and providers](inputs.md) for the file contracts and
[Masks](masks.md) for spatial requirements.

## Input and output

`input_layout.mode` is `custom` or `bids`.
The custom provider resolves literal stems below each subject directory.
The BIDS provider uses PyBIDS entity queries and requires exactly one image per
role. NeuroSnake never chooses the first ambiguous match.

`input_data.processing_level` is `raw` or
`hcp_preprocessed`. The latter consumes a staged import manifest and
can optionally reuse a staged BedpostX model. Details are in
[HCP preprocessed input](hcp-preprocessed-input.md).

`output_layout.mode` is `custom`,
`bids_derivatives`, or `both`. The custom output tree remains
the workflow's native provenance root.

## Preprocessing

```yaml
dwi_preprocessing:
  phase_pair: [AP, PA]
  rpe_mode: all
  total_readout_time: null
  hcp_pipeline: ""
  eddy_initrand: true
```

The valid phase pairs are AP/PA, PA/AP, LR/RL, and RL/LR.
Use `rpe_mode: all` when both acquisitions contain matching diffusion
directions; use `split` when the directions are divided between the
pair. Readout time normally comes from image metadata. An explicit positive
`total_readout_time` is available when metadata are absent.

`eddy_initrand` (default `true`) adds `--initrand` to the eddy options. eddy then
seeds the random selection of the voxels it uses to estimate its hyperparameters, and
two runs on the same input and machine give identical corrected images. Without it
(`eddy_initrand: false`) the selection is unseeded, repeated runs differ slightly, and
the eddy options are `--slm=linear` (plus `--data_is_shelled` for multi-shell data).

`multishell` may be `true`, `false`, or omitted for
cohort inference. Automatic inference requires a homogeneous selected cohort.

### Provided T1 brain mask

`pipeline_settings.t1_brain_extraction` is `ants` (default), `synthstrip`,
`fsl`, or `provided`. With `provided`, no brain-extraction tool runs: the rule
`t1_brain_extraction_ants` binarises an existing mask and applies it to the
debiased T1 with `fslmaths` (FSL container).

```yaml
pipeline_settings:
  t1_brain_extraction: provided
  t1_brain_mask: /data/study/sub-01/T1_brain_mask.nii.gz
```

The mask must be on the grid of the input T1; `fslmaths` refuses a mask whose
dimensions differ, but it does not compare the orientation. `t1_brain_mask` is
required with `provided`, must be absolute, and is refused with the other
options. One path serves every subject of the run, so the option suits
single-subject data such as the demo phantom. The path must be inside the
container binds. With the other options the rule and the job graph are
unchanged.

## Stages

Direct stages include:

- `preprocess`
- `t1_brain_ants` and `synthstrip_validation`
- `create_midline_mask_fsl` or
  `create_midline_mask_mrtrix`
- `exclusion_masks_ants`, `exclusion_masks_fsl`, and
  `exclusion_masks_fs`
- exactly one of `bedpostx_cpu` or `bedpostx_gpu` when the
  FSL model is needed
- `singleshell_fod_mrtrix`,
  `multishell_fod_mrtrix`, and `5tt_mrtrix`

Registration and tensor stages can select one or more backends:

```yaml
enabled_stages:
  - seed_mni2dwi: [ants, fsl]
  - target_left_to_DWI: [ants, fsl]
  - target_right_to_DWI: [ants, fsl]
  - tensor_fit: [mrtrix]
```

The accepted vocabulary is versioned by the RunSpec. A configuration using an
unknown stage fails before Snakemake constructs a DAG. See
[Pipeline stages](pipeline-stages.md) for dependencies and products.

## Tractography

`WTA_tractography` is the preferred selector:

```yaml
connectivity_weighting: unit
WTA_tractography:
  engines:
    fsl:
      enabled: true
      mask_algs: [ants]
      target_types: [single]
      modes: [competitive]
    mrtrix:
      enabled: false
```

Each enabled engine is an independent estimator. Registration backends are also
kept separate in output identities. Do not pool them merely because they share
a target set.

For FSL, `probtrackx_compute` explicitly chooses `cpu` or
`gpu`. CPU is the portable starter choice:

```yaml
enabled_stages:
  - bedpostx_cpu
probtrackx_compute: cpu
```

GPU acceleration is opt-in:

```yaml
enabled_stages:
  - bedpostx_gpu
probtrackx_compute: gpu
```

NeuroSnake does not silently change a selected backend because backend identity is
part of the scientific provenance.

`connectivity_weighting` is `unit` or
`path_length`. The setting has no universal scientific default; freeze
the study estimand before processing. MRtrix tracking parameters live under
`tckgen`. The sealed `p3_native_union_stop` profile rejects
ad-hoc `tckgen` option overrides.

### Five-tissue-type image (`five_tt`)

The MRtrix3 engine pulls in the 5TT/GMWMI chain. By default `tt5_mrtrix` runs
`5ttgen fsl` on the debiased T1. When FSL FIRST cannot segment the T1, give an
existing 5TT image instead:

```yaml
five_tt:
  source: provided              # default: fsl (the same as omitting the block)
  path: /data/study/sub-01/5TT.nii.gz
```

With `source: provided`, the rule `tt5_mrtrix_provided` converts the image to
`fod/5TT_t1.mif` and checks it with `5ttcheck`. The image must be on the grid of
the input T1, because the T1-to-DWI transform is applied to it next. `path` is
required with `provided`, must be absolute, and is refused with `fsl`. One path serves every subject of
the run, so the block suits single-subject data such as the demo phantom. The
path must be inside the container binds. The P3 route (`p3_native_union_stop`) does
not use ACT, so there the image only feeds the 5TT QC figure and the GMWMI image;
the legacy ACT route tracks with it. The run identity does not list this file.

### MRtrix traversal route (opt-in)

`WTA_tractography.mrtrix_traversal` is a sibling of `engines`. It is not an
engine and adds no `modes` value. It runs single-shell CSD, then one untruncated
traversal tractogram per subject, hemisphere and registration backend. Both the
`traversal` and `first_entry` readouts, with their WTA labels, come from that
same file.

```yaml
WTA_tractography:
  mrtrix_traversal:
    enabled: true           # default true when the block is present
    mask_algs: [ants]       # required, non-empty, no repeats
    starts_per_voxel: 5000  # > 0
    threads: 4              # > 0
    campaign: neurosnake-mrtrix-traversal-v1
    expected_mrtrix_commit: null  # 40-hex to pin; null records the commit the container reports
    python: null            # interpreter for the cell and post-analysis scripts; null = Snakemake's
  engines:
    fsl:
      enabled: true
      mask_algs: [ants]
      target_types: [single]
      modes: [competitive]
```

The block must sit beside `engines`. The flat `WTA_tractography` layout is
rejected when the block is present. Each compartment needs exactly one target
mask, because the compartment name is the traversal target ID. Target paths come
from the FSL route's own helper, so `ants`, `fsl` and `fs` naming is identical.

Outputs live under `{subject}/mrtrix_traversal_st/{hemisphere}_{alg}/`:
`cell/` holds the tractogram, seed ledger, `tckinfo`, artifact validation and
cell provenance. `postanalysis/` holds the bundle, and `postanalysis_evidence/`
holds the container validation, native exclusion gate, MRtrix commit record and
the tractogram SHA-256 as recorded by the cell, before post-analysis and after it.
All three must agree. A failed post-analysis writes that record to
`postanalysis_evidence/failed/tractogram_immutability.json` instead. Logs go to
`{subject}/mrtrix_traversal_st/logs/{hemisphere}_{alg}_{cell,postanalysis}.log`.
Omitting the block, or setting `enabled: false`, adds no jobs. The frozen
`p3_native_union_stop` profile and its checks are not used by this route.

**Readouts and WTA.** Both readouts, `traversal` and `first_entry`, take their
WTA labels from the bundle's own argmax: `state/{estimator}_wta_labels.nii.gz`.
Exact ties and voxels with no target hit are labelled 0. The configurable
`connectivity_parcellation.assignment` policy (`minimum_*`, `tie_tolerance`) does
not apply to either readout, and the route adds no engine token to
`target_parcellation.smk`.

**Branch policy.** The cell and post-analysis record the branch they ran on.
- The Snakemake route may run from any branch, with any campaign name. The branch is
  written to the cell provenance and to the bundle's `source.branch`.
- Only a post-analysis under the frozen target contract requires `main`. The
  Snakemake route always uses the dynamic contract, so only the standalone runners
  can reach that case.
- In a git checkout, HEAD must equal the commit the DAG was built from, and tracked
  files must be clean. Untracked files do not count. A tree with a `.git` entry
  that git cannot read stops the run. A tree without its own checkout (an
  unpacked archive, or a copy inside another repository) has no commit: the cell
  and post-analysis record the release version from `VERSION` and an empty commit
  and branch. Post-analysis accepts such a cell only when its release version
  equals the `VERSION` of the run, and refuses it under the frozen target contract,
  which needs a branch.

These checks run at DAG build, so a bad checkout fails before any PBS job starts.
A detached HEAD or a dirty tree stops Snakemake with a message naming the cause.

**Host requirements.** Both rules run on the host, with no Snakemake container.
The interpreter (`python`, or the Snakemake interpreter when unset) needs
`numpy`, `nibabel` and the neurosnake library from `workflow/lib`. The host also
needs the container runtime named by `singularity.runtime` (default
`singularity`), because the cell and the native gate start the MRtrix image
themselves. Each script checks its imports at startup and exits with a message
naming the interpreter when one is missing.

**Combinations.** The legacy MRtrix ACT engine rejects explicit
`connectivity_weighting`. With the selector on, the single-shell FOD keeps its
`gmwmSeed` ordering input whenever an MRtrix engine is configured.

## Target-level parcellation

`connectivity_parcellation.enabled: true` creates target-resolved
probability channels and an argmax label map. Targets are discovered from the
configured mask directory in sorted order. Optional assignment thresholds can
leave uncertain voxels unassigned; ties are unassigned within
`tie_tolerance`.

These maps express the configured tractography estimator. They are not an
anatomical reference segmentation.

## Quality control

Subject JSON and HTML reports are mandatory. Hard checks cover readable
artifacts, compatible grids, non-empty required masks, valid probability
ranges, model completeness, and semantic tractography receipts. Each stage also
gets figures and informative values (see
[Outputs, provenance, and QC](provenance-qc.md#subject-report)).

Dataset-sensitive thresholds are intentionally unset in the general research
policy. Add warning or failure thresholds only when justified for the study:

```yaml
quality_control:
  policy: general_research_v1
  stop_on_stage_fail: false   # true: a stage QC hard FAIL stops new work
  qform_quaternion_precision: error   # accept: see below
  thresholds:
    eddy_max_absolute_motion_mm:
      warning: 2.0
      fail: 4.0
```

`stop_on_stage_fail` (default `false`) makes a per-stage QC job that finds a
hard failure, such as an empty registered mask, exit non-zero. Snakemake's own
failure handling then stops scheduling new jobs (with `--keep-going`, only
independent jobs continue). Leave it off when stage checks should only observe.

`qform_quaternion_precision` (default `error`) controls one case of the grid
policy. `error` rejects any coded qform that differs from the sform by more
than 1e-5. `accept` admits a qform that is only the float32-quaternion encoding
of the same sform; a qform that is a different transform is rejected either
way. Outputs then record the policy id
`neurosnake-grid-policy-v1+qform-quaternion-precision`. See
[Troubleshooting](troubleshooting.md#coded-qform-and-sform-disagree).

Thresholds and observations are embedded in the report. See
[Outputs, provenance, and QC](provenance-qc.md).

## Resources are scheduler estimates

`resources` describes threads, memory estimates, wall-time estimates,
accelerator slots, and concurrency limits. These values help Snakemake decide
what may run together; they are not hardware eligibility checks.

```yaml
resources:
  default: {threads: 1, mem_mb: 4000, runtime: 60}
  heavy: {threads: 4, mem_mb: 12000, runtime: 720}
  limits:
    gpu_slots: 0
    heavy_slots: 1
    medium_slots: 1
```

A smaller host can process a full cohort serially. Lower concurrency and CPU
backends increase elapsed time but do not invalidate the workflow.

## Execution boundaries and resume

`execution_scope.boundary` can stop at:

- `preprocessed_dwi`
- `registered_masks`
- `tractography_inputs`
- `tractography_outputs`
- `parcellation_outputs`
- `evaluation_outputs`
- `configured_outputs` for the complete selected route

For a copied prior result tree, `runtime.seed_output_dir` and
`runtime.touch_then_run` reconcile trusted existing products before
computing missing work. Keep the source and destination separate whenever
possible. See [Local execution](running.md#resume-a-trusted-output-tree).

## Configuration overlays

Large studies may compose five layers:

1. `workflow/configs/base.yaml`
2. one `datasets/*.yaml`
3. one `environments/*.yaml`
4. `workflow/configs/resources.yaml`
5. one `combos/*.yaml`

Mappings merge recursively; lists and scalar values replace earlier values.
Additional `--overlay` files are applied last. The equivalent CLI is:

```bash
neurosnake validate \
  --dataset hcp \
  --environment wsl \
  --combo thalamus \
  --overlay /data/study/cohort.yaml
```

For publication or review, preserve the resolved effective configuration written
under the run attempt, not only the source layers.
