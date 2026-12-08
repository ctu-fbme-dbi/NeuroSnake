# Outputs, provenance, and QC

NeuroSnake distinguishes process success from scientifically usable completion.

## Attempt record

`neurosnake run` creates an immutable attempt directory under:

```text
OUTPUT/.neurosnake/attempts/<timestamp>-<id>/
```

It contains the effective configuration, resolved typed specification and
source layers, sealed cohort input manifest, preflight checks, exact Snakemake
arguments, combined log, lifecycle status, and semantic artifact summary.

Two more records are written before Snakemake starts a computing run:

- `run-contract.json` (schema `neurosnake.run-contract.v1`) states what the run
  was started under: every preflight check with its failure class
  (`configuration`, `input`, `environment`, `scientific_contract`, `resource`,
  `scheduler`) and result, the core, memory and GPU limits, the result of the
  limits canary, the frozen method parameters (P3 seed-mask tolerance, `tckgen`
  threads, `qform_quaternion_precision`, connectivity weighting), the pipeline
  version and commit, and the Python and Snakemake versions. It holds no input
  path and no subject-level value. It is written for a failed start as well.
- `limits-canary.json` is the measurement that the installed Snakemake keeps
  `--cores` and `--resources`; see
  [Cluster execution](hpc.md#resource-limits).

When a command stops with an error, the message names the failure class of its
cause, and the JSON form (`--format json` of `validate`, `plan` and `report`)
carries `failure_class` and `retriable`. A retriable failure is an infrastructure fault: the same command
can be run again unchanged.

Cluster jobs add records of their own under `OUTPUT/.neurosnake/cluster/`:
`copyback_state/<job id>.json` says whether the copied tree is complete, and
`batches/<stamp>/environment_failures.tsv` lists jobs that ended on an
infrastructure fault before staging. See [Cluster execution](hpc.md#records).

## Skipped subjects

A subject that the input audit finds unfit is skipped, not silently: the run
continues with the other subjects and the exclusion is recorded in the output
root before anything is computed.

- `OUTPUT/.neurosnake/skipped_subjects/<record id>.json`: one file per skipped
  subject and job (schema `neurosnake.skipped-subject.v1`; the record id is
  time, job, subject and a random suffix). Files are only added, so jobs that
  write to the same output root at the same time, and copy-back from scratch,
  cannot lose a record.
- `OUTPUT/.neurosnake/skipped_subjects.json` (schema
  `neurosnake.skipped-subjects.v1`): all records in one file, rebuilt from the
  files above after every change. `python -m neurosnake.subject_skip reindex
  --output-root OUTPUT` rebuilds it by hand.

Each record holds `subject`, `code` (the stable audit code), `codes` (all
codes of the subject), `failure_class` (`input`), `message`, `measured` (for
example `volume_counts` per phase-encoding series, or the largest
qform/sform difference), `findings`, `rule` (the rule that excluded the
subject, with the decision), `detected_at` (`job_start` for the audit before
staging, `run_preflight` for the `plan` and `run` commands), `mode`, `job`,
`source_commit` and `timestamp` (UTC). It holds no input path. `attempt.json`
of a run lists the subjects that the command skipped under `skipped_subjects`.

A subject admitted under `quality_control.qform_quaternion_precision: accept`
is not skipped and has no such record; its outputs carry the policy id
`neurosnake-grid-policy-v1+qform-quaternion-precision`, and the audit table
lists the header as `INPUT_QFORM_SFORM_CONFLICT` with severity `INFO`
(relation `quaternion_precision`, "accepted by
quality_control.qform_quaternion_precision").

## Run identity

Before Snakemake starts, `neurosnake run` writes `run-identity.json` into the
attempt directory and adds a summary under `run_identity` in `attempt.json`.
It records:

- the release version, read from the `VERSION` file of the project; it is always
  recorded, also from an unpacked archive, and a missing `VERSION` stops the run;
- the git commit of the project checkout and whether the worktree was dirty.
  The commit is recorded only when the project root is the top level of the git
  work tree. A copy unpacked inside another repository, and a tree without git,
  record `null` for both, so the enclosing repository's commit is never named.
  A tree with a `.git` entry that git cannot read stops the run. The report shows
  "not recorded (not a git clone)" where no commit was recorded;
- each configuration layer with its SHA-256;
- each distinct container image used by an enabled `singularity` entry, with the
  config keys that name it, its size and its SHA-256;
- each input file of the sealed cohort manifest, per subject and role, with its
  size and its SHA-256;
- each mask the run reads: the seed mask of each hemisphere, every `*.nii.gz`
  file of each target mask directory, every `*.nii.gz` file of the exclusion
  mask directory (when `midline_exclusion.include_other_exclusions` is on), and
  the `midline_exclusion.path` file when its source resolves to `existing`. Masks
  are read only when an enabled stage uses them (seed, target or exclusion
  registration, or any tractography stage or `WTA_tractography`). Otherwise
  `masks` is empty and `masks_reason` says why. Each mask has its role,
  hemisphere, compartment, size and SHA-256, and `masks_sha256` digests the list.
  A missing mask is recorded with `"missing": true` and a `null` digest; it does
  not stop the run, and Snakemake fails later if a rule needs it;
- the study file as submitted, when the run comes from `cluster/submit.sh --config`
  (`study_file_sha256`, from the job file). The record holds the file before the
  submitter's overrides, which the frozen copy in the job holds. A run started
  directly, or from the compose form, records `null`;
- the host environment: the Python version, the Snakemake version, and the
  versions of the packages that host-side rules import (`nibabel`, `numpy`,
  `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `nilearn`,
  `pydantic`, `PyYAML`). A package that is not installed is `null`.

A missing input is recorded with `"error": "missing"` and a `null` digest, and a
missing mask with `"missing": true` and a `null` digest. Any other read failure
stops the run before Snakemake starts. Tool versions in the
containers are not part of the record; they stay with the explicit version guards.

The record does not cover:

- masks that no enabled stage reads, and generated masks: the midline file is
  not listed unless `midline_exclusion.source` resolves to `existing`;
- files that a rule reads from elsewhere than the configured mask paths;
- the FSL, MRtrix, ANTs and FreeSurfer versions inside the containers (only the
  image digests are recorded);
- the packages that rules run only inside a container.

Each SHA-256 in the record is a digest of the bytes read at run time, or a digest
held in the cache described below. It does not check the content against any
other source. On a cluster, the configuration layer and the masks named by the
configuration are the copies rewritten into the job's scratch storage, so the
digest names those copies. The study file as submitted is the only digest that
names the file the submitter chose.

A directory (a sandbox image, or an input such as a bedpostx result) is recorded
with `"kind": "directory"`, a `tree_sha256` over its regular files, and its file
count and total size. Links are followed only to files inside the tree; other
links are counted under `skipped_links`.

The subject report shows the container images and this subject's input files
with their full digests and base names only.

Digests are cached in `${XDG_CACHE_HOME:-~/.cache}/neurosnake/sha256-cache.json`,
keyed by resolved path and valid only while the file's size and modification
time are unchanged. To force rehashing, delete that file; the next run that
hashes a file writes it again. An unreadable or corrupt cache is ignored and
rewritten. The cache is advisory: two concurrent runs can drop each other's new
entries, and a lost entry only costs a rehash. On the cluster the identity names
the staged copies in the job's scratch directory; those paths are new for every
job, so each job hashes its inputs once.

## Subject report

Every run produces a visual QC report per subject, plus a cohort page:

```text
OUTPUT/<subject>/qc/subject-report/index.html   # open this first
OUTPUT/<subject>/qc/subject-report/report.json  # same content, machine-readable
OUTPUT/<subject>/qc/subject-report/assets/      # figures (PNG), one folder per stage
OUTPUT/<subject>/qc/stages/<stage>.json         # per-stage figures and values
OUTPUT/qc/index.html                            # one row per subject
```

Copy the whole `qc/` folder (or the subject folder) when moving a report; the
HTML links its figures relatively.

The report is the first QC pass after a run. It answers three questions:

1. **What the run aimed to do** — configured stages, tractography engines,
   connectivity weighting, hemispheres, compartments, containers and the
   execution boundary.
2. **What actually ran** — for the attempt that produced the report: planned
   jobs per rule, finished, failed and not-reached jobs, time per stage, the
   first failed rule and the exception classes, git commit and config layers.
   Only rule names and counts are taken from the Snakemake log; log lines are
   never copied into the report.
3. **State and result of each stage** — an overview table (aimed · ran · state
   · key values · time), then one section per stage with figures, a value
   table and the underlying checks.

| Stage | Values | Figures |
|---|---|---|
| Input and gradients | volumes per shell, matrix, voxel size | gradient directions per shell; raw b0 of each phase-encoding direction |
| Denoising and Gibbs removal | noise σ, b0 SNR, residual SD/σ | raw · denoised · residual · Gibbs-corrected · removed ringing on the same slices (b0 and highest shell); noise map |
| Topup and Eddy | EddyQC motion, outliers, CNR per shell | motion per volume, outlier-slice map, mean b0 per phase vs corrected; link to the eddy_quad PDF |
| Bias-field correction | field range (p5–p95) | before, after, estimated field |
| Brain extraction | brain volumes | T1 and DWI masks as contours (3 planes and axial strip) |
| Registration | normalized mutual information per leg | edges of the registered image over the fixed image; side-by-side pair |
| Registered seeds and targets | volume, side of the brain, seed L/R ratio | seed (fill), targets (contours), exclusion (fill) through the seed centre; one colour per mask, legend names each one |
| Ventricle correction | removed voxels | kept seed vs removed voxels and ventricle mask |
| Diffusion tensor fit | median FA/MD in brain, seeds, targets; FSL vs MRtrix FA/MD agreement | FA, MD, colour-FA per backend; FA difference map |
| FOD, 5TT and ACT | tissue volumes, WM response | dominant 5TT tissue, GM–WM interface, WM FOD (l=0) |
| BedpostX | median f1, % voxels with a second fibre | f1, f2, dyads1 × f1 |
| Tractography paths | waytotal, streamline counts | FSL `fdt_paths` and MRtrix track-density (`tckmap`) projections on a log colour scale with a colour bar; window = 1st–99.5th percentile of the non-zero voxels, values outside it clipped, zero transparent; MRtrix seed density |
| Winner-takes-all segmentation | voxels per label, unassigned seed fraction, FSL vs MRtrix Dice | target-level label map per engine and hemisphere (one colour per target, legend with the target names from `target_manifest.tsv`, label 0 transparent); label map in the seed, per engine |

The report has no stage for the MRtrix traversal route. Its FOD can therefore read "not
aimed, not run" although the run computed it, and its jobs, like every job that belongs
to no stage, are counted under "Probability and uncertainty maps". The route's own
records are in `OUTPUT/<subject>/mrtrix_traversal_st/`.

Axial and coronal panels use neurological orientation (patient left on the
image left); every panel is marked L/R. Panel images are rendered at 180 dpi,
so a three-plane panel is about 1,200 px wide or more. Cards in a row keep their
own height.

States are `PASS`, `WARNING`, `FAIL`, `NOT_RUN` and `NOT_APPLICABLE`. A
deliberately partial boundary reports later stages as `NOT_RUN`; a required but
missing artifact is a failure. The new measurements are informative: they do
not fail a subject unless a study sets a threshold in
`quality_control.thresholds`. Figures that cannot be rendered downgrade a stage
to `WARNING` and never hide its measurements.

Optional evidence of an older tree is not a failure. With no run configuration and
no run record or resolved manifest, the input manifest is `WARNING`; with a
configuration, a missing input manifest is `FAIL`. A missing EddyQC `qc.json` or
`Atropos_CSF_selection.json` is `NOT_APPLICABLE` when no run configuration is
known. When the configuration is known, the same gap is a failure (EddyQC on
the HCP route is `WARNING`), so a real failure of a step that ran is still shown.
The eddy rules also stop at once when EddyQC wrote no `quad/qc.json`, because
`dwifslpreproc` itself only warns when `eddy_quad` fails. An image without
`eddy_quad` therefore fails this step.
The 5TT image must hold five finite tissue volumes with no value below
`-1e-5`; the brain mask must hold only 0 and 1, and a value within `1e-6` of 0
or 1 counts as 0 or 1. A failing check names the real reason, such as the
offending volume shape, value or voxel count.

### Preflight & fault-injection verification

Preflight header/gradient validation (`neurosnake.input_audit`), post-execution
immutability checks (`artifact_validation`), and subject QC stage checks are
exercised against synthetic negative controls by `demo/run_fault_injection.py`
(emitting `qc_checks_and_faults.json` and `qc_checks_and_faults.md`). Injected
faults verify deterministic `FAIL` or `WARNING` detection for malformed `.bvec`
tables, mismatched `AP`/`PA` phase-encode or `qform`/`sform` headers, out-of-brain
or empty masks, truncated `.tck` tractograms (SHA-256 / count mismatch), and
untouched ventricular or zero-hit seed compartments. For manuscript or archival
figures, `demo/export_paper_figures.py` renders 300-DPI headless-browser crops
of the `#overview` table and expanded stage cards directly from
`qc/subject-report/index.html`.

### When the report is built

- **During the run.** One `qc_stage` job per stage runs as soon as that
  stage's products exist; an additive `qc_tdi_mrtrix` job maps each MRtrix
  tractogram to a track-density image. Tractography producers are unchanged.
- **After the run, always.** `neurosnake run` rebuilds every subject report when
  Snakemake exits, successfully or not, and adds the attempt record. A run that
  stops part-way therefore still shows every finished stage with figures; the
  failed and later stages show `FAIL` or `NOT_RUN`. An older report is
  replaced. This relies on the per-subject QC plan
  (`qc/subject-report/plan.json`) written when execution starts.
- **Optionally stop on a failed stage.** Set
  `quality_control.stop_on_stage_fail: true` to make a stage QC job with a hard
  `FAIL` exit non-zero, so Snakemake's own failure handling stops scheduling
  new work. Default: `false` (stage checks only observe).

### Rebuild reports from existing outputs

```bash
neurosnake report --output-path /data/study/results --rebuild-qc
neurosnake report --output-path /data/study/results --rebuild-qc --subject sub-01
neurosnake report --output-path /data/study/results --rebuild-qc --recompute-stages
```

`--rebuild-qc` regenerates subject reports and the cohort page without running
any pipeline job. It reuses stage evidence that is newer than its inputs and
computes missing or stale evidence. `--recompute-stages` recomputes all of it.
For output trees produced before the visual report existed (no `plan.json`),
the plan is discovered from NeuroSnake's output layout and the report says so;
the MRtrix track-density images need the `qc_tdi_mrtrix` job and are omitted
until a pipeline run creates them. The run configuration comes from the first of
these that exists: an explicit `--config` (or the dataset, environment and combo
layers); the latest attempt's `effective-config.yaml`; the configuration recorded
in a subject's `qc/subject-report/plan.json`; none. The default layer only locates
the output root and is never taken as the run configuration. The command prints
one line naming the source, for example `report: configuration from attempt`.
The input manifest comes from the latest attempt record when present.

When no configuration is known, the report says so in its header ("Rebuilt
without run configuration"). Checks that need the configuration are then
`NOT_APPLICABLE` with that reason, and the phase-encoding names are read from
the files found (for example `LR` and `RL`). A correct tree is not reported as
failed because the rebuild cannot see the configuration.

## Semantic receipts

Tractography is not accepted from file existence or process exit status alone.
Receipts validate engine-specific invariants such as:

- exact target inventory and declared target identities;
- finite, nonnegative maps and positive target-hit evidence;
- streamline and accepted-seed counts;
- count conservation (`configured_attempts`, `accepted_streamlines`,
  `target_reaching_streamlines`, `target_free_accepted_streamlines`,
  `per_target_traversal_sums`, `per_target_first_entry_sums`, and
  `multi_hit_excess` in `postanalysis/summary.json`, alongside per-seed
  `seed_maps.npz` ledgers);
- explicit attribution-directionality policy in MRtrix traversal post-analysis
  (`estimator_policy` in `postanalysis/summary.json` and receipts):
  - `DYNAMIC_TARGET_CONTRACT` (used by `WTA_tractography.mrtrix_traversal` and
    `demo/`): two-arm outward `first_entry` from `vertices[seed_index]` along
    both streamline arms (`first_entry_definition:
    "bidirectional_per_arm_from_seed"`, `first_entry_arms: "both"`,
    `first_entry_arm_combination: "maximum_per_target"`), invariant to `.tck`
    vertex order with `0 <= first_entry <= traversal` at every voxel and target;
  - `FROZEN_TARGET_CONTRACT` (historical unidirectional-oracle validation route):
    forward-only `first_entry` from `seed_index` (`first_entry_definition:
    "forward_from_seed_index"`, `first_entry_arms: "forward"`);
- controlled stochastic records (`fsl_probtrackx_receipt.json`, additive
  `fsl_first_entry_receipt.json`, and `traversal_cell` / P3 receipts);
- output grids, labels, typed assignment states (`assigned`, `no_signal`, `tie`,
  and threshold-abstention codes), and SHA-256 checksums.

If a producer fails before the normal report rule, the CLI attempts to finalize
a partial failure report without hiding the original error.

## Reporting

```bash
neurosnake report --config /data/study/config.yaml
neurosnake report --output-path /data/study/results --format json
```

The command returns nonzero for failed or invalid subject reports. Use the JSON
form for automation and retain the HTML report for visual review.

File names and directory layouts are detailed in [Tractography output
files](tractography-output-files.md).
