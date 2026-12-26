# Troubleshooting

Start with the structured CLI error, the latest attempt record, the Snakemake
log, and the subject report:

```bash
neurosnake report --output-path /data/study/results/run-01
```

Do not erase failed attempts. They distinguish software, input, environment,
resource, and scientific-QC failures.

## No NVIDIA GPU is available

Use the supported CPU route:

```yaml
enabled_stages:
  - bedpostx_cpu
probtrackx_compute: cpu
resources:
  limits:
    gpu_slots: 0
```

```bash
neurosnake plan \
  --config /data/study/neurosnake-cpu.yaml \
  --profile profiles/singularity/cpu \
  --cores 4 --gpu-count 0 --gpu-slots 0
```

CPU execution and lower concurrency take longer; see [scheduling on a smaller
computer](running.md#scheduling-on-a-smaller-computer).

If GPU algorithms were selected intentionally, check host driver visibility,
the container runtime's NVIDIA passthrough option, the GPU profile, and the
device allocation from within the job. Keep a CPU-method rerun under a new
configuration/output identity.

## A process was killed or ran out of memory

First reduce total cores and concurrent heavy/medium slots. This often fixes an
overlap of large rules without changing the method.

```yaml
resources:
  limits:
    heavy_slots: 1
    medium_slots: 1
  rules:
    failing_rule_name:
      threads: 4
      mem_mb: 12000
      runtime: 1440
```

`mem_mb` is a scheduler estimate, not a minimum-host check. On a
cluster, increasing a reservation may improve throughput; locally, serializing
rules may be sufficient. Confirm which rule was active before changing values.

## Input match is missing or ambiguous

NeuroSnake requires exactly one file for every selected role. For the custom
provider, verify literal stems and the configured phase pair. For BIDS, narrow
the entity query with session, acquisition, run, reconstruction, echo, or part.
The workflow never selects the first candidate.

Run full validation on the execution filesystem:

```bash
neurosnake validate --config /data/study/neurosnake.yaml --format json
```

## Shell classification is wrong or mixed

Inspect b-values for every subject. Omit `multishell` for automatic
classification only when the selected cohort is homogeneous. Split mixed
single-shell and multishell subjects into separate configurations/runs, or set
an explicit justified policy.

## Readout-time validation fails

Provide valid DWI JSON metadata or a positive
`dwi_preprocessing.total_readout_time`. The
`HCP_1200` preset is only for the matching HCP acquisition contract;
do not use it as a generic default.

## Registered masks are empty or misplaced

Inspect source images and final masks over
`masks/mean_b0.nii.gz`. Check coordinate-space identity, affine,
hemisphere, interpolation, thresholding, and transform logs. An output that is
non-empty but anatomically misplaced is not rescued by tractography.

Use `execution_scope.boundary: registered_masks` for a focused QC
run before expensive modelling.

## No streamlines or target hits

Check, in order:

1. final registered seed and target masks;
2. target and exclusion overlap;
3. midline/exclusion masks;
4. fibre-model completion and semantic receipt;
5. target-list/channel manifest;
6. tracking parameters and logs.

Do not lower thresholds repeatedly until a result appears. Record the failure,
change one scientifically justified parameter in a new configuration, and
compare the new attempt.

## Container image or licence is missing

Verify every selected `singularity` path and, for applicable
FreeSurfer routes, `fs_license`:

```bash
ls -lh /path/to/containers/neurosnake-core.sif
apptainer inspect /path/to/containers/neurosnake-core.sif
```

Build documented images with `workflow/scripts/build_containers.sh`.
Record file digests and resolved tool versions for the run.

## Preflight lists many `ERROR` lines

`PREFLIGHT_FAILED` prints one line for each check that failed, for example
`ERROR container_runtime: apptainer/singularity not found on PATH` or
`ERROR singularity.fsl: path does not exist [...]`. Fix those, or plan without the
host checks (`neurosnake plan --static-validation`, or `validate --static`) when the
machine is only used to inspect the plan.

## Source checkout is detached

Message: `source checkout is detached; check out a branch so the run records it`.

The MRtrix traversal route (and the synthetic demo, which uses it) records the git
branch of the source tree and refuses a detached HEAD or a modified tracked file.
Checking out a tag or cloning with `-b v1.0.0` leaves HEAD detached. Create a branch
at the tag, or run from an unpacked source archive:

```bash
git switch -c my-release v1.0.0
```

## Snakemake says nothing needs to be done

This normally means the selected boundary products exist and satisfy current
rerun triggers. Use `neurosnake report` and inspect semantic receipts
before accepting them.

For a trusted copied output tree, use the documented
`--seed-output-dir --touch-then-run` workflow. For a changed
scientific method, use a new output root rather than touching or deleting prior
results.

## A stage is absent from the plan

Confirm the accepted stage name in [Pipeline stages](pipeline-stages.md), the
resolved configuration, execution boundary, hemisphere, engine, and WTA
selector. Dependencies may appear under internal rule names, while a stable
stage selector may produce multiple rules.

## Subject QC is FAIL

Read `report.json` for the exact hard check or configured threshold.
Fix missing/corrupt artifacts or investigate the measured scientific issue.
Changing a dataset-sensitive threshold is appropriate only when a prespecified
and justified policy was wrong—not to conceal an unfavourable subject.

## Phase-encoding series differ in length

`INPUT_PHASE_VOLUME_MISMATCH` or, in a run without the audit, `dwifslpreproc:
[ERROR] If using -rpe_all option, input image must contain an even number of
volumes`.

With `dwi_preprocessing.rpe_mode: all` the two series are concatenated and
`dwifslpreproc -rpe_all` treats the first half as one phase encoding and the
second half as the other. If the series differ in length, an odd total stops
the run; an even total is accepted and the surplus volumes get the wrong phase
encoding. The audit names the runs that do not pair, for example a missing or
shortened acquisition. Such a subject is excluded (decision
[D3](design-notes.md#unequal-phase-series-decision-d3)): the job skips it with a `WARNING`
and a record and processes the other subjects; see
[Cluster execution](hpc.md#subjects-that-cannot-be-processed). NeuroSnake does
not drop volumes and does not repair the series. To use the subject, rebuild
both series from the runs that exist in both directions outside the pipeline
and document it.

`INPUT_PHASE_GRADIENT_MISMATCH` means the lengths agree but volume *i* of one
series is not the same diffusion weighting as volume *i* of the other.
`INPUT_REVERSE_B0_ONLY` means the reverse series holds only b=0 volumes; that
acquisition design needs a preprocessing mode NeuroSnake does not implement.

## Coded qform and sform disagree

`NIFTI_QFORM_SFORM_CONFLICT`, or `INPUT_QFORM_SFORM_CONFLICT` at preflight.

A NIfTI header can store its transform twice: as a matrix (sform) and as a
quaternion (qform). The quaternion fields are float32. For a rotation close to
180 degrees the matrix rebuilt from them is off by up to about 1e-3, although
both describe the same transform; the size also depends on the reading
software. The grid policy compares the two matrices at 1e-5.

The message tells the two cases apart:

- *the qform is the float32-quaternion encoding of the same sform*: no tool in
  the chain reads a different transform. Set
  `quality_control.qform_quaternion_precision: accept` to admit exactly this
  case. Outputs then record the policy id
  `neurosnake-grid-policy-v1+qform-quaternion-precision`. The raw-HCP dataset
  overlay (`workflow/configs/datasets/hcp.yaml`) sets `accept` (decision
  [D2](design-notes.md#qformsform-policy-decision-d2)); the default for every other
  dataset is `error`.
- *the two transforms are different*: the header is inconsistent and is
  rejected under either setting. Find out which transform is right before use.

At preflight and in the audit before staging, a subject with
`INPUT_QFORM_SFORM_CONFLICT` is skipped with a record and the other subjects
run; see [Cluster execution](hpc.md#subjects-that-cannot-be-processed).

Because the raw DWI header is inherited by every DWI-space product, the check
runs on the raw input before any compute. Do not widen the affine tolerance to
get a header through.

## Recorded seed lies outside the seed mask

`tckgen` computes seed positions in float32. On an oblique grid a seed drawn
inside a mask voxel can be recorded a few float32 steps (millionths of a
millimetre) outside the voxel face. The P3 post-analysis accepts seeds within
`1e-4` mm of an active voxel. The same test runs right after `tckgen`, in the
validation rule of the cell, and prints a `NEUROSNAKE_SEED_GEOMETRY=` line. If
it reports seeds farther out, the seed mask is not the one `tckgen` used.

## More jobs run than the cores allow

Look for `NEUROSNAKE_SCHEDULER_RESOURCE_FIX=` at the start of the Snakemake
log and for `NEUROSNAKE_LIMITS_CANARY=` in the output of `neurosnake run`.
`patched` or `not_needed`, and a passed canary, mean the limits are enforced.
`unsupported_layout` means the installed Snakemake differs from the pinned
version; the run then stops with `ENV_SCHEDULER_LIMITS_UNKNOWN` unless the
canary measured enforcement. `ENV_LIMITS_NOT_ENFORCED` means the canary saw
more running at once than the limits allow: use the pinned environment or a
Snakemake release from 9.17.1. See
[Cluster execution](hpc.md#resource-limits).

## Output has older modification time than input

Snakemake stops with `Output ... has older modification time (...) than input
... This could indicate a clock skew problem`. The job itself finished; the
system clock stepped back after its input was written. WSL2 does this under
load. NeuroSnake accepts a gap of up to 30 s: it gives the output a
modification time just after its input's and prints a
`NEUROSNAKE_CLOCK_SKEW_TOLERATED` warning with the rule, the output and the
gap. File contents are not changed. Set
`NEUROSNAKE_CLOCK_SKEW_TOLERANCE_SECONDS` to change the limit; `0` restores
Snakemake's strict check. A larger gap still fails: then the clock or the
file system is wrong by more than a short step.

To check the clock on WSL2, compare `date` with the Windows clock, and look at
`/sys/devices/system/clocksource/clocksource0/current_clocksource`. If it is
`tsc` and the clock keeps stepping back, `hyperv_clocksource_tsc_page` may be
steadier:
`echo hyperv_clocksource_tsc_page | sudo tee /sys/devices/system/clocksource/clocksource0/current_clocksource`.
The setting lasts until WSL restarts.

## Stale file handle, or storage did not answer (exit 75)

`ENV_INTERPRETER_UNAVAILABLE` or `ENV_STORAGE_UNAVAILABLE`, exit status 75,
`failure class: environment (retriable infrastructure fault)`. In a job without
the check the symptom is a line such as `.../bin/python: Stale file handle`
and an exit status of 126 within the first minute.

The interpreter, a container image, the licence or a data root on network
storage did not answer, also after the bounded retry. This is not an error of
the data, the configuration or the method, and nothing was staged or computed.
Submit the same job again. Failed batches are listed in
`environment_failures.tsv` beside their job file. If the fault repeats on the
same path, report it to the site's administrator.

`ENV_PATH_UNREADABLE` (exit 2) is different: permission was refused, and a
retry does not help. See [Cluster execution](hpc.md#environment-check).

## Cluster job reached its wall-time

Retain and copy back the attempt/log, verify completed artifacts, plan remaining
work, and resubmit smaller independent batches or branches. Check log growth,
resource use, and output modification times before deciding a long-running rule
is stuck.

See [Cluster execution](hpc.md#wall-time-expiry-and-recovery).
