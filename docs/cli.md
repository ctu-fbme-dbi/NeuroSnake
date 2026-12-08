# Command-line interface

The installed `neurosnake` command owns configuration resolution,
preflight, DAG planning, execution attempts, and result summaries.

```bash
neurosnake --version
neurosnake --help
```

## Commands

| Command | Effect |
|---|---|
| `validate` | Resolve the complete RunSpec and check configuration, inputs, paths, and selected tools |
| `plan` | Perform validation and render the concrete Snakemake DAG without executing jobs |
| `run` | Create a recorded attempt and execute the validated DAG |
| `report` | Summarize an attempt, semantic artifact receipts, and subject QC |

## Validate

```bash
neurosnake validate --config /data/study/neurosnake.yaml
```

Full validation opens selected inputs and checks host paths and containers.
Static validation is useful when the data filesystem is intentionally absent:

```bash
neurosnake validate --static \
  --config /data/study/neurosnake.yaml \
  --format json \
  --schema-output run-spec.schema.json
```

Static validation does not establish that images, masks, container images, or
licences are available on the execution host.

## Plan

CPU-only planning should state both the CPU profile and zero accelerator slots:

```bash
neurosnake plan \
  --config /data/study/neurosnake.yaml \
  --profile profiles/singularity/cpu \
  --cores 18 \
  --gpu-count 0 \
  --gpu-slots 0
```

The P3 tractography profile (`tckgen.profile: p3_native_union_stop`) needs at
least 18 cores, and `plan` refuses fewer. The cluster equivalent is `--cpus 20`
in [Cluster execution](hpc.md). Use `--cores 4` only for a configuration without
that profile.

The plan reports job counts, enabled stages, execution boundary, and the exact
Snakemake command. Save a machine-readable plan with `--save plan.json`.
Use `--static-validation` only when planning away from the data host.

## Run

```bash
neurosnake run \
  --config /data/study/neurosnake.yaml \
  --profile profiles/singularity/cpu \
  --cores 18 \
  --gpu-count 0 \
  --gpu-slots 0 \
  --memory-mb 15000
```

`--cores` and `--memory-mb` are total scheduling budgets.
They limit concurrency; they are not dataset-acceptance thresholds.

For an explicitly configured GPU run, select the GPU algorithms in YAML and
provide a GPU-capable profile:

```bash
neurosnake run \
  --config /data/study/neurosnake-gpu.yaml \
  --profile profiles/singularity/gpu \
  --cores 18 \
  --gpu-count 1 \
  --gpu-slots 1
```

Backend choices are never silently changed. A configuration that selects GPU
algorithms must run where that backend is available, or be revised as a new
CPU-method configuration before execution.

Before Snakemake starts, a computing run measures that the installed Snakemake
keeps `--cores` and `--resources`: a 30-second workflow of sleep jobs (the
limits canary). A failed measurement stops the run with
`ENV_LIMITS_NOT_ENFORCED`. `--skip-limits-canary`, or
`NEUROSNAKE_LIMITS_CANARY=0`, skips it; the skip is recorded in the attempt.
The attempt also records `run-contract.json`; see
[Outputs, provenance, and QC](provenance-qc.md#attempt-record).

## Exit status and failure class

| Exit status | Meaning |
|---|---|
| 0 | Success. |
| 2 | The configuration or an argument was rejected. |
| 3 | A preflight check failed: inputs, containers, licence, limits. |
| 4 | Planning (the Snakemake dry-run) failed. |
| 5 | The workflow failed. |
| 6 | A report could not be built. |
| 65 | Unfit subjects: no selected subject can be processed (`COHORT_NO_SUBJECT_LEFT`), or `--fail-on-skip` is set and a subject was skipped (`COHORT_SUBJECT_SKIPPED`). Not an infrastructure fault: submitting again gives the same result. |
| 75 | Storage did not answer (`ENV_STORAGE_UNAVAILABLE`). An infrastructure fault; run the same command again. |
| 130 | The run was interrupted (Ctrl-C, or `SIGTERM` from a cluster job). |

Every error names a stable code and the failure class of its cause:
`configuration`, `input`, `environment`, `scientific_contract`, `resource` or
`scheduler`. A new blocking input or environment code must be registered with
the check that detects it and a regression test; see
[Extending NeuroSnake](extending.md).

### Subjects that cannot be processed

A subject whose own input makes it unprocessable does not stop the other
subjects. When the content validation finds one of the per-subject input codes
below, `plan` and `run` skip that subject and continue with the rest; `validate`
reports it with status `warn`. For each skipped subject the command prints

```text
WARNING [INPUT_PHASE_VOLUME_MISMATCH] subject sub-07 is skipped: <finding>. Measured: AP=98 PA=97. Rule: decision D3: a subject whose two phase-encoding series differ in length is excluded; nothing is repaired and no volume is dropped.
NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=sub-07 class=input detected_at=run_preflight
```

and ends with `NEUROSNAKE_SKIP_SUMMARY processed=N skipped=M`. `run` also
writes the record described in
[Outputs, provenance, and QC](provenance-qc.md#skipped-subjects) before
anything is computed; if it cannot be written, the run stops with
`ENV_SKIP_RECORD_NOT_WRITTEN`. `plan` writes the record when the output root
is writable and only warns when it is not. With `--format json` the lines go
to standard error and the payload carries `skipped_subjects`. Nothing is
repaired and no volume is dropped.

Skipped (class `input`, one subject): `INPUT_PHASE_VOLUME_MISMATCH`,
`INPUT_PHASE_GRADIENT_MISMATCH`, `INPUT_REVERSE_B0_ONLY`,
`INPUT_QFORM_SFORM_CONFLICT`, `INPUT_COUNT_MISMATCH`, `INPUT_GRID_MISMATCH`,
`INPUT_NO_B0`, `INPUT_NO_DIFFUSION_WEIGHTING`, `INPUT_GRADIENT_TABLE_INVALID`,
`INPUT_FEW_DIRECTIONS`, `INPUT_PHASE_ENCODING_NOT_OPPOSED`, `INPUT_T1_NOT_3D`.

Never skipped; the command stops as before: a missing or unresolved input
(`INPUT_MISSING`, `INPUT_MATCH_*`, `INPUT_PROVIDER_INVALID`: a wrong path or
a storage fault looks the same as a missing file), every cohort-level finding
(`COHORT_*`, mixed shells), a subject that has a skippable and a non-skippable
finding, and every failure of another class (`configuration`, `environment`,
`scientific_contract`, `resource`, `scheduler`).

`--fail-on-skip` (or `NEUROSNAKE_FAIL_ON_SKIP=1`) on `plan` and `run`: the
remaining subjects are still planned or processed, then the command exits 65.
A workflow failure keeps its own exit status. With no subject left the command
exits 65 under either setting and starts no compute.

Unless `--static` (`validate`) or `--static-validation` (`plan`, `run`) is
given, the commands first read one byte of every configured container, the
licence, the mask and template directories and the input root. A storage fault
is tried again (`NEUROSNAKE_ENVIRONMENT_CHECK_ATTEMPTS`, default 4;
`NEUROSNAKE_ENVIRONMENT_CHECK_WAIT`, default 5 seconds) before the command
exits 75.

## Report

```bash
neurosnake report --config /data/study/neurosnake.yaml
neurosnake report --output-path /data/study/results/run-01 --format json
```

By default, `report` reads the latest attempt. Use
`--attempt ATTEMPT_ID` to select another record and
`--no-scan` to avoid rescanning a large result tree.

### Rebuild the visual QC reports

```bash
neurosnake report --output-path /data/study/results/run-01 --rebuild-qc
neurosnake report --output-path /data/study/results/run-01 --rebuild-qc --subject sub-01 --subject sub-02
neurosnake report --output-path /data/study/results/run-01 --rebuild-qc --recompute-stages
```

| Option | Meaning |
|---|---|
| `--rebuild-qc` | Regenerate every subject's `qc/subject-report/index.html` and the cohort page `qc/index.html` from existing outputs. No pipeline job runs. |
| `--subject ID` | With `--rebuild-qc`: only this subject (repeatable). |
| `--recompute-stages` | With `--rebuild-qc`: recompute all stage figures and values, not only missing or stale ones. |

`neurosnake run` already does this automatically at the end of every attempt,
including failed ones; use `--rebuild-qc` for output trees copied from
elsewhere, older runs, or after deleting figures. See
[Outputs, provenance, and QC](provenance-qc.md#subject-report).

## Configuration selection

A complete file uses `--config`. It cannot be mixed with composed
dataset/environment/combo arguments.

```bash
neurosnake plan --config /data/study/neurosnake.yaml
```

A composed run must provide all three axes:

```bash
neurosnake plan \
  --dataset hcp \
  --environment wsl \
  --combo thalamus \
  --cores 18 \
  --resources workflow/configs/resources.yaml \
  --overlay /data/study/cohort.yaml
```

Each `--overlay` is applied in argument order after the primary
configuration. The resolved attempt records all source layers.

## Resume

Seed a new destination from a trusted prior output tree, reconcile timestamps,
and compute missing products:

```bash
neurosnake run \
  --config /data/study/recovery.yaml \
  --seed-output-dir /data/study/results/prior-run \
  --touch-then-run \
  --profile profiles/singularity/cpu \
  --cores 18 --gpu-count 0 --gpu-slots 0
```

The configured `output_path` must be empty unless it is the same
directory as the seed. A separate destination keeps the previous run intact.

## External command options

NeuroSnake exposes an allowlisted option registry for selected FSL, MRtrix3,
ANTs, and FreeSurfer commands. Inspect the accepted options with:

```bash
neurosnake validate --static \
  --config /data/study/neurosnake.yaml \
  --show-options fsl.probtrackx2
```

Options live under `tool_options` in the RunSpec. Unknown command
names, option names, or invalid values fail validation. This prevents arbitrary
shell fragments from entering a scientific configuration.

## Compatibility wrapper

`workflow/scripts/start_neurosnake.sh` forwards to the typed interface.
Its `--dry-run` flag maps to `neurosnake plan`. New automation
should call `neurosnake` directly unless the wrapper provides a needed
site integration.
