# Local execution

Use the typed command interface for new runs. It validates the complete input
contract before Snakemake starts and records each attempt below the configured
output directory.

## Before the first run

1. Install the environment and package as described in
   [Installation](installation.md).
2. Build or obtain the container images selected in the configuration.
3. Copy `workflow/configs/config.yaml` to a study-owned path.
4. Set a new `output_path`; do not mix experiments in one result tree.
5. Validate masks and input roles for every selected subject.

The synthetic [demo](demo.md) is the fastest end-to-end check of the local CPU
route.

## Let the containers see your directories

Every tool runs in a container, and Apptainer shows a container only some host
directories. Which ones depends on the Apptainer version and the site configuration.
NeuroSnake itself binds only the FreeSurfer licence file, and
`neurosnake validate` does not check this. Bind every directory that the
configuration names (input, output, masks, templates) before a run:

```bash
export APPTAINER_BIND=/data/study,/data/reference
export SINGULARITY_BIND="$APPTAINER_BIND"
```

Without the binds, a containerized rule typically stops with "No such file or
directory" for a file that exists on the host. The demo sets its own binds. For a
cluster job see [Cluster execution](hpc.md#what-a-site-is).

## Reference images

NeuroSnake ships no template images. The directories in the configuration must hold:

| Key | Files | Needed for | Source |
|---|---|---|---|
| `fsl_templates` | `MNI152_T1_1mm.nii.gz` | every registration backend | `$FSLDIR/data/standard` of an FSL installation, or of the FSL image |
| `fsl_templates` | `MNI152_T1_1mm_brain.nii.gz`, `MNI152_T1_1mm_brain_mask_dil.nii.gz` | FSL registration | as above |
| `oasis_brain_masks_ants` | `T_template0.nii.gz`, `T_template0_BrainCerebellumProbabilityMask.nii.gz` | ANTs brain extraction (the default) | the OASIS template of the [ANTs/ANTsR Brain Templates](https://doi.org/10.6084/m9.figshare.915436); check its terms of use |

The synthetic demo generates its own files under these names.

## Validate, plan, run, report

```bash
config=/data/study/neurosnake.yaml

neurosnake validate --config "$config"

neurosnake plan \
  --config "$config" \
  --profile profiles/singularity/cpu \
  --cores 4 --gpu-count 0 --gpu-slots 0 \
  --memory-mb 15000

neurosnake run \
  --config "$config" \
  --profile profiles/singularity/cpu \
  --cores 4 --gpu-count 0 --gpu-slots 0 \
  --memory-mb 15000

neurosnake report --config "$config"
```

Inspect the planned subjects, enabled stages, backends, rule counts, and output
root before executing. The plan is read-only and uses an isolated temporary
output location.

## CPU and GPU choices

The portable route selects:

```yaml
enabled_stages:
  - bedpostx_cpu
probtrackx_compute: cpu
```

Run it with the CPU profile and zero GPU slots. This is a full scientific route,
not a reduced-data mode.

GPU acceleration is an explicit method choice:

```yaml
enabled_stages:
  - bedpostx_gpu
probtrackx_compute: gpu
```

Use a GPU profile and non-zero `--gpu-count` only for that
configuration. NeuroSnake does not silently switch between CPU and GPU algorithms
inside a frozen run.

## Scheduling on a smaller computer

`--cores` and `--memory-mb` are total budgets that constrain
the Snakemake scheduler. Rule-level `threads` and `mem_mb`
values are scheduling estimates. They help avoid overlapping expensive rules;
they do not decide whether a subject or cohort is accepted.

On a small computer, for example one with 4 cores and 16 GB, use one heavy slot,
one medium slot, CPU BedpostX, and CPU ProbtrackX. Only the fast synthetic demo has
been run with 4 cores, memory use has not been measured, and the MRtrix P3 presets need 18 cores. A larger cohort runs
serially and may take a long time, but its size is not blocked.

Example conservative resource overlay:

```yaml
resources:
  default: {threads: 1, mem_mb: 3000, runtime: 120}
  light: {threads: 1, mem_mb: 2000, runtime: 60}
  medium: {threads: 2, mem_mb: 6000, runtime: 480}
  heavy: {threads: 4, mem_mb: 12000, runtime: 1440}
  limits:
    gpu_slots: 0
    heavy_slots: 1
    medium_slots: 1
    light_slots: 2
```

Treat wall-time values as estimates and adjust them from observed attempts.

## Attempt records

Every `neurosnake run` creates:

```text
<output>/.neurosnake/attempts/<attempt-id>/
├── attempt.json
├── effective-config.yaml
├── resolved-run-spec.json
├── input-manifest.json
├── preflight.json
└── snakemake.log
```

The effective configuration and input manifest are immutable provenance for the
attempt. The final metadata records success, failure, interruption, duration,
semantic receipt counts, and subject-QC status. A failed attempt remains part of
the record. Do not delete a failed attempt; rerun under the same configuration
after fixing the cause.

## Stable partial runs

Set an execution boundary when only a stable product family is required:

```yaml
execution_scope:
  mode: boundary
  boundary: registered_masks
```

Other boundaries include `preprocessed_dwi`,
`tractography_inputs`, `tractography_outputs`,
`parcellation_outputs`, `evaluation_outputs`, and
`configured_outputs`. Prefer these contracts to internal Snakemake
rule names.

## Resume a trusted output tree

To preserve the original run, configure a new empty destination and seed it
from the previous tree:

```yaml
output_path: /data/study/results/recovery-01
runtime:
  mode: local
  seed_output_dir: /data/study/results/original
  touch_then_run: true
```

Then validate, plan, and run normally. The CLI copies the prior tree, applies
Snakemake touch reconciliation, and executes missing work with mtime rerun
triggers.

Equivalent flags are:

```bash
neurosnake run \
  --config /data/study/recovery.yaml \
  --seed-output-dir /data/study/results/original \
  --touch-then-run \
  --profile profiles/singularity/cpu \
  --cores 4 --gpu-count 0 --gpu-slots 0
```

Only seed outputs whose origin and configuration are known. Touching files
asserts that existing products satisfy their upstream rules; it does not
scientifically validate compatibility.

## Interrupted and failed runs

First read:

- the printed structured error code;
- `.neurosnake/attempts/<id>/snakemake.log`;
- `attempt.json`;
- each subject's `qc/subject-report/index.html` and
  `report.json` (rebuilt after every attempt, also a failed one: finished
  stages keep their figures, and the "Run: aimed vs executed" section names the
  first failed rule);
- the cohort page `qc/index.html`.

After correcting an environmental failure, rerun the same frozen configuration.
Snakemake reuses complete products. If the scientific configuration or input
identity changes, use a new output root.

See [Troubleshooting](troubleshooting.md) for common diagnoses.

## Compatibility wrapper

The supported wrapper forwards to the CLI:

```bash
bash workflow/scripts/start_neurosnake.sh \
  --dry-run \
  --config /data/study/neurosnake.yaml \
  --profile profiles/singularity/cpu \
  --cores 4 --gpu-count 0 --gpu-slots 0
```

`--dry-run` selects `plan`; omitting it selects
`run`.
