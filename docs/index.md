# NeuroSnake documentation

NeuroSnake turns an explicit diffusion-MRI input contract and a set of seed,
target, and optional exclusion masks into registered masks, diffusion models,
tractography maps, typed parcellations, provenance, and subject-level QC.

The stable abstraction is **seed + targets + optional exclusions**. Thalamic
and striosome/matrix configurations are maintained examples of that general
workflow, not separate pipeline implementations.

## Workflow at a glance

```text
input provider + masks + typed configuration
                    |
                    v
        validation and sealed input manifest
                    |
                    v
 preprocessing/import -> registration -> diffusion model
                    |
                    v
          FSL or MRtrix tractography
                    |
                    v
 typed probabilities, assignments, provenance, and QC
```

The authoritative entry point is `workflow/NeuroSnake.smk`. The installable
`neurosnake` command resolves configuration layers, validates every selected
subject, plans or runs the workflow, and reports semantic completion.

## Start here

1. Follow the [quick start](getting-started.md).
2. Read [inputs and providers](inputs.md) and choose the route matching your
   data.
3. Configure masks and stages with the [configuration reference](configuration.md).
4. Validate and inspect the DAG with the [typed CLI](cli.md).
5. Run locally with [resource-aware scheduling](running.md).
6. Inspect [outputs, provenance, and QC](provenance-qc.md).

The [synthetic demo](demo.md) is the shortest end-to-end test and needs no
participant data or GPU.

## Scientific interpretation

Tractography and registration choices are measurement factors. NeuroSnake keeps
their identities separate instead of implying that raw FSL and MRtrix values
are calibrated equivalents. See [target
design](tractography-target-strategy.md) and [reproducibility and
citation](reproducibility.md).
