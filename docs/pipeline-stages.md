# Pipeline stages

`enabled_stages` selects stable workflow capabilities. Snakemake adds
their file dependencies; users should select scientific stages and execution
boundaries rather than internal rule names.

## Preprocessing

`preprocess` resolves one validated input route per subject.

For raw inputs, the route converts diffusion data, denoises, removes Gibbs
rings, performs susceptibility/motion correction, applies bias correction, and
creates diffusion-space products and QC. The exact phase-encoding behavior
comes from `dwi_preprocessing.phase_pair` and `rpe_mode`.

Susceptibility and motion correction is FSL topup and eddy, run through MRtrix
`dwifslpreproc`. eddy uses `--slm=linear` (plus `--data_is_shelled` for
multi-shell data) and, by default, `--initrand`. `--initrand` seeds the random
voxel selection that eddy uses to estimate its hyperparameters; without it, two
runs on the same data and machine give slightly different corrected images. Set
`dwi_preprocessing.eddy_initrand: false` to run eddy unseeded. See
[Configuration](configuration.md) and
[Reproducibility](reproducibility.md).

For `hcp_preprocessed` input, the stage imports the staged DWI,
gradients, brain mask, T1, and source manifest instead of rerunning raw
correction. The output identity records which route produced it.

## Brain extraction and masks

`pipeline_settings.t1_brain_extraction` selects `ants`,
`synthstrip`, `fsl`, or `provided` (an existing mask in
`pipeline_settings.t1_brain_mask`, see
[Configuration](configuration.md#provided-t1-brain-mask)). The
`dwi_brain_mask` setting can choose one provider globally or a
per-consumer mapping for BedpostX, FSL tractography, and quantification.

Optional standalone stages are:

- `t1_brain_ants`;
- `synthstrip_validation`;
- `create_midline_mask_fsl` or
  `create_midline_mask_mrtrix`;
- `exclusion_masks_ants`, `exclusion_masks_fsl`, and
  `exclusion_masks_fs`.

Generated masks are checked for readability, grid compatibility, and non-empty
support before downstream use.

## Seed and target registration

Registration stages accept one or more backends:

```yaml
enabled_stages:
  - seed_mni2dwi: [ants, fsl, fs]
  - target_left_to_DWI: [ants, fsl, fs]
  - target_right_to_DWI: [ants, fsl, fs]
```

Each backend writes a distinct mask family. The `fs` family uses
SynthMorph/FreeSurfer components and may require a FreeSurfer licence depending
on the configured route. No registration family is treated as anatomical truth.

Inspect registered masks over the native diffusion reference before accepting
tractography.

## FSL crossing-fibre model

Select exactly one compute route when a new FSL model is required:

- `bedpostx_cpu` for portable CPU execution;
- `bedpostx_gpu` for explicit GPU acceleration.

FSL tractography consumes the selected model. A staged HCP BedpostX model can be
imported instead when `reuse_bedpostx` is enabled; that is a distinct
input route.

CPU and GPU selections change how the model is produced and are recorded. They
are not chosen automatically from host memory or cohort size.

## MRtrix fibre orientations and ACT inputs

- `singleshell_fod_mrtrix` estimates a single-shell response/FOD.
- `multishell_fod_mrtrix` estimates the multishell route.
- `5tt_mrtrix` produces the five-tissue and interface inputs required
  by the `legacy_act` tractography profile.

The selected shell route must match the validated cohort. MRtrix tractography
pulls required upstream products into the DAG.

## Tensor fitting

```yaml
enabled_stages:
  - tensor_fit: [fsl, mrtrix]
tensor_fit:
  max_bval: 1000
```

Both routes write tensor-derived maps under backend-specific directories.
`max_bval` limits the fit to b=0 plus shells at or below the threshold.
The default low-b cap reflects the mono-exponential tensor model; setting it to
`null` fits all shells and should be reported.

## Tractography

The preferred selector is `WTA_tractography`:

```yaml
WTA_tractography:
  engines:
    fsl:
      enabled: true
      mask_algs: [ants]
      target_types: [single]
      modes: [competitive]
    mrtrix:
      enabled: true
      mask_algs: [ants]
      target_types: [single]
      modes: [competitive]
```

The axes are independent:

- engine: FSL or MRtrix;
- registered mask family: ANTs, FSL, or FreeSurfer;
- target representation: single or composite;
- mode: competitive or independent where supported.

Direct tractography stage names are still accepted when `WTA_tractography` is
absent. Do not mix them with the unified selector.

FSL BedpostX selection and FSL ProbtrackX selection are independent:
`probtrackx_compute: cpu` calls CPU ProbtrackX; `gpu` calls
the GPU implementation.

## Connectivity parcellation

When enabled, target discovery reads sorted mask basenames, constructs one
channel per target, normalizes within each seed voxel, and assigns labels by
argmax. Minimum connectivity, dominant-probability, and margin thresholds can
leave voxels unassigned. Ties within tolerance are unassigned.

Target-level outputs preserve the channel manifest and estimator identity.

## Compartment quantification

The optional `compartment_quant` features consume accepted
tractography maps to create classification, equal-volume, tensor
microstructure, reverse-tract, and ratio-QC products. Each feature is
independently enabled and records its parameters. See
[Compartment quantification](compartment-quant-stage.md).

## Mandatory QC and completion

The final selected route requires semantic validation receipts and a subject
report. Completion means that the configured execution boundary was reached
with valid artifacts; it does not imply that every optional stage in NeuroSnake
was run or that the result is anatomically correct.
