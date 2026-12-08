# HCP preprocessed input

NeuroSnake can import Human Connectome Project Young Adult minimally preprocessed
diffusion products without presenting them as BIDS. This route skips NeuroSnake's
raw diffusion correction stage and records the imported artifact identity.

Access and stage HCP data only after accepting the
[HCP data use terms](https://humanconnectome.org/study/hcp-young-adult/data-use-terms).
NeuroSnake does not distribute participant data or credentials. Publications that use
the data must include the acknowledgement those terms require.

## Per-subject layout

With the default custom subject directory, stage:

```text
<input>/<subject>/base/
├── T1.nii.gz
└── hcp_preprocessed/
    ├── data.nii.gz
    ├── bvals
    ├── bvecs
    ├── nodif_brain_mask.nii.gz
    ├── import_manifest.json
    ├── grad_dev.nii.gz          # optional provenance input
    ├── eddylogs/                # optional inherited QC
    ├── QUAD/                    # optional inherited QC
    ├── structural/              # optional source metadata
    └── hcp_bedpostx/            # required only when reuse is enabled
```

The image volume count must match both gradient tables. The brain mask must be
readable, non-empty, finite, and on the diffusion grid. The import manifest must
be valid JSON.

Optional source metadata are copied into the subject's
`hcp_source_metadata` directory when present. Absence of inherited
Eddy/QUAD evidence is reported as a QC warning; NeuroSnake does not rerun raw
correction merely to create that external evidence.

## Import and recompute the diffusion model

Use the `hcp_preprocessed` dataset overlay or write:

```yaml
input_layout:
  mode: custom
input_data:
  processing_level: hcp_preprocessed
  hcp_preprocessed:
    staged_dir: hcp_preprocessed
    data: data.nii.gz
    bvals: bvals
    bvecs: bvecs
    brain_mask: nodif_brain_mask.nii.gz
    manifest: import_manifest.json
    reuse_bedpostx: false
dwi_preprocessing:
  phase_pair: [LR, RL]
  hcp_pipeline: HCP_1200
multishell: true
```

Select CPU or GPU BedpostX explicitly in `enabled_stages`. Recomputing
the model does not apply gradient-deviation modelling unless the selected
downstream method does so; record this distinction in interpretation.

## Reuse the staged HCP BedpostX model

Use the `hcp_preprocessed_bedpostx` overlay or set:

```yaml
input_data:
  processing_level: hcp_preprocessed
  hcp_preprocessed:
    reuse_bedpostx: true
    bedpostx: hcp_bedpostx
enabled_stages:
  - bedpostx_gpu
```

The imported directory must include the three fitted-fibre sample sets:

- `merged_th1samples.nii.gz`,
  `merged_ph1samples.nii.gz`, and
  `merged_f1samples.nii.gz`;
- the corresponding `th2/ph2/f2` and `th3/ph3/f3` files;
- `nodif_brain_mask.nii.gz`;
- `mean_f1samples.nii.gz` and `dyads1.nii.gz`.

`commands.txt` is optional but improves provenance. If present, it is
inspected for evidence of gradient-deviation handling. Do not enable
`bedpostx_cpu` while reusing the imported model. The imported model is written
under the normal BedpostX output name, so downstream rules read it unchanged.

## T1 image identity

The default route expects `base/T1.nii.gz` beside the staged
diffusion directory. Preserve whether this is the subject's HCP structural
product, another T1 image, or a derived image in `import_manifest.json`.
Registration comparisons are interpretable only when the T1 identity and
coordinate space are explicit.

## Import provenance

The workflow writes:

```text
<output>/<subject>/provenance/hcp_preprocessed_input.json
<output>/<subject>/provenance/hcp_bedpostx_reuse.json  # when reused
```

Records include file paths, sizes, SHA-256 checksums, gradient counts, source
metadata, and route-specific details. The attempt's input manifest separately
records every resolved role.

## Validation

Run full validation on the filesystem where processing will occur:

```bash
neurosnake validate --config /data/study/hcp-preprocessed.yaml
neurosnake plan \
  --config /data/study/hcp-preprocessed.yaml \
  --profile profiles/singularity/cpu \
  --cores 4 --gpu-count 0 --gpu-slots 0
```

The CPU example assumes the model is recomputed with
`bedpostx_cpu` and FSL tracking uses
`probtrackx_compute: cpu`. Reusing an imported model is a separate
method and should be analysed as such.

## Interpretation

Raw-input, minimally preprocessed-input, and imported-model routes do not differ
only in runtime. They may differ in artifact correction, gradient handling,
mask identity, model estimation, and inherited QC. Preserve route identity in
outputs.
