# Analysis and quality control

NeuroSnake separates artifact integrity, visual QC, spatial agreement, and
scientific inference. A valid artifact is not automatically a plausible
parcellation, and agreement between methods is not anatomical truth.

The general utilities are under `workflow/analyzes`. The `run_traversal_*.py`
and other study-specific scripts there are not general tools.

## Start with run and subject reports

```bash
neurosnake report --output-path /data/study/results/run-01
```

Review every subject's:

```text
qc/index.html                                # cohort overview, one row per subject
<subject>/qc/subject-report/index.html       # figures, values and checks per stage
<subject>/qc/subject-report/report.json
<subject>/qc/subject-report/qc.accepted.json
```

The report combines input, preprocessing, brain-mask, registration, model,
tractography, segmentation, probability, and provenance checks, with figures
for each stage (denoising before/after, registration edges, masks, tensor
maps, path densities, winner-takes-all labels) and FSL-versus-MRtrix agreement
values. Hard integrity failures cannot be converted to warnings by changing a
study threshold. To regenerate reports for an existing output tree, run
`neurosnake report --output-path ... --rebuild-qc`.

## Binary-mask overlap

Copy `workflow/analyzes/configs/overlap_example.yaml` to a
study-owned path and replace every example path. Preview file resolution:

```bash
cd workflow/analyzes
python run_overlap.py \
  --config /data/study/registration-overlap.yaml \
  --dry-run
```

Then compute:

```bash
python run_overlap.py --config /data/study/registration-overlap.yaml
```

The binary-mask library reports Dice, Jaccard, sensitivity, precision, voxel
volumes, intersection/union, and spatial geometry fields. Directional metrics
require an explicitly declared reference operand.

Grid mismatch fails by default. If resampling is scientifically justified,
declare all three fields:

```yaml
auto_resample: true
resample_reference: a
resample_reason: "Evaluate operand B on the prespecified operand-A grid."
```

Nearest-neighbour resampling preserves labels but does not estimate a
registration or prove that two images share an anatomical space.

## Label-map and parcellation agreement

```bash
cd workflow/analyzes
python run_parcellation_overlap.py \
  --config /data/study/parcellation-overlap.yaml
```

Analysis should read completed
`target_parcellation/<engine>/<method>/` outputs. The
`target_manifest.tsv` is authoritative for label identity; numeric
codes are never assumed to match across methods.

The default exact label-set policy rejects different target universes.
Alternative intersection or union policies must be explicit and retain omitted
labels as excluded states rather than silently converting them to background.

Outputs include a tidy metric CSV. When a disagreement directory is configured,
each method pair also receives:

- `disagreement.nii.gz` and `confusion.tsv`;
- `typed_disagreement.nii.gz` and
  `typed_confusion.tsv`;
- `codebook.json` with canonical labels, transition meanings,
  excluded voxels, identity sources, and resampling provenance.

The label comparison includes Dice and Jaccard by canonical label, geometric
differences in world units, and adjusted Rand index for the joint label map.
Interpret metrics together: a single summary number cannot distinguish
different target loss, background transitions, ties, or low-signal abstention.

## Aggregate over subjects

```bash
python workflow/analyzes/aggregate_stats.py \
  --input /data/study/parcellation_overlap.csv \
  --outdir /data/study/aggregate
```

The aggregator writes `summary.csv` and pairwise mean matrices. It
groups by hemisphere, label, methods, metric, unit, metric version, spatial
contract, and resampling contract. Rows produced under different contracts are
not silently pooled.

The summary retains total, observed, and missing counts plus mean, standard
deviation, and a t-based 95% interval when at least two finite observations
exist. Treat these as descriptive unless the study design and inferential model
justify more.

## Headless QC montage

Render an existing indexed map:

```bash
python workflow/analyzes/qc_montage.py \
  --label-map /data/study/result/left_compartments_indexed_voxels.nii.gz \
  --manifest /data/study/result/compartment_voxels_manifest.tsv \
  --underlay /data/study/result/mean_b0.nii.gz \
  --out-dir /data/study/qc \
  --subject-id sub-001 \
  --method-id fsl-left-ants
```

Or render target maps with `--target-dir` and
`--engine fsl|mrtrix`. The tool uses a non-interactive plotting
backend and appends per-label voxel counts, empty/tiny flags, grid status, and
source identity to `qc_flags.csv`.

Automated flags prioritize review; they are not universal anatomical
acceptance thresholds.

## Interactive exploration

```bash
python -m streamlit run workflow/analyzes/dashboard.py -- \
  --csv /data/study/parcellation_overlap.csv
```

The dashboard filters by object, metric, unit, metric version, hemisphere,
label, and method pair. Preserve the source CSV and analysis configuration;
screenshots are not a reproducible result.

## Reporting checklist

For each comparison report:

- subject inclusion, exclusions, failures, and missingness;
- engine, registration backend, target representation, mode, and weighting;
- target/compartment manifest and label-set policy;
- comparison support and reference grid;
- any resampling, interpolation, and reason;
- metric name, unit, and version;
- continuous probability/uncertainty results alongside hard labels;
- whether analyses were prespecified, exploratory, or sensitivity checks.

Diffusion-tractography agreement supports reproducibility and robustness
claims. It does not, by itself, establish anatomical validity.
