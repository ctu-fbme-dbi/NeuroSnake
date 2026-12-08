# Analysis and QC utilities

This directory contains the analysis and QC tools.

Run commands from the repository's installed environment.

## Binary-mask overlap

Copy and edit `configs/overlap_example.yaml`:

```bash
cd workflow/analyzes
python run_overlap.py --config /data/study/overlap.yaml --dry-run
python run_overlap.py --config /data/study/overlap.yaml
```

The YAML defines subject discovery, file-pair templates, optional wildcards,
threshold, and any explicit resampling policy.

## Parcellation agreement

```bash
cd workflow/analyzes
python run_parcellation_overlap.py \
  --config /data/study/parcellation-overlap.yaml
```

Use completed target-parcellation artifacts and their manifests. The driver
canonicalizes labels by name, compares all selected method pairs, writes tidy
metrics, and can emit compact and typed disagreement images, confusion tables,
and a JSON codebook.

Legacy filename inference exists only for explicit compatibility use. It is not
recommended for new results.

## Aggregate metrics

```bash
python aggregate_stats.py \
  --input /data/study/parcellation_overlap.csv \
  --outdir /data/study/stats
```

Rows are grouped by method factors, metric, unit, metric version, spatial
contract, and resampling contract. Missingness is retained.

## QC montage

From an indexed label map:

```bash
python qc_montage.py \
  --label-map /data/study/result/left_compartments_indexed_voxels.nii.gz \
  --manifest /data/study/result/compartment_voxels_manifest.tsv \
  --underlay /data/study/result/mean_b0.nii.gz \
  --out-dir /data/study/qc \
  --subject-id sub-001 \
  --method-id fsl-left-ants
```

From per-target maps, use `--target-dir` and
`--engine fsl|mrtrix`. The tool writes the rendered label map, PNG,
and append-only QC flags.

## Compartment summaries

```bash
python read_compartment_quant.py \
  --base-dir /data/study/results/run-01/sub-001 \
  --out /data/study/compartment_quant_summary.csv
```

## Interactive exploration

```bash
python -m streamlit run dashboard.py -- \
  --csv /data/study/parcellation_overlap.csv
```

Interactive views are exploratory. Preserve the source CSV, configuration, and
script version used to create a reported figure.

## Tests

```bash
python -m pytest -q workflow/analyzes/tests
```

See `METHODOLOGY.md` and `docs/analysis.md` for spatial,
label-identity, metric, missingness, and interpretation contracts.
