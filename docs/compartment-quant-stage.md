# Compartment quantification

`compartment_quant` is an additive compatibility stage for the
prespecified striosome/matrix competitive composite-target route. It reads
tractography outputs and writes parallel classification, equal-volume,
microstructure, reverse-tract, and ratio-summary products.

It requires:

- `pipeline_settings.compartments: [striosome, matrix]` in that
  order;
- an enabled competitive composite-target WTA specification for every
  requested engine.

It must not be applied unchanged to thalamus or another anatomy.

The design is inspired by
[Waugh et al.](https://doi.org/10.1016/j.neuroimage.2021.118714), but the
implementation and acquisition are not assumed to be protocol-equivalent.
Outputs are connectivity-defined classes, not histological compartment labels.

## Example

```yaml
compartment_quant:
  classification:
    enabled: true
    engines: [fsl, mrtrix]
    threshold_mode: absolute
    absolute_threshold: 0.87
    sd_above_mean: 1.5
    min_probability_floor: 0.55

  equal_volume_masks:
    enabled: true
    engines: [fsl, mrtrix]
    min_probability_floor: 0.55
    volume:
      mode: fixed
      target_voxels: 76
      tie_tolerance: 2

  ratio_qc:
    enabled: true
    engines: [fsl, mrtrix]
    source: tail
    matrix_fraction: 0.85
    striosome_fraction: 0.15
    tolerance: 0.10

  microstructure:
    enabled: true
    engines: [fsl, mrtrix]
    tensor_backend: mrtrix

  reverse_tract:
    enabled: false
    engines: [fsl]
    bait_subtract: true
```

Unknown fields and ineligible engine routes fail validation.

## Probability-tail classification

`classification` applies an additional confidence rule to the
competitive winner:

- `absolute` uses `absolute_threshold`;
- `sd` uses mean plus `sd_above_mean` standard deviations
  of the supported winning-ratio distribution.

`min_probability_floor` supplies a lower bound. Ties and unsupported
voxels remain label zero. The output is a stricter derived classifier, not a
replacement for continuous ratios.

Outputs include an indexed `_tail` map and a manifest recording the
configured and realized threshold, tie policy, support rule, engine, weighting,
and raw unit.

## Equal-volume masks

For each compartment, `equal_volume_masks` ranks supported voxels by
connection probability and retains the requested number, subject to the
probability floor and tie tolerance.

This harmonizes the size of the derived sampling masks. It does not remove
target-size, distance, registration, or tractography bias from the upstream
connectivity estimate. Preserve the selection info sidecar and report when too
few candidates were available.

## Ratio summary

`ratio_qc` counts matrix and striosome labels in either:

- `source: wta` for the original WTA map; or
- `source: tail` for the confidence-tail map.

The expected fractions and tolerance are study parameters. The output TSV is a
descriptive/sensitivity flag, not universal anatomical acceptance. An observed
deviation can reflect biology, acquisition, masks, registration, target design,
or tractography and requires investigation.

Selecting `tail` implicitly requires the classification feature for
the same engines.

## Microstructure

`microstructure` reports mean FA and MD inside the derived
equal-volume masks. `tensor_backend` selects FSL or MRtrix tensor
maps and pulls the corresponding tensor fit into the DAG.

The default tensor fit uses b=0 and shells at or below
`tensor_fit.max_bval: 1000`. The connectivity-defined masks mean these
measurements are not independent anatomical validation.

Microstructure implicitly requires equal-volume masks.

## Reverse tractography

`reverse_tract` is compute-intensive. It seeds an extrastriate
grey-matter region and targets the equal-volume compartment masks.
`bait_subtract` reduces one circularity pathway by removing bait
regions, but does not make the analysis independent.

The MRtrix reverse rule uses the ACT/SIFT2 identity. It is therefore
incompatible with explicit `unit` or `path_length` weighting.
For an explicitly weighted run, request FSL-only reverse tractography or leave
the feature disabled.

Reverse tractography implicitly requires equal-volume masks.

## Aggregate outputs

```bash
python workflow/analyzes/read_compartment_quant.py \
  --base-dir /data/study/results/run-01/sub-001 \
  --out /data/study/compartment_quant_summary.csv
```

Report all thresholds, dependency-expanded features, engine identities,
missing/failed subjects, and sensitivity choices with the aggregate table.
