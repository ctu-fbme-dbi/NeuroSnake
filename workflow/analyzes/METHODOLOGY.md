# Analysis methodology

This document defines the general methodological contract for NeuroSnake overlap,
parcellation-agreement, aggregation, and visual-QC utilities.

## Questions

The utilities address separate questions:

1. Did a selected artifact satisfy its structural and semantic contract?
2. Are registered binary masks spatially similar?
3. Are connectivity-defined label maps similar after canonical label alignment?
4. Which voxels differ, and why are they assigned or unassigned?
5. Are patterns stable across subjects, engines, registration backends, input
   routes, or stochastic replicates?

None of these questions alone establishes anatomical ground truth.

## Analysis layers

### Artifact integrity

Use effective configurations, input manifests, semantic receipts, completion
records, checksums, and subject reports. Failed and missing artifacts remain in
the audit; they are not removed until only successful cases remain.

### Binary masks

Compare prespecified pairs with Dice, Jaccard, sensitivity, precision, volume,
and world-coordinate geometry. Directional metrics declare a reference
operand. Empty support and grid mismatch are explicit states.

### Label maps

Canonical target/compartment names come from manifests. Numeric codes are
run-local. Compare per-label overlap and the joint label map, and preserve
background/unassigned transitions.

### Typed disagreement

Distinguish outside support, no signal, threshold rejection, ties,
dominant-probability rejection, margin rejection, and assigned labels.
Compact agreement alone can hide these mechanisms.

### Cohort summaries

Aggregate at subject level under one metric, unit, spatial, and resampling
contract. Retain missing/failed counts. Use subject-aware bootstrap or a
prespecified statistical model when dependence, repeated methods, or
hierarchical data require it.

## Spatial policy

Native-grid comparison is preferred. Grid mismatch fails unless a declared
policy specifies:

- the reference operand;
- interpolation appropriate to the data type;
- the scientific reason;
- the resulting sampling transform and world overlap.

Nearest-neighbour interpolation is used for categorical masks and labels.
Continuous probability maps require continuous interpolation only when the
analysis explicitly permits it. Resampling is not registration.

## Label identity

The default exact policy requires identical canonical label universes.
Intersection or union policies are sensitivity choices and must record omitted
labels. Omitted labels are excluded states, not background.

Assignment state and target label must be mutually consistent. A completed
artifact with invalid label/state codes, incompatible grids, missing channels,
or an inconsistent manifest is rejected.

## Metrics

Use a set of complementary quantities:

- Dice and Jaccard for overlap;
- sensitivity and precision when a reference direction is meaningful;
- volume similarity and world-coordinate centroid displacement;
- adjusted Rand index for joint label agreement;
- confusion and disagreement maps for localization;
- normalized probabilities, winner margin, and entropy for uncertainty.

Metric names, units, implementation versions, and spatial contracts travel with
every tidy row. Different contracts are not pooled silently.

## Scientific interpretation

FSL and MRtrix are independent estimators with different propagation,
attribution, and raw-unit contracts. Registration backends and input routes can
also change results. Agreement supports reproducibility or robustness claims;
disagreement identifies sensitivity. Neither is automatically truth.

Target size, distance, overlap, masks, acquisition, preprocessing, and
tractography parameters may confound comparisons. Freeze primary estimands and
separate exploratory and sensitivity analyses.

Relevant limitations are discussed by:

- [Thomas et al.](https://doi.org/10.1073/pnas.1405672111);
- [Maier-Hein et al.](https://doi.org/10.1038/s41467-017-01285-x);
- [Schilling et al.](https://doi.org/10.1016/j.neuroimage.2021.118502).

## Reporting

Preserve:

- inclusion/exclusion and missingness;
- software/configuration/input identity;
- engine, registration, target representation, mode, and weighting;
- label manifests and comparison support;
- resampling policy;
- metric/unit/version;
- subject-level rows and aggregation method;
- QC failures, sensitivity results, and deviations from the plan.

Do not report only the most favourable metric or rerun until a threshold is
crossed.
