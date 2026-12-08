# Tractography output files

Output identities encode the subject, engine, hemisphere, registration backend,
sampling mode, target representation, and—when explicit—connectivity weighting.
Do not compare files by basename alone. Read the adjacent manifest and
provenance receipt.

In path patterns below:

- `{engine}` is `fsl` or `mrtrix`;
- `{hemisphere}` is `left` or `right`;
- `{alg}` is the mask-registration backend
  (`ants`, `fsl`, or `fs`);
- `{mode_suffix}` records competitive/independent mode and optional
  `weight-unit` or `weight-path_length` identity.

## Target-resolved artifact

Competitive individual-target runs with
`connectivity_parcellation.enabled` write:

```text
<subject>/target_parcellation/<engine>/
  <hemisphere>_<alg><mode_suffix>/
```

Key files are:

| File | Meaning |
|---|---|
| `target_manifest.tsv` | Authoritative channel order, canonical comparison ID, source mask/map, engine, backend, weighting, unit, and assignment policy |
| `raw/<target>.nii.gz` | Engine-specific raw channel; units are declared in the manifest |
| `probability/<target>.nii.gz` | Channel divided by within-voxel channel sum |
| `<hemisphere>_targets_indexed_voxels.nii.gz` | Run-local target labels; zero is unassigned/background |
| `<hemisphere>_target_total_connectivity.nii.gz` | Sum of raw channels |
| `<hemisphere>_target_dominant_probability.nii.gz` | Largest normalized channel |
| `<hemisphere>_target_second_probability.nii.gz` | Second-largest normalized channel |
| `<hemisphere>_target_margin.nii.gz` | Dominant minus second probability |
| `<hemisphere>_target_entropy.nii.gz` | Normalized channel entropy on supported voxels |
| `<hemisphere>_target_assigned_mask.nii.gz` | Binary assigned-voxel mask |
| `<hemisphere>_target_assignment_state.nii.gz` | Typed reason for assigned or unassigned status |
| `assignment_state_codebook.json` | Meaning of assignment-state codes |
| `target_parcellation_provenance.json` | Inputs, policies, source identities, and result ledger |
| `.complete` | Completion receipt written last |

Numeric label codes are local to the artifact. Align methods using
`comparison_target_id` from the manifest, never by assuming that the
same integer means the same target.

The assignment state distinguishes outside support, no signal, threshold
failure, tie, dominant-probability failure, margin failure, and assigned
voxels. Every unassigned state has label zero.

## Composite FSL results

Composite-target results are under:

```text
<subject>/fsl_tract/
  tractography_ct_<hemisphere>_<alg><mode_suffix>/
  tractography_ct_<hemisphere>_<alg><mode_suffix>_results/
```

The producer directory contains ProbtrackX outputs, target-list records, and
semantic validation. The `_results` directory contains:

- one raw and one normalized ratio map per compartment;
- one binary winner mask per compartment;
- `<hemisphere>_compartments_indexed_voxels.nii.gz`;
- `compartment_voxels_manifest.tsv`;
- raw-derivation and artifact-validation receipts.

Read compartment indices from the manifest. Their order follows
`pipeline_settings.compartments`.

## Composite MRtrix results

Composite-target results are under:

```text
<subject>/mrtrix_tract_ct/
  <hemisphere>_<alg><mode_suffix>/
  <hemisphere>_<alg><mode_suffix>_results/
```

The producer directory contains the selected tractogram and engine-specific
post-analysis evidence. The result directory contains:

- `<hemisphere>_compartments_indexed_voxels.mif`;
- `density_total.mif`;
- `dominant_ratio.mif`;
- per-compartment raw, ratio, and winner maps;
- `compartment_voxels_manifest.tsv`;
- artifact validation and, for sealed routes, source/result integrity records.

Set `mrtrix_nifti_export: true` to emit additive NIfTI copies for
viewers that do not read MIF.

## Current weighted MRtrix route

The `p3_native_union_stop` profile records a native first-union-stop
tractogram, accepted-seed ledger, per-target unit-hit maps, per-target
seed-to-first-hit arc-length maps, and union/midline audits. The configured
`connectivity_weighting` selects one channel family for derived
results.

ACT/SIFT2 products keep their own identity and units. They are not relabelled
as unit or path-length outputs.

## Semantic receipts

`artifact_validation.json`, derivation receipts, and
`.complete` records verify expected structure, identity, hashes, and
semantic invariants. These are local integrity records, not cryptographic proof
of authorship. An actor able to replace both data and receipts can rewrite the
record.

Use `neurosnake report` to summarize receipt counts and invalid
artifacts.

## Which file should I analyse?

| Question | Artifact |
|---|---|
| Which target won? | Target-resolved indexed map plus `target_manifest.tsv` |
| Why was a voxel unassigned? | Assignment-state image plus codebook |
| How uncertain is the target winner? | Dominant, second, margin, entropy, and probability maps |
| Which composite compartment won? | Engine-specific indexed compartment map plus its manifest |
| How strong is one raw channel? | Raw map plus manifest/provenance unit; do not compare absolute values across engines by default |
| Is the artifact complete and internally consistent? | Completion, provenance, and semantic validation receipts |

Always preserve continuous maps and manifests with hard labels. A label image
alone hides signal absence, ambiguity, uncertainty, and method identity.
