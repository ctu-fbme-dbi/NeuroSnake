# Inputs and providers

NeuroSnake resolves every selected subject through one explicit provider. It
never chooses the first filesystem match.

## Custom layout

```yaml
input_layout:
  mode: custom
  custom:
    subject_dir: "{subject}/base"
    ap_stem: AP
    pa_stem: PA
    lr_stem: LR
    rl_stem: RL
    t1_stem: T1
```

The selected `dwi_preprocessing.phase_pair` determines which two diffusion
roles are required. Each DWI role needs an image, b-values, b-vectors, and
readout metadata or a validated explicit readout fallback. T1 is required by
the registration routes.

## BIDS provider

```yaml
input_layout:
  mode: bids
  bids:
    session: "01"
    validate: true
    ap: {direction: AP}
    pa: {direction: PA}
    t1: {}
```

PyBIDS is optional:

```bash
python -m pip install -e '.[bids]'
```

Entity filters must resolve exactly one file per role. Ambiguous acquisition,
run, reconstruction, echo, or part matches fail validation.

## HCP preprocessed provider

`input_data.processing_level: hcp_preprocessed` imports already completed
official HCP diffusion products into the same downstream contract. See
[HCP preprocessed input](hcp-preprocessed-input.md).

## Cohort validation

`neurosnake validate` checks all selected subjects for:

- required roles and unique resolution;
- image/gradient volume counts;
- for a paired phase-encoding acquisition (`rpe_mode: all`): both series the
  same length, with the same shell and direction volume by volume;
- one transform in the raw DWI header (qform and sform, see
  [Troubleshooting](troubleshooting.md#coded-qform-and-sform-disagree));
- acquisition properties that stop preprocessing or make it wrong: a b=0 volume
  in each series, at least six diffusion directions, a finite gradient table,
  both series on one grid, sidecars that describe a reversed pair, and a T1
  that is one 3D volume;
- b-vector shape and finite values;
- readout metadata;
- consistent automatic shell classification;
- input and mask paths needed by the selected stages.

The resolved paths and identities are sealed into an input manifest used by
planning and execution.

A subject that fails one of the per-subject content checks (series of unequal
length, a qform conflict, no b=0 volume, and so on) is left out of the manifest
with a `WARNING`, the line `NEUROSNAKE_SUBJECT_SKIPPED code=... subject=...`
and a record in `OUTPUT/.neurosnake/skipped_subjects.json`; the other subjects
are planned and run. A missing or ambiguous input, a cohort-level
inconsistency, or no subject left stops the command. The codes and the exit
status are in
[Command-line interface](cli.md#subjects-that-cannot-be-processed).

The same checks are available without the pipeline environment. The audit
script needs only the Python standard library, reads headers, gradient tables
and JSON sidecars (never image data), and takes seconds per subject:

```bash
python -I workflow/lib/neurosnake/input_audit.py \
    --input-dir /data/study/input --all --phase-pair AP PA \
    --tsv input_audit.tsv --json input_audit.json --report-only
```

`--aggregate-only` prints and writes cohort counts only, with no subject
identifier and no file name. The audit reports and never repairs data or
drops volumes; the launcher and the CLI skip an unfit subject as a whole, with
a record. [Clinical data risks](clinical-data-risks.md) lists what it catches in
scanner data and what it cannot see.

## Mask source space

The current generic registration route expects each configured seed, target,
and exclusion set to share the standard template declared by the selected
registration resources. The bundled examples use FSL MNI152 resources.
Template-aware mixing of unrelated atlas spaces is not an implicit feature:
transform those masks through an explicit, validated registration before using
them together.
