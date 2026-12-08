# Dry-run matrix

The dry-run harness constructs NeuroSnake DAGs from tiny valid NIfTI, gradient,
JSON, mask, and template fixtures. Each scenario checks required and forbidden
rule families, canonical stage expansion, execution boundaries, and normalized
inventories of jobs and rendered commands.

It tests planning behavior only. It does not execute neuroimaging tools or make
an anatomical claim.

## Run

Representative local CI subset:

```bash
bash Test/dryruns/run_dryrun_matrix.sh --ci --runtime local
```

Focused scenarios across both compatibility wrappers:

```bash
bash Test/dryruns/run_dryrun_matrix.sh \
  --runtime both \
  --scenario preprocess_lr_rl_split \
  --scenario hcp_preprocessed_reuse
```

Use `--full` for the complete matrix. Set
`NEUROSNAKE_CONDA_ENV` when the environment is not named
`neurosnake`.

The runner creates an isolated temporary root and prints its location. It
contains:

- `logs/*.log` with full Snakemake output;
- `inventories/*.tsv` with normalized rule/wildcard rows;
- `commands/*.tsv` with normalized rendered commands;
- `results/*.json` with semantic/baseline assertions;
- `actual_inventory.tsv` as a review candidate when all scenarios
  pass.

## Updating a baseline

```bash
bash Test/dryruns/run_dryrun_matrix.sh \
  --run-root /tmp/neurosnake-dryrun-review \
  --runtime both \
  --bootstrap-baseline
```

Review semantic assertions, scope records, job inventories, and command
inventories before copying accepted rows into
`Test/dryruns/expected_inventory.tsv`. The runner never changes the
tracked baseline itself.

A scenario marked expected-failure documents a known defect and must match its
specific failure signature. It does not count as a passing route.

## Unit tests

```bash
PYTHONDONTWRITEBYTECODE=1 conda run -n neurosnake python -m pytest \
  Test/dryruns/test_dryrun_harness.py -q -p no:cacheprovider
```

The optional `Test/dryruns/install_git_hook.sh` installs a local hook
that runs the full matrix. It is not required by repository CI.
