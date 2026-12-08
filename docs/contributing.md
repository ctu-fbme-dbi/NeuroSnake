# Contributing and testing

## Development setup

```bash
conda env create -f environment.yaml
conda activate neurosnake
python -m pip install -e ".[docs]"
```

Keep generated data, container images, result trees, credentials, and local
licence files outside Git.

## Validation tiers

```bash
bash Test/validate_repository.sh --fast
bash Test/validate_repository.sh --ci
bash Test/validate_repository.sh --full
```

- `--fast` (default): Python tests (`Test/docs`, `workflow/scripts/tests`,
  `workflow/analyzes/tests`), ruff F-rule lint, browser-builder tests, shell syntax
  checks and the generated documentation-asset check.
- `--ci`: everything in `--fast`, plus the strict documentation build,
  `Test/cluster`, the representative dry-run matrix and the synthetic demo plan.
- `--full`: everything in `--ci`, plus the complete dry-run matrix and
  `Test/execution_scope_resume`.

The validator needs no private data. The dry-run matrix runner
(`Test/dryruns/run_dryrun_matrix.sh`) takes its environment name from
`NEUROSNAKE_CONDA_ENV` (default `neurosnake`). The MRtrix traversal route refuses a detached HEAD, so run
`--ci` and `--full` on a branch (`git switch -c NAME`), not on a tag checkout.

Container-backed numerical fixtures and the synthetic execution demo are
separate because they require built images:

```bash
python Test/numerical/run_wta_backend_fixture.py
bash demo/run_demo.sh --execute
```

## Adding a tool or stage

See [Extending NeuroSnake](extending.md) for the files a new container, rule,
stage, preset or report section touches, with a tested worked example.

## Documentation changes

Run:

```bash
mkdocs build --strict
python -m pytest -q Test/docs
node --test Test/docs/*.test.mjs
```

Every command, path, configuration key, and stage name in public documentation
must match the current implementation.

## Pull-request expectations

Explain the user-visible contract, add or update tests, identify any numerical
behavior change, and preserve unrelated user files. Scientific algorithm
changes need an explicit rationale and numerical validation rather than only a
successful dry run.
