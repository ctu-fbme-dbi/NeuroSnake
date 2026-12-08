# Tests

This directory contains repository-level validation that complements unit tests
under `workflow/scripts/tests` and
`workflow/analyzes/tests`.

- `docs/`: documentation, browser-generator, launcher, container, and
  configuration contracts;
- `dryruns/`: fixture-backed DAG and rendered-command inventories;
- `numerical/`: optional container arithmetic fixtures;
- `execution_scope_resume/`: partial-run and resume contracts;
- `cluster/`: launcher tests with fake `qsub` and `sbatch`;
- `docs/fixtures/`: tiny non-participant test inputs.

Run the supported entry point from the repository root:

```bash
bash Test/validate_repository.sh --fast   # default
bash Test/validate_repository.sh --ci
bash Test/validate_repository.sh --full
```

- `--fast`: Python tests, ruff F rules, browser-builder tests, shell syntax and the
  generated documentation-asset check.
- `--ci`: `--fast` plus the strict documentation build, `cluster/`, the
  representative dry-run matrix and the synthetic demo plan.
- `--full`: `--ci` plus the complete dry-run matrix and `execution_scope_resume/`.

The MRtrix traversal route refuses a detached HEAD, so run `--ci` and `--full` on a
branch. `numerical/` needs built containers and is run separately. Generated state
is confined to a temporary directory.
