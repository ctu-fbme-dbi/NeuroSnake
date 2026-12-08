# Contributing to NeuroSnake

Please open an issue before a large scientific or interface change. Describe
the question, affected route, compatibility impact, and validation evidence.

## Development setup

```bash
conda env create -f environment.yaml
conda activate neurosnake
python -m pip install -e ".[docs]"
```

## Validation

```bash
bash Test/validate_repository.sh --fast   # default tier
bash Test/validate_repository.sh --ci     # adds strict docs build, Test/cluster, dry-runs
bash Test/validate_repository.sh --full   # adds the complete dry-run matrix
```

These checks also need Node.js on `PATH`. Run `--ci` and `--full` on a branch, not on
a detached tag checkout.

The full check list and the tests each change needs are in
[Contributing and testing](docs/contributing.md).

## Change requirements

- preserve backward compatibility or document a versioned migration;
- add tests for configuration, DAG, numerical, and receipt contracts affected;
- keep CPU execution supported and GPU acceleration explicit;
- treat resource declarations as scheduling estimates, not hardware gates;
- update public documentation and examples with the implementation;
- do not add participant data, credentials, licences, private paths, or
  generated outputs;
- report known limitations.

Scientific claims require traceable evidence. A successful process exit does
not establish artifact validity.

By contributing, you agree that your contribution is licensed under the
repository's MIT License.
