# Writing a NeuroSnake cluster hook

A hook copies one subject from persistent storage into the job scratch in the layout the
config's input provider expects. Write a hook only when a plain copy is not enough: the subject
needs renaming, merging split runs, choosing files out of a larger tree, or a derived T1.
If `SRC/base/` already holds the files the provider needs, use `template.sh` unchanged.

## Contract

Run once per subject inside the job, after the shared roots are staged.

| Variable | Meaning |
|---|---|
| `SRC` | subject folder on persistent storage; read only |
| `DST` | subject folder in scratch; exists and is empty |
| `SUBJECT` | subject id |
| `NEUROSNAKE_CONFIG` | scratch-rewritten study YAML |
| `NEUROSNAKE_CHECKOUT` | scratch copy of the repository |
| `NEUROSNAKE_SCRATCH` | job scratch root |
| `NEUROSNAKE_CONTAINER_RUNTIME` | `apptainer` or `singularity` |
| `KEY` | one variable per `submit.sh --hook-env KEY=VALUE` |

Rules: leave `DST` in the provider layout; write only inside `NEUROSNAKE_SCRATCH`; never modify
`SRC`; on failure exit non-zero with one line on stderr. `HOOK --ready SRC` exits 0 when the
raw subject is complete, 1 otherwise, and writes nothing.

## Steps

1. Look at one subject's file names first; image or table contents are not needed to write a hook.
2. Find the expected layout in `docs/inputs.md` and `docs/cluster-hooks.md`, or in the config's
   `input_layout` and `input_data` blocks. The custom provider reads `{input_path}/{subject}/base/`.
3. Copy `cluster/hooks/template.sh` to a new file. Keep it executable.
4. Implement the staging: copy or rename into `$DST/base/`, and make `--ready` test for the
   same files. Use `hook_config_get KEY` from `hcp_common.sh` to read the study config.
5. Check one subject:
   `python cluster/hooks/check_hook.py --hook PATH --config STUDY.yaml --subject ID`.
   Read the `PASS` and `FAIL` lines. Fix and repeat until `RESULT: PASS`.
   The no-new-entries check compares only names directly under the input root and the study file's folder: it catches a new or removed entry there, not a changed file, a write deeper inside another subject's folder, or a write elsewhere on disk.
6. Choose it at submit time with `submit.sh --hook NAME|PATH`, adding `--hook-env KEY=VALUE` once per variable. `NAME` resolves to `cluster/hooks/NAME.sh`; `PATH` is your own file.

## Data protection

- Keep image contents and subject identifiers out of hook output and logs. Report file names as
  patterns, for example `<subject>/T1w/*.nii.gz`.
- Keep hooks for private data sets in your private repository, not in a public tree.
- Pass site paths through the study config, not hard-coded in the hook.
- Use neutral names in examples and docs: `sub-01`, `/data/study`.

## Reference hooks

- `template.sh`: copies `SRC/.` to `DST` and checks for `base/`.
- `hcp_raw.sh`: raw HCP runs, merged in the FSL container with `scripts/concat_hcp_dwi.py`.
- `hcp_preprocessed.sh`: curated `base/hcp_preprocessed` or the official HCP layout.
- `hcp_common.sh`: sourced helpers (`hook_config_get`, `hook_seed_outputs`).
