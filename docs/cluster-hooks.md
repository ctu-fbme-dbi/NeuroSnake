# Cluster data hooks

A hook prepares one subject for a cluster job. It runs inside the job. When a hook is
selected, the job does not copy subject folders itself: the hook reads the persistent
subject folder and copies or converts it into the layout the study's input provider
expects, inside scratch.

Use a hook when a data set needs more than a plain copy. Examples are split DWI runs
that must be merged, a T1 that has to be taken from another file, or a curated HCP
folder. If the subject already has `base/` with the provider's files, no hook is needed.

## Contract

The job runs one hook per subject with these variables set.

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

Rules:

- Leave `DST` in the layout the config's input provider expects.
- Write only inside `NEUROSNAKE_SCRATCH`.
- Never modify `SRC`.
- Exit non-zero with one line on stderr when the subject cannot be staged.

A hook can also run in readiness mode: `HOOK --ready SRC_DIR` exits 0 when the raw
subject has what the hook needs, exits 1 otherwise, and writes nothing. `submit.sh
--random-sample` uses this mode to pick complete subjects.

## Shipped hooks

| Hook | Use for | Knobs |
|---|---|---|
| `cluster/hooks/template.sh` | subjects already laid out as `base/` | none |
| `cluster/hooks/hcp_raw.sh` | raw HCP diffusion runs in `base/` | `HCP_MERGE_DWI=1`, `HCP_PREPARE_T1=1`, `HCP_DEREF_SYMLINKS=0` |
| `cluster/hooks/hcp_preprocessed.sh` | curated `base/hcp_preprocessed` or the official HCP folder | `HCP_SOURCE_LAYOUT=auto`, `HCP_STAGE_DIRS`, `HCP_REUSE_BEDPOSTX`, `HCP_PREPROCESSED_DWI_RELPATH`, `HCP_PREPROCESSED_T1_RELPATH`, `HCP_BEDPOSTX_RELPATH` |

Both HCP hooks accept `HCP_SEED_OUTPUT_DIRS`, a list of prior output folders of the
subject. Those folders are copied into the scratch output, never into `SRC`.

`hcp_raw.sh` merges split runs such as `LR_1.nii.gz` and `LR_2.nii.gz` into `LR.nii.gz`
inside the FSL container, using `scripts/concat_hcp_dwi.py`. When `base/` has no
`T1.nii.gz`, it links the first `T1w_MPR1.nii.gz` or `T1w_MPR2.nii.gz` and writes a
placeholder `T1.json`.

`hcp_preprocessed.sh` detects the layout from the subject folder. With
`HCP_REUSE_BEDPOSTX=1` it links an existing BedpostX directory instead of recomputing it.
The job fails when that directory is missing.

Shared helpers are in `cluster/hooks/hcp_common.sh`. Source it from a hook in the same
folder.

## Write a hook

Start from the template:

```bash
cp cluster/hooks/template.sh ~/hooks/mystudy.sh
chmod 755 ~/hooks/mystudy.sh
```

Then replace the copy line with the staging your data needs. Keep `--ready` consistent
with the files the staging reads. A short step-by-step guide is in
`cluster/hooks/README.md`.

Keep hooks for private data sets in your private repository. Pass site paths through the
study YAML, not through the hook.

## Check a hook

`check_hook.py` runs the hook on one subject in a temporary scratch. It then checks:

- the hook exits 0;
- `SRC` is unchanged, including every file and folder under it;
- no new entries beside the subject or the study file;
- the input provider accepts the staged subject with content validation;
- `--ready` exits 0 or 1 only, changes nothing in `SRC`, `DST` or the scratch, and does not exit 1 after a successful staging.

The no-new-entries check compares only the names directly under the input root and under the study file's folder. It catches a new or removed entry there, but not a changed file, a write deeper inside another subject's folder, or a write anywhere else on disk.

`check_hook.py` runs `HOOK --ready SRC` on every hook, so a hook must implement `--ready` as the contract describes.

```bash
python cluster/hooks/check_hook.py \
    --hook ~/hooks/mystudy.sh \
    --config /data/study/study.yaml \
    --subject sub-01
```

Output lines start with `PASS:` or `FAIL:`. The last line is `RESULT: PASS` or
`RESULT: FAIL`. The exit status is 0 or 1. Add `--keep` to keep the temporary scratch and
print its path as `KEPT:`. Pass extra variables with `--hook-env KEY=VALUE`, repeated
as needed.

`check_hook.py` does not copy masks, templates, containers, or the repository, so it is quicker than a full staging run. It passes the real
checkout as `NEUROSNAKE_CHECKOUT`, so it does not catch a hook that writes into the checkout.

## Choose a hook at submit time

```bash
bash cluster/submit.sh --config /data/study/study.yaml --subjects sub-01,sub-02 \
    --hook hcp_raw --hook-env HCP_MERGE_DWI=1
```

`--hook NAME|PATH` chooses the hook. `NAME` resolves to `cluster/hooks/NAME.sh`, a shipped
hook; `PATH` is your own file. Give `--hook-env KEY=VALUE` once per variable; the flag
repeats. The choice is recorded in the batch job file.
