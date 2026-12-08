# Selective result transfer

NeuroSnake result trees can be much larger than the aggregate maps needed for
inspection or review. The selection tool copies an allowlisted subset while
retaining provenance and writing a checksum inventory.

`workflow/data_transfer/pull_selected_outputs.sh` supports
`rsync` and `scp`. It inventories the remote run first,
matches paths against a manifest, and writes into a new local directory named
after the remote run.

## Inspect before copying

```bash
bash workflow/data_transfer/pull_selected_outputs.sh \
  --remote user@cluster.example \
  --remote-run /project/results/run-01 \
  --local-root /data/neurosnake-downloads \
  --manifest workflow/data_transfer/manifests/scientific_core.patterns \
  --list-only
```

Then preview the transfer command:

```bash
bash workflow/data_transfer/pull_selected_outputs.sh \
  --remote user@cluster.example \
  --remote-run /project/results/run-01 \
  --local-root /data/neurosnake-downloads \
  --manifest workflow/data_transfer/manifests/scientific_core.patterns \
  --dry-run
```

Remove `--dry-run` only after checking the resolved source,
destination, subject set, and selected paths.

## Configuration file

For repeatable transfers, create a private file such as `transfer.conf` with these
fields (keys that the script does not accept are rejected):

```text
REMOTE=user@cluster.example
REMOTE_RUN=/project/results/run-01
LOCAL_ROOT=/data/neurosnake-downloads
MANIFEST=/path/to/scientific_core.patterns
BACKEND=auto
SUBJECTS=all
WRITE_INVENTORY=1
```

The parser accepts literal `KEY=VALUE` lines only. It does not execute
the file as shell code. Command-line values override the file.

```bash
bash workflow/data_transfer/pull_selected_outputs.sh \
  --config /data/study/transfer.conf \
  --subjects sub-001,sub-004 \
  --dry-run
```

## Selection manifests

Each non-empty line is a path pattern relative to the remote run root.
Lines beginning with `!` exclude matches. Blank lines and
`#` comments are ignored.

```text
# Run-level provenance
output/.neurosnake/attempts/**
logs/**

# Selected subject products
output/*/qc/subject-report/**
output/*/target_parcellation/**

# Exclude optional images from this reduced copy
!output/*/target_parcellation/**/figures/**
```

Use a study-owned manifest for a shared package. The bundled
manifests are examples and may include more artifacts than a specific sharing
agreement permits.

## What should always accompany results

Retain:

- effective configuration and resolved RunSpec;
- input-cohort manifest and import provenance;
- attempt metadata and Snakemake log;
- semantic artifact-validation receipts;
- subject JSON and HTML QC reports;
- target/channel manifests;
- a checksum inventory of transferred files.

An aggregate map without its engine, registration backend, target inventory,
weighting, input route, and QC record is not a reproducible NeuroSnake result.

## Verification and reruns

The default transfer writes `selected_files.sha256.tsv` under the
local run directory. Preserve an existing inventory and compare it after a
repeated transfer. `rsync` is preferred when available because it can
resume file-level copies; `scp` is a compatibility fallback.

The tool refuses a remote root of `/`, requires an absolute remote
run path, validates subject identifiers, and prevents multiple remote files
from mapping to the same local path.

## Privacy

!!! warning "Logs, configurations and the inventory identify people and sites"
    The bundled manifests select `logs/**` and effective configurations, and some
    also select image files such as the mean b0 image. Logs, configurations and the
    inventory written by `WRITE_INVENTORY=1` contain subject identifiers, filesystem paths and
    the remote account (`user@host:path` for every file). Review them, and remove
    what a sharing agreement does not permit, before you share a transferred
    package. Do not copy identifying logs off a cluster for clinical data.

Selection is not de-identification. Inspect every matched path before transfer.
Do not include raw or subject-level neuroimaging data in a shared package
unless the data licence, consent, and sharing plan explicitly permit it.

For a public repository, use aggregate tables, checksums, synthetic examples,
and documented validation summaries rather than participant images or
subject-level rows.
