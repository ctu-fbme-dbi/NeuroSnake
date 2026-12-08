# Selective output transfer

`pull_selected_outputs.sh` inventories a remote NeuroSnake run and
copies only paths matched by an allowlist manifest. It preserves the run
directory name and hierarchy and writes a checksum inventory.

## Preview

```bash
bash workflow/data_transfer/pull_selected_outputs.sh \
  --remote user@cluster.example \
  --remote-run /project/results/run-01 \
  --local-root /data/neurosnake-downloads \
  --manifest workflow/data_transfer/manifests/scientific_core.patterns \
  --subjects sub-001,sub-004 \
  --list-only
```

Use `--dry-run` to print the transfer operation. Remove preview flags
only after reviewing every selected path.

The automatic backend prefers `rsync` when it is available on both
hosts and otherwise uses `scp`. Force one with
`--backend rsync|scp`.

## Repeatable configuration

Create a private configuration file with literal `KEY=VALUE` fields (see
`pull_selected_outputs.sh --help` for the keys). It is not evaluated as shell code.

```bash
bash workflow/data_transfer/pull_selected_outputs.sh \
  --config /data/study/transfer.conf \
  --dry-run
```

Command-line values override the file.

## Manifests

Patterns are relative to the remote run root. A leading `!` excludes
a match; `#` begins a comment. Create a study-owned manifest rather
than broadening the script.

The bundled general manifests demonstrate selections for core scientific
outputs, reduced thalamic products, and striosome/matrix products. Frozen
study-specific manifests and wrappers are reproducibility assets and should be
used only with their matching run contract.

## Verification

After transfer, `selected_files.sha256.tsv` records local relative
path, size, digest, and remote origin. Repeating an rsync transfer resumes
partial files. Neither backend deletes unrelated local files, so a narrower
later manifest does not prune an earlier download.

Always include attempt metadata, effective configurations, input manifests,
logs, QC reports, semantic receipts, and checksums with analysis products.
Selection is not de-identification; inspect sharing permissions and every
matched path.

The full public guide is `docs/data-transfer.md`.
