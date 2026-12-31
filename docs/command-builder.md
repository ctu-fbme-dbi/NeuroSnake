---
hide:
  - toc
---

# Browser generators

This page provides two client-side helpers:

- a launch-command builder for the portable local CPU wrapper and for
  `cluster/submit.sh`;
- a YAML builder based on the current configuration templates.

Values stay in the browser. The page does not execute commands, read local
files, or upload configurations. Generated text is a starting point: validate
it with the installed NeuroSnake version before use.

<nav class="neurosnake-builder-links" aria-label="Generator sections">
  <a href="#launch-command">Launch command</a>
  <a href="#configuration-yaml">Configuration YAML</a>
  <a href="#validation">Validation</a>
</nav>

## Launch command

The initial state is a local CPU preview. Review the configuration, output
directory, profile, and resource budget before execution.

<div id="neurosnake-command-builder" data-schema-url="../assets/command-builder-options.json">
  <noscript>This generator requires JavaScript. Use the examples in <a href="../running/">Local execution</a> instead.</noscript>
</div>

The local `--cores` field defaults to 18 and the cluster `--cpus` field asks for
20 CPUs. Both are minimums for the P3 profile; the core rule is in the
[Typed CLI](cli.md#plan). The builder cannot read a YAML file, so lower the
values only for configurations without that profile.

The **PBS cluster** target emits `bash cluster/submit.sh` with the flags you set.
It assumes the site file at `~/.config/neurosnake/site.sh` (or `$NEUROSNAKE_SITE`)
unless the site field is set. Subjects and the configuration YAML are required.
Plan, preview and resume fields map one-to-one to the submitter flags listed in
`cluster/submit.sh --help`; see [Cluster execution](hpc.md) for their meaning.
Queue, account, storage, and container settings belong to the site file. GPU use
is an explicit `--gpus` choice, not a browser default.

## Configuration YAML

The YAML helper can create:

- a complete standalone configuration;
- a dataset overlay;
- an analysis-combo overlay.

The complete template uses portable example paths and CPU FSL backends by
default. Selecting GPU stages is an explicit change. Resource values are
scheduling estimates.

For a complete configuration the page offers six numbered steps:

1. **Input provider**: custom, optional BIDS, or HCP official preprocessed DWI.
2. **Data-set overlay**: a file from `workflow/configs/datasets/`, or none.
3. **Analysis preset**: a public combo or default. Choosing one sets the
   engines and registration back ends in steps 4 and 5.
4. **Engines**: FSL, MRtrix, or both.
5. **Registration back end**: ANTs, FSL, FreeSurfer / SynthMorph.
6. **Download**: save the YAML shown below as a file. The file has the same
   text as the preview.

Other settings are under **Advanced**, between step 5 and step 6. The walkthrough for the human example is
in [examples/README.md](https://github.com/ctu-fbme-dbi/NeuroSnake/blob/main/examples/README.md).

<div id="neurosnake-config-builder" data-templates-url="../assets/config-builder-templates.json">
  <noscript>This generator requires JavaScript. See <a href="../configuration/">Configuration</a> for manual YAML examples.</noscript>
</div>

The anatomical presets demonstrate current thalamus and striosome/matrix
configuration shapes. They do not select scientifically appropriate masks,
thresholds, or estimands for a new cohort. Those choices remain the
investigator's responsibility.

## Validation

Save generated YAML outside the checkout, then run:

```bash
neurosnake validate --config /data/study/generated.yaml
neurosnake plan \
  --config /data/study/generated.yaml \
  --profile profiles/singularity/cpu \
  --cores 18 --gpu-count 0 --gpu-slots 0
```

Correct all validation errors and inspect the complete DAG before execution.
The generated file is not a frozen method until paths, inputs, masks, stage
choices, tool options, and provenance have been reviewed and archived.
