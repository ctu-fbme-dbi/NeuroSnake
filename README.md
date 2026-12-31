# NeuroSnake

NeuroSnake is a mask-driven, containerized Snakemake workflow for diffusion-MRI
tractography and connectivity-based parcellation. A run is defined by seed
masks, target masks, optional exclusion masks, an input provider, and explicit
registration and tractography backends.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25841781.svg)](https://doi.org/10.5281/zenodo.25841781)

Documentation: <https://ctu-fbme-dbi.github.io/NeuroSnake/>

## Purpose and main contribution

Connectivity-based parcellation is usually assembled from ad hoc scripts. NeuroSnake
provides one workflow in which the seed/target/exclusion contract, the registration
backend (ANTs, FSL, or FreeSurfer SynthMorph) and the tractography engine (FSL
ProbtrackX or MRtrix3) are explicit configuration. The engines stay distinct, with
typed outputs, winner-takes-all labels and ratios, a recorded run identity, and a
visual QC report per subject. Agreement between engines is reported, not treated as
anatomical ground truth. Thalamic parcellation and striosome/matrix analyses are
maintained examples of the same workflow; custom mask sets use the same route.

## Requirements

- Linux or WSL2 (the shell tooling uses GNU utilities).
- git, to clone the repository and to use the demo from a checkout. An unpacked
  source archive needs no git.
- conda (or mamba) for the host environment: Python and Snakemake 9.11.6. A plain
  Python 3.11 or newer virtual environment also works for planning and the fast demo
  plan (see [Installation](docs/installation.md#without-conda)); the reference
  environment is the conda one.
- Apptainer or SingularityCE; the neuroimaging tools run in containers built from
  `profiles/definitions/`.
- Storage for the container images and study outputs. A GPU is optional; CPU
  BedpostX and ProbtrackX are supported. The synthetic demo needs 4 cores.

The shipped definitions download MRtrix3, ANTs, FreeSurfer, and (for FreeSurfer
images) the MATLAB Runtime. They copy FSL from a NeuroDesk image on Docker Hub that is
pinned by digest, so a build never contacts the FSL download server. Their terms are
listed under [Third-party terms](#third-party-terms).

## Installation

NeuroSnake is installed from this repository; it is not distributed on PyPI.

```bash
git clone https://github.com/ctu-fbme-dbi/NeuroSnake.git
cd NeuroSnake
conda env create -f environment.yaml
conda activate neurosnake
python -m pip install -e .
neurosnake --version
```

To use a release tag, create a branch at it: `git switch -c my-release v1.0.0`. The
MRtrix traversal route and the demo refuse a detached HEAD. An unpacked source archive
needs no branch. See [Installation](docs/installation.md).

## Quick start on the synthetic phantom

The phantom has no participant data and needs no GPU. It tests the software wiring,
not anatomy.

```bash
bash demo/run_demo.sh                                   # plan only (job table)
bash workflow/scripts/build_containers.sh --profile demo
bash demo/run_demo.sh --execute                         # run, verify, audit
```

The fast profile is sized for 4 cores and about 16 GB of memory (the memory figure is
an estimate; it was not measured). Keep at least 40 GB of disk free for the image
build and the run. For the full profile, build the images with
`--profile demo-full` and run with `DEMO_PROFILE=full`, 18 cores and your own
`FS_LICENSE`; it adds FSL and FreeSurfer SynthMorph registration and the MRtrix3
composite engine. See [Synthetic demo](docs/demo.md) and the recorded disk and time
figures in [Reproducibility](docs/reproducibility.md#hardware-and-licences).

## Inputs and outputs

Inputs: per-subject DWI (two phase-encoding series, or HCP-preprocessed products),
b-values, b-vectors, a T1, and seed, target, and exclusion masks in MNI space. A
custom folder layout, an optional BIDS provider, and an HCP-preprocessed provider
resolve exact stems and seal a cohort manifest; nothing is picked by a broad match.
See [Inputs and providers](docs/inputs.md).

Outputs, per subject under `output_path`: preprocessed DWI, registered masks, BedpostX
and FOD products, engine-specific tractography maps with winner-takes-all labels,
`qc/subject-report/index.html`, and `.neurosnake/attempts/` records holding the
run identity and contract. See [Outputs, provenance, and QC](docs/provenance-qc.md).

## Basic usage

```bash
neurosnake validate --config /data/study/neurosnake.yaml
neurosnake plan     --config /data/study/neurosnake.yaml --profile profiles/singularity/cpu --cores 18
neurosnake run      --config /data/study/neurosnake.yaml --profile profiles/singularity/cpu --cores 18
neurosnake report   --help
```

First bind your directories into the containers and provide the reference images; see
[Local execution](docs/running.md#let-the-containers-see-your-directories).

Start from `workflow/configs/config.yaml` and replace the `/data/neurosnake/...`
placeholders. On a PBS or Slurm cluster, `cluster/submit.sh` submits one job per batch
of subjects (`--preview` first). See [Quick start](docs/getting-started.md),
[Typed CLI](docs/cli.md), and [Cluster execution](docs/hpc.md).

NeuroSnake has no hardware eligibility gate based on CPU count, RAM, GPU
availability, or cohort size. A 4-core, 16-GB CPU-only system is not refused:
Snakemake reduces threads and concurrent jobs to the resources supplied, and
smaller computers and larger cohorts take longer. Only the fast synthetic demo has
been run at the 4-core size, and memory use has not been measured on any route. The
one exception is the frozen MRtrix P3 profile, which fixes 18 `tckgen` threads and is
refused with fewer cores.

## Reproduction

[Reproducibility](docs/reproducibility.md) gives the commands for the fast and full
demo, fault injection, agreement, repeatability, and figure export, states what is
deterministic and what is not, and lists what the repository cannot reproduce.
The repository contains synthetic data only. Repository checks:

```bash
bash Test/validate_repository.sh --fast     # --ci and --full add more checks
```

The checks need `pytest`, `ruff` and Node.js on `PATH`. The conda environment provides
the first two; install Node.js yourself. `--ci` and `--full` also need `mkdocs` and a
branch checkout (`pip install -e ".[docs]"` gives `mkdocs`).

## Known limitations

- Container images are not distributed and must be built locally.
- Multishell and single-shell data cannot be mixed in one run.
- Multithreaded MRtrix tractography is not bitwise repeatable.
- Slurm support is experimental (tested only with a fake `sbatch`).
- Image-based input checks (topup consistency, gradient-table orientation, mask
  coverage) are not implemented; see [Clinical data risks](docs/clinical-data-risks.md).
- Masks for the striosome/matrix presets are not shipped, and the thalamus masks
  must be built from your own FSL installation.
- The subject QC report has no stage for the MRtrix traversal route; its records are in
  the route's own output folder (see [Outputs, provenance, and QC](docs/provenance-qc.md)).
- With ANTs, the optional `largest_component` ventricle mask (kept only to reproduce
  results made before 1.0.0) can trim the seed of one hemisphere only, without a
  warning. The default, `interior_csf`, uses all CSF inside the brain mask; see
  [Masks](docs/masks.md#ants-csf-selection).
- The synthetic demo checks software behaviour, not anatomy.

## Third-party terms

The MIT License covers the NeuroSnake code only. FSL is free for non-commercial use
only. Building a FreeSurfer image accepts the MathWorks licence of the MATLAB Runtime
on your behalf, and FreeSurfer stages need your own licence file. Do not redistribute
built images. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

GitHub's citation interface reads [`CITATION.cff`](CITATION.cff); machine-readable
metadata is in [`codemeta.json`](codemeta.json). Report the NeuroSnake version,
configuration, container digests, input route, tractography engine, and registration
backend, and cite the neuroimaging tools used by the selected route. Version 1.0.0
is archived on Zenodo as [10.5281/zenodo.25841782](https://doi.org/10.5281/zenodo.25841782); the concept DOI
[10.5281/zenodo.25841781](https://doi.org/10.5281/zenodo.25841781) always resolves to the latest version. A software
article describing NeuroSnake is in preparation; its reference will be added on
publication.

## License

NeuroSnake is released under the [MIT License](LICENSE).

## Repository layout

| Path | Content |
|---|---|
| `workflow/` | Snakemake workflow, rules, `lib/` Python packages, configs, analysis scripts |
| `cluster/` | PBS/Slurm launcher (`submit.sh`, `job.sh`), site example, data hooks |
| `profiles/` | Apptainer definitions and Snakemake profiles |
| `demo/` | synthetic phantom, runner, verifier, fault injection, repeatability |
| `examples/` | worked human-data study file |
| `docs/` | documentation site sources (`mkdocs.yml`) |
| `Test/` | repository-level tests and dry-run matrix |
