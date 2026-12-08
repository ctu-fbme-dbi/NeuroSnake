# Installation and containers

## Host requirements

- Linux or WSL2;
- git, unless you work from an unpacked source archive;
- conda or another compatible environment manager (a plain Python 3.11 or newer
  virtual environment also works, see [Without conda](#without-conda));
- Apptainer or SingularityCE;
- enough storage for the selected container images and study outputs (recorded
  sizes are in [Reproducibility](reproducibility.md#hardware-and-licences)).

NVIDIA hardware is optional. Use CPU BedpostX and CPU ProbtrackX when no GPU is
available.

## Python environment

NeuroSnake is installed from this repository. It is not distributed on PyPI, and a package named `neurosnake` there is not this project.

```bash
conda env create -f environment.yaml
conda activate neurosnake
python -m pip install -e .
```

### Without conda

The package metadata (`pyproject.toml`) declares everything that planning, the demo
plan, `neurosnake validate|plan|report` and the fault-injection demo import, so a
plain virtual environment is enough for those:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .          # add ".[docs]" for the documentation build
neurosnake --version
```

This route resolves the newest Snakemake allowed by the declared range
(`>=9.11.6,<10`), not the 9.11.6 of `environment.yaml`. With it the synthetic demo plan
(66 jobs fast, 256 jobs full) and the fault-injection run were checked; container
execution was not. Differences from the conda environment:

- `pandas`, `scikit-learn`, `seaborn`, `nilearn` and `streamlit` are not installed;
  only the analysis scripts under `workflow/analyzes/` import them, so
  `validate_neurosnake_environment.py --scope all` fails here. Use `--scope pipeline`.
- `pytest` and `ruff` are not installed, so `Test/validate_repository.sh` stops until
  you add them. It also needs Node.js, which neither route installs.
- `--require-conda` (used below) fails by design.

Neuroimaging command-line tools remain inside containers. Host-side Python
provides Snakemake, configuration validation, planning, provenance, QC, and
analysis utilities.

Validate the environment directly when diagnosing an installation:

```bash
python workflow/scripts/validate_neurosnake_environment.py \
  --scope all --require-conda --verbose
```

## Container images

Images are generated locally and are not committed to Git. Definitions live under
`profiles/definitions/`; completed images normally live under `profiles/containers/`.

!!! warning "Licences of the container contents"
    The MIT License does not cover the software inside the images. FSL is free for
    non-commercial use only. Building a FreeSurfer image also accepts the MathWorks
    licence of the MATLAB Runtime on your behalf (the recipes run its installer with
    `-agreeToLicense yes`). Do not redistribute built images. Read
    [`THIRD_PARTY_NOTICES.md`](https://github.com/ctu-fbme-dbi/NeuroSnake/blob/main/THIRD_PARTY_NOTICES.md)
    in the repository before you build. The recipes download upstream software
    without pinned checksums.

| Configuration key | Principal tools |
|---|---|
| `singularity.fsl` | FSL |
| `singularity.mrtrix` | MRtrix3 and FSL |
| `singularity.ants` | ANTs |
| `singularity.freesurfer` | FreeSurfer and SynthStrip |
| `singularity.freesurfer_fsl_ants` | FreeSurfer, FSL, and ANTs |
| `singularity.mrtrix_ants` | MRtrix3 and ANTs |
| `singularity.bash_python` | portable shell/Python utilities |

`singularity.synthmorph` points to `freesurfer_fsl_ants.sif`, which contains
`mri_synthmorph`; no separate SynthMorph definition exists. Running SynthMorph needs
no licence key, but FreeSurfer stages need a user-supplied `FS_LICENSE` file.

Build a selected profile:

```bash
bash workflow/scripts/build_containers.sh --profile demo
```

Or build an individual definition:

```bash
apptainer build profiles/containers/ants.sif profiles/definitions/ants.def
```

`build_containers.sh` runs `apptainer build --fakeroot` by default, which needs
fakeroot support on the host (unprivileged user namespaces or a `subuid` mapping,
depending on the installation). Set
`CONTAINER_FAKEROOT=0` to let SingularityCE select its proot path instead, and
`APPTAINER_TMPDIR` to a directory with enough space for the build. The recipes
download FSL, MRtrix3, ANTs and FreeSurfer from their upstream sites, so a build needs
network access; a failed build leaves no usable `.sif`. Set `REPLACE=1` to rebuild an
existing image.

Definitions accept version build arguments. Resolve and validate candidate
images before a cohort starts, then keep their bytes unchanged and record their
SHA-256 digests. Do not use a moving image tag midway through a study.

Container resources are scheduler requests. On a smaller machine, reduce
concurrency or select the CPU route; see [scheduling on a smaller
computer](running.md#scheduling-on-a-smaller-computer).

## Install from a release tag

The MRtrix traversal route (`WTA_tractography.mrtrix_traversal`) refuses a detached
HEAD, and so does the demo that uses it. `git checkout v1.0.0` and
`git clone -b v1.0.0` both leave HEAD detached. Create a branch at the tag:

```bash
git switch -c my-release v1.0.0
```

An unpacked source archive has no git state and works unchanged; it records the
release version instead of a commit. A modified tracked file is also refused.
