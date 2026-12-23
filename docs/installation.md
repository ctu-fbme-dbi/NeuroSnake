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

This route installs the same Snakemake as `environment.yaml` (9.11.6). The synthetic
demo plan (66 jobs fast, 256 jobs full) and the fault-injection run were checked on it;
container execution was not. Differences from the conda environment:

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
    in the repository before you build. Apart from the FSL image, which is pinned
    by digest, the recipes download upstream software without pinned checksums.

The default configuration uses two images: `neurosnake-core.sif` (FSL, MRtrix3
and ANTs) for the FSL, MRtrix, ANTs and shell rules, and `freesurfer_fsl_ants.sif`
(FreeSurfer, FSL and ANTs) for the FreeSurfer rules. Each configuration key can
point at another image instead, for example a per-tool image from the right-hand
column. Images that are mixed must hold the same tool versions.

| Configuration key | Default image | Per-tool alternative |
|---|---|---|
| `singularity.fsl` | `neurosnake-core.sif` | `fsl.sif` (FSL) |
| `singularity.mrtrix` | `neurosnake-core.sif` | `mrtrix_with_fsl.sif` (MRtrix3 and FSL) |
| `singularity.ants` | `neurosnake-core.sif` | `ants.sif` (ANTs) |
| `singularity.mrtrix_ants` | `neurosnake-core.sif` | `mrtrix_with_ants.sif` (MRtrix3 and ANTs) |
| `singularity.bash_python` | `neurosnake-core.sif` | `bash_python.sif` (shell utilities) |
| `singularity.freesurfer`, `singularity.synthstrip` | `freesurfer_fsl_ants.sif` | `freesurfer.sif` (FreeSurfer and FSL) |
| `singularity.synthmorph`, `singularity.freesurfer_fsl_ants` | `freesurfer_fsl_ants.sif` | none |

`freesurfer_fsl_ants.sif` contains `mri_synthmorph`; no separate SynthMorph
definition exists. Running SynthMorph needs no licence key, but FreeSurfer stages
need a user-supplied `FS_LICENSE` file.

Build a profile:

```bash
bash workflow/scripts/build_containers.sh --profile demo        # neurosnake-core
bash workflow/scripts/build_containers.sh --profile demo-full   # + freesurfer_fsl_ants
bash workflow/scripts/build_containers.sh --profile split       # the five per-tool images
bash workflow/scripts/build_containers.sh --profile split-full  # per-tool images + freesurfer_fsl_ants
bash workflow/scripts/build_containers.sh --profile all         # every definition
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
download MRtrix3, ANTs and FreeSurfer from their upstream sites and pull the FSL image
from Docker Hub, so a build needs network access; a failed build leaves no usable
`.sif`. Set `REPLACE=1` to rebuild an existing image.

FSL is not installed during the build. The FSL-bearing definitions (`neurosnake-core`,
`fsl`, `mrtrix_with_fsl`, `freesurfer`, `freesurfer_fsl_ants`) copy `/opt/fsl-6.0.7.22`
from the NeuroDesk image `vnmd/fsl_6.0.7.22`, pinned by digest (build argument and
environment variable `FSL_IMAGE`). NeuroDesk made that folder with FSL's own installer.
The definitions undo NeuroDesk's two changes to it: they restore FSL's `eddy` launcher
and remove the eight Python packages that NeuroDesk adds to FSL's Python. The FSL
download server is often slow, and its installer does not retry, so builds that ran
the installer often failed. Another FSL release needs `FSL_VERSION` together with an
`FSL_IMAGE` that holds `/opt/fsl-<version>`:

```bash
FSL_VERSION=6.0.7.24 FSL_IMAGE=docker.io/vnmd/fsl_6.0.7.24@sha256:<digest> \
    bash workflow/scripts/build_containers.sh --profile demo
```

The FSL-bearing builds need a lot of disk space. The FSL image is an 8.3 GB
download that stays in the Apptainer cache, the build unpacks it and assembles
the new image in `APPTAINER_TMPDIR`, and `neurosnake-core.sif` is about 6.3 GB.
Plan for about 40 GB free where `APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR`
point, for example:

```bash
export APPTAINER_CACHEDIR=/path/with/space/apptainer-cache
export APPTAINER_TMPDIR=/path/with/space/apptainer-tmp
bash workflow/scripts/build_containers.sh --profile demo
```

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
