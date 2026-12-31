# Reproducibility and citation

## Freeze the complete run identity

For every study retain:

- NeuroSnake release version;
- effective configuration and input manifest;
- container file digests and resolved tool versions;
- seed, target, and exclusion-mask identities;
- input-provider and preprocessing route;
- registration and tractography backends;
- random-seed records and thread policy;
- attempt record, subject QC, semantic receipts, and output checksums.

A Git branch name by itself is not a scientific identity, and a clean process
exit is not proof that expected artifacts are valid.

## Pinned tool versions vs. container build digests

The container definitions in `profiles/definitions/` build the tested versions by
default. No definition defaults to `latest`.

| Definition | Defaults |
| --- | --- |
| `neurosnake-core.def` | FSL 6.0.7.22, MRtrix3 3.0.8, ANTs 2.6.5 |
| `ants.def` | ANTs 2.6.5 |
| `fsl.def` | FSL 6.0.7.22 |
| `mrtrix_with_fsl.def` | MRtrix3 3.0.8, FSL 6.0.7.22 |
| `mrtrix_with_ants.def` | MRtrix3 3.0.8, ANTs 2.6.5 |
| `freesurfer.def` | FreeSurfer 8.1.0, FSL 6.0.7.22 |
| `freesurfer_fsl_ants.def` | FreeSurfer 8.1.0, FSL 6.0.7.22, ANTs 2.6.5 |
| `synthstrip.def` | no default; `SYNTHSTRIP_VERSION` must be given |

`neurosnake-core.def` installs FSL, MRtrix3 and ANTs with the same commands as
`fsl.def`, `mrtrix_with_fsl.def` and `ants.def`, so the core image and the per-tool
images hold the same tool versions. The default configuration uses the core image;
the per-tool images remain an alternative for each configuration key. The FSL-bearing
definitions copy FSL from the NeuroDesk image `vnmd/fsl_6.0.7.22`, pinned by digest,
instead of running the FSL installer; see
[Container images](installation.md#container-images).

The tested runs used `mri_synthstrip` of FreeSurfer 8.1.0 from `freesurfer.sif`,
not the SynthStrip image; the default configuration now takes it from
`freesurfer_fsl_ants.sif`, which installs the same FreeSurfer package. Earlier,
`freesurfer_fsl_ants.def` defaulted to ANTs 2.6.2 when built directly; every
definition and `workflow/scripts/build_containers.sh` now default to ANTs 2.6.5.

Definition pinning and runtime image identity play complementary roles:

- **Definition pinning (`.def`):** fixes upstream software versions and package
  channels when building Apptainer/Singularity images. Because SquashFS/SIF
  archives embed build-time timestamps, filesystem metadata, and conda/apt
  solver state, two independent builds from the same `.def` file share tool
  versions rather than identical image bytes.
- **Runtime digest recording (`run-identity.json` and `containers.json`):**
  hashes the exact `.sif` files (SHA-256 and byte size) executed by the run, so
  reruns on the same image binary are cryptographically linked while cross-site
  rebuilds compare explicit tool versions and behavioural outputs.

The host environment file `environment.yaml` pins every package it lists to the
version of the reference environment, including the host-side packages that
`script:` rules import. Packages that conda installs as dependencies of these
are not listed, so a fresh solve can pick other versions of them. The optional
pybids entry was not installed in the reference environment; it is pinned to
0.22.0.

The brain-extraction stage pulls `docker://freesurfer/synthstrip:latest` when the
configuration selects SynthStrip without a local image. This runtime default is
not pinned; set `singularity.synthstrip` to a built image to fix the version.

To build another version, pass the build argument explicitly. `latest` remains
accepted as an explicit value for FSL, FreeSurfer, ANTs and MRtrix:

```bash
apptainer build --fakeroot --build-arg ANTS_VERSION=2.6.2 ants.sif profiles/definitions/ants.def
```

The wrappers take the same values from the environment, for example
`FSL_VERSION=6.0.7.21 bash workflow/scripts/build_fsl_containers.sh`. Record the
versions you use in the methods section.

## Single-thread determinism vs. multithreaded repeatability

Probabilistic tractography combines explicit pseudo-random number generation with
parallel worker execution. Three settings control the seeds:

- `random_seed` sets FSL `--rseed`.
- `stochastic_control.master_seed` sets the derived `MRTRIX_RNG_SEED` of the MRtrix
  composite-target routes (P3 and legacy).
- The MRtrix traversal route does not read `stochastic_control`. It derives each
  cell's `MRTRIX_RNG_SEED` from a fixed master seed (20260807, in
  `workflow/lib/neurosnake/p3_maps.py`) and from the subject, hemisphere and
  registration backend. Only the repeatability harness passes other seeds to it.

eddy (topup and eddy correction) runs with `--initrand` by default
(`dwi_preprocessing.eddy_initrand`), which seeds its random voxel selection. On a
synthetic test input, three eddy runs with `--initrand` on one machine were
bit-identical, while two unseeded runs differed in most voxels. Different CPU models
can still give small floating-point differences.

Thread count then decides how repeatable a run is:

- **Single-thread replay (`threads=1`, fixed seed):** eliminates worker-thread
  work-queue races on a given host and container binary, allowing bitwise
  SHA-256 identity checks of `.tck` tractograms, raw hit maps, and winner-takes-all
  (WTA) label maps.
- **Multithreaded execution (`threads > 1`, fixed seed):** MRtrix `tckgen` and
  parallel reductions schedule streamline draws dynamically across worker
  threads, so fixed seeds provide controlled stochastic provenance and high
  distributional/parcellation repeatability rather than cross-thread bitwise
  identity.
- **Empirical repeatability harness (`demo/run_repeatability.py`):** measures
  single-thread bitwise identity, fixed-seed multithreaded scheduling variance,
  varied-seed Monte Carlo sampling variance, and workstation-vs-cluster
  cross-platform agreement (exact WTA match, macro Dice, Adjusted Rand Index,
  and continuous Pearson/Spearman correlations) on the synthetic phantom.

## Reproducing the synthetic-phantom results

The synthetic phantom contains no participant data. All commands run from the root of
a branch checkout or an unpacked source archive (a detached tag checkout is refused;
see [Installation](installation.md#install-from-a-release-tag)) with the `neurosnake`
conda environment active and `python -m pip install -e .` done.

**Fast demo** (ANTs registration, FSL and MRtrix traversal routes; 4 cores, 16 GB
suggested, no GPU, no FreeSurfer):

```bash
bash workflow/scripts/build_containers.sh --profile demo
bash demo/run_demo.sh                 # plan only: prints the job table
bash demo/run_demo.sh --execute       # run, verify, audit, agreement
```

**Full demo** (ANTs, FSL and FreeSurfer SynthMorph registration, plus the MRtrix P3
engine; at least 18 cores, 24 GB suggested; 20 cores on a cluster). It needs a
FreeSurfer licence file supplied by you:

```bash
bash workflow/scripts/build_containers.sh --profile demo-full
DEMO_PROFILE=full CORES=18 FS_LICENSE=/path/to/license.txt \
    bash demo/run_demo.sh --execute
```

`--execute` writes everything into `RUN_DIR` (default `demo/runs/<UTC time>`) and runs,
in order, the FSL first-entry companion, the `find_the_biggest` parity check,
`demo/verify_demo.py` (exit status non-zero if a check fails), `demo/audit_summary.py`
and `demo/compute_demo_agreement.py`. The last two can be rerun on a finished run:

```bash
python demo/audit_summary.py --run-dir RUN_DIR --profile fast
python demo/compute_demo_agreement.py --run-dir RUN_DIR --profile fast
```

Use `--profile full` for a full run. The dry-run job tables are 66 jobs (fast) and 256
jobs (full).

**Fault injection** (needs no container image and no GPU: it builds a phantom and
stand-in bundles on the host and calls the production checks; its evidence grade is
recorded as a host fake):

```bash
python demo/run_fault_injection.py --output-dir fault_injection
```

It writes `qc_checks_and_faults.{json,md}` and exits 0 only when the positive control
passes and each of the five injected faults is caught.

**Repeatability** (needs the demo images; reuses a finished fast run for the shared
preprocessing and reruns tractography in replicate workspaces; defaults are 5
single-thread, 10 multithreaded and 10 varied-seed replicates):

```bash
python demo/run_repeatability.py --execute --workspace-dir repeatability \
    --baseline-run-dir RUN_DIR --profile fast
python demo/run_repeatability.py --analyze-only --workspace-dir repeatability
```

Without `--baseline-run-dir` the script first runs a baseline with
`demo/run_demo.sh --execute`. The cross-platform comparison (`--platform-a-run-dir`,
`--platform-b-run-dir`) is recorded as `NOT_PROVIDED` unless both are given.
`--include-p3` adds the MRtrix P3 composite engine (full profile).

**Figure export** (needs a verified run; the HTML crops need a headless Chromium or
Chrome, found on `PATH` or given with `--chrome-bin`; `--skip-html-crops` exports only
the NIfTI slice panels):

```bash
python demo/export_paper_figures.py --run-dir RUN_DIR --output-dir figures
```

An unverified or synthetic fixture is exported only with `--allow-synthetic-fixture`,
and the outputs are then stamped as non-evidence.

### What is deterministic

- The phantom: `demo/make_phantom.py` uses a fixed seed (20260804) and the manifest
  records the digest of the generator, so a changed generator is detected and the
  phantom regenerated.
- The plan: the dry-run job table and the rendered commands.
- The verdict rules: `verify_demo.py` takes the wiring expectations from the phantom
  manifest and the numeric floors from constants in the script, and exports them to
  `verifier_thresholds.{json,md}`.
- Seeds are fixed and recorded: `random_seed` (FSL `--rseed`) and the derived
  `MRTRIX_RNG_SEED` of each MRtrix cell (see
  [the seed settings](#single-thread-determinism-vs-multithreaded-repeatability)).

### What is not guaranteed

- Bitwise identity of tractograms. The demo configuration states that MRtrix may
  reorder draws across threads, so replay is semantic, not bitwise. The repeatability
  harness measures identity (whole-file SHA-256, `.tck` payload SHA-256 without the
  timestamp header, vertex equality, voxel equality) for single-thread, multithreaded
  and varied-seed conditions and reports each as measured; it does not assume it.
- Exact streamline counts and hit counts across hosts, thread counts and container
  builds. Expect values close to, not equal to, those of another run.
- Identical image bytes from two builds of the same definition (see above); compare
  the recorded tool versions and the digests in `containers.json`.

### Hardware and licences

Fast demo: 4 CPU cores, no GPU. Full demo: at least 18 cores and a user-supplied
FreeSurfer licence. FSL is licensed for non-commercial use only; see
[`THIRD_PARTY_NOTICES.md`](https://github.com/ctu-fbme-dbi/NeuroSnake/blob/main/THIRD_PARTY_NOTICES.md).

What the code enforces, and what is only a size estimate:

| Requirement | Enforced by the code | Measured or estimated |
|---|---|---|
| Cores | `demo/run_demo.sh` refuses `DEMO_PROFILE=full` below 18 cores; `neurosnake run` refuses the frozen MRtrix P3 profile when `--cores` is below its 18 `tckgen` threads; `run_demo_pbs.sh` refuses fewer than 20 CPUs for the full profile. The fast demo has no minimum (`CORES` defaults to 4). | The 4-core figure is the default the recorded fast runs used. |
| Memory | None for the demo. `--memory-mb` is a Snakemake scheduling budget, and in a cluster job it is derived from the job's memory limit. | 16 GB (fast) and 24 GB (full) are estimates; memory use was not recorded in any run. |
| Disk | None. | Recorded in demo runs with the per-tool images: the five fast images are about 12.7 GB, `freesurfer_fsl_ants.sif` adds about 19.8 GB; the output tree is about 0.6 GB (fast, 594 files) and about 2.7 GB (full, 1879 files). Intermediate and image-build space is not recorded. |
| Wall time | None. | Recorded Snakemake wall time: fast 2520 s and 4415 s on two different hosts (the timing records do not state core count or CPU), full 8449 s. Fast demo wall times on your machine may differ by a factor of two. |
| FreeSurfer licence | Only for the `fs` registration route: preflight needs the `singularity.fs_license` path to exist, and `run_demo.sh` needs `FS_LICENSE` to be a readable file for `DEMO_PROFILE=full --execute`. Neither checks the file's content. | |
| Container runtime | `apptainer` or `singularity` must be on `PATH` for `--execute` and for a full preflight; planning with `--static-validation` (the dry-run default of the demo) needs none. | |
| OS | No check. The shell tooling uses GNU utilities (for example `realpath -m`). | Linux and WSL2 only were exercised. |
| GPU | None; the demo uses CPU BedpostX and CPU ProbtrackX. | |

### What this repository cannot reproduce

- Results on human data: no participant data are distributed, and the HCP and any
  clinical data must be obtained under their own terms.
- Cluster timings and cross-platform comparisons: they depend on the site, and the
  runs of another platform are not included.
- Numbers or figures taken from a recorded demo run elsewhere: the repository holds the
  scripts that compute them from a run you make (`audit_summary.py`,
  `compute_demo_agreement.py`, `run_repeatability.py`, `export_paper_figures.py`), not
  the recorded runs. Expect values near, not equal (see above). The repeatability
  replicates reuse the preprocessing of the baseline run you pass, and the
  cross-platform comparison needs a second run from another platform.
- The full demo without a FreeSurfer licence file or with fewer than 18 cores, and the
  HTML figure crops without a Chromium or Chrome binary.
- Runs that need masks the repository does not ship: the striosome/matrix presets name
  mask files that are not included, and the thalamus masks must be built from your own
  FSL installation with the shipped recipe (see [Masks](masks.md#building-the-masks)).

### Data availability

The only data in this repository are synthetic: `demo/make_phantom.py` generates the
phantom on demand. No participant data, atlas data or container images are included.

## External tool licensing boundaries

NeuroSnake itself is open-source, while containerized neuroimaging suites carry
their own upstream terms:

- **FSL:** distributed under the Oxford University Innovation non-commercial
  academic licence; commercial users must arrange licensing separately with OUI.
- **FreeSurfer & SynthMorph:** FreeSurfer tools require a personal, user-supplied
  FreeSurfer licence file (`FS_LICENSE` / `singularity.fs_license`) whenever
  FreeSurfer stages run. NeuroSnake never bundles, generates, or fabricates a
  FreeSurfer licence file. Deep-learning `mri_synthmorph` registration in
  FreeSurfer 8.1.0 executes without consuming a proprietary feature key, while
  production preflight still verifies a readable `FS_LICENSE` file whenever the
  `fs` registration route is enabled.

## Interpret comparisons conservatively

Diffusion tractography has known anatomical and quantitative limitations.
Pipeline agreement therefore measures reproducibility, not truth. NeuroSnake
keeps FSL and MRtrix raw units and attribution policies explicit and does not
silently pool them.

Relevant methodological context includes:

- Behrens et al., thalamocortical connectivity mapping,
  [doi:10.1038/nn1075](https://doi.org/10.1038/nn1075);
- Maier-Hein et al., tractography challenge,
  [doi:10.1038/s41467-017-01285-x](https://doi.org/10.1038/s41467-017-01285-x);
- Thomas et al., anatomical limits,
  [doi:10.1073/pnas.1405672111](https://doi.org/10.1073/pnas.1405672111);
- Schilling et al., workflow variability,
  [doi:10.1016/j.neuroimage.2021.118502](https://doi.org/10.1016/j.neuroimage.2021.118502).

These sources support cautious interpretation; they do not validate a
particular NeuroSnake output.

## Cite the software and selected tools

Use `CITATION.cff` for the current software citation. In a methods section,
report the version and route details above, then cite FSL, MRtrix3, ANTs,
FreeSurfer, or other tools that materially contributed to the selected run.

Version 1.0.0 is archived on Zenodo as
[10.5281/zenodo.25841782](https://doi.org/10.5281/zenodo.25841782). The concept DOI
[10.5281/zenodo.25841781](https://doi.org/10.5281/zenodo.25841781) always resolves to the
latest version. The article DOI will be added on publication.
