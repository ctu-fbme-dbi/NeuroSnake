# Synthetic diagnostic demo

The demo runs NeuroSnake on a fully synthetic phantom: diffusion, smooth
three-class T1, seeds, targets, exclusion masks, and synthetic registration
templates. It needs no participant data, cohort credentials, or GPU. The data
carry no anatomical meaning. It is a diagnostic benchmark: the phantom has
known wiring, so the verifier checks that every active registration backend and
tractography readout produces the designed behaviour, not just that the
workflow finishes.

```bash
conda activate neurosnake     # or the virtual environment of docs/installation.md#without-conda
bash demo/run_demo.sh                                   # fast dry run (4 cores)
bash demo/run_demo.sh --execute                         # fast execute, verify, audit, agreement
DEMO_PROFILE=full CORES=18 bash demo/run_demo.sh        # full 3-backend dry run
DEMO_PROFILE=full CORES=18 FS_LICENSE=/path/to/license.txt \
    bash demo/run_demo.sh --execute                     # full 3-backend execute
```

Keep at least 40 GB of free disk space before you build the demo image: the
Apptainer cache and build directory hold the 8.3 GB FSL source image while
`neurosnake-core.sif` (about 6.3 GB) is assembled. `full` mode needs more. See
[Synthetic demo](../docs/demo.md).

The demo uses the same CLI as a real study. Dry runs call
`neurosnake plan --static-validation`, so planning requires neither a container
runtime, `.sif` images, nor `FS_LICENSE`. `--execute` checks the container
runtime, required `.sif` images, and (for `DEMO_PROFILE=full`) `FS_LICENSE`
upfront, then runs `neurosnake plan` and `neurosnake run` with full preflight
validation (no `--static-validation`), writing an attempt record under
`output/.neurosnake/attempts/<id>/` (`attempt.txt` in `RUN_DIR` names it).

The demo runs from a git checkout or from an unpacked tree without `.git`. A
checkout must be on a branch with no uncommitted tracked changes, and the
traversal selector refuses any other checkout. An unpacked tree records its
release version instead of a commit. `run_demo_pbs.sh` checks a `.git` entry
and fails with a clear message when git cannot read it or the checkout does not
meet the rule.

## The phantom

The phantom is 40 × 32 × 24 voxels at 2 mm, mirror-symmetric about the midline,
with a 4-volume `b = 0` block and 60 directions at `b = 1500` (`single_shell`).

Each hemisphere has three seed zones and an enclosed pocket:

| Part | Design | What it tests |
|---|---|---|
| Zone 1 (S1) | An anterior-going (`+y`) tube passes through intermediate target A and continues to distal target B | Traversal readouts count both A and B (the verifier requires a `B / A` hit-sum ratio of at least 0.5 under MRtrix traversal); first-entry readouts (`mrtrix_first_entry`, `fsl_first_entry`, and `mrtrix_p3` in `full` mode) stop at A. |
| Zone 2 (S2) | Wide-angle (`64.8°`) crossing voxels: 75% signal along the main anterior (`+y`) bundle to B, 25% along the lateral-posterior branch to C | Sub-dominant crossing resolution across both CSD (`iFOD2`) and canonical `probtrackx2` (`--cthr=0.2`): B wins the WTA label while C retains positive sub-dominant connectivity. |
| Zone 3 (S3) | Single-fibre lateral bundle to C alone | C holds a clean, non-zero territory in both hemispheres. |
| Pocket | Isotropic signal enclosed by an avoidance shell connected to the midline exclusion mask | Seed voxels receive tracking attempts (`configured_starts > 0`) while retaining zero target hits and unassigned label `0` (`no_signal` / `no_hit`). |

Expected winners and numerical contrast bounds are declared in
`phantom_manifest.json` before any run; `verify_demo.py` reads them from the
manifest and exports the active threshold catalog alongside `verification.json`.

## Demo profiles (`DEMO_PROFILE=fast|full`)

### `fast` (default, 4 cores)

- **Registration backend:** `ants` (`MNI -> T1 -> DWI` with the phantom's crisp 3-class T1 and synthetic template).
- **Tractography & readouts (4 routes):**
  - **FSL visit-count (`fsl_visit_count`):** `bedpostx_cpu` + CPU `probtrackx2 --os2t` without `--stop`, followed by NeuroSnake target parcellation.
  - **FSL first-entry (`fsl_first_entry`):** companion `demo/run_fsl_first_entry.py` reuses the sealed `fsl_probtrackx_receipt.json` causal inputs and RNG seed while adding `--stop=<union_target_mask>` under `fsl_first_entry/`.
  - **MRtrix3 shared-tractogram pair (`mrtrix_traversal` & `mrtrix_first_entry`):** single-shell CSD (`dwinormalise` and `dwi2fod csd`) and one untruncated `tckgen` draw per hemisphere, scored for full-path `traversal` and bidirectional two-arm `first_entry`.
- **Parity & agreement companions:** `demo/check_find_the_biggest.py --require-measured-container` verifies 100% voxel-for-voxel parity against container `find_the_biggest` on all unique-maximum and zero-signal seed voxels; `demo/compute_demo_agreement.py` summarises within-backend route agreement.
- **Containers:** `neurosnake-core.sif` (FSL, MRtrix3 and ANTs), or with `CONTAINER_SET=split` the 5 per-tool images (`fsl`, `ants`, `bash_python`, `mrtrix_with_fsl`, `mrtrix_with_ants`). No FreeSurfer image or `FS_LICENSE` is required.

### `full` (`DEMO_PROFILE=full`, >= 18 local cores / >= 20 PBS CPUs)

- **Registration backends (all 3):** `ants`, `fsl` (`flirt`/`fnirt` with the phantom's synthetic templates), and `fs` (`mri_synthmorph` rigid MNI-to-T1 + `antsApplyTransforms` T1-to-DWI).
- **Tractography & readouts (5 routes across all 3 backends):** everything in `fast` across `ants`, `fsl`, and `fs`, plus the production MRtrix3 composite engine (`mrtrix_p3`, `p3_native_union_stop`, 5000 starts/voxel, `mrtrix_nifti_export: true`, and exact per-seed streamline ledger in `p3_postanalysis/seed_maps.npz`).
- **Agreement matrix:** `demo/compute_demo_agreement.py` emits both cross-backend registration dice/WTA agreement (`ants` vs `fsl`, `ants` vs `fs`, `fsl` vs `fs`) and within-backend 5-route agreement.
- **Containers & license:** requires the `fast` images plus `freesurfer_fsl_ants.sif` (and optional `SYNTHMORPH_SIF`; falls back to `CONTAINER_DIR/synthmorph_latest.sif` or `CONTAINER_DIR/synthmorph.sif` if present, else `CONTAINER_DIR/freesurfer_fsl_ants.sif`). `DEMO_PROFILE=full --execute` also requires `FS_LICENSE` pointing to a readable FreeSurfer license file that you supply (never fabricated by the runner) to satisfy production preflight; the runner and preflight check that the path exists and is readable, not the file's content.

## Building containers and running

Build the container set once:

```bash
bash workflow/scripts/build_containers.sh --profile demo        # fast profile (neurosnake-core)
bash workflow/scripts/build_containers.sh --profile demo-full   # full profile (+ freesurfer_fsl_ants)
bash workflow/scripts/build_containers.sh --profile split       # per-tool images, CONTAINER_SET=split
bash workflow/scripts/build_containers.sh --profile split-full  # per-tool images + freesurfer_fsl_ants
```

Dry run first, then execute:

```bash
bash demo/run_demo.sh
bash demo/run_demo.sh --execute
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DEMO_PROFILE` | `fast` | `fast` (1 backend, 4 routes, 4 cores) or `full` (3 backends, 5 routes, >= 18 local cores / >= 20 PBS CPUs) |
| `DEMO_DIR` | `demo/phantom` | phantom input directory |
| `CORES` | `4` (`fast`) / `18` (`full`) | CPU cores for planning and `--execute` |
| `CONTAINER_DIR` | `profiles/containers` | directory holding `.sif` container images |
| `CONTAINER_SET` | `core` | `core`: `neurosnake-core.sif` for FSL, MRtrix3 and ANTs; `split`: the 5 per-tool images. `containers.json` records the same role names for both |
| `SYNTHMORPH_SIF` | auto-resolved (`full`) | optional path to a standalone SynthMorph `.sif`; otherwise `CONTAINER_DIR/synthmorph_latest.sif` or `CONTAINER_DIR/synthmorph.sif` if present, else `CONTAINER_DIR/freesurfer_fsl_ants.sif` |
| `FS_LICENSE` | unset | path to a real FreeSurfer license file; required only for `DEMO_PROFILE=full` `--execute` (bound and exported into Apptainer/Singularity) |
| `RUN_DIR` | `demo/runs/<UTC time>` | directory for resolved configs, logs, reports, and `RUN_DIR/output` |
| `CONTAINER_RUNTIME` | first of `singularity`, `apptainer` on `PATH` | container runtime |
| `DEMO_RESUME` | `0` | `1` continues an existing `RUN_DIR` after a failure (**debugging only**; use a fresh `RUN_DIR` for clean timings) |

`--execute` refuses a `RUN_DIR` whose `output/` already holds files unless `DEMO_RESUME=1`.

## Verification

`verify_demo.py` checks integrity, bilateral territories, crossing sub-dominance,
shared-draw invariants, unassigned pocket states, expected zone winners,
`find_the_biggest` parity, and (in `full` mode) the MRtrix3 `mrtrix_p3` label
map across all three registration backends. Details are in
[Verification](../docs/demo.md#verification).

## Cluster (`PBS`)

`run_demo_pbs.sh` wraps `run_demo.sh` for PBS Pro. Set `NEUROSNAKE_CONDA_ENV`
and `CONTAINER_DIR` (plus `FS_LICENSE` when running `DEMO_PROFILE=full` with
`execute` or `both`), then submit from the repository root (`4` CPUs for `fast`,
`>= 20` CPUs for `full`). `DEMO_MODE` selects `dryrun`, `execute`, or `both`
(default `both`). Cluster and workstation execution details are documented in
[Cluster run and Windows (WSL2)](../docs/demo.md#cluster-run-and-windows-wsl2).

## Run directory (`RUN_DIR`)

| File | Written by | Content |
|---|---|---|
| `config.resolved.yaml` | both modes | base demo config with resolved real paths and runtime |
| `config_full.resolved.yaml` | `full` (both modes) | resolved full-profile overlay (`ants`/`fsl`/`fs`, `mrtrix_p3`, SynthMorph image, and `fs_license` path) |
| `dryrun.log` | both modes | `neurosnake plan --static-validation` output and Snakemake job table |
| `plan.json` | both modes | structured execution plan saved by `neurosnake plan --save` |
| `containers.json` | `--execute` | name, path, `sha256`, and byte size of every active `.sif` image |
| `snakemake.log` | `--execute` | copy of the attempt's Snakemake log with `--printshellcmds` |
| `attempt.txt` | `--execute` | path of the attempt record under `output/.neurosnake/attempts/` |
| `run.out` | `--execute` | console output of `neurosnake run` |
| `fsl_first_entry_summary.json` | `--execute` | summary of additive CPU `probtrackx2 --os2t --stop` first-entry runs across active cells |
| `find_the_biggest_parity.json`, `.md` | `--execute` | container-measured `find_the_biggest` parity report across all active `fsl_traversal` and `fsl_first_entry` cells |
| `timing.json` | `--execute` | start/end UTC timestamps, Snakemake wall time, companion runtimes, and exit codes |
| `verification.json` | `--execute` | machine-readable results of `verify_demo.py` |
| `verifier_thresholds.json`, `.md` | `--execute` | complete catalog of active verifier checks, comparators, and thresholds |
| `demo_audit_summary.json`, `.md` | `--execute` | computed audit summary (job counts, seed coverage, per-zone streamline/sample count ledger, WTA & typed states, provenance, verifier status) |
| `runtime_and_storage.json`, `.md` | `--execute` | per-stage wall/summed runtime and output storage breakdown by category (including `.tck`-only bytes) |
| `demo_agreement.json`, `.md` | `--execute` | cross-backend registration Dice/WTA agreement (`full`) and within-backend route agreement (`fast` & `full`) |
| `output/` | both modes (created empty) | pipeline subject output tree (`output/demo/`); `--execute` refuses non-empty `output/` without `DEMO_RESUME=1` |

`--execute` exits with `verify_demo.py`'s status.

Containers run with `--cleanenv`. The repository, phantom, output, and run
directories (plus the directory holding `FS_LICENSE` in `full --execute`, along
with `APPTAINERENV_FS_LICENSE` and `SINGULARITYENV_FS_LICENSE`) are bound
through `APPTAINER_BIND`, `SINGULARITY_BIND`, and `profile/config.yaml`.

## Files in `demo/`

| File | Role |
|---|---|
| `make_phantom.py` | generate the synthetic phantom, smooth 3-class T1, and registration templates (`--if-stale` regenerates only on generator change) |
| `config_demo.yaml` | base `fast`-profile configuration template |
| `config_demo_full.yaml` | `full`-profile overlay enabling `ants`/`fsl`/`fs` and `mrtrix_p3` |
| `render_config.py` | substitute config placeholders with YAML-safe resolved paths |
| `run_demo.sh` | run dry-run planning or full `--execute` workflow + companions + verification + audit + agreement |
| `run_demo_pbs.sh` | PBS wrapper for `run_demo.sh` (`DEMO_MODE`, `DEMO_PROFILE`, git cleanliness check) |
| `record_containers.py` | record container digests and byte sizes in `containers.json` |
| `run_fsl_first_entry.py` | run additive CPU `probtrackx2 --os2t --stop` first-entry companion from sealed FSL receipts |
| `check_find_the_biggest.py` | verify NeuroSnake WTA labels against container `find_the_biggest` |
| `verify_demo.py` | verify completed `fast` or `full` demo runs and export `verifier_thresholds.*` |
| `audit_summary.py` | write `demo_audit_summary.*` and `runtime_and_storage.*` |
| `compute_demo_agreement.py` | write `demo_agreement.*` across active backends and routes |
| `run_repeatability.py` | run single-thread vs multi-thread, fixed-seed vs varied-seed, and cross-platform repeatability checks (`repeatability_summary.*`) |
| `run_fault_injection.py` | tabulate QC/preflight check rules and execute negative-control fault injections (`qc_checks_and_faults.*`) |
| `export_paper_figures.py` | render 300-DPI Subject QC HTML crops and white-background orthographic multi-route / multi-backend figures (`figures_manifest.json`) |

Generated phantom inputs (`demo/phantom/`) and run directories (`demo/runs/`) are git-ignored.
