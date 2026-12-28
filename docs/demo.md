# Synthetic diagnostic demo

The demo runs the mask-driven NeuroSnake workflow on a small deterministic
phantom with known 3D wiring, smooth three-class T1 structural contrast,
reversed phase-encode DWI labels, seed/target/exclusion masks, and synthetic
registration templates. It needs no participant data, cohort credentials, or GPU.

```bash
bash demo/run_demo.sh
```

The default is a dry run: `neurosnake plan --static-validation` prints the job
table and runs nothing. After building the demo containers, `--execute` runs
`neurosnake run` with full preflight validation, executes the additive FSL
first-entry (`probtrackx2 --os2t --stop`) and `find_the_biggest` parity checks,
verifies every behavioural invariant, and writes an attempt record
under `<RUN_DIR>/output/.neurosnake/attempts/`:

```bash
bash demo/run_demo.sh --execute
```

**Disk space.** Keep at least 40 GB free before you build the demo image. The
build keeps the 8.3 GB FSL source image in the Apptainer cache, unpacks it in
`APPTAINER_TMPDIR`, and writes `neurosnake-core.sif` (about 6.3 GB); a `fast` run
then writes about 0.6 GB. `full` mode needs more, because `freesurfer_fsl_ants.sif`
alone is about 19.8 GB. To build on another disk, set `APPTAINER_CACHEDIR` and
`APPTAINER_TMPDIR` as in [Container images](installation.md#container-images).

## Modes

`DEMO_PROFILE` selects the mode. The default is `fast`.

| Mode | Command | Cores | Suggested memory | GPU | Registration backends | Tracking & attribution routes | Plan jobs |
|---|---|---|---|---|---|---|---|
| `fast` | `bash demo/run_demo.sh` | 4 | 16 GB | none | `ants` | 4 (`fsl_visit_count`, `fsl_first_entry`, `mrtrix_traversal`, `mrtrix_first_entry`) | 66 |
| `full` | `DEMO_PROFILE=full CORES=18 bash demo/run_demo.sh` | 18 local, 20 on PBS | 24 GB | none | `ants`, `fsl`, `fs` (SynthMorph) | 5 (`fast` routes across all 3 backends + `mrtrix_p3`) | 256 |

- **`fast` mode** runs on 4 CPU cores with one container, `neurosnake-core.sif`
  (FSL, MRtrix3 and ANTs). `CONTAINER_SET=split` runs it with the five per-tool
  images instead (`fsl`, `ants`, `bash_python`, `mrtrix_with_fsl`,
  `mrtrix_with_ants`). No FreeSurfer container or `FS_LICENSE` is needed.
- **`full` mode** expands registration across all three supported backends
  (`ants`, `fsl` FLIRT/FNIRT, and `fs` `mri_synthmorph` rigid MNI-to-T1 + ANTs
  T1-to-DWI) and adds the MRtrix3 composite-target engine of the presets
  (`tckgen` with `p3_native_union_stop`, `5000` starts per voxel, competitive
  mode, `unit` weighting, and `mrtrix_nifti_export: true`). Its MRtrix3 engine
  block in `demo/config_demo_full.yaml` matches `striosome_matrix.yaml`
  identically (`mask_algs: [ants, fsl, fs]`, `target_types: [composite]`,
  `modes: [competitive]`) and differs from `thalamus.yaml` only in
  `target_types` (`[composite]` vs `[single]`, because the single-target P3
  route is frozen to seven thalamic targets whereas the phantom has three).
  Its `tckgen` block uses 18 threads, so `run_demo.sh` refuses fewer than 18
  cores before planning (`DEMO_PROFILE=full needs at least 18 cores (20 on a cluster)`).
- **`full` containers & FreeSurfer licence:** `DEMO_PROFILE=full` adds
  `freesurfer_fsl_ants.sif`, which serves as the SynthMorph image
  (`singularity.synthmorph`) unless `SYNTHMORPH_SIF` or a `synthmorph_latest.sif` or
  `synthmorph.sif` in the container directory is present. Running
  `mri_synthmorph` needs no licence key, but the `fs` registration route still
  requires `FS_LICENSE` to point to a readable, user-supplied FreeSurfer licence
  file (bound into the container and never fabricated) at preflight, so `--execute`
  in `full` mode needs it.
- **Provided 5TT and brain mask:** `full` mode reads the phantom's crisp
  five-tissue-type volume (`five_tt.source: provided`) instead of running
  `5ttgen fsl`, because FSL FIRST is an anatomical subcortical shape model not
  applicable to synthetic geometry (and `p3_native_union_stop` does not use
  ACT). Both modes read `t1_brain_extraction: provided` so registered seed masks
  are unaffected by skull-stripping heuristics on synthetic tissue.
- **Thread pinning across modes:** in `full` mode, `run_demo.sh` pins the shared
  preprocessing and ANTs rules (`denoise_mri3`, `bias_correction_mri3`,
  `eddy_and_topup_singleshell`, the four ANTs T1/registration rules, and
  `fod_mrtrix_ss`) to 4 threads via `set-threads` so shared preprocessing and
  ANTs registrations match `fast` mode.

`demo/run_demo_pbs.sh` honours `DEMO_PROFILE` and `DEMO_MODE` (`dryrun`,
`execute`, or `both`). In `full` mode it refuses `PBS_NCPUS` below 20 before
running (`qsub -l select=1:ncpus=20:mem=24gb -v DEMO_PROFILE=full,...`).

## Phantom geometry (`64.8°` wide-angle crossing & 3-backend templates)

`demo/make_phantom.py` generates a `40 × 32 × 24` grid at `2.0 mm` isotropic
resolution, exact mirror-symmetric across the midline (`x' = 39 - x`), with 4
`b = 0` volumes and 60 golden-spiral directions at `b = 1500 s/mm²` (full even
spherical-harmonic rank 45 at `lmax = 8`), a crisp spatially flat 3-class
`T1.nii.gz` (ventricular CSF `~150`, GM `~600`, WM bundles `~900`, `0` outside
`brain`), crisp `5TT.nii.gz`, and synthetic registration templates saved
under the OASIS and FSL `MNI152` file names (including `MNI152_T1_1mm_brain.nii.gz` and
`MNI152_T1_1mm_brain_mask_dil.nii.gz`) so ANTs (`N4` + `Atropos` + `SyN`), FSL,
and SynthMorph all converge near identity; the verifier requires each zone to keep
at least 80% of its voxels inside the ANTs registered seed mask and at least 70%
inside the `fsl` and `fs` ones. The 70% floor is empirical: it was set after a full
run kept 35 of 48 voxels (73%) of one zone under FSL registration.

Each hemisphere contains three seed subregions (`S1`, `S2`, `S3`) separated from
the midline exclusion (`x in [19, 21)`) by `>= 4` voxels (`8 mm`) of pure
isotropic tissue, plus an exclusion-sealed pocket:

- **Zone 1 (`S1`):** single-fibre anterior (`+y`) bundle passing serially
  through proximal `target_a` and terminating in distal `target_b`. Full-path
  traversal credits both `A` and `B` (the verifier requires a `B / A` hit-sum ratio of at least 0.5 under MRtrix
  traversal), whereas
  first-entry routes stop at `A`.
- **Zone 2 (`S2`):** wide-angle (`64.8°`) two-fibre crossing root (`>= 60°`
  single-shell CSD separation floor and `< 78.5°` canonical `probtrackx2`
  `--cthr=0.2` curvature bound) with `75%` anterior (`+y`) volume fraction to
  `target_b` and `25%` lateral-posterior (`-x/-y` on the left, `+x/-y` on the
  right) volume fraction to lateral `target_c`. Hard WTA assigns `S2` to
  dominant `target_b`, while continuous probability maps retain a positive
  sub-dominant `target_c` share (the designed volume fraction is `25%`; the share
  each engine measures differs).
- **Zone 3 (`S3`):** single-fibre lateral-posterior (`-x/-y` / `+x/-y`) bundle
  into `target_c`, separated in `z` from `S2`'s lateral branch by `>= 4` voxels
  so tubes never intersect outside `S2`'s crossing root, giving `target_c` a
  clean territory in both hemispheres.
- **Pocket:** isotropic seed voxels enclosed by a 26-connected avoidance shell
  joined to the midline exclusion mask. Tracking starts are attempted from every
  pocket voxel (`configured_starts > 0`), while target hits remain `0` and WTA
  emits unassigned label `0` (`no_signal` / `no_hit`).

## Engines, attribution routes, and companions

1. **FSL visit-count (`fsl_visit_count`):** CPU `bedpostx` + `probtrackx2 --os2t`
   (`5000` samples/voxel, `--rseed=42`, no `--stop`), counting every target a
   streamline visits before NeuroSnake target-level WTA parcellation.
2. **FSL first-entry (`fsl_first_entry`):** companion `demo/run_fsl_first_entry.py`
   reads each sealed `fsl_probtrackx_receipt.json`, builds the exact binary
   union of registered targets, and runs CPU `probtrackx2 --os2t --stop=<union>`
   with the identical `bedpostx_cpu` model, masks, and RNG seed into a separate
   `fsl_first_entry/` tree, isolating attribution (`--os2t` vs `--os2t --stop`)
   within FSL without altering production FSL rules.
3. **MRtrix3 shared-tractogram pair (`mrtrix_traversal` & `mrtrix_first_entry`):**
   single-shell CSD (`dwinormalise` and `dwi2fod csd`) and one untruncated
   bidirectional `tckgen` draw (`1000` starts/voxel) per `(hemisphere, backend)`.
   Post-analysis (`DYNAMIC_TARGET_CONTRACT`) scores full-path `traversal` and
   **bidirectional two-arm outward `first_entry`** (`estimator_policy`:
   `first_entry_definition: "bidirectional_per_arm_from_seed"`, walking outward
   from `vertices[seed_index]` along both `seed_index -> N-1` and
   `seed_index -> 0` and combining per-arm first hits via `max(w_fwd, w_rev)`).
4. **MRtrix3 composite P3 (`mrtrix_p3`, `full` mode):** production
   `p3_native_union_stop` (`5000` starts/voxel, `18` threads) stopping natively
   at the union of targets and exporting NIfTI raw/WTA maps plus per-seed
   `p3_postanalysis/seed_maps.npz` ledgers across `ants`, `fsl`, and `fs`.
5. **Companion analyses & publication figures:**
   - `demo/check_find_the_biggest.py` runs FSL `find_the_biggest` inside
     the FSL image across all active FSL traversal and first-entry cells, verifying
     `100%` voxel-for-voxel agreement with NeuroSnake's unthresholded WTA on all
     unique-positive-maximum and zero-signal seed voxels (while documenting
     `find_the_biggest`'s first-listed tie breaking vs NeuroSnake's typed `TIE`
     and optional threshold-abstention states).
   - `demo/audit_summary.py` writes `demo_audit_summary.{json,md}` (complete
     per-zone streamline/sample ledger and WTA/typed-state counts including Zone
     1 `mrtrix_traversal`) and `runtime_and_storage.{json,md}`.
   - `demo/compute_demo_agreement.py` writes `demo_agreement.{json,md}`
     quantifying 3×3 pre-tracking registration Dice (`ants`, `fsl`, `fs`) and
     factorized WTA / macro-Dice / ARI / Spearman $\rho$ / Lin's CCC agreement
     across registration, attribution, and tracking-engine factors.
   - `demo/run_repeatability.py` quantifies single-thread bitwise determinism
     (`threads=1`), multithreaded fixed-seed variance, varied-seed Monte Carlo
     variance, and cross-platform workstation-vs-PBS agreement
     (`repeatability_summary.{json,md}`).
   - `demo/run_fault_injection.py` tabulates preflight/stage QC check rules and
     executes negative-control fault injections (`qc_checks_and_faults.{json,md}`).
   - `demo/export_paper_figures.py` exports 300-DPI headless-Chromium crops of
     `qc/subject-report/index.html` (`fig_qc_overview.png`, `fig_qc_stage.png`)
     and white-background orthographic WTA + continuous Zone 2 `p_C` +
     multi-backend comparison panels (`fig_phantom_wta_panels.{png,pdf}`,
     `fig_phantom_backends_panels.{png,pdf}`, and `figures_manifest.json`),
     requiring a verified measured run unless `--allow-synthetic-fixture` is
     explicitly supplied.

## Cluster run and Windows (WSL2)

`demo/run_demo_pbs.sh` wraps `demo/run_demo.sh` for PBS Pro (`4` CPUs for `fast`,
`>= 20` CPUs for `full`); `DEMO_RESUME=1` continues a failed run for debugging
only. Per-stage wall times and output byte sizes are written automatically to
`<RUN_DIR>/timing.json` and `<RUN_DIR>/runtime_and_storage.{json,md}`.

On Windows, run inside an Ubuntu WSL2 distribution using the CPU Singularity
profile (`profiles/singularity/cpu` is selected automatically by `run_demo.sh`).
The 40 GB must be free on the Windows drive that holds the distribution's
virtual disk; `df -h ~` inside WSL can show more space than that drive has:

```bash
conda env create -f environment.yaml
conda activate neurosnake
bash workflow/scripts/build_containers.sh --profile demo
bash demo/run_demo.sh
bash demo/run_demo.sh --execute
```

For the per-tool images, build with `--profile split` and run with
`CONTAINER_SET=split`. For `DEMO_PROFILE=full`, build with `--profile demo-full`
(or `split-full`) and pass `CORES=18`
and `FS_LICENSE=/path/to/license.txt` on `--execute`. If a run fails, attach
`<RUN_DIR>/output/.neurosnake/attempts/<attempt>/` (named in
`<RUN_DIR>/attempt.txt`), `<RUN_DIR>/verification.json`, and `wsl --version`.

## Verification

`demo/verify_demo.py` reads its expectations from `phantom_manifest.json`, runs
seven checks in `fast` mode (eight in `full` mode across `ants`, `fsl`, and
`fs`), exports the complete active threshold catalog to
`verifier_thresholds.{json,md}`, and exits non-zero if any check fails.

| Check | What it proves |
|---|---|
| `integrity` | Expected files, grids, containers, sealed FSL/MRtrix receipts, two-arm `estimator_policy`, and RNG seeds are present and consistent across active backends. |
| `bilateral_targets` | `target_a`, `target_b`, and `target_c` each receive connectivity and WTA territory in both hemispheres. |
| `sub_dominant` | In Zone 2 (`S2`), sub-dominant `target_c` gets positive hits while dominant `target_b` holds a strict WTA majority. |
| `same_draw` | Both MRtrix traversal readouts come from one `.tck` per `(hemisphere, backend)`, satisfy `first_entry <= traversal + 1e-6`, and meet the Zone 1 traversal-vs-first-entry contrast bounds. |
| `unassigned_state` | Pocket voxels receive configured starts while retaining zero target hits and unassigned label `0` across every active readout. |
| `expected_winners` | Every zone/readout winner, positivity requirement, and FSL `--os2t` vs `--stop` Zone 1 contrast in `phantom_manifest.json` holds. |
| `find_the_biggest_parity` | Container-executed FSL `find_the_biggest` matches NeuroSnake unthresholded WTA on 100% of unique-positive-maximum and zero-signal seed voxels across `fsl_traversal` and `fsl_first_entry`. |
| `mrtrix_label_map` (`full` mode) | Production MRtrix3 `p3_native_union_stop` label and raw NIfTI maps satisfy bilateral territories, `S2` sub-dominance, and first-entry zone winners across `ants`, `fsl`, and `fs`. |

Numerical pass thresholds exported in `verifier_thresholds.{json,md}`:

| Name | Value | What it bounds |
|---|---|---|
| `ZONE_COVERAGE_MIN` | `0.8` | Minimum fraction of each zone (`S1`, `S2`, `S3`, `pocket`) retained inside the reference ANTs registered seed mask (`integrity`). |
| `SECONDARY_BACKEND_ZONE_COVERAGE_MIN` | `0.7` | Minimum fraction of each zone retained inside secondary `fsl` and `fs` registered seed masks (`integrity`, `full` mode). |
| `SUB_DOMINANT_FRACTION_MIN` | `0.5` | Minimum fraction of Zone 2 (`S2`) voxels with WTA winner `target_b` and positive `target_c` hits (`sub_dominant`, `mrtrix_label_map`). |
| `min_ratio` `target_b_over_target_a` | `0.5` | Minimum Zone 1 (`S1`) `B / A` hit-sum ratio under `mrtrix_traversal` (`expected_winners`). |
| `zone1_b_traversal_over_first_entry_min` | `5.0` | Minimum Zone 1 (`S1`) `target_b` traversal-over-first-entry ratio in both MRtrix and FSL (`same_draw`, `expected_winners`). |
| `zone1_b_over_a_first_entry_max` | `0.1` | Maximum Zone 1 (`S1`) `B / A` hit-sum ratio under first-entry readouts (`same_draw`, `expected_winners`, `mrtrix_label_map`). |
| `FIRST_ENTRY_TOLERANCE` | `1e-6` | Maximum per-voxel float32 rounding excess of `first_entry` above `traversal` (`same_draw`). |
| `FTB_UNIQUE_MAX_PARITY_MIN` | `1.0` | Required exact label parity fraction (`100%`) between FSL `find_the_biggest` and NeuroSnake unthresholded WTA on unique-maximum seed voxels (`find_the_biggest_parity`). |

The demo verifies that the packaged software routes execute and honour their
declared contracts; it does not validate brain anatomy or establish a clinical
use. See [`demo/README.md`](https://github.com/ctu-fbme-dbi/NeuroSnake/blob/main/demo/README.md)
for environment variables, `RUN_DIR` outputs, and file-by-file descriptions.
