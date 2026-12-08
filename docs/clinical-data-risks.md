# Clinical data risks

What can go wrong when the pipeline meets clinical scanner data, how it would show up, what
already catches it and what does not. The checks were written for clinical scanner data and raw HCP data. The design rationale for
some of them is in [Design notes](design-notes.md).

"Audit" is `neurosnake.input_audit`: it reads image headers, gradient tables and JSON sidecars,
never image data, and takes seconds per subject. It runs in three places: by hand or as a small
job for a whole cohort, at the start of every cluster job before staging, and inside
`neurosnake run` before Snakemake. Findings are `FAIL`, `WARNING` or `INFO`. A `FAIL` that concerns
one subject's own data (the codes in [Command-line interface](cli.md#subjects-that-cannot-be-processed))
skips that subject with a `WARNING` and a record, and the other subjects run; a missing input, a
cohort-level `FAIL` or no subject left stops the job. The audit never repairs data and never drops
volumes.

Identifiers: the skip `WARNING`, the line `NEUROSNAKE_SUBJECT_SKIPPED` and
`OUTPUT/.neurosnake/skipped_subjects.json` name the subject as it was selected, like every job log.
They are written on the cluster next to the data and hold no input path. Do not copy them off the
cluster for a clinical cohort; report counts with `--aggregate-only`.

```bash
# whole cohort, identifiers in the table
python3 -I workflow/lib/neurosnake/input_audit.py --input-dir /data/cohort --all \
    --phase-pair AP PA --tsv audit.tsv --json audit.json
# clinical cohort: counts and distributions only, no identifier and no file name
python3 -I workflow/lib/neurosnake/input_audit.py --input-dir /data/cohort --all \
    --phase-pair AP PA --aggregate-only --json audit.aggregate.json
```

## Risk table

| Risk | How it would show up | Existing check | Missing | Proposal |
|---|---|---|---|---|
| Reverse series not actually reversed (same direction, or other axis) | **Silent.** Run completes; distortion correction is wrong. | Audit: `INPUT_PHASE_ENCODING_NOT_OPPOSED` (FAIL) from the sidecars. | Data without sidecars, or sidecars without polarity (some GE/Philips exports): reported as `INPUT_PHASE_ENCODING_POLARITY_UNKNOWN` only. | Image-based test after topup: the two mean b=0 images must be more similar after correction than before. Not implemented. |
| Phase label says AP but the data are encoded left-right | **Silent.** Correction along the wrong axis. | Audit: `INPUT_PHASE_LABEL_AXIS_MISMATCH` (WARNING). | It is a warning because a re-oriented image makes the sidecar stale. | Promote to FAIL once a cohort shows no false alarm. |
| Reverse series holds only b=0 images (`-rpe_pair` design) | Stops after about 20 min: "even number of volumes". | Audit: `INPUT_REVERSE_B0_ONLY` + `INPUT_PHASE_VOLUME_MISMATCH` (FAIL). | The preprocessing mode itself (`rpe_mode: pair`) is not implemented. | - |
| Two series of different length; odd volume counts | Stops at 20 min, or **silent** when the total is even. | Audit: `INPUT_PHASE_VOLUME_MISMATCH`, `INPUT_PHASE_GRADIENT_MISMATCH` (FAIL). | None. | See [Unequal phase series](design-notes.md#unequal-phase-series-decision-d3). |
| Missing bval/bvec; counts differ from image volumes | Stops at input resolution or in the first MRtrix step. | Input manifest (`INPUT_MATCH_MISSING`), audit `INPUT_MISSING`, `INPUT_COUNT_MISMATCH`. | None. | - |
| Not a diffusion series (reference image, aborted scan) matched as the series | Generic failure at preflight or in preprocessing. | Audit: `INPUT_NO_DIFFUSION_WEIGHTING` (FAIL). | None. | - |
| No b=0 image in a series | topup preparation fails after denoising. | Audit: `INPUT_NO_B0` (FAIL). | None. | - |
| Too few directions; shells | Tensor/fibre model fails or is poor. | Audit: `INPUT_FEW_DIRECTIONS` (FAIL below 6 in total, WARNING below 28 per shell); shell classification in the input manifest. | Whether a shell count suits the chosen model is not judged. | - |
| Single-shell and multishell mixed in one run | Wrong preprocessing and model rules for part of the cohort. | Input manifest refuses a mixed cohort; audit `COHORT_SHELL_MODE_MIXED` (FAIL). Run single-shell and multishell data separately. | None. | - |
| Gradient table sign or axis flip | **Silent.** Fibre directions mirrored; tractography wrong. "Small rotations of the gradient table ... are much more difficult to detect" (Jeurissen et al. 2014). | Audit catches non-finite values, zero vectors, non-unit vectors (`INPUT_GRADIENT_NOT_UNIT`: MRtrix scales the b-value by the squared length) and a half-sphere scheme. It cannot see a flip. The visual QC report shows direction-coloured maps. | An automatic test. | Add a stage check after preprocessing with MRtrix `dwigradcheck` ("Check the orientation of the diffusion gradient table") on one subject per protocol group, or on all. Costs minutes of tractography per subject. Not implemented. |
| Oblique acquisition | qform/sform precision failure ([decision D2](design-notes.md#qformsform-policy-decision-d2)); gradient rotation errors in old converters. | Audit measures the tilt (`obliquity_deg`) and classifies the header; grid policy option `accept`. | Verification that the converter rotated the gradient table (dcm2niix itself warns: "Limited validation for non-Axial DTI: confirm gradient vector transformation"). | Same `dwigradcheck` stage as above. |
| Orientation / stride flips between files | Mask and image disagree; registration fails or mirrors. | Audit: orientation code per file, `INPUT_GRID_MISMATCH` (FAIL) when the two series differ; grid policy on every product. | Left-right mirror of a whole dataset cannot be seen without a marker. | Out of scope for software; needs acquisition knowledge. |
| Different slice count or re-prescribed slice block between series | Concatenation fails (different size) or correction is degraded (shift). | Audit: `INPUT_GRID_MISMATCH` (FAIL), `INPUT_PHASE_GRID_SHIFT` (WARNING). | How much shift is tolerable is not known. | Review the QC images of flagged subjects; set a threshold from them. |
| Odd number of slices | topup sub-sampling fails; EddyQC failed on 111 slices (HCP). | `dwifslpreproc` pads; the EddyQC wrapper handles the padded case; the rule fails if no QC report is written. Audit reports `INPUT_ODD_SPATIAL_AXIS` (INFO). | None known. | - |
| Field-of-view cut; slab does not hold the whole brain | Seeds or targets partly outside the image; connectivity to missing cortex is zero without an error. | Audit: `INPUT_FIELD_OF_VIEW_SMALL` (WARNING below 110 mm), from the header only. | Coverage of the actual structures: needs the registered masks. | Stage check after mask registration: fraction of every seed and target mask inside the diffusion brain mask; fail below a set fraction. Not implemented. "Analyses of whole-brain tissue microstructure and connectivity can be severely impeded by an incomplete field-of-view (FOV)" (arXiv:2405.03652). |
| Motion, signal dropout | Poor fits, biased connectivity; no failure. | EddyQC (`eddy_quad`) report per subject is mandatory (Bastiani et al. 2019); the QC gate requires it. | Thresholds on its numbers; group-level outliers. | Agree exclusion thresholds (relative motion, outlier percentage) and add them to the QC gate as configurable limits. |
| T1 variants (thick slices, multi-echo, interpolated) | Brain extraction and registration degrade or fail. | Audit: `INPUT_T1_NOT_3D` (FAIL), `INPUT_T1_RESOLUTION`, `INPUT_T1_FIELD_OF_VIEW_SMALL` (WARNING). | Contrast (with/without contrast agent, MP2RAGE) is not checked. | Sidecar sequence name in the protocol signature. |
| Defacing / anonymisation | Brain extraction or registration fails or shifts: "failed in 0-19% of cases in [defaced] images versus 0-2% of cases in full images" (de Sitter et al. 2020). | Registration QC images in the subject report. | A number: overlap between the registered template brain mask and the subject's brain mask. | Add as a stage invariant with a warning threshold. Not implemented. |
| Subject identifiers with session suffixes, spaces, commas | Scheduler variables split; two sessions collide. | Job files carry subjects quoted; audit `INPUT_SUBJECT_ID_UNSAFE`, `COHORT_SUBJECT_ID_COLLISION`, `COHORT_SESSION_SUFFIX_MIXED`. | None. | - |
| Repeated sessions treated as independent subjects | Statistics wrong. | Audit `COHORT_REPEATED_SESSIONS` (INFO). | Out of scope of the pipeline. | Analysis plan. |
| Mixed protocols or scanner software within one cohort | Systematic differences mistaken for group effects. | Audit: protocol signature per subject (grid, voxel size, volumes, shells, directions, echo and repetition time, readout time, multiband factor, scanner model and software) and `COHORT_PROTOCOL_MIXED` (WARNING). | None in detection. | Covariate or harmonisation in the analysis. |
| Ambiguous file matching (two candidates for one role) | Wrong file used. | The preparation script refuses (`INPUT_MATCH_AMBIGUOUS`), never picks the first. | None. | Resolve by hand. |

Sources: Jeurissen B et al., Med Image Anal 2014, doi:10.1016/j.media.2014.05.012. de Sitter A et
al., Eur Radiol 2020, doi:10.1007/s00330-019-06459-3. Bastiani M et al., NeuroImage 2019,
doi:10.1016/j.neuroimage.2018.09.073. Incomplete field of view: arXiv:2405.03652,
doi:10.1117/1.JMI.11.4.044008. FSL eddy and topup user guides. dcm2niix source.

## What is implemented and what is not

Implemented and tested on synthetic data: every audit code in the table, the aggregate mode, and
the escalation of the `FAIL` codes into the run preflight. Not implemented (proposals above): the
image-based checks (topup consistency, `dwigradcheck`, mask coverage, registration overlap) and
thresholds on EddyQC numbers. They need image data and compute time, and three of them need
thresholds that should come from your data.
