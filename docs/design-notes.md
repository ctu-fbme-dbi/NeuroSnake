# Design notes

Short explanations of five behaviours that can surprise a user. The labels D1, D2,
D3, D5 and D6 appear in program output and in other pages. Each note states the
rule as the code implements it today and why the rule exists.

## Seed-mask tolerance (decision D1)

**Rule.** The P3 post-analysis of MRtrix tractography places every recorded seed in
a seed-mask voxel. A seed that lies outside its voxel is still accepted when it is
within `1e-4` mm of an active voxel. The same test runs right after `tckgen`
(`neurosnake.seed_geometry`) and prints a `NEUROSNAKE_SEED_GEOMETRY=` line, so a real
geometry problem stops the cell in about a minute instead of after the
post-analysis, which takes hours.

**Why.** `tckgen` computes seed positions in float32. On an oblique DWI grid a seed
drawn inside a voxel can be recorded a few float32 steps, millionths of a
millimetre, outside the voxel face. A tolerance below the float32 step of the
coordinates cannot hold on such a grid. `1e-4` mm is far below the voxel size, so it
cannot move a seed into a different voxel. Seeds farther out mean that the mask is
not the one `tckgen` used, and the run stops. The value is part of the frozen P3
contract; it is not a user option.

The MRtrix traversal route keeps its own stricter value, `1e-6` mm. On an oblique grid
float32 round-off can exceed it, and the post-analysis then stops with an error; it
never assigns a seed to a wrong voxel.

## qform/sform policy (decision D2)

**Rule.** A NIfTI header stores its transform twice, as a matrix (sform) and as a
quaternion (qform). The grid policy compares them at `1e-5` and rejects a
conflict. With `quality_control.qform_quaternion_precision: accept`, a qform that is
exactly the float32-quaternion encoding of the sform is admitted, and outputs record
the policy id `neurosnake-grid-policy-v1+qform-quaternion-precision`. Any other
difference (rotation, offset, voxel size, shear) is rejected under either setting.
The default is `error`. The raw-HCP dataset overlay
(`workflow/configs/datasets/hcp.yaml`) sets `accept`.

**Why.** The quaternion fields are float32. For rotations near 180 degrees, common in
raw HCP diffusion images, the matrix rebuilt from them differs from the sform by up
to about `1e-3` although both describe the same transform. Rejecting those headers
would exclude correct data; widening the affine tolerance would also admit headers
whose transforms really differ. The narrow, explicit option admits only the first
case and keeps the choice visible in the outputs. See
[Troubleshooting](troubleshooting.md#coded-qform-and-sform-disagree).

## Unequal phase series (decision D3)

**Rule.** With `dwi_preprocessing.rpe_mode: all`, the two phase-encoding series are
concatenated and `dwifslpreproc -rpe_all` treats the first half as one direction and
the second half as the other. A subject whose series differ in length
(`INPUT_PHASE_VOLUME_MISMATCH`), are not volume-wise pairs
(`INPUT_PHASE_GRADIENT_MISMATCH`) or hold only b=0 volumes in the reverse series
(`INPUT_REVERSE_B0_ONLY`) is skipped. The job prints a `WARNING` with the code and the
measured numbers, writes a record under `.neurosnake/skipped_subjects/`, and processes
the other subjects. Nothing is repaired and no volume is dropped. Exit status 65
means that no subject is left, or that a skip occurred under `--fail-on-skip`.

**Why.** If the series differ and the total is odd, `dwifslpreproc` stops after a long
computation. If the total is even, it accepts the data and gives the surplus volumes
the wrong phase encoding, with no error. Dropping volumes or choosing a pairing would
be a scientific decision made silently. A skip with a record keeps the cohort running
and makes the exclusion visible; the user can rebuild the series outside the
pipeline and document it. See [Cluster execution](hpc.md#subjects-that-cannot-be-processed).

## Snakemake resource limits (decision D5)

**Rule.** Declared `threads`, `mem_mb` and `gpu` values limit how many jobs run at
once. NeuroSnake repairs the scheduler in process
(`neurosnake.snakemake_compat`, which prints `NEUROSNAKE_SCHEDULER_RESOURCE_FIX=`),
refuses a Snakemake whose accounting it cannot read, and, before a computing run,
measures enforcement with a 30-second test workflow (the limits canary). It stops with
`ENV_LIMITS_NOT_ENFORCED` if more jobs run than the limits allow. `--skip-limits-canary`
or `NEUROSNAKE_LIMITS_CANARY=0` skips the measurement.

**Why.** Snakemake 9.10.0 to 9.16.3 (9.11.6 is pinned) starts a job without
subtracting its resources when it is the only ready job. In a pipeline whose jobs
become ready one at a time, `--cores` and `--resources` then stop limiting, and
heavy jobs such as 18-thread `tckgen` or GPU ProbtrackX can run together on one
machine. Because the limits are real, size rule resources honestly. See
[Cluster execution](hpc.md#resource-limits).

## Resuming after a stop (decision D6)

**Rule.** A stopped cluster job keeps finished work through incremental copy-back,
a deadline reserve and signal forwarding. `--resume-from DIR --seed-scope
pre_tractography` seeds everything before tractography (preprocessing, registration,
BedpostX, FOD and 5TT, QC, provenance) and recomputes tractography and target
parcellation. Seeding a tree that holds weighted tractography evidence is refused.

**Why.** FSL ProbtrackX receipts, P3 attestations and seals, and weighted target
parcellations record the absolute paths of the job that produced them. Scratch paths
differ between jobs, so this evidence is bound to its job and cannot move to another.
Everything before tractography does not carry such paths and can be reused. See
[Cluster execution](hpc.md#keeping-finished-work-when-a-job-is-stopped).
