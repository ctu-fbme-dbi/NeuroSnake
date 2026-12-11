# Cluster execution

`cluster/submit.sh` runs NeuroSnake on a scheduler. It runs on the login node,
composes the study configuration, splits the subjects into batches, writes one
job file per batch, and submits each batch with `qsub` (PBS) or `sbatch`
(Slurm, experimental). `cluster/job.sh` runs on the compute node.

The study configuration is the same YAML file a workstation runs. Its paths
point at persistent storage. The job copies the selected inputs into scratch,
runs `neurosnake run`, and copies the results back to `output_path`.

## What a site is

A site is one cluster installation. Its settings live in one sourced Bash file,
the site file. It holds:

- the scheduler (`SITE_SCHEDULER=pbs` or `slurm`), queue, and submit arguments;
- the resource templates and walltimes for run and plan jobs;
- the scratch directory and the container runtime;
- `site_activate()`, which puts the NeuroSnake Python environment on `PATH` on
  the login and compute nodes;
- an optional `site_cleanup()`, which runs at job end.

The launcher adds no container binds. If your site's Apptainer does not show the scratch
and storage directories inside containers, export them in `site_activate()`, for example
`export APPTAINER_BIND="${SCRATCHDIR:-}" SINGULARITY_BIND="${SCRATCHDIR:-}"`. See
[Local execution](running.md#let-the-containers-see-your-directories).

Storage paths are not in the site file. They come from the study YAML.

`cluster/site.example.sh` lists every key with comments. The submitter finds the
site file in this order: `--site FILE`, then `$NEUROSNAKE_SITE`, then
`~/.config/neurosnake/site.sh`. If none exists, the error names all three.

## Quick start

1. Clone the repository and create the site file. Edit the queue, submit
   arguments, resource templates, and `site_activate` for your cluster.

   ```bash
   mkdir -p ~/.config/neurosnake
   cp cluster/site.example.sh ~/.config/neurosnake/site.sh
   ```

2. Generate the synthetic demo phantom and render its study configuration.
   Use absolute paths for `<dir>`. `<containers>` holds the images of the chosen
   set: `neurosnake-core.sif` (`--set core`) or the five per-tool images listed in
   `demo/README.md` (`--set split`).

   ```bash
   python demo/make_phantom.py --output <dir>/phantom
   mapfile -t images < <(python demo/container_set.py --container-dir <containers> \
     --set core --profile fast --placeholders)
   python demo/render_config.py demo/config_demo.yaml <dir>/demo.yaml \
     DEMO_DIR=<dir>/phantom DEMO_OUTPUT=<dir>/output \
     CONTAINER_RUNTIME=apptainer NEUROSNAKE_ROOT=$PWD "${images[@]}"
   ```

3. Preview the plan job. This writes nothing and submits nothing.

   ```bash
   cluster/submit.sh --config <dir>/demo.yaml --subjects all --plan --preview
   ```

   Example output (paths shortened):

   ```text
   Subjects: 1 in 1 batch(es) of up to 1
   batch_01 1 subjects: demo
     qsub -N neurosnake_demo_b01_1s -q default -W group_list=mygroup -l select=1:ncpus=2:mem=8gb:scratch_local=60gb -l walltime=00:20:00 -v NEUROSNAKE_JOB_FILE=<dir>/output/.neurosnake/cluster/batches/<UTC stamp>-<pid>/batch_01.job <repo>/cluster/job.sh
   Preview only: nothing written or submitted.
   ```

4. Submit the plan job. Cluster only: this calls `qsub` or `sbatch`.

   ```bash
   cluster/submit.sh --config <dir>/demo.yaml --subjects all --plan
   ```

5. Submit the run job once the plan is reviewed. Add `--preview` first to check
   the command, as in step 3.

   ```bash
   cluster/submit.sh --config <dir>/demo.yaml --subjects all
   ```

Step 3 needs only the repository, a site file, and the rendered YAML. It prints
the scheduler command for each batch. Steps 4 and 5 need a cluster.

## One job

`--subjects` takes one value: `all`, or a comma-separated list such as
`sub-01,sub-02`. A space-separated list must be quoted:
`--subjects "sub-01 sub-02"`. Without `--batch-size`, all subjects go into one
job. The job file is passed to the job with a single
`-v NEUROSNAKE_JOB_FILE=<path>` item.

## Cohort

- `--subjects all` selects every subject under `input_path`.
- `--batch-size N` splits the subjects into jobs of up to `N` subjects. Each
  batch is one scheduler job with its own scratch directory. Batches copy back
  into the same `output_path`.
- `--random-sample N --random-seed S` keeps `N` subjects chosen with
  `random.Random(S)`. With `--hook`, only subjects that pass `HOOK --ready SRC`
  are candidates. Without a hook, the input provider decides.

```bash
cluster/submit.sh --config /data/study/neurosnake.yaml --subjects all \
  --batch-size 15 --preview
```

## Resume

Resume jobs seed the new scratch output from an earlier output tree, touch the
seeded outputs so Snakemake does not rerun them, and then run the pipeline in
the same job.

- `--resume-from DIR` seeds from `DIR`, touches, and runs.
- `--seed-dirs LIST` seeds only the listed output directories. Needs
  `--resume-from`. To keep the preprocessing, list `provenance` and `qc`
  with the preprocessing directories: `provenance/raw_input.json` and
  `qc/eddy` are outputs of the conversion and eddy rules, and without them
  the job recomputes everything from the conversion step. To rerun only
  tractography:

  ```bash
  --seed-dirs mifs,denoising,degibbs,topup,eddy,masks,masks_dwi,bedpostx_prep,bedpostx_gpu,fod,provenance,qc
  ```
- `--rerun-mrtrix` deletes the seeded MRtrix tractography outputs so they run
  again. Needs `--resume-from`.
- `--touch-only` marks the seeded outputs current and runs nothing. Needs
  `--resume-from`. The touched tree is copied back to `output_path`.
- `--seed-scope pre_tractography` seeds everything except the tractography and
  target-parcellation directories and recomputes those. Needs `--resume-from`
  and excludes `--seed-dirs`. Use it after a stopped job; see
  [Resuming after a stop](#resuming-after-a-stop).

To rerun one rule and its downstream targets, first mark the seeded tree
current, then resume from the touched tree with the rule forced. Both steps are
scheduler jobs, and the seeded tree must be readable from the compute nodes.

```bash
cluster/submit.sh --config /data/study/neurosnake.yaml --subjects sub-01 \
  --resume-from /data/study/output --touch-only --output /data/study/output_touched
cluster/submit.sh --config /data/study/neurosnake.yaml --subjects sub-01 \
  --resume-from /data/study/output_touched --output /data/study/output_touched \
  --snakemake-args "--forcerun <rule_name>"
```

## Plan and preview

- `--preview` prints the batch plan and each scheduler command. It writes no
  records and submits nothing. Run it before every real submission.
- `--plan` submits a plan job. It uses `SITE_PLAN_RESOURCES` and
  `SITE_PLAN_WALLTIME`, and the job runs `neurosnake plan` instead of
  `neurosnake run`. The plan job dry-runs with the `--cpus` value of the run, on the
  small plan resources.
- `--prepare-only` stages the scratch tree and skips Snakemake. Use it to check
  staging on a compute node.

## Resources

`--cpus`, `--mem-gb`, `--scratch-gb`, `--gpus`, and `--walltime` fill the
placeholders of the site resource template. Each defaults to its `SITE_*` value.
`--gpu-slots` limits concurrent GPU rules and `--profile DIR` replaces the
Snakemake profile. Without `--profile`, `--gpus` above zero selects
`profiles/singularity/gpu` and zero selects `profiles/singularity/cpu`.

Snakemake uses the scheduler CPU count, minus 2 when that count is above 4.

The Snakemake RAM budget defaults to 95 % of `--mem-gb`. `--snakemake-mem-mb`
sets it explicitly. Without a budget, `neurosnake run` in a job reads the job's
own memory cgroup, then the host total, and uses the smaller value.

### Resource limits

Snakemake 9.10.0 to 9.16.3 (9.11.6 is pinned) does not subtract the resources of
a job that is the only ready job, so `--cores` and `--resources` were not
enforced in pipelines whose jobs become ready one at a time. Three things keep
the limits:

- The workflow repairs the scheduler at parse time and prints
  `NEUROSNAKE_SCHEDULER_RESOURCE_FIX=patched`, or `not_needed` on a Snakemake
  without the defect.
- Before every computing run, `neurosnake run` executes a 30-second workflow of
  sleep jobs with the installed Snakemake and the run's limits (the limits
  canary). More threads, declared memory or GPU jobs at once than the limits
  allow stops the run with `ENV_LIMITS_NOT_ENFORCED` before any pipeline job.
  The record is `limits-canary.json` in the attempt directory.
- A Snakemake whose scheduler accounting cannot be read stops the workflow with
  `ENV_SCHEDULER_LIMITS_UNKNOWN` unless the canary measured enforcement.

Without an explicit budget the RAM budget of a cluster run is 95 % of the
smallest of the job's own memory cgroup limit, the scheduler grant
(`PBS_RESC_MEM`) and the node memory; `--snakemake-mem-mb` overrides it.

With `tckgen.profile: p3_native_union_stop` and MRtrix enabled, `--cpus` must be at least 20 (18 tckgen threads plus the reserve; the local rule is in [Typed CLI](cli.md#plan)); `submit.sh` refuses smaller values before submitting anything.

## Records

Records are written under `output_path/.neurosnake/cluster/`.

Login node, one directory per submission
(`batches/<UTC stamp>-<pid>/`):

- `config.yaml`: the composed study configuration, frozen at submit time;
- `batch_NN.subjects`: the subjects in batch `NN`;
- `batch_NN.job`: the job file the compute node sources;
- `submitted.tsv`: batch, scheduler job id, subject count, and the exact
  scheduler command. A failed submission gets a `FAILED` row;
- the scheduler's own job stdout and stderr files, because `submit.sh` submits
  from this directory;
- `jobs.tsv`: one row per started job with job id, host, scratch path and start
  time, written by the compute node;
- `environment_failures.tsv`: one row per job that ended on an infrastructure
  fault before staging (time, job id, host, code, message). The file exists
  only after such a fault; see [Environment check](#environment-check).

Compute node, one directory per scheduler job (`jobs/<job id>/`):

- `config.effective.yaml`: the configuration the job ran;
- `staging.json`: which input and output roots were staged, and where;
- `logs/`: the Snakemake and launcher logs;
- `provenance/`: source commit, container hashes, launcher context, exit status,
  and scheduler status snapshots;
- `input/`: the staged input, only with `--copy-input-back`.

One file per scheduler job, `copyback_state/<job id>.json`, says whether the
tree in `output_path` is complete; see
[Keeping finished work when a job is stopped](#keeping-finished-work-when-a-job-is-stopped).

Copy-back merges subject outputs into `output_path/<subject>/` and never deletes
existing files. `--no-copy-back` keeps the results in scratch. `--no-provenance`
skips provenance; `--require-provenance` fails the job when provenance cannot be
captured.

## Scheduler adapters

- **PBS** (PBS Pro, OpenPBS, and Torque through the resource template) is the
  tested adapter. The site file sets the resource template, for example
  `select=1:ncpus={cpus}:mem={mem_gb}gb:scratch_local={scratch_gb}gb`.
- **Slurm** is experimental. It is tested only with a fake `sbatch`
  (`Test/cluster/fakes/sbatch`). It has not run on a Slurm cluster.

## Hooks

A hook prepares one subject inside the job. With a hook, the job does not copy
the subject folders; the hook reads the persistent subject folder (`SRC`) and
writes the staged subject into scratch (`DST`). Select it with `--hook NAME` for `cluster/hooks/NAME.sh`, or with
`--hook PATH`. Pass values to it with `--hook-env KEY=VALUE`, repeated as
needed. Without a hook, the job copies the subject folder as it is.

See [Cluster data hooks](cluster-hooks.md) for the contract, the shipped hooks,
and the checker.

## Environment check

The interpreter, the containers, the licence and the mask directories of a
cluster job usually lie on network storage. A storage fault (a stale NFS file
handle, an I/O error, a mount that does not answer) says nothing about the data
or the method, and it often clears within seconds. Before anything is staged,
`job.sh` therefore checks that the environment can be read:

1. It runs `site_activate` and starts the interpreter (`python -c pass`).
2. It reads the study configuration, then one byte of every configured
   container image, the FreeSurfer licence, the mask, template and brain-mask
   directories, the input root, each selected subject folder, the checkout,
   the site file and the hook (`neurosnake.environment_check`). A directory is
   listed and one file in it is read. Each probe has a time limit, because a
   dead mount blocks instead of failing.

A step that fails with a storage fault is tried again. The job file sets the
bounds: `ENVIRONMENT_CHECK_ATTEMPTS` (default 4), `ENVIRONMENT_CHECK_WAIT`
(default 5 seconds between attempts) and `ENVIRONMENT_CHECK_TIMEOUT` (default
20 seconds per probe). `submit.sh` has no flags for them; the defaults apply
unless a wrapper writes the keys.

| Outcome | Code | Exit status | What to do |
|---|---|---|---|
| The interpreter did not start after the last attempt | `ENV_INTERPRETER_UNAVAILABLE` | 75 | Submit the same job again. |
| A path did not answer after the last attempt | `ENV_STORAGE_UNAVAILABLE` | 75 | Submit the same job again. |
| Permission refused on a path | `ENV_PATH_UNREADABLE` | 2 | Fix the permissions; waiting does not help. |
| A path does not exist | none here | 2 | The staging preflight that follows names the configuration key. |

Exit status 75 means an infrastructure fault: nothing was staged or computed,
and the failure class printed with the error is `environment (retriable
infrastructure fault)`. Each such job appends one row to
`batches/<stamp>/environment_failures.tsv`, so a submitter can find the batches
to submit again. If the same batch fails this way repeatedly, the storage or
the environment needs the site's administrator.

A fault that clears is reported and the job continues:
`Environment recovered: the interpreter started on attempt N`, or
`NEUROSNAKE_ENVIRONMENT_CHECK=pass ... recovered=<path label>`.

`neurosnake validate`, `plan` and `run` make the same path check before they
read the inputs, unless `--static` or `--static-validation` is given. The
bounds are `NEUROSNAKE_ENVIRONMENT_CHECK_ATTEMPTS` and
`NEUROSNAKE_ENVIRONMENT_CHECK_WAIT`; the command exits 75 for a fault that
stays.

## Checking a cohort before submitting

`job.sh` audits the raw inputs of every selected subject before staging, for
plan, run and resume jobs with the custom raw layout and a configured
`dwi_preprocessing.phase_pair`. `--no-input-audit` skips this (job-file key
`INPUT_AUDIT=0`). When a hook still has to build the phase files, the audit
before staging is skipped with a log line and `neurosnake run` audits the
staged inputs at preflight instead; the rule below is the same there.

### Subjects that cannot be processed

A subject whose own input makes it unprocessable (unequal phase-encoding
series, a qform that is a real conflict, no b=0 volume, and the other
per-subject input codes listed in
[Command-line interface](cli.md#subjects-that-cannot-be-processed)) is
**skipped; the job continues with the other subjects**. The subject is not
staged and nothing is computed for it. Nothing is repaired and no volume is
dropped. The job log holds, for every skipped subject:

```text
WARNING [INPUT_PHASE_VOLUME_MISMATCH] subject sub-07 is skipped: <finding>. Measured: AP=98 PA=97. Rule: decision D3: a subject whose two phase-encoding series differ in length is excluded; nothing is repaired and no volume is dropped.
NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=sub-07 class=input detected_at=job_start
```

and, as its last line, `NEUROSNAKE_SKIP_SUMMARY processed=N skipped=M`.
`grep NEUROSNAKE_SUBJECT_SKIPPED` over the job logs lists every exclusion.
The same facts are written to `OUTPUT/.neurosnake/skipped_subjects.json`
before staging, directly in the persistent output root; see
[Outputs, provenance, and QC](provenance-qc.md#skipped-subjects).

| Situation | Exit status | Compute |
|---|---|---|
| Some subjects skipped, the others ran | 0 | The others. |
| No subject left (also a one-subject job whose subject is unfit) | 65, `COHORT_NO_SUBJECT_LEFT` | None; nothing is staged. The record is already in the output root. |
| `--fail-on-skip` and a subject was skipped | 65, `COHORT_SUBJECT_SKIPPED` | The others ran and were copied back. |
| A skip and a failed run | The status of the run | As for any failed run. |

Exit status 65 is not 75: it is a property of the data, so submitting the same
job again gives the same result. `--fail-on-skip` (job-file key
`FAIL_ON_SKIP=1`) is for campaigns whose subject list must be processed
completely.

Not skipped; the job stops with exit status 2 and the table of findings, as
before: a missing subject directory or file (a wrong path or a storage fault
cannot be told apart from a missing file), a cohort-level finding
(`COHORT_*`) among the subjects that remain, and a subject with any finding
outside the list. Failures of the classes `environment`, `scheduler`,
`scientific_contract`, `resource` and `configuration` are never skipped.

Subject identifiers: the WARNING line and the record name the subject as it is
selected, as every job log already does. Both stay on the cluster next to the
data. Do not copy them off the cluster for a clinical cohort; use the audit's
`--aggregate-only` for anything that leaves it
(see [Clinical data risks](clinical-data-risks.md)).

Audit the whole cohort once before the first submission, so that a subject
that cannot run is never submitted:

```bash
python -I workflow/lib/neurosnake/input_audit.py \
    --input-dir /data/study/input --all --phase-pair LR RL \
    --tsv input_audit.tsv --json input_audit.json --report-only
```

The script needs only the Python standard library and reads headers, gradient
tables and sidecars. With nibabel installed it also gives the exact verdict of
the grid policy on each header. See
[Inputs and providers](inputs.md#cohort-validation) for the checks and
[Troubleshooting](troubleshooting.md#phase-encoding-series-differ-in-length)
for the findings.

## Keeping finished work when a job is stopped

A job keeps its results in scratch until copy-back. Four mechanisms protect
them when the job ends early.

| Mechanism | Setting | Default | Effect |
|---|---|---|---|
| Incremental copy-back | `--incremental-copyback-minutes N` (job-file key `INCREMENTAL_COPYBACK_MINUTES`) | 30 | While NeuroSnake runs, the declared outputs of finished Snakemake jobs are copied to `output_path`. Outputs of running jobs are never copied, and an output that is being recomputed waits until its job finishes. `0` disables. |
| Run deadline | `SITE_RUN_DEADLINE_RESERVE` in the site file | `02:00:00` | NeuroSnake is stopped this long before the wall time, so the final copy-back runs. See [Wall-time expiry and recovery](#wall-time-expiry-and-recovery). |
| Signal forwarding | none | on | A scheduler signal (`SIGTERM`) reaches NeuroSnake as a graceful stop: Snakemake stops its jobs, the attempt is recorded as interrupted, and copy-back starts. |
| Copy-back state | none | on | One record per job says how far the copy got. |

Incremental copy-back needs the rsync backend and a full copy-back: it is off
with `--copy-back-backend cp`, with `--copy-back-dirs`, with `--no-copy-back`,
and for plan, prepare and touch-only jobs. The total amount written is about
that of the final copy alone, spread over the run. The grace period a
scheduler gives after its signal is short, so the incremental copies are what
survives a hard stop.

`output_path/.neurosnake/cluster/copyback_state/<job id>.json` holds the state:

| `state` | Meaning |
|---|---|
| `incremental` | Only outputs of finished jobs were copied; the job did not reach its final copy-back. |
| `final_copy_in_progress`, `interrupted` | The final copy did not finish; treat the tree as partial. |
| `complete` | The run succeeded and everything was copied. |
| `complete_run_failed` | Everything was copied; at least one Snakemake job failed. |
| `complete_run_stopped` | Everything was copied; the run was stopped by the deadline or by a signal (`stop_reason`). |

A tree without a record was not written by a job of this version, or copy-back
was disabled.

### Resuming after a stop

Weighted tractography evidence (FSL ProbtrackX receipts, P3 attestations and
seals, weighted target parcellations) records absolute paths of the job that
produced it. Scratch paths differ between jobs, so this evidence cannot move
into another job, and seeding a tree that contains it is refused. Everything
before tractography can be reused:

```bash
cluster/submit.sh --config /data/study/neurosnake.yaml --subjects sub-01 \
  --resume-from /data/study/output --seed-scope pre_tractography
```

This seeds preprocessing, registration, BedpostX, FOD and 5TT, QC and
provenance and leaves out `fsl_tract`, `mrtrix_tract_st`, `mrtrix_tract_ct`,
`mrtrix_traversal_st` and `target_parcellation`; the job then recomputes
tractography and target parcellation. As with every resume, the job first
touches the seeded outputs and then runs. Read the job table at the start of
the Snakemake log: only tractography, post-analysis, parcellation and QC jobs
may appear.

## Wall-time expiry and recovery

If the scheduler ends a job:

1. keep the job's records under `.neurosnake/cluster/jobs/<job id>/` and the
   scheduler log;
2. check the copied outputs and the logs before resuming;
3. resume with `--resume-from` on the output tree, optionally limited with
   `--seed-dirs`;
4. for a cohort, resubmit smaller batches with `--batch-size`.

Check log growth and the active rule before resubmitting. Repeated blind
resubmission hides a stuck job.

The scheduler kills the whole job at its wall time, before any copy-back. To
keep the results, `job.sh` stops NeuroSnake a reserve before the wall time:

- It sends `SIGTERM` to `neurosnake run`. Snakemake stops its running jobs, and
  the attempt is recorded as `interrupted`. Copy-back then runs as after a
  failed run, and the job exits non-zero.
- Snakemake runs in its own process group. Anything still running after 120 s
  is killed, so no job process writes into the tree during copy-back.
- The reserve is `SITE_RUN_DEADLINE_RESERVE` in the site file (default
  `02:00:00`; `0` turns the deadline off). It counts from the start of
  `job.sh`, so it must cover the copy-back of the output tree.
- The deadline is not armed, with a warning, when the reserve is not shorter
  than the wall time (for example plan jobs), or when the wall time is not
  written as `[D-]HH:MM:SS`. `submit.sh` warns about such a wall time at
  submission.

`provenance/run_deadline.tsv` in the job record says whether the deadline was
armed and reached.

Outputs of jobs that were still running when NeuroSnake stopped are
incomplete; check them before any resume. Sealed weighted tractography outputs
cannot be seeded into a new scratch root, so a resume recomputes them (see
[Resuming after a stop](#resuming-after-a-stop)). Size the wall time for the whole tractography of a batch.

`job.sh` never deletes scratch itself; scratch cleanup is the site's
(`site_cleanup`, or the cluster's own policy). A kill that comes before the
deadline (an earlier scheduler kill, or a reserve too short for the copy-back)
can still leave copy-back incomplete.

## Presets and QC

Study presets are combos in `workflow/configs/combos/`. Select one with
`--combo NAME`. Give each output its
own `--output` directory.

Each copy-back includes `qc/index.html` and every subject's `qc/subject-report/`.
To rebuild the reports from copied outputs without rerunning the pipeline, use
`neurosnake report --output-path <copied output> --rebuild-qc`.

## Cluster-only steps

These steps need a real cluster and are not run by the preview:

- the scheduler submission (`qsub`, `sbatch`);
- `site_activate` and the container runtime on a compute node;
- the scratch directory on the compute node;
- copy-back to the persistent `output_path`.

Tested on PBS. The demo plan and run jobs and one HCP subject (to `--boundary
registered_masks`) have been run end to end. Slurm and GPU jobs are not tested.
