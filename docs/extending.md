# Extending NeuroSnake

NeuroSnake has no plug-in interface. A new tool or stage is a change to the
tree: a container definition, a rule file, a stage name in two places, an
optional preset, and an optional report stage. This page walks through each
part with `dwi_shell_summary`, a small stage that is in the tree, off by
default, and covered by tests. The stage reads the b-values of the preprocessed
DWI and writes a shell table. It needs no container.

| Part | Files for the worked example |
|---|---|
| Rule file | `workflow/rules_singularity/dwi_shell_summary.smk` |
| Host script | `workflow/scripts/dwi_shell_summary.py` |
| Stage name and targets | `workflow/lib/neurosnake/config.py`, `workflow/NeuroSnake.smk` |
| Example overlay | `docs/examples/dwi_shell_summary.yaml` |
| Report stage | `workflow/lib/neurosnake/stage_qc.py`, `workflow/lib/neurosnake/qc_runlog.py`, `workflow/rules_singularity/validation/subject_qc.smk` |
| Tests | `workflow/scripts/tests/test_dwi_shell_summary.py`, `workflow/scripts/tests/test_stage_qc.py` |

## 1. Container definition

Skip this section when the tool runs in an existing image or on the host.

A tool that needs its own image gets a definition in `profiles/definitions/`,
for example `profiles/definitions/mytool.def`. Build it with the wrapper:

```bash
bash workflow/scripts/build_containers.sh mytool
```

The wrapper writes `profiles/containers/mytool.sif` (set `OUTPUT_DIR` to choose
another directory). Each definition takes its versions as build arguments with pinned defaults
(never `latest`). Add the new definition's arguments to `EXPECTED_ARGUMENTS`
in `Test/docs/test_container_definition_arguments.py`, so the defaults and the
placeholders are checked; `Test/docs/test_pinned_tool_versions.py` rejects a
`latest` default in any definition or build wrapper.

The rules read images by key, so the key must exist in the typed configuration.
`SingularitySettings` in `workflow/lib/neurosnake/config.py` is a strict model:
an unknown key is rejected. Add the field there and a path under the
`singularity:` block of `workflow/configs/config.yaml`.

`dwi_shell_summary` declares no container. A rule that uses one looks like this
(from `workflow/rules_singularity/p_tractography/quant/tensor_fit.smk`):

```python
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    container: config['singularity'].get('mrtrix')
    shell:
        r"""
        source {params.env_file_setter} {threads}
        ...
        """
```

## 2. Rule file

A rule file lives in `workflow/rules_singularity/` and is included from
`workflow/NeuroSnake.smk`. The optional stages are included together, unconditionally;
whether their targets are built is decided in step 3. The worked example
rule:

```python
rule dwi_shell_summary:
    input:
        bvals="{output_path}/{subject}/eddy/dwi_unbiased.bval",
    output:
        tsv="{output_path}/{subject}/dwi_summary/shells.tsv",
        json="{output_path}/{subject}/dwi_summary/shells.json",
    threads: lambda w: get_resource("dwi_shell_summary", "threads", "light", 1)
    resources:
        mem_mb=lambda w, attempt: get_resource("dwi_shell_summary", "mem_mb", "light", 1000) * attempt,
        runtime=lambda w, attempt: get_resource("dwi_shell_summary", "runtime", "light", 5) * attempt,
    script:
        "../scripts/dwi_shell_summary.py"
```

- Wildcards: `{output_path}` and `{subject}` are the usual ones. `subject` is
  constrained by the cohort's subject names. Constraints for `alg`,
  `hemisphere`, `tr_type`, `engine` and `compartment` are set in
  `wildcard_constraints` in `workflow/NeuroSnake.smk`.
- Resources: `get_resource(rule, key, profile, default)` in
  `workflow/rules_singularity/functions.smk` reads, in order, the rule's entry
  under `resources.rules` in the configuration, the profile in
  `workflow/configs/resources.yaml`, and the default given in the call.
- Host scripts use `script:`. The script imports the shared package through
  `neurosnake_bootstrap.add_workflow_lib` (see `workflow/scripts/dwi_shell_summary.py`).
  A rule that runs in a container uses `container:` and `params.env_file_setter`
  as in the snippet above.
- Outputs are the rule's files only. Snakemake pulls in producers of the inputs
  (here the preprocessing rules) automatically.

## 3. Stage switch in the typed configuration

A stage needs two names in the code, and they must agree.

1. The name is listed in `_DIRECT_STAGES` in `workflow/lib/neurosnake/config.py`.
   The typed configuration rejects any other name with `unknown stage`. A
   grouped stage such as `tensor_fit: [fsl, mrtrix]` is listed in `_GROUPED_STAGES`
   instead.
2. `build_all_targets()` in `workflow/NeuroSnake.smk` adds the stage's outputs
   to `CONFIGURED_TARGETS` only when the name is in `ENABLED`:

   ```python
       if "dwi_shell_summary" in ENABLED:
           targets += expand(
               "{output_path}/{subject}/dwi_summary/shells.tsv",
               output_path=output_path,
               subject=samples,
           )
   ```

   The same function also lists the stage's producer in `configured_producers`,
   which feeds the execution-scope record. A stage that reads the preprocessed
   DWI is also added to `DWI_DEPENDENT_NON_TRACTOGRAPHY_STAGES` in the same file.

The stage is then on in a configuration with `enabled_stages` containing
`- dwi_shell_summary`. Tractography stages are not listed here; they are defined
in `WTA_tractography`.

Execution boundaries decide how much of `CONFIGURED_TARGETS` a run builds.
The default boundary, `configured_outputs`, builds all of it, so the stage runs.
A partial boundary (`execution_scope.boundary`) builds the targets that have an
artifact role in `workflow/scripts/execution_scope.py`. The shell table has no
role, so a partial boundary does not build it. Adding a role means a registry
change and a registry version bump, which the worked example does not make.

To check what a configuration builds without running it, use the plan:

```bash
neurosnake plan --config <run config> --overlay docs/examples/dwi_shell_summary.yaml --format json
```

The output has `job_counts`, and `dwi_shell_summary` appears there with one job
per subject.

## 4. Preset and overlay

Presets in `workflow/configs/combos/` are for real analyses. An overlay is a
YAML layer that `neurosnake plan` and `neurosnake run` apply after the other
layers, given with `--overlay FILE` (repeatable). The worked example is
`docs/examples/dwi_shell_summary.yaml`:

```yaml
enabled_stages:
  - preprocess
  - seed_mni2dwi:
      - ants
  # ... the other demo stages, unchanged ...
  - bedpostx_cpu
  - dwi_shell_summary
```

Layers are merged key by key, but a list in a later layer replaces the list in
an earlier one. An overlay therefore repeats the whole `enabled_stages` list of
the preset it is applied to, with the new name added. Other keys need no
repetition.

## 5. Report stage

Each subject report has one section per applicable stage. A stage's section is
built by a function in `workflow/lib/neurosnake/stage_qc.py`:

1. Add the stage to `STAGES` as `id: (label, report section)`.
2. Write a builder and register it in `BUILDERS` in the same file. The builder
   gets a `StageContext` and records:
   - values with `ctx.value(label, value, unit)`,
   - figures with `ctx.figure(name, caption, render)`; the render functions live
     in `workflow/lib/neurosnake/qc_render.py`,
   - checks with `ctx.check(id, status, summary, artifacts)`. A check is `FAIL`
     only for a hard integrity problem, such as a missing product.

   The worked example records values and one check, and no figures:

   ```python
   def _stage_dwi_shell_summary(ctx: StageContext) -> None:
       path = ctx.p("dwi_summary/shells.tsv")
       ...
       if not rows:
           ctx.check("shells", "FAIL", "Shell table dwi_summary/shells.tsv is missing or empty", [ctx.rel(path)])
           return
       for b_value, volumes in rows:
           ctx.value(f"b = {b_value} s/mm²", volumes, "volumes")
   ```

3. Map the rule names to the stage in `STAGE_RULE_PATTERNS` in
   `workflow/lib/neurosnake/qc_runlog.py`, so the run log files the rule under
   the stage.
4. List the stage's inputs in `_qc_compute_stage_inputs` in
   `workflow/rules_singularity/validation/subject_qc.smk`. A stage with no
   inputs gets no `qc_stage` job and no section, so a stage that is off adds
   nothing to the DAG.

The inputs must not widen a partial boundary. The report reads only products the
run builds anyway, so `_qc_compute_stage_inputs` keeps a candidate only when it
is in `planned`, the set of targets of this invocation. A stage input that builds an extra product, or that
changes a producer's command or receipt, is wrong even if it passes tests.

## Failure codes

Every stable error code has a failure class in
`workflow/lib/neurosnake/failure_taxonomy.py`: `configuration`, `input`,
`environment`, `scientific_contract`, `resource` or `scheduler`. A new blocking
code that starts with `INPUT_`, `COHORT_` or `ENV_` must be added to the
registry there with the earliest point where it is detected, the function that
detects it, and the regression test that reproduces the failure it was written
for. `workflow/scripts/tests/test_failure_taxonomy.py` fails until this is
done. A failure met in production therefore leaves behind a check that runs
before the compute and a test that keeps the check alive.

A new `INPUT_` code also needs a decision: does it stop the job, or is the
subject skipped and the job continued? Add it to `SUBJECT_SKIPPABLE` in the
same file only if it is measured on one subject's own data and cannot be
caused by a wrong path or a storage fault, and add its fixture to `UNFIT` in
`workflow/scripts/tests/test_subject_skip.py`; that test fails for a skippable
code without a fixture. Codes of the other classes are never skippable.

## Test it

These are the commands used for the worked example.

```bash
python -m pytest -q -p no:cacheprovider workflow/scripts/tests/test_dwi_shell_summary.py workflow/scripts/tests/test_stage_qc.py
python -m pytest -q -p no:cacheprovider Test/docs
python -m ruff check workflow/scripts/dwi_shell_summary.py workflow/scripts/tests/test_dwi_shell_summary.py
python -m mkdocs build --strict --site-dir /tmp/neurosnake-site
bash Test/dryruns/run_dryrun_matrix.sh --ci --runtime local --run-root /tmp/neurosnake-ci
```

`test_dwi_shell_summary.py` checks the script on synthetic b-values, checks that
the shell rule matches the pipeline's multishell rule, and builds the demo
phantom's DAG with and without the example overlay. `test_stage_qc.py` checks
the report stage. The dry-run matrix needs the `neurosnake` conda environment on
`PATH`. Its job tables stay the same when the stage is off, so the matrix
checks that the stage adds nothing to the other configurations. `--run-root`
must be empty or absent.
