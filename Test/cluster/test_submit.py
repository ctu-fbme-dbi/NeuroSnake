"""cluster/submit.sh: login-node composition, validation, batching and job-file records."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SUBMIT = REPO / "cluster" / "submit.sh"
FAKES = Path(__file__).resolve().parent / "fakes"
DRYRUNS = REPO / "Test" / "dryruns"

sys.path.insert(0, str(DRYRUNS))
import prepare_dryrun_fixtures as fixtures  # noqa: E402

SUBJECTS = ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]

PBS_SITE = """\
SITE_SCHEDULER=pbs
SITE_QUEUE=default
SITE_SUBMIT_ARGS=(-W group_list=mygroup)
SITE_RESOURCES='select=1:ncpus={cpus}:mem={mem_gb}gb:scratch_local={scratch_gb}gb'
SITE_PLAN_RESOURCES='select=1:ncpus=2:mem=8gb:scratch_local=60gb'
SITE_CPUS=4
SITE_MEM_GB=16
SITE_SCRATCH_GB=600
SITE_GPUS=0
SITE_WALLTIME=24:00:00
SITE_PLAN_WALLTIME=00:20:00
SITE_CONTAINER_RUNTIME=singularity
site_activate() { :; }
"""

SLURM_SITE = """\
SITE_SCHEDULER=slurm
SITE_QUEUE=default
SITE_SUBMIT_ARGS=(--account=mygroup)
SITE_RESOURCES='--cpus-per-task={cpus} --mem={mem_gb}G --tmp={scratch_gb}G'
SITE_PLAN_RESOURCES='--cpus-per-task=2 --mem=8G --tmp=60G'
SITE_CPUS=4
SITE_MEM_GB=16
SITE_SCRATCH_GB=600
SITE_GPUS=0
SITE_WALLTIME=24:00:00
SITE_PLAN_WALLTIME=00:20:00
site_activate() { :; }
"""


def build_study(root, subjects=SUBJECTS):
    """Synthetic custom-layout cohort: <root>/input/<subject>/base with AP/PA, T1 and gradients."""
    input_root = root / "input"
    stage = root / "stage"
    for subject in subjects:
        fixtures._write_custom(stage, fixtures.MULTI_BVALS)
        destination = input_root / subject / "base"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stage / "merged" / "base"), str(destination))
        shutil.rmtree(stage)
    (root / "output").mkdir(parents=True, exist_ok=True)
    return input_root, root / "output"


def write_env_overlay(root, input_root, output_root):
    path = root / "study_env.yaml"
    path.write_text(f"input_path: {input_root}\noutput_path: {output_root}\n")
    return path


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "study"
    input_root, output_root = build_study(root)
    home = tmp_path / "home"
    home.mkdir()
    site = tmp_path / "site.sh"
    site.write_text(PBS_SITE)
    return {
        "root": root,
        "input": input_root,
        "output": output_root,
        "home": home,
        "site": site,
        "log": tmp_path / "sched.log",
        "tmp": tmp_path,
    }


def make_env(study):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("SITE_", "PBS_", "SLURM_", "NEUROSNAKE_"))
        and key not in ("TMPDIR", "FAKE_SCHED_LOG", "FAKE_SCHED_STATUS_EXIT")
    }
    env["HOME"] = str(study["home"])
    env["PATH"] = f"{FAKES}{os.pathsep}{os.environ['PATH']}"
    env["FAKE_SCHED_LOG"] = str(study["log"])
    return env


def config_file(study):
    """Study YAML for the --config form: the repo overlays composed onto the synthetic paths."""
    path = study["root"] / "study.yaml"
    env_path = write_env_overlay(study["tmp"], study["input"], study["output"])
    configs = REPO / "workflow" / "configs"
    subprocess.run(
        [
            sys.executable, str(REPO / "workflow" / "scripts" / "compose_config.py"),
            "--output", str(path),
            str(configs / "base.yaml"),
            str(configs / "datasets" / "clinical.yaml"),
            str(env_path),
            str(configs / "resources.yaml"),
            str(configs / "combos" / "thalamus_fsl_only.yaml"),
        ],
        check=True,
        capture_output=True,
    )
    return path


def run_submit(study, *args, env_extra=None):
    env = make_env(study)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [str(SUBMIT), "--site", str(study["site"]), *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def path_with(study, *dirs):
    return os.pathsep.join([*map(str, dirs), make_env(study)["PATH"]])


def write_script(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def record_dirs(study):
    batches = study["output"] / ".neurosnake" / "cluster" / "batches"
    if not batches.is_dir():
        return []
    return sorted(path for path in batches.iterdir() if path.is_dir())


def logged_argv(log):
    if not log.exists():
        return []
    return [line for line in log.read_text().splitlines() if line.strip()]


def sourced(job, expression):
    result = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "$1"; {expression}', "_", str(job)],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def qsub_lines(study):
    """Parse the fake qsub argv log written by fakes/qsub (one JSON array per line)."""
    return [json.loads(line) for line in logged_argv(study["log"])]


def test_preview_writes_nothing_and_prints_one_qsub_per_batch(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "all",
                        "--batch-size", "2", "--preview")

    assert result.returncode == 0, result.stderr
    qsub_plan = [line for line in result.stdout.splitlines() if line.strip().startswith("qsub ")]
    assert len(qsub_plan) == 3
    assert not study["log"].exists()
    assert not (study["output"] / ".neurosnake").exists()


def test_real_submit_writes_records_and_submits_each_batch(study):
    hook = study["tmp"] / "ready_hook.sh"
    hook.write_text("#!/usr/bin/env bash\nexit 0\n")
    hook.chmod(0o755)
    study_yaml = config_file(study)

    result = run_submit(
        study,
        "--config", study_yaml,
        "--subjects", "all",
        "--batch-size", "2",
        "--hook", str(hook),
        "--hook-env", "NOTE=a b,c",
        "--hook-env", "PLAIN=1",
    )

    assert result.returncode == 0, result.stderr
    records = record_dirs(study)
    assert len(records) == 1
    record = records[0]
    assert sorted(path.name for path in record.iterdir()) == [
        "batch_01.job", "batch_01.subjects",
        "batch_02.job", "batch_02.subjects",
        "batch_03.job", "batch_03.subjects",
        "config.yaml", "submitted.tsv",
    ]
    assert (record / "batch_03.subjects").read_text().splitlines() == ["sub-05"]

    frozen = record / "config.yaml"
    job = record / "batch_01.job"
    assert sourced(job, 'printf "%s" "$NEUROSNAKE_CONFIG"') == str(frozen)
    assert sourced(job, 'printf "%s" "$SUBJECTS"') == "sub-01 sub-02"
    assert sourced(job, 'printf "%s" "$MODE"') == "run"
    assert sourced(job, 'printf "%s" "$NEUROSNAKE_SRC"') == str(REPO)
    assert sourced(job, 'printf "%s" "$HOOK"') == str(hook)
    assert sourced(job, 'printf "%s\\n" "${HOOK_ENV[@]}"').splitlines() == ["NOTE=a b,c", "PLAIN=1"]
    assert sourced(job, 'printf "%s" "$STUDY_SHA256"') == hashlib.sha256(study_yaml.read_bytes()).hexdigest()

    submitted = (record / "submitted.tsv").read_text().splitlines()
    assert submitted[0].split("\t") == ["batch", "job_id", "n_subjects", "command"]
    rows = [line.split("\t") for line in submitted[1:]]
    assert [row[:3] for row in rows] == [
        ["batch_01", "1001.fake-server", "2"],
        ["batch_02", "1002.fake-server", "2"],
        ["batch_03", "1003.fake-server", "1"],
    ]

    qsubs = qsub_lines(study)
    assert len(qsubs) == 3
    for index, argv in enumerate(qsubs, start=1):
        assert argv[0] == "qsub"
        assert argv.count("-v") == 1
        assert argv[argv.index("-v") + 1] == f"NEUROSNAKE_JOB_FILE={record / f'batch_{index:02d}.job'}"
        assert argv[-1] == str(REPO / "cluster" / "job.sh")
    assert qsubs[0][qsubs[0].index("-N") + 1] == "neurosnake_study_b01_2s"


def test_batch_plan_splits_five_subjects_by_two_into_three(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "all",
                        "--batch-size", "2", "--preview")

    assert result.returncode == 0, result.stderr
    assert "batch_01 2 subjects: sub-01 sub-02" in result.stdout
    assert "batch_03 1 subjects: sub-05" in result.stdout


def test_random_sample_is_reproducible_and_only_picks_resolving_subjects(study):
    (study["input"] / "sub-02" / "base" / "T1.nii.gz").unlink()
    args = ["--config", config_file(study), "--subjects", "all",
            "--random-sample", "3", "--random-seed", "7", "--preview"]

    first = run_submit(study, *args)
    second = run_submit(study, *args)

    assert first.returncode == 0, first.stderr
    planned = [line for line in first.stdout.splitlines() if line.startswith("batch_")]
    assert planned == [line for line in second.stdout.splitlines() if line.startswith("batch_")]
    chosen = [name for line in planned for name in line.split(":", 1)[1].split()]
    assert "sub-02" not in chosen
    assert len(chosen) == 3


def test_random_sample_with_hook_uses_ready_exit_status(study):
    hook = study["tmp"] / "ready_hook.sh"
    hook.write_text(
        "#!/usr/bin/env bash\n"
        "[[ \"$1\" == --ready ]] || exit 2\n"
        "[[ \"$(basename \"$2\")\" != sub-03 ]]\n"
    )
    hook.chmod(0o755)

    result = run_submit(study, "--config", config_file(study), "--subjects", "all",
                        "--random-sample", "4", "--hook", str(hook), "--preview")

    assert result.returncode == 0, result.stderr
    assert "sub-03" not in result.stdout
    assert "sub-01" in result.stdout


def test_study_digest_is_the_file_as_submitted_not_the_overridden_copy(study):
    study_yaml = config_file(study)
    alternative = study["tmp"] / "alternative-output"

    result = run_submit(
        study,
        "--config", study_yaml,
        "--output", str(alternative),
        "--subjects", "sub-01",
        "--batch-size", "1",
    )

    assert result.returncode == 0, result.stderr
    (record,) = sorted((alternative / ".neurosnake" / "cluster" / "batches").iterdir())
    job = record / "batch_01.job"
    digest = sourced(job, 'printf "%s" "$STUDY_SHA256"')
    assert digest == hashlib.sha256(study_yaml.read_bytes()).hexdigest()
    frozen = record / "config.yaml"
    assert hashlib.sha256(frozen.read_bytes()).hexdigest() != digest


def test_compose_form_has_no_study_digest(study):
    result = run_submit(
        study,
        "--dataset", "clinical",
        "--combo", "thalamus_fsl_only",
        "--env", write_env_overlay(study["tmp"], study["input"], study["output"]),
        "--subjects", "sub-01",
        "--batch-size", "1",
    )

    assert result.returncode == 0, result.stderr
    job = record_dirs(study)[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$STUDY_SHA256"') == ""


def test_compose_form_and_env_as_path(study):
    env_path = write_env_overlay(study["tmp"], study["input"], study["output"])

    result = run_submit(
        study,
        "--dataset", "clinical",
        "--combo", "thalamus_fsl_only",
        "--env", env_path,
        "--subjects", "sub-01",
        "--preview",
    )

    assert result.returncode == 0, result.stderr
    assert "sub-01" in result.stdout


def test_missing_site_names_all_three_locations(study):
    env = make_env(study)
    result = subprocess.run(
        [str(SUBMIT), "--site", str(study["tmp"] / "absent.sh"),
         "--config", str(config_file(study)), "--subjects", "all", "--preview"],
        env=env, capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 2
    assert "NEUROSNAKE_SITE" in result.stderr
    assert ".config/neurosnake/site.sh" in result.stderr
    assert "site file argument" in result.stderr


@pytest.mark.parametrize(
    "args, code",
    [
        (["--boundary", "registered_masks", "--snakemake-args", "--until all"], "EXECUTION_SELECTOR_CONFLICT"),
        (["--snakemake-args", "--until all", "--snakemake-args-json", '["--until", "all"]'],
         "EXPERT_SELECTOR_ENCODING_CONFLICT"),
    ],
)
def test_selector_conflicts_exit_2_without_record(study, args, code):
    result = run_submit(study, "--config", config_file(study), "--subjects", "all", *args)

    assert result.returncode == 2
    assert code in result.stderr
    assert record_dirs(study) == []
    assert not study["log"].exists()


def test_plan_uses_plan_resources_and_walltime(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", "--plan")

    assert result.returncode == 0, result.stderr
    records = record_dirs(study)
    assert len(records) == 1
    assert sourced(records[0] / "batch_01.job", 'printf "%s" "$MODE"') == "plan"
    qsubs = qsub_lines(study)
    assert len(qsubs) == 1
    assert "select=1:ncpus=2:mem=8gb:scratch_local=60gb" in qsubs[0]
    assert "walltime=00:20:00" in qsubs[0]


@pytest.mark.parametrize("extra", [["--plan"], []], ids=["plan", "run"])
def test_job_file_records_the_run_cpus_for_plan_and_run(study, extra):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", "--cpus", "24", *extra)

    assert result.returncode == 0, result.stderr
    job = record_dirs(study)[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$RUN_CPUS"') == "24"


def test_job_file_carries_walltime_for_the_run_deadline(study):
    result = run_submit(
        study, "--config", config_file(study), "--subjects", "sub-01", "--walltime", "47:30:00"
    )

    assert result.returncode == 0, result.stderr
    (record,) = record_dirs(study)
    assert sourced(record / "batch_01.job", 'printf "%s" "$WALLTIME"') == "47:30:00"
    assert sourced(record / "batch_01.job", 'printf "%s" "$RUN_DEADLINE_RESERVE"') == "02:00:00"
    assert "walltime=47:30:00" in qsub_lines(study)[0]
    assert "cannot stop NeuroSnake" not in result.stderr


def test_unreadable_walltime_warns_at_submit(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", "--walltime", "2880")

    assert result.returncode == 0, result.stderr
    assert "walltime 2880 is not [D-]HH:MM:SS" in result.stderr


def test_invalid_site_deadline_reserve_is_rejected_before_submission(study):
    study["site"].write_text(study["site"].read_text() + "SITE_RUN_DEADLINE_RESERVE=soon\n")
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01")

    assert result.returncode != 0
    assert "SITE_RUN_DEADLINE_RESERVE must be" in result.stderr
    assert record_dirs(study) == []
    assert not study["log"].exists()


def test_gpus_without_gpu_placeholder_is_rejected(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", "--gpus", "1")

    assert result.returncode == 2
    assert "{gpus}" in result.stderr
    assert qsub_lines(study) == []


def test_touch_only_without_resume_exits_2(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "all", "--touch-only")

    assert result.returncode == 2
    assert record_dirs(study) == []


def test_resume_maps_to_touch_then_run_with_seed_dir(study):
    seed = study["tmp"] / "prior_output"
    seed.mkdir()

    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01",
                        "--resume-from", seed)

    assert result.returncode == 0, result.stderr
    job = record_dirs(study)[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$MODE"') == "touch_then_run"
    assert sourced(job, 'printf "%s" "$SEED_OUTPUT_DIR"') == str(seed)


def test_slurm_site_builds_sbatch_call(study):
    slurm_site = study["tmp"] / "slurm_site.sh"
    slurm_site.write_text(SLURM_SITE)
    study["site"] = slurm_site

    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", "--cpus", "2")

    assert result.returncode == 0, result.stderr
    rows = logged_argv(study["log"])
    assert len(rows) == 1
    assert '"sbatch"' in rows[0]
    assert '"--parsable"' in rows[0]
    assert '"--cpus-per-task=2"' in rows[0]
    assert '"--time=24:00:00"' in rows[0]
    assert any(item.startswith('"--export=ALL,NEUROSNAKE_JOB_FILE=') for item in rows[0].split(", "))
    assert "2001" in (record_dirs(study)[0] / "submitted.tsv").read_text()


def test_snakemake_ram_budget_defaults_to_95_percent_of_requested_memory(study):
    result = run_submit(
        study, "--config", config_file(study), "--subjects", "sub-01", "--mem-gb", "64"
    )

    assert result.returncode == 0, result.stderr
    (record,) = record_dirs(study)
    assert sourced(record / "batch_01.job", 'printf "%s" "$SNAKEMAKE_MEM_MB"') == str(64 * 1024 * 95 // 100)


def test_explicit_snakemake_mem_mb_wins_over_requested_memory(study):
    result = run_submit(
        study,
        "--config", config_file(study),
        "--subjects", "sub-01",
        "--mem-gb", "64",
        "--snakemake-mem-mb", "2048",
    )

    assert result.returncode == 0, result.stderr
    (record,) = record_dirs(study)
    assert sourced(record / "batch_01.job", 'printf "%s" "$SNAKEMAKE_MEM_MB"') == "2048"


def test_job_file_is_only_v_item_and_path_has_no_comma(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01")

    assert result.returncode == 0, result.stderr
    argv = qsub_lines(study)[0]
    v_values = [argv[i + 1] for i, item in enumerate(argv) if item == "-v"]
    assert len(v_values) == 1
    assert v_values[0].startswith("NEUROSNAKE_JOB_FILE=")
    assert "," not in v_values[0]


def test_scheduler_runs_in_the_batch_record_dir(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01")

    assert result.returncode == 0, result.stderr
    cwd_log = Path(f"{study['log']}.cwd")
    assert cwd_log.read_text().splitlines() == [str(record_dirs(study)[0])]


def test_overrides_are_written_to_frozen_config(study):
    other = study["tmp"] / "other_output"
    other.mkdir()

    result = run_submit(
        study,
        "--config", config_file(study),
        "--subjects", "sub-01",
        "--output", other,
        "--boundary", "registered_masks",
        "--stochastic", "regression",
        "--master-seed", "3",
        "--replicate-id", "rep-1",
        "--scientific-run-id", "run-1",
    )

    assert result.returncode == 0, result.stderr
    records = sorted((other / ".neurosnake" / "cluster" / "batches").iterdir())
    assert len(records) == 1
    frozen = yaml.safe_load((records[0] / "config.yaml").read_text())
    assert frozen["output_path"] == str(other)
    assert frozen["execution_scope"] == {"mode": "boundary", "boundary": "registered_masks"}
    assert frozen["stochastic_control"] == {
        "mode": "regression",
        "master_seed": 3,
        "replicate_id": "rep-1",
        "scientific_run_id": "run-1",
    }
    job = records[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$OUTPUT_DIR"') == str(other)


TRICKY = "a$HOME 'single' \"double\"\nsecond line `tick` \\back"


def test_job_file_round_trips_tricky_values(study):
    result = run_submit(
        study, "--config", config_file(study), "--subjects", "sub-01",
        "--profile", TRICKY,
        "--hook-env", f"NOTE={TRICKY}",
        "--hook-env", "PLAIN=1",
    )

    assert result.returncode == 0, result.stderr
    job = record_dirs(study)[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$SNAKE_PROFILE"') == TRICKY
    items = sourced(job, 'printf "%s\\0" "${HOOK_ENV[@]}"').split("\0")[:-1]
    assert items == [f"NOTE={TRICKY}", "PLAIN=1"]


def test_help_exits_0(study):
    result = run_submit(study, "--help")

    assert result.returncode == 0
    assert result.stdout.startswith("Usage: cluster/submit.sh")


def test_unknown_flag_exits_2(study):
    result = run_submit(study, "--no-such-flag")

    assert result.returncode == 2
    assert "unknown argument: --no-such-flag" in result.stderr


@pytest.mark.parametrize(
    "modes",
    [("--plan", "--prepare-only"), ("--plan", "--touch-only"), ("--prepare-only", "--touch-only")],
)
def test_mutually_exclusive_modes_exit_2(study, modes):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", *modes)

    assert result.returncode == 2
    assert "mutually exclusive" in result.stderr
    assert record_dirs(study) == []


def test_run_control_defaults_reach_the_job_file(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01")

    assert result.returncode == 0, result.stderr
    job = record_dirs(study)[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$INPUT_AUDIT"') == "1"
    assert sourced(job, 'printf "%s" "$INCREMENTAL_COPYBACK_MINUTES"') == "30"
    assert sourced(job, 'printf "%s" "$SEED_OUTPUT_SCOPE"') == "all"
    assert sourced(job, 'printf "%s" "$FAIL_ON_SKIP"') == "0"


def test_fail_on_skip_reaches_the_job_file_and_the_preview(study):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", "--fail-on-skip")

    assert result.returncode == 0, result.stderr
    job = record_dirs(study)[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$FAIL_ON_SKIP"') == "1"

    preview = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", "--fail-on-skip", "--preview")
    assert preview.returncode == 0, preview.stderr
    assert "fail on skip" in preview.stdout.lower()


def test_fail_on_skip_is_documented_in_the_launcher_help(study):
    result = run_submit(study, "--help")

    assert "--fail-on-skip" in result.stdout
    assert "65" in result.stdout


def test_run_control_flags_reach_the_job_file(study):
    seed = study["tmp"] / "prior_output"
    seed.mkdir()

    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01",
                        "--resume-from", seed, "--seed-scope", "pre_tractography",
                        "--no-input-audit", "--incremental-copyback-minutes", "010")

    assert result.returncode == 0, result.stderr
    job = record_dirs(study)[0] / "batch_01.job"
    assert sourced(job, 'printf "%s" "$INPUT_AUDIT"') == "0"
    assert sourced(job, 'printf "%s" "$INCREMENTAL_COPYBACK_MINUTES"') == "10"
    assert sourced(job, 'printf "%s" "$SEED_OUTPUT_SCOPE"') == "pre_tractography"


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--seed-scope", "pre_tractography"], "--seed-scope needs --resume-from"),
        (["--resume-from", "SEED", "--seed-scope", "half"], "--seed-scope must be"),
        (["--resume-from", "SEED", "--seed-scope", "pre_tractography", "--seed-dirs", "eddy"], "mutually exclusive"),
        (["--incremental-copyback-minutes", "soon"], "--incremental-copyback-minutes must be"),
    ],
)
def test_run_control_flags_are_validated_before_any_record(study, flags, message):
    seed = study["tmp"] / "prior_output"
    seed.mkdir()
    flags = [str(seed) if item == "SEED" else item for item in flags]

    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", *flags)

    assert result.returncode == 2
    assert message in result.stderr
    assert record_dirs(study) == []


@pytest.mark.parametrize("flag", [["--seed-dirs", "output/sub-01"], ["--rerun-mrtrix"]])
def test_seed_and_rerun_flags_need_resume_from(study, flag):
    result = run_submit(study, "--config", config_file(study), "--subjects", "sub-01", *flag)

    assert result.returncode == 2
    assert record_dirs(study) == []


def test_second_qsub_failure_records_failed_row_and_stops(study):
    wrapper = study["tmp"] / "qsub_bin"
    wrapper.mkdir()
    write_script(wrapper / "qsub", f"""#!/usr/bin/env bash
set -euo pipefail
source "{FAKES}/fake_common.sh"
counter="$FAKE_SCHED_LOG.calls"
n=$(( $(cat "$counter" 2>/dev/null || echo 0) + 1 ))
printf '%s\\n' "$n" > "$counter"
fake_log_argv qsub "$@"
if (( n == 2 )); then
    echo "qsub: refused" >&2
    exit 1
fi
printf '%s.fake-server\\n' "$(( 1000 + n ))"
""")

    result = run_submit(
        study, "--config", config_file(study), "--subjects", "all", "--batch-size", "2",
        env_extra={"PATH": path_with(study, wrapper)},
    )

    assert result.returncode == 1
    assert "batches submitted: batch_01" in result.stderr
    record = record_dirs(study)[0]
    rows = [line.split("\t") for line in (record / "submitted.tsv").read_text().splitlines()[1:]]
    assert [row[:2] for row in rows] == [["batch_01", "1001.fake-server"], ["batch_02", "FAILED"]]
    assert rows[1][2] == "2"
    assert not (record / "batch_03.job").exists()
    assert len(logged_argv(study["log"])) == 2


def test_two_submissions_in_one_second_do_not_collide(study):
    clock = study["tmp"] / "clock_bin"
    clock.mkdir()
    real_date = shutil.which("date")
    write_script(clock / "date", f"""#!/usr/bin/env bash
if [[ "$1" == -u && "$2" == "+%Y%m%dT%H%M%SZ" ]]; then
    printf '20260101T000000Z\\n'
    exit 0
fi
exec "{real_date}" "$@"
""")
    args = ["--config", config_file(study), "--subjects", "sub-01"]
    env_extra = {"PATH": path_with(study, clock)}

    first = run_submit(study, *args, env_extra=env_extra)
    second = run_submit(study, *args, env_extra=env_extra)

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    names = [path.name for path in record_dirs(study)]
    assert len(names) == 2
    assert all(re.fullmatch(r"20260101T000000Z-\d+", name) for name in names)


def test_preview_leaves_no_temp_dir(study):
    tmpdir = study["tmp"] / "submit_tmp"
    tmpdir.mkdir()

    result = run_submit(study, "--config", config_file(study), "--subjects", "all", "--preview",
                        env_extra={"TMPDIR": str(tmpdir)})

    assert result.returncode == 0, result.stderr
    assert list(tmpdir.iterdir()) == []


def test_ready_hook_sees_validated_config(study):
    hook = study["tmp"] / "ready_capture.sh"
    captured = study["tmp"] / "captured.yaml"
    write_script(hook, f"""#!/usr/bin/env bash
[[ "$1" == --ready ]] || exit 2
cp -- "$NEUROSNAKE_CONFIG" "{captured}"
""")

    result = run_submit(study, "--config", config_file(study), "--subjects", "all",
                        "--random-sample", "2", "--hook", str(hook), "--preview")

    assert result.returncode == 0, result.stderr
    assert yaml.safe_load(captured.read_text())["input_path"] == str(study["input"])
