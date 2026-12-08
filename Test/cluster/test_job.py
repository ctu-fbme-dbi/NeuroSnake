"""cluster/job.sh on a synthetic study, with scheduler, container and interpreter stand-ins."""

import csv
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
JOB = REPO / "cluster" / "job.sh"
FAKES = Path(__file__).resolve().parent / "fakes"
CONFIGS = REPO / "workflow" / "configs"
sys.path.insert(0, str(REPO / "Test" / "dryruns"))
import prepare_dryrun_fixtures as fixtures  # noqa: E402

SCHED_ID = "4242.testsched"
JOB_KEY = "4242.testsched"
CONTAINERS = ("ants.sif", "freesurfer.sif", "fsl.sif", "mrtrix_with_fsl.sif")

WRAPPER = """#!{python}
import json
import os
import sys
from pathlib import Path

REAL = {python!r}
args = sys.argv[1:]
if args == ["-c", "import yaml"] and os.environ.get("FAKE_NO_YAML"):
    sys.exit(1)
if args[:3] in (["-m", "neurosnake", "plan"], ["-m", "neurosnake", "run"]):
    keys = ["SEED_OUTPUT_DIR", "TOUCH_THEN_RUN", "PYTHONPATH", "NEUROSNAKE_ENV_VALIDATED", "NEUROSNAKE_STUDY_SHA256"]
    record = {{"argv": args, "env": {{key: os.environ.get(key) for key in keys}}}}
    with open(os.environ["CLI_LOG"], "a") as handle:
        handle.write(json.dumps(record) + "\\n")
    for relative, text in json.loads(os.environ.get("FAKE_CLI_FILES", "[]")):
        target = Path(os.environ["FAKE_CLI_OUTPUT"], relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    Path("logs").mkdir(exist_ok=True)
    Path("logs", "fake.log").write_text("fake run\\n")
    if os.environ.get("FAKE_CLI_SLEEP"):
        import signal
        import time

        def stopped(signum, frame):
            with open(os.environ["CLI_LOG"], "a") as handle:
                handle.write(json.dumps({{"signal": signal.Signals(signum).name}}) + "\\n")
            sys.exit(130)

        signal.signal(signal.SIGTERM, stopped)
        time.sleep(float(os.environ["FAKE_CLI_SLEEP"]))
    sys.exit(int(os.environ.get("FAKE_CLI_STATUS", "0")))
os.execv(REAL, [REAL, *args])
"""

SITE = """\
SITE_SCHEDULER=pbs
SITE_SCRATCH={scratch}
SITE_CONTAINER_RUNTIME=apptainer
site_activate() {{ :; }}
"""

SLURM_SITE = SITE.replace("SITE_SCHEDULER=pbs", "SITE_SCHEDULER=slurm")

RESUME_FILES = {
    "eddy/dwi.txt": "eddy\n",
    "mrtrix_tract_st/tracts.txt": "st\n",
    "mrtrix_tract_ct/tracts.txt": "ct\n",
    "target_parcellation/mrtrix/labels.txt": "mrtrix\n",
    "target_parcellation/fsl/target_manifest.tsv": "path\t/old/site/output/sub-01/target_parcellation/fsl/x.nii.gz\n",
}

HOOK = """\
#!/usr/bin/env bash
set -euo pipefail
[[ "$SUBJECT" != "${FAIL_SUBJECT:-}" ]] || exit 4
printf 'SRC=%s\\nDST=%s\\nSUBJECT=%s\\nNEUROSNAKE_CONFIG=%s\\nNEUROSNAKE_CHECKOUT=%s\\nNEUROSNAKE_SCRATCH=%s\\nNEUROSNAKE_CONTAINER_RUNTIME=%s\\nMARK_VALUE=%s\\n' \\
    "$SRC" "$DST" "$SUBJECT" "$NEUROSNAKE_CONFIG" "$NEUROSNAKE_CHECKOUT" "$NEUROSNAKE_SCRATCH" \\
    "$NEUROSNAKE_CONTAINER_RUNTIME" "$MARK_VALUE" > "$HOOK_DIR/$SUBJECT.env"
printf 'marked\\n' > "$DST/marker.txt"
"""


@pytest.fixture(scope="module")
def fixture_tree(tmp_path_factory):
    return fixtures.build_fixtures(tmp_path_factory.mktemp("synthetic") / "fixtures")


@pytest.fixture
def study(tmp_path, fixture_tree):
    root = tmp_path / "study"
    shutil.copytree(fixture_tree / "custom_multi" / "merged", root / "input" / "sub-01")
    shutil.copytree(fixture_tree / "custom_single" / "merged", root / "input" / "sub-02")
    for name in ("masks", "fsl_templates", "oasis"):
        shutil.copytree(fixture_tree / name, root / name)
    (root / "containers").mkdir()
    for name in CONTAINERS:
        (root / "containers" / name).write_bytes(b"")
    (root / "licence").mkdir()
    (root / "licence" / "license.txt").write_text("synthetic licence\n")

    composed = tmp_path / "composed.yaml"
    subprocess.run(
        [
            sys.executable,
            str(REPO / "workflow" / "scripts" / "compose_config.py"),
            "--output",
            str(composed),
            str(CONFIGS / "base.yaml"),
            str(CONFIGS / "datasets" / "clinical.yaml"),
            str(CONFIGS / "resources.yaml"),
            str(CONFIGS / "combos" / "thalamus.yaml"),
        ],
        check=True,
    )
    config = yaml.safe_load(composed.read_text())
    containers = root / "containers"
    config["input_path"] = str(root / "input")
    config["output_path"] = str(root / "results")
    config["oasis_brain_masks_ants"] = str(root / "oasis")
    config["fsl_templates"] = str(root / "fsl_templates")
    config.setdefault("masks", {})["path"] = str(root / "masks")
    config["singularity"] = {
        "enabled": True,
        "fsl": str(containers / "fsl.sif"),
        "mrtrix": str(containers / "mrtrix_with_fsl.sif"),
        "ants": str(containers / "ants.sif"),
        "synthstrip": str(containers / "freesurfer.sif"),
        "freesurfer": str(containers / "freesurfer.sif"),
        "fs_license": str(root / "licence" / "license.txt"),
    }
    (root / "config").mkdir()
    (root / "config" / "study.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return root


class Job:
    def __init__(self, tmp_path, study):
        self.tmp = tmp_path
        self.study = study
        self.scratch = tmp_path / "scratch"
        self.scratch.mkdir()
        self.output = study / "results"
        self.config = study / "config" / "study.yaml"
        self.jobdir = tmp_path / "jobs"
        self.jobdir.mkdir()
        self.job_file = self.jobdir / "batch_01.job"
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        self.cli_log = tmp_path / "cli.jsonl"
        self.hook_dir = tmp_path / "hook"
        self.hook_dir.mkdir()
        self.site = tmp_path / "site.sh"
        self.site.write_text(SITE.format(scratch=self.scratch))
        apptainer = self.bin / "apptainer"
        apptainer.write_text("#!/usr/bin/env bash\nexit 0\n")
        apptainer.chmod(0o755)
        wrapper = self.bin / "neurosnake-python"
        wrapper.write_text(WRAPPER.format(python=sys.executable))
        wrapper.chmod(0o755)
        self.hook = tmp_path / "hook.sh"
        self.hook.write_text(HOOK)
        self.hook.chmod(0o755)

    def write_job(self, values):
        lines = []
        for key, value in values.items():
            if isinstance(value, list):
                items = " ".join(shlex.quote(item) for item in value)
                lines.append(f"{key}=({items})")
            else:
                lines.append(f"{key}={shlex.quote(str(value))}")
        self.job_file.write_text("\n".join(lines) + "\n")

    def cli_calls(self):
        if not self.cli_log.exists():
            return []
        return [json.loads(line) for line in self.cli_log.read_text().splitlines()]

    def run(self, mode="prepare", job=None, env=None, background=False):
        values = {
            "NEUROSNAKE_SRC": str(REPO),
            "NEUROSNAKE_SITE": str(self.site),
            "NEUROSNAKE_CONFIG": str(self.config),
            "SUBJECTS": "sub-01 sub-02",
            "OUTPUT_DIR": str(self.output),
            "MODE": mode,
            # sub-01 and sub-02 differ in shell mode, which the audit refuses; it has its own tests below.
            "INPUT_AUDIT": "0",
        }
        values.update(job or {})
        self.write_job(values)
        base_env = {
            "PATH": os.pathsep.join(
                [str(self.bin), str(FAKES), str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin"]
            ),
            "HOME": str(self.tmp),
            "LANG": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NEUROSNAKE_PYTHON": str(self.bin / "neurosnake-python"),
            "PBS_JOBID": SCHED_ID,
            "PBS_NCPUS": "8",
            "FAKE_SCHED_LOG": str(self.tmp / "sched.log"),
            "CLI_LOG": str(self.cli_log),
            "HOOK_DIR": str(self.hook_dir),
            "FAKE_CLI_STATUS": "0",
            "NEUROSNAKE_JOB_FILE": str(self.job_file),
        }
        base_env.update(env or {})
        if background:
            return subprocess.Popen(
                ["bash", str(JOB)], env=base_env, cwd=str(self.tmp),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
        return subprocess.run(
            ["bash", str(JOB)],
            env=base_env,
            cwd=str(self.tmp),
            capture_output=True,
            text=True,
            timeout=600,
        )

    def record(self):
        return self.output / ".neurosnake" / "cluster" / "jobs" / JOB_KEY


@pytest.fixture
def job(tmp_path, study):
    return Job(tmp_path, study)


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


def absolute_leaves(node):
    if isinstance(node, dict):
        for child in node.values():
            yield from absolute_leaves(child)
    elif isinstance(node, list):
        for child in node:
            yield from absolute_leaves(child)
    elif isinstance(node, str) and node.startswith("/"):
        yield node


def test_prepare_stages_tree_and_leaves_study_untouched(job):
    before = snapshot(job.study)

    result = job.run(mode="prepare")

    assert result.returncode == 0, result.stderr
    after = snapshot(job.study)
    for relative, stat in before.items():
        assert after.get(relative) == stat, relative
    created = set(after) - set(before)
    assert created
    assert all(path.startswith("results/.neurosnake/cluster/") for path in created)

    scratch = job.scratch
    assert (scratch / "NeuroSnake/workflow/configs/_effective.yaml").is_file()
    assert (scratch / "Data/input/sub-01/base/T1.nii.gz").is_file()
    assert (scratch / "Data/input/sub-02/base/T1.nii.gz").is_file()
    assert not (scratch / "NeuroSnake/profiles/containers/fsl.sif").exists()

    config = yaml.safe_load((scratch / "NeuroSnake/workflow/configs/_effective.yaml").read_text())
    assert config["runtime"]["mode"] == "cluster"
    assert config["input_path"] == str(scratch / "Data/input")
    assert config["output_path"] == str(scratch / "Data/output")
    assert config["masks"]["path"] == str(scratch / "Data/masks")
    images = {key: value for key, value in config["singularity"].items() if str(value).endswith(".sif")}
    assert images and all(not value.startswith(str(scratch)) for value in images.values())
    assert config["pipeline_settings"]["subjects"] == ["sub-01", "sub-02"]
    leaves = [leaf for leaf in absolute_leaves(config) if not leaf.endswith(".sif")]
    assert leaves
    assert all(leaf.startswith(str(scratch) + "/") for leaf in leaves), leaves

    jobs_tsv = job.jobdir / "jobs.tsv"
    rows = [line.split("\t") for line in jobs_tsv.read_text().splitlines()]
    assert len(rows) == 1
    job_id, host, scratch_recorded, utc = rows[0]
    assert job_id == SCHED_ID
    assert scratch_recorded == str(scratch)
    assert utc.endswith("Z")
    assert host


def test_provenance_uses_scheduler_neutral_names(job):
    result = job.run(mode="prepare")

    assert result.returncode == 0, result.stderr
    provenance = job.record() / "provenance"
    names = {path.name for path in provenance.iterdir()}
    assert {
        "launcher_context.tsv",
        "scheduler_status.start.txt",
        "scheduler_status.near_final.txt",
        "scheduler_environment.txt",
        "container_sha256.tsv",
        "config.effective.yaml",
    } <= names
    assert not [name for name in names if name.startswith("pbs_")]
    with (provenance / "launcher_context.tsv").open() as handle:
        context = {row["field"]: row["value"] for row in csv.DictReader(handle, delimiter="\t")}
    assert context["job_id"] == SCHED_ID
    assert context["scheduler"] == "pbs"
    assert context["hook"] == ""
    assert context["mode"] == "prepare"
    assert context["config"] == str(job.config)
    assert context["output_dir"] == str(job.output)
    containers = (provenance / "container_sha256.tsv").read_text()
    assert "\tok\t" in containers
    assert "fsl.sif" in containers
    assert f"PBS_JOBID={SCHED_ID}" in (provenance / "scheduler_environment.txt").read_text()


@pytest.mark.parametrize(
    "mode, command, extra",
    [
        ("plan", "plan", []),
        ("run", "run", []),
        ("touch", "run", ["--touch"]),
        ("touch_then_run", "run", ["--touch-then-run"]),
    ],
)
def test_cli_argv_and_environment(job, mode, command, extra):
    result = job.run(mode=mode)

    assert result.returncode == 0, result.stderr
    calls = job.cli_calls()
    assert len(calls) == 1
    scratch = job.scratch
    assert calls[0]["argv"] == [
        "-m",
        "neurosnake",
        command,
        "--project-root",
        str(scratch / "NeuroSnake"),
        "--config",
        str(scratch / "NeuroSnake/workflow/configs/_effective.yaml"),
        "--profile",
        str(scratch / "NeuroSnake/profiles/singularity/cpu"),
        "--cores",
        "6",
        "--allow-expert-snakemake-args",
        *extra,
    ]
    assert calls[0]["env"]["NEUROSNAKE_ENV_VALIDATED"] == "1"
    assert calls[0]["env"]["PYTHONPATH"] == str(scratch / "NeuroSnake/workflow/lib")


@pytest.mark.parametrize(
    "mode, run_cpus, scheduler_cpus, cores",
    [
        ("plan", "24", "4", "22"),
        ("run", "24", "4", "4"),
        ("plan", "", "4", "4"),
        ("plan", "0", "4", "4"),
        ("plan", "many", "4", "4"),
    ],
)
def test_plan_dry_run_uses_the_run_cpus(job, mode, run_cpus, scheduler_cpus, cores):
    values = {"RUN_CPUS": run_cpus} if run_cpus else {}
    result = job.run(mode=mode, job=values, env={"PBS_NCPUS": scheduler_cpus})

    assert result.returncode == 0, result.stderr
    argv = job.cli_calls()[0]["argv"]
    assert argv[argv.index("--cores") + 1] == cores


def test_study_digest_reaches_the_cli_from_the_job_file(job):
    digest = "ef" * 32

    result = job.run(mode="run", job={"STUDY_SHA256": digest})

    assert result.returncode == 0, result.stderr
    assert job.cli_calls()[0]["env"]["NEUROSNAKE_STUDY_SHA256"] == digest


def test_study_digest_is_empty_when_the_job_file_has_none(job):
    result = job.run(mode="run")

    assert result.returncode == 0, result.stderr
    assert job.cli_calls()[0]["env"]["NEUROSNAKE_STUDY_SHA256"] == ""


def test_seed_variable_is_hidden_from_cli(job, tmp_path):
    seed = tmp_path / "seed"
    (seed / "sub-01").mkdir(parents=True)

    result = job.run(
        mode="touch_then_run",
        job={"SEED_OUTPUT_DIR": str(seed)},
        env={"SEED_OUTPUT_DIR": str(seed)},
    )

    assert result.returncode == 0, result.stderr
    assert (job.scratch / "Data/output/sub-01").is_dir()
    calls = job.cli_calls()
    assert len(calls) == 1
    assert calls[0]["argv"][-1] == "--touch-then-run"
    assert calls[0]["env"]["SEED_OUTPUT_DIR"] is None
    assert calls[0]["env"]["TOUCH_THEN_RUN"] is None


def test_hook_runs_per_subject_with_environment(job):
    result = job.run(mode="prepare", job={"HOOK": str(job.hook), "HOOK_ENV": ["MARK_VALUE=blue"]})

    assert result.returncode == 0, result.stderr
    input_dir = job.scratch / "Data/input"
    assert not (input_dir / "sub-01/base").exists()
    for subject in ("sub-01", "sub-02"):
        assert (input_dir / subject / "marker.txt").read_text() == "marked\n"
    recorded = dict(
        line.split("=", 1)
        for line in (job.hook_dir / "sub-01.env").read_text().splitlines()
    )
    assert recorded["SRC"] == str(job.study / "input" / "sub-01")
    assert recorded["DST"] == str(input_dir / "sub-01")
    assert recorded["SUBJECT"] == "sub-01"
    assert recorded["NEUROSNAKE_CONFIG"] == str(job.scratch / "NeuroSnake/workflow/configs/_effective.yaml")
    assert recorded["NEUROSNAKE_CHECKOUT"] == str(job.scratch / "NeuroSnake")
    assert recorded["NEUROSNAKE_SCRATCH"] == str(job.scratch)
    assert recorded["NEUROSNAKE_CONTAINER_RUNTIME"] == "apptainer"
    assert recorded["MARK_VALUE"] == "blue"


def test_failing_hook_names_subject_and_hook(job):
    result = job.run(
        mode="prepare",
        job={"HOOK": str(job.hook), "HOOK_ENV": ["MARK_VALUE=x"]},
        env={"FAIL_SUBJECT": "sub-02"},
    )

    assert result.returncode != 0
    assert "sub-02" in result.stderr
    assert job.hook.name in result.stderr


def test_copy_back_keeps_logs_and_provenance_on_cli_failure(job):
    result = job.run(mode="run", env={"FAKE_CLI_STATUS": "3"})

    assert result.returncode == 3, result.stderr
    assert (job.record() / "logs" / "fake.log").is_file()
    assert (job.record() / "provenance" / "launcher_context.tsv").is_file()
    exit_record = (job.record() / "provenance" / "launcher_exit.tsv").read_text()
    assert "scientific_exit_status\t3" in exit_record


def test_run_deadline_stops_cli_and_still_copies_back(job):
    """Walltime minus the reserve: job.sh stops the CLI with SIGTERM and copies back before the scheduler kill."""
    result = job.run(
        mode="run",
        job={"WALLTIME": "00:00:20", "RUN_DEADLINE_RESERVE": "00:00:02"},
        env={
            "FAKE_CLI_SLEEP": "120",
            "FAKE_CLI_FILES": json.dumps([["sub-01/done/result.txt", "kept\n"]]),
            "FAKE_CLI_OUTPUT": str(job.scratch / "Data" / "output"),
        },
    )

    assert result.returncode == 130, result.stderr
    assert {"signal": "SIGTERM"} in job.cli_calls()
    assert "run deadline reached" in result.stderr
    assert (job.output / "sub-01" / "done" / "result.txt").read_text() == "kept\n"
    assert (job.record() / "logs" / "fake.log").is_file()
    deadline = (job.record() / "provenance" / "run_deadline.tsv").read_text()
    assert "walltime_seconds\t20\n" in deadline
    assert "reserve_seconds\t2\n" in deadline
    assert "reached\tyes\n" in deadline
    assert "stop_reason\trun_deadline\n" in deadline
    state = json.loads((job.output / ".neurosnake/cluster/copyback_state" / f"{JOB_KEY}.json").read_text())
    assert state["state"] == "complete_run_stopped" and state["stop_reason"] == "run_deadline"


def test_run_deadline_not_armed_when_reserve_exceeds_walltime(job):
    result = job.run(
        mode="run",
        job={"WALLTIME": "00:00:02", "RUN_DEADLINE_RESERVE": "01:00:00"},
        env={"FAKE_CLI_SLEEP": "3"},
    )

    assert result.returncode == 0, result.stderr
    assert {"signal": "SIGTERM"} not in job.cli_calls()
    assert "run deadline not armed" in result.stderr
    deadline = (job.record() / "provenance" / "run_deadline.tsv").read_text()
    assert "reached\tno\n" in deadline


def test_unreadable_walltime_warns_and_runs_without_deadline(job):
    result = job.run(mode="run", job={"WALLTIME": "2-12"})

    assert result.returncode == 0, result.stderr
    assert "run deadline not armed: cannot read walltime 2-12" in result.stderr


def test_preflight_failure_exits_2_without_touching_scratch_or_output(job, study):
    broken = study / "config" / "broken.yaml"
    config = yaml.safe_load(job.config.read_text())
    config["masks"]["path"] = str(study / "missing_masks")
    broken.write_text(yaml.safe_dump(config, sort_keys=False))

    result = job.run(mode="prepare", job={"NEUROSNAKE_CONFIG": str(broken)})

    assert result.returncode == 2, result.stderr
    assert not (job.scratch / "NeuroSnake").exists()
    assert not job.output.exists()


def test_interpreter_without_yaml_is_named(job):
    result = job.run(mode="prepare", env={"FAKE_NO_YAML": "1"})

    assert result.returncode == 1
    assert "neurosnake-python" in result.stderr
    assert "yaml" in result.stderr


@pytest.mark.parametrize(
    "job_values, env_values",
    [
        ({"MODE": "bogus"}, {}),
        ({"SEED_OUTPUT_DIRS": "fod"}, {}),
        ({"RERUN_MRTRIX_TRACTOGRAPHY": "1"}, {}),
        ({"COPY_BACK_BACKEND": "zip"}, {}),
        ({"REQUIRE_PROVENANCE": "1", "CAPTURE_PROVENANCE": "0"}, {}),
        ({"WALLTIME": "48:00:00", "RUN_DEADLINE_RESERVE": "soon"}, {}),
    ],
)
def test_invalid_job_keys_fail_before_any_mutation(job, job_values, env_values):
    result = job.run(mode="prepare", job=job_values, env=env_values)

    assert result.returncode == 1
    assert not (job.scratch / "NeuroSnake").exists()
    assert not job.output.exists()


def test_no_scheduler_specifics_in_job_script():
    text = JOB.read_text()
    assert not re.search(r"SCRATCHDIR|qsub|PBS_", text, re.IGNORECASE)


def write_tree(root, files):
    for relative, text in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)


def fake_cli_output(job, files):
    return {"FAKE_CLI_OUTPUT": str(job.scratch / "Data/output"), "FAKE_CLI_FILES": json.dumps(files)}


def exit_record(record):
    return (record / "provenance" / "launcher_exit.tsv").read_text()


def launcher_context(record):
    with (record / "provenance" / "launcher_context.tsv").open() as handle:
        return {row["field"]: row["value"] for row in csv.DictReader(handle, delimiter="\t")}


def test_direct_run_uses_unique_job_key(job):
    result = job.run(mode="prepare", env={"PBS_JOBID": ""})

    assert result.returncode == 0, result.stderr
    jobs_root = job.output / ".neurosnake/cluster/jobs"
    keys = [child.name for child in jobs_root.iterdir()]
    assert len(keys) == 1
    assert re.fullmatch(r"direct-\d{8}T\d{6}Z-\d+", keys[0]), keys
    row = (job.jobdir / "jobs.tsv").read_text().split("\t")
    assert row[0] == keys[0]
    assert launcher_context(jobs_root / keys[0])["job_id"] == keys[0]


def test_missing_selected_copy_back_directory_warns_and_copies_the_rest(job):
    result = job.run(
        mode="run",
        job={"COPY_BACK_OUTPUT_DIRS": "eddy"},
        env={"FAKE_CLI_STATUS": "3", **fake_cli_output(job, [["sub-01/eddy/dwi.txt", "e\n"]])},
    )

    assert result.returncode == 3, result.stderr
    assert "sub-02/eddy" in result.stderr
    assert (job.output / "sub-01/eddy/dwi.txt").is_file()
    assert not (job.output / "sub-02").exists()
    assert (job.record() / "logs" / "fake.log").is_file()
    assert (job.record() / "config.effective.yaml").is_file()
    assert "scientific_exit_status\t3" in exit_record(job.record())


def test_copy_back_selection_includes_neurosnake_metadata(job):
    files = [
        ["sub-01/eddy/dwi.txt", "e\n"],
        ["sub-01/mrtrix_tract_st/tracts.tck", "big\n"],
        [".neurosnake/cluster/marker.txt", "m\n"],
    ]
    result = job.run(mode="run", job={"COPY_BACK_OUTPUT_DIRS": "eddy"}, env=fake_cli_output(job, files))

    assert result.returncode == 0, result.stderr
    assert (job.output / "sub-01/eddy/dwi.txt").is_file()
    assert (job.output / ".neurosnake/cluster/marker.txt").is_file()
    assert not (job.output / "sub-01/mrtrix_tract_st").exists()


def test_resume_full_seed_invalidates_mrtrix_and_rebases(job, tmp_path):
    seed = tmp_path / "seed"
    write_tree(seed / "sub-01", RESUME_FILES)

    result = job.run(
        mode="touch_then_run",
        job={"SEED_OUTPUT_DIR": str(seed), "RERUN_MRTRIX_TRACTOGRAPHY": "1"},
    )

    assert result.returncode == 0, result.stderr
    out = job.scratch / "Data/output/sub-01"
    assert (out / "eddy/dwi.txt").is_file()
    assert (out / "target_parcellation/fsl/target_manifest.tsv").is_file()
    for gone in ("mrtrix_tract_st", "mrtrix_tract_ct", "target_parcellation/mrtrix"):
        assert not (out / gone).exists(), gone
    assert "NEUROSNAKE_SEEDED_PATH_REBASE subject=sub-01 files=1 replacements=1" in result.stdout
    manifest = (out / "target_parcellation/fsl/target_manifest.tsv").read_text()
    assert str(out) in manifest
    assert "/old/site" not in manifest
    assert "Invalidated seeded MRtrix output" in result.stdout
    assert job.cli_calls()[0]["argv"][-1] == "--touch-then-run"


def test_refused_rebase_status_propagates_and_skips_cli(job, tmp_path):
    seed = tmp_path / "seed"
    receipt = {"schema_version": "neurosnake.fsl-probtrackx-receipt.v1"}
    write_tree(seed / "sub-01", {"fsl_tract/targets/t/fsl_probtrackx_receipt.json": json.dumps(receipt)})

    result = job.run(mode="touch_then_run", job={"SEED_OUTPUT_DIR": str(seed)})

    assert result.returncode == 2, result.stderr
    assert "NEUROSNAKE_SEEDED_PATH_REBASE_REFUSED" in result.stderr
    assert job.cli_calls() == []
    assert "scientific_exit_status\t2" in exit_record(job.record())


def test_seed_output_dirs_copies_only_selected(job, tmp_path):
    seed = tmp_path / "seed"
    write_tree(seed / "sub-01", {"eddy/dwi.txt": "e\n", "mrtrix_tract_st/tracts.txt": "st\n"})

    result = job.run(mode="prepare", job={"SEED_OUTPUT_DIR": str(seed), "SEED_OUTPUT_DIRS": "eddy"})

    assert result.returncode == 0, result.stderr
    out = job.scratch / "Data/output/sub-01"
    assert sorted(child.name for child in out.iterdir()) == ["eddy"]
    assert (out / "eddy/dwi.txt").is_file()


def test_required_provenance_failure_exits_70_after_successful_cli(job):
    result = job.run(mode="run", job={"REQUIRE_PROVENANCE": "1", "PROVENANCE_CONTAINERS": "absent.sif"})

    assert result.returncode == 70, result.stderr
    assert len(job.cli_calls()) == 1
    errors = (job.record() / "provenance" / "capture_errors.tsv").read_text()
    assert "absent.sif" in errors
    record = exit_record(job.record())
    assert "scientific_exit_status\t0" in record
    assert "launcher_exit_status\t70" in record


def test_copy_input_back_stores_staged_input_under_record(job):
    result = job.run(mode="prepare", job={"COPY_INPUT_BACK": "1"})

    assert result.returncode == 0, result.stderr
    staged = job.record() / "input"
    assert (staged / "sub-01/base/T1.nii.gz").is_file()
    assert (staged / "sub-02/base/T1.nii.gz").is_file()


def test_copy_back_disabled_copies_nothing(job):
    result = job.run(mode="run", job={"COPY_BACK": "0", "COPY_INPUT_BACK": "1"})

    assert result.returncode == 0, result.stderr
    assert len(job.cli_calls()) == 1
    assert not job.output.exists()


def test_stochastic_records_are_kept_even_when_copy_back_omits_them(job):
    seed_record = '{"seed": 7}\n'
    files = [["sub-01/mrtrix_tract_st/tracts_rng.json", seed_record], ["sub-01/eddy/dwi.txt", "e\n"]]

    result = job.run(mode="run", job={"COPY_BACK_OUTPUT_DIRS": "eddy"}, env=fake_cli_output(job, files))

    assert result.returncode == 0, result.stderr
    kept = job.record() / "provenance/stochastic_records/sub-01/mrtrix_tract_st/tracts_rng.json"
    assert kept.read_text() == seed_record
    count = job.record() / "provenance/stochastic_record_count.txt"
    assert count.read_text().strip() == "1"
    assert not (job.output / "sub-01/mrtrix_tract_st").exists()


def test_slurm_site_end_to_end(job):
    job.site.write_text(SLURM_SITE.format(scratch=job.scratch))

    result = job.run(
        mode="run",
        env={"PBS_JOBID": "", "SLURM_JOB_ID": "4343", "SLURM_CPUS_PER_TASK": "8"},
    )

    assert result.returncode == 0, result.stderr
    record = job.output / ".neurosnake/cluster/jobs/4343"
    assert (job.jobdir / "jobs.tsv").read_text().split("\t")[0] == "4343"
    context = launcher_context(record)
    assert context["job_id"] == "4343"
    assert context["scheduler"] == "slurm"
    argv = job.cli_calls()[0]["argv"]
    assert argv[argv.index("--cores") + 1] == "6"
    for phase in ("start", "near_final"):
        status = (record / "provenance" / f"scheduler_status.{phase}.txt").read_text()
        assert "JobId=4343" in status
    assert "SLURM_JOB_ID=4343" in (record / "provenance/scheduler_environment.txt").read_text()


# ---- Environment readable, input audit, run control (robustness port) ----

FLAKY_SITE = SITE + """\
site_activate() {{
    local count=0
    [[ ! -f "{counter}" ]] || count="$(cat "{counter}")"
    count=$(( count + 1 ))
    printf '%s\\n' "$count" > "{counter}"
    if (( count <= {failures} )); then
        printf 'conda: Stale file handle\\n' >&2
        return 126
    fi
}}
"""


def flaky_site(job, failures):
    counter = job.tmp / "activations"
    job.site.write_text(FLAKY_SITE.format(scratch=job.scratch, counter=counter, failures=failures))
    return counter


def test_interpreter_that_never_starts_ends_the_job_in_seconds_as_retriable(job):
    """The environment's python answered 'Stale file handle' and the job died unexplained."""
    counter = flaky_site(job, failures=99)
    started = time.monotonic()

    result = job.run(mode="run", job={"ENVIRONMENT_CHECK_ATTEMPTS": "3", "ENVIRONMENT_CHECK_WAIT": "1"})

    assert time.monotonic() - started < 30
    assert result.returncode == 75, result.stderr
    assert counter.read_text().strip() == "3", "bounded retry"
    assert "ERROR [ENV_INTERPRETER_UNAVAILABLE]" in result.stderr
    assert "failure class: environment (retriable infrastructure fault" in result.stderr
    assert job.cli_calls() == []
    assert list(job.scratch.iterdir()) == []
    assert not job.output.exists()
    failures = (job.jobdir / "environment_failures.tsv").read_text().split("\t")
    assert failures[1] == SCHED_ID and failures[3] == "ENV_INTERPRETER_UNAVAILABLE"


def test_interpreter_that_starts_on_a_later_attempt_lets_the_job_run(job):
    flaky_site(job, failures=2)

    result = job.run(mode="run", job={"ENVIRONMENT_CHECK_ATTEMPTS": "4", "ENVIRONMENT_CHECK_WAIT": "0"})

    assert result.returncode == 0, result.stderr
    assert "Environment recovered: the interpreter started on attempt 3" in result.stdout
    assert len(job.cli_calls()) == 1
    assert not (job.jobdir / "environment_failures.tsv").exists()


def test_storage_that_does_not_answer_stops_the_job_before_staging(job, tmp_path):
    """The fake failing path: a licence 'file' that is a FIFO nobody writes to, so reading it never returns."""
    config = yaml.safe_load(job.config.read_text())
    stuck = job.study / "licence" / "stuck"
    os.mkfifo(stuck)
    config["singularity"]["fs_license"] = str(stuck)
    path = tmp_path / "stuck.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    started = time.monotonic()

    result = job.run(
        mode="run",
        job={
            "NEUROSNAKE_CONFIG": str(path), "ENVIRONMENT_CHECK_ATTEMPTS": "2", "ENVIRONMENT_CHECK_WAIT": "1",
            "ENVIRONMENT_CHECK_TIMEOUT": "1",
        },
    )

    assert result.returncode == 75, result.stderr
    assert time.monotonic() - started < 60
    assert "ERROR [ENV_STORAGE_UNAVAILABLE]" in result.stderr
    assert "singularity.fs_license (TIMEOUT" in result.stderr
    assert "NEUROSNAKE_ENVIRONMENT_CHECK=fail" in result.stdout
    assert job.cli_calls() == []
    assert not (job.scratch / "NeuroSnake").exists() and not job.output.exists()
    failures = (job.jobdir / "environment_failures.tsv").read_text()
    assert "ENV_STORAGE_UNAVAILABLE" in failures and SCHED_ID in failures


def test_readable_environment_is_reported_once(job):
    result = job.run(mode="prepare")

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("NEUROSNAKE_ENVIRONMENT_CHECK=pass") == 1


def test_input_audit_stops_the_job_before_anything_is_staged(job):
    """sub-01 is multishell and sub-02 single-shell: one run handles one shell mode."""
    result = job.run(mode="run", job={"INPUT_AUDIT": "1"})

    assert result.returncode == 2, result.stderr
    assert "COHORT_SHELL_MODE_MIXED" in result.stdout
    assert "input audit failed" in result.stderr and "--no-input-audit" in result.stderr
    assert job.cli_calls() == []
    assert not (job.scratch / "NeuroSnake").exists()
    assert not job.output.exists()


def test_input_audit_passes_and_the_job_runs(job):
    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01"})

    assert result.returncode == 0, result.stderr
    assert "Input audit passed for 1 of 1 subject(s)" in result.stdout
    assert len(job.cli_calls()) == 1
    assert "input_audit\t1\n" in (job.record() / "provenance/launcher_context.tsv").read_text()


def test_input_audit_does_not_run_for_prepare(job):
    result = job.run(mode="prepare", job={"INPUT_AUDIT": "1"})

    assert result.returncode == 0, result.stderr
    assert "INPUT_AUDIT_SUMMARY" not in result.stdout


def test_input_audit_runs_for_plan_so_that_the_plan_is_the_plan_of_the_run(job):
    result = job.run(mode="plan", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01"})

    assert result.returncode == 0, result.stderr
    assert "Input audit passed for 1 of 1 subject(s)" in result.stdout
    assert [call["argv"][2] for call in job.cli_calls()] == ["plan"]


def test_input_audit_is_left_to_the_run_preflight_when_a_hook_builds_the_phase_files(job):
    for subject in ("sub-01", "sub-02"):
        base = job.study / "input" / subject / "base"
        for path in list(base.glob("AP.*")):
            path.rename(path.with_name("orig_" + path.name))

    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "HOOK": str(job.hook), "HOOK_ENV": ["MARK_VALUE=x"]})

    assert result.returncode == 0, result.stderr
    assert "Input audit skipped before staging" in result.stdout
    assert len(job.cli_calls()) == 1


# ---- a subject whose own input data are unfit is skipped; the others run (decision D3)

# Synthetic oblique affine: its float32 quaternion qform differs from the sform by 9.9e-4.
AFFINE_NEAR_180 = np.array(
    [[-1.2499096, 0.014658361, -0.0033340848, 90.0],
     [0.014971218, 1.1887329, -0.38625128, -40.0],
     [0.0013587795, 0.38626328, 1.1888225, -80.0],
     [0, 0, 0, 1]]
)


def add_subject(job, name, like="sub-01"):
    shutil.copytree(job.study / "input" / like, job.study / "input" / name)
    return job.study / "input" / name / "base"


def lengthen_reverse_series(base):
    """A raw HCP subject in miniature: AP holds 7 volumes, PA one more (its last volume twice)."""
    image = nib.load(base / "PA.nii.gz")
    data = np.asarray(image.dataobj)
    nib.save(nib.Nifti1Image(np.concatenate([data, data[..., -1:]], axis=3), image.affine), base / "PA.nii.gz")
    for name in ("PA.bval", "PA.bvec"):
        rows = [line.split() for line in (base / name).read_text().splitlines() if line.strip()]
        (base / name).write_text("\n".join(" ".join([*row, row[-1]]) for row in rows) + "\n")


def tilt_near_180_degrees(base):
    """A raw HCP subject in miniature: the qform is only the float32-quaternion encoding of the sform."""
    for phase in ("AP", "PA"):
        image = nib.Nifti1Image(np.asarray(nib.load(base / f"{phase}.nii.gz").dataobj), AFFINE_NEAR_180)
        image.set_sform(AFFINE_NEAR_180, 1)
        image.set_qform(AFFINE_NEAR_180, 1)
        nib.save(image, base / f"{phase}.nii.gz")


def skip_index(job):
    return json.loads((job.output / ".neurosnake" / "skipped_subjects.json").read_text())


def staged_subjects(job):
    root = job.scratch / "Data/input"
    return sorted(path.name for path in root.iterdir()) if root.is_dir() else []


@pytest.fixture
def unfit(job):
    """sub-03: a copy of sub-01 whose reverse series is one volume longer."""
    lengthen_reverse_series(add_subject(job, "sub-03"))
    return job


def test_unfit_subject_is_skipped_before_staging_and_the_other_subject_runs(unfit):
    job = unfit
    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01 sub-03"})

    assert result.returncode == 0, result.stderr
    assert "WARNING [INPUT_PHASE_VOLUME_MISMATCH] subject sub-03 is skipped" in result.stdout
    assert "AP=7" in result.stdout and "PA=8" in result.stdout
    assert (
        "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=sub-03 class=input detected_at=job_start"
        in result.stdout
    )
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=1"
    assert "Input audit passed for 1 of 2 subject(s); 1 skipped" in result.stdout

    assert len(job.cli_calls()) == 1
    assert staged_subjects(job) == ["sub-01"], "the skipped subject is never staged"
    effective = yaml.safe_load((job.scratch / "NeuroSnake/workflow/configs/_effective.yaml").read_text())
    assert effective["pipeline_settings"]["subjects"] == ["sub-01"]

    index = skip_index(job)
    assert index["schema_version"] == "neurosnake.skipped-subjects.v1" and index["subjects"] == ["sub-03"]
    (record,) = index["records"]
    assert record["code"] == "INPUT_PHASE_VOLUME_MISMATCH" and record["failure_class"] == "input"
    assert record["measured"]["volume_counts"] == {"AP": 7, "PA": 8}
    assert record["job"] == JOB_KEY and record["mode"] == "run" and record["detected_at"] == "job_start"
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert record["source_commit"] == head
    assert record["timestamp"].endswith("Z")

    context = launcher_context(job.record())
    assert context["subjects"] == "sub-01"
    assert context["requested_subjects"] == "sub-01 sub-03"
    assert context["skipped_before_staging"] == "sub-03"


def test_single_subject_job_whose_subject_is_unfit_exits_65_and_computes_nothing(unfit):
    job = unfit
    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-03"})

    assert result.returncode == 65, result.stderr
    assert "ERROR [COHORT_NO_SUBJECT_LEFT]" in result.stderr
    assert "failure class: input" in result.stderr and "retriable" not in result.stderr
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=sub-03" in result.stdout
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=0 skipped=1"
    assert job.cli_calls() == []
    assert not (job.scratch / "NeuroSnake").exists() and staged_subjects(job) == []
    assert skip_index(job)["subjects"] == ["sub-03"], "the record is in the persistent output root"


def test_fail_on_skip_processes_the_rest_and_exits_65_after_copy_back(unfit):
    job = unfit
    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01 sub-03", "FAIL_ON_SKIP": "1"})

    assert result.returncode == 65, result.stderr
    assert len(job.cli_calls()) == 1
    assert "ERROR [COHORT_SUBJECT_SKIPPED]" in result.stderr
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=1"
    assert (job.record() / "logs" / "fake.log").is_file(), "copy-back ran before the exit"
    assert copyback_state(job)["state"] == "complete"
    assert launcher_context(job.record())["fail_on_skip"] == "1"


def test_a_failed_run_keeps_its_exit_status_when_a_subject_was_skipped(unfit):
    job = unfit
    result = job.run(
        mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01 sub-03", "FAIL_ON_SKIP": "1"},
        env={"FAKE_CLI_STATUS": "5"},
    )

    assert result.returncode == 5, result.stderr
    assert "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=1" in result.stdout


def test_plan_job_skips_the_unfit_subject_and_plans_the_rest(unfit):
    job = unfit
    result = job.run(mode="plan", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01 sub-03"})

    assert result.returncode == 0, result.stderr
    assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_PHASE_VOLUME_MISMATCH subject=sub-03" in result.stdout
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=1"
    assert [call["argv"][2] for call in job.cli_calls()] == ["plan"]
    assert staged_subjects(job) == ["sub-01"]
    assert skip_index(job)["records"][0]["mode"] == "plan"


def test_no_input_audit_means_no_skip_at_job_start(unfit):
    job = unfit
    result = job.run(mode="run", job={"INPUT_AUDIT": "0", "SUBJECTS": "sub-01 sub-03"})

    assert result.returncode == 0, result.stderr
    assert "NEUROSNAKE_SUBJECT_SKIPPED" not in result.stdout
    assert staged_subjects(job) == ["sub-01", "sub-03"], "the run preflight on the staged data decides instead"
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=2 skipped=0"


@pytest.mark.parametrize(
    ("policy", "skipped"),
    [("error", ["sub-03"]), ("accept", [])],
)
def test_precision_class_qform_is_skipped_under_error_and_admitted_under_accept(job, policy, skipped):
    """Decision D2: the raw-HCP overlay sets accept; a dataset without the setting keeps error."""
    tilt_near_180_degrees(add_subject(job, "sub-03"))
    config = yaml.safe_load(job.config.read_text())
    config.setdefault("quality_control", {})["qform_quaternion_precision"] = policy
    job.config.write_text(yaml.safe_dump(config, sort_keys=False))

    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01 sub-03"})

    assert result.returncode == 0, result.stderr
    assert staged_subjects(job) == sorted({"sub-01", "sub-03"} - set(skipped))
    summary = f"NEUROSNAKE_SKIP_SUMMARY processed={2 - len(skipped)} skipped={len(skipped)}"
    assert result.stdout.rstrip().splitlines()[-1] == summary
    if skipped:
        assert "NEUROSNAKE_SUBJECT_SKIPPED code=INPUT_QFORM_SFORM_CONFLICT subject=sub-03" in result.stdout
        (record,) = skip_index(job)["records"]
        assert record["measured"]["relation"] == "quaternion_precision"
        assert 1e-5 < record["measured"]["max_abs_difference"] < 2e-3
    else:
        assert "NEUROSNAKE_SUBJECT_SKIPPED" not in result.stdout
        assert "quaternion_precision" in result.stdout, "the audit table names the admitted header class"
        assert not (job.output / ".neurosnake" / "skipped_subjects.json").exists()


def test_a_finding_that_is_not_per_subject_still_stops_the_whole_job(unfit):
    """sub-02 is single-shell beside multishell sub-01: a cohort finding, with a skippable subject beside it."""
    job = unfit
    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01 sub-02 sub-03"})

    assert result.returncode == 2, result.stderr
    assert "COHORT_SHELL_MODE_MIXED" in result.stderr
    assert "NEUROSNAKE_SUBJECT_SKIPPED" not in result.stdout
    assert job.cli_calls() == []
    assert not job.output.exists(), "a blocked job records no skip"


def skip_event(subject, code="INPUT_QFORM_SFORM_CONFLICT"):
    """What `neurosnake run` writes into the scratch output root when its preflight skips a subject."""
    record = {
        "schema_version": "neurosnake.skipped-subject.v1", "record_id": f"20261205T180000Z-{JOB_KEY}-{subject}-0a1b2c3d",
        "subject": subject, "code": code, "codes": [code], "failure_class": "input", "message": "m",
        "measured": {}, "findings": [], "rule": "r", "detected_at": "run_preflight", "mode": "run",
        "job": JOB_KEY, "source_commit": "abc", "timestamp": "2026-12-05T18:00:00Z",
    }
    return [f".neurosnake/skipped_subjects/{record['record_id']}.json", json.dumps(record)]


def test_subject_skipped_by_the_run_preflight_is_counted_and_its_record_is_copied_back(job):
    """A hook builds the phase files, so only the run preflight on the staged data can audit them."""
    result = job.run(mode="run", env=fake_cli_output(job, [skip_event("sub-02")]))

    assert result.returncode == 0, result.stderr
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=1"
    index = skip_index(job)
    assert index["subjects"] == ["sub-02"], "the merged view is rebuilt in the persistent root after copy-back"
    assert len(list((job.output / ".neurosnake" / "skipped_subjects").glob("*.json"))) == 1


def test_run_preflight_that_leaves_no_subject_ends_the_job_with_65_and_a_copied_record(job):
    result = job.run(
        mode="run", job={"SUBJECTS": "sub-02"},
        env={**fake_cli_output(job, [skip_event("sub-02")]), "FAKE_CLI_STATUS": "65"},
    )

    assert result.returncode == 65, result.stderr
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=0 skipped=1"
    assert skip_index(job)["subjects"] == ["sub-02"]
    assert copyback_state(job)["state"] == "complete_run_failed"


def test_fail_on_skip_also_counts_a_subject_skipped_by_the_run_preflight(job):
    result = job.run(mode="run", job={"FAIL_ON_SKIP": "1"}, env=fake_cli_output(job, [skip_event("sub-02")]))

    assert result.returncode == 65, result.stderr
    assert "ERROR [COHORT_SUBJECT_SKIPPED]" in result.stderr
    assert skip_index(job)["subjects"] == ["sub-02"]


def test_records_of_an_earlier_job_in_the_same_output_root_are_kept(unfit):
    job = unfit
    earlier = skip_event("sub-99", code="INPUT_PHASE_VOLUME_MISMATCH")
    write_tree(job.output, {earlier[0]: earlier[1]})

    result = job.run(mode="run", job={"INPUT_AUDIT": "1", "SUBJECTS": "sub-01 sub-03"})

    assert result.returncode == 0, result.stderr
    assert skip_index(job)["subjects"] == ["sub-03", "sub-99"]
    assert result.stdout.rstrip().splitlines()[-1] == "NEUROSNAKE_SKIP_SUMMARY processed=1 skipped=1"


@pytest.mark.parametrize("value", ["2", "yes please"])
def test_invalid_fail_on_skip_is_rejected_before_any_mutation(job, value):
    result = job.run(mode="run", job={"FAIL_ON_SKIP": value})

    assert result.returncode != 0
    assert "FAIL_ON_SKIP" in result.stderr
    assert job.cli_calls() == [] and not job.output.exists()


def copyback_state(job):
    path = job.output / ".neurosnake/cluster/copyback_state" / f"{JOB_KEY}.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("status, state", [("0", "complete"), ("3", "complete_run_failed")])
def test_copyback_state_says_whether_the_tree_is_complete(job, status, state):
    result = job.run(mode="run", env={"FAKE_CLI_STATUS": status})

    assert result.returncode == int(status), result.stderr
    record = copyback_state(job)
    assert record["schema_version"] == "neurosnake.copyback-state.v1"
    assert (record["state"], record["snakemake_status"], record["stop_reason"]) == (state, int(status), "")


def test_scheduler_signal_stops_the_cli_and_copies_back_what_exists(job):
    """A job stopped by the cluster mid-run must keep what it finished."""
    process = job.run(
        mode="run",
        job={"INCREMENTAL_COPYBACK_MINUTES": "0"},
        env={
            "FAKE_CLI_SLEEP": "120",
            "FAKE_CLI_FILES": json.dumps([["sub-01/done/result.txt", "kept\n"]]),
            "FAKE_CLI_OUTPUT": str(job.scratch / "Data" / "output"),
        },
        background=True,
    )
    deadline = time.monotonic() + 120
    while not job.cli_calls() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert job.cli_calls(), "the CLI did not start"
    time.sleep(1)
    process.send_signal(signal.SIGTERM)
    stdout, stderr = process.communicate(timeout=120)

    assert process.returncode == 130, stderr
    assert {"signal": "SIGTERM"} in job.cli_calls()
    assert "stopping NeuroSnake (scheduler_signal)" in stderr
    assert (job.output / "sub-01/done/result.txt").read_text() == "kept\n"
    record = copyback_state(job)
    assert record["state"] == "complete_run_stopped" and record["stop_reason"] == "scheduler_signal"
    assert "stop_reason\tscheduler_signal\n" in (job.record() / "provenance/run_deadline.tsv").read_text()


def test_finished_outputs_reach_storage_while_the_run_is_still_going(job):
    out = job.scratch / "Data" / "output"
    log = (
        "[Mon Nov 30 15:44:19 2026]\n"
        f"localrule convert:\n    output: {out}/sub-01/mifs/a.mif\n    jobid: 3\n\n"
        "[Mon Nov 30 15:44:20 2026]\n"
        f"localrule tckgen:\n    output: {out}/sub-01/tract/all.tck\n    jobid: 4\n\n"
        "[Mon Nov 30 15:45:00 2026]\nFinished jobid: 3 (Rule: convert)\n"
    )
    files = [
        ["sub-01/mifs/a.mif", "a"],
        ["sub-01/tract/all.tck", "half written"],
        [".neurosnake/attempts/a1/snakemake.log", log],
    ]

    process = job.run(
        mode="run",
        env={
            "FAKE_CLI_SLEEP": "120", "FAKE_CLI_FILES": json.dumps(files), "FAKE_CLI_OUTPUT": str(out),
            "INCREMENTAL_COPYBACK_SECONDS": "1",
        },
        background=True,
    )
    try:
        deadline = time.monotonic() + 120
        copied = job.output / "sub-01/mifs/a.mif"
        while not copied.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        assert copied.read_text() == "a", "the finished output did not reach storage during the run"
        assert not (job.output / "sub-01/tract").exists(), "an unfinished job's output was copied"
        state_file = job.output / ".neurosnake/cluster/copyback_state" / f"{JOB_KEY}.json"
        while not state_file.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        assert copyback_state(job)["state"] == "incremental"
    finally:
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=120)
    assert "Incremental copy-back started" in stdout
    assert "[INCREMENTAL_COPYBACK] finished_jobs=1" in stdout
    assert (job.output / "sub-01/tract/all.tck").exists(), "the final copy-back takes everything"
    assert copyback_state(job)["state"] == "complete_run_stopped"


@pytest.mark.parametrize(
    "values",
    [{"COPY_BACK_OUTPUT_DIRS": "eddy"}, {"COPY_BACK_BACKEND": "cp"}, {"INCREMENTAL_COPYBACK_MINUTES": "0"}],
)
def test_incremental_copyback_is_off_for_selective_cp_or_disabled(job, values):
    result = job.run(mode="run", job=values)

    assert result.returncode == 0, result.stderr
    assert "Incremental copy-back started" not in result.stdout


def test_incremental_copyback_is_off_for_plan(job):
    result = job.run(mode="plan")

    assert result.returncode == 0, result.stderr
    assert "Incremental copy-back started" not in result.stdout


def test_pre_tractography_scope_seeds_everything_before_tractography(job, tmp_path):
    seed = tmp_path / "seed"
    write_tree(seed / "sub-01", {**RESUME_FILES, "fsl_tract/t/x.txt": "f\n", "bedpostx_gpu/m.txt": "b\n",
                                 "mrtrix_traversal_st/x.txt": "t\n", "provenance.json": "{}\n"})

    result = job.run(mode="prepare", job={"SEED_OUTPUT_DIR": str(seed), "SEED_OUTPUT_SCOPE": "pre_tractography"})

    assert result.returncode == 0, result.stderr
    out = job.scratch / "Data/output/sub-01"
    assert sorted(child.name for child in out.iterdir()) == ["bedpostx_gpu", "eddy", "provenance.json"]
    assert "Seeded pre-tractography prior output for sub-01" in result.stdout


@pytest.mark.parametrize(
    "values, message",
    [
        ({"SEED_OUTPUT_SCOPE": "half"}, "SEED_OUTPUT_SCOPE must be"),
        ({"SEED_OUTPUT_SCOPE": "pre_tractography"}, "requires SEED_OUTPUT_DIR"),
        ({"INCREMENTAL_COPYBACK_MINUTES": "soon"}, "INCREMENTAL_COPYBACK_MINUTES must be"),
        ({"ENVIRONMENT_CHECK_ATTEMPTS": "0"}, "ENVIRONMENT_CHECK_ATTEMPTS must be"),
        ({"ENVIRONMENT_CHECK_WAIT": "-1"}, "ENVIRONMENT_CHECK_WAIT must be"),
    ],
)
def test_run_control_values_fail_before_any_mutation(job, values, message):
    result = job.run(mode="run", job=values)

    assert result.returncode == 1
    assert message in result.stderr
    assert list(job.scratch.iterdir()) == [] and not job.output.exists()
