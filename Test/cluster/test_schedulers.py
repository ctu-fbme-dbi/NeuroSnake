"""Scheduler adapters, site loading and resource rendering, driven through bash."""

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CLUSTER = REPO / "cluster"
FAKES = Path(__file__).resolve().parent / "fakes"
LIB = CLUSTER / "lib.sh"

PBS_TEMPLATE = "select=1:ncpus={cpus}:mem={mem_gb}gb:scratch_local={scratch_gb}gb"
TORQUE_TEMPLATE = "nodes=1:ppn={cpus},mem={mem_gb}gb"
SLURM_TEMPLATE = "--cpus-per-task={cpus} --mem={mem_gb}G --tmp={scratch_gb}G"

PBS_SITE = """\
SITE_SCHEDULER=pbs
SITE_QUEUE=default
SITE_SUBMIT_ARGS=(-A 'my project')
SITE_RESOURCES='select=1:ncpus={cpus}:mem={mem_gb}gb:scratch_local={scratch_gb}gb'
"""

SLURM_SITE = """\
SITE_SCHEDULER=slurm
SITE_QUEUE=default
SITE_SUBMIT_ARGS=(-A 'my project')
SITE_RESOURCES='--cpus-per-task={cpus} --mem={mem_gb}G --tmp={scratch_gb}G'
"""


def make_env(home, **extra):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("SITE_", "PBS_", "SLURM_"))
        and key not in ("NEUROSNAKE_SITE", "TMPDIR", "SCRATCHDIR", "FAKE_SCHED_LOG", "FAKE_SCHED_STATUS_EXIT")
    }
    env["HOME"] = str(home)
    env["PATH"] = f"{FAKES}{os.pathsep}{os.environ['PATH']}"
    env.update(extra)
    return env


def run(script, env):
    return subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60
    )


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def logged_argv(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def source_lib():
    return f"source {shlex.quote(str(LIB))}"


def test_render_pbs_template(tmp_path):
    proc = run(
        f'{source_lib()}; cluster_render_resources {shlex.quote(PBS_TEMPLATE)} 4 16 600 0',
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "select=1:ncpus=4:mem=16gb:scratch_local=600gb\n"


def test_render_torque_template(tmp_path):
    proc = run(
        f'{source_lib()}; cluster_render_resources {shlex.quote(TORQUE_TEMPLATE)} 4 16 600 0',
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "nodes=1:ppn=4,mem=16gb\n"


def test_render_slurm_template(tmp_path):
    proc = run(
        f'{source_lib()}; cluster_render_resources {shlex.quote(SLURM_TEMPLATE)} 4 16 600 0',
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "--cpus-per-task=4 --mem=16G --tmp=600G\n"


def test_render_substitutes_gpus(tmp_path):
    proc = run(
        f'{source_lib()}; cluster_render_resources "ngpus={{gpus}}" 4 16 600 2',
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "ngpus=2\n"


def test_render_leftover_placeholder_fails(tmp_path):
    proc = run(
        f'{source_lib()}; cluster_render_resources "ncpus={{cpus}}:gpu={{gpu_model}}" 4 16 600 0',
        make_env(tmp_path),
    )
    assert proc.returncode != 0
    assert "gpu_model" in proc.stderr


def test_load_site_explicit_file(tmp_path):
    site = write(tmp_path / "explicit.sh", PBS_SITE)
    proc = run(
        f'{source_lib()}; cluster_load_site {shlex.quote(str(site))}; echo "$SITE_QUEUE"',
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "default"


def test_load_site_from_environment(tmp_path):
    site = write(tmp_path / "env-site.sh", SLURM_SITE)
    proc = run(
        f'{source_lib()}; cluster_load_site; echo "$SITE_SCHEDULER"',
        make_env(tmp_path, NEUROSNAKE_SITE=str(site)),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "slurm"


def test_load_site_home_fallback(tmp_path):
    home = tmp_path / "home"
    write(home / ".config" / "neurosnake" / "site.sh", PBS_SITE)
    proc = run(
        f'{source_lib()}; cluster_load_site; echo "$SITE_SCHEDULER"',
        make_env(home),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "pbs"


def test_load_site_missing_names_all_three_places(tmp_path):
    home = tmp_path / "empty-home"
    home.mkdir()
    proc = run(f"{source_lib()}; cluster_load_site", make_env(home))
    assert proc.returncode == 2
    assert "site file argument" in proc.stderr
    assert "NEUROSNAKE_SITE" in proc.stderr
    assert "~/.config/neurosnake/site.sh" in proc.stderr


def test_load_site_unknown_scheduler(tmp_path):
    site = write(tmp_path / "site.sh", "SITE_SCHEDULER=lsf\n")
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}",
        make_env(tmp_path),
    )
    assert proc.returncode != 0
    assert "lsf" in proc.stderr


def test_load_site_defaults(tmp_path):
    site = write(tmp_path / "site.sh", "SITE_SCHEDULER=pbs\n")
    proc = run(
        f'{source_lib()}; cluster_load_site {shlex.quote(str(site))}; '
        'echo "${SITE_CONTAINER_RUNTIME}|${#SITE_SUBMIT_ARGS[@]}"; site_cleanup && echo cleaned',
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["apptainer|0", "cleaned"]


@pytest.mark.parametrize(
    ("scheduler", "site_text", "expected"),
    [
        (
            "pbs",
            PBS_SITE,
            [
                "qsub", "-N", "sg", "-q", "default", "-A", "my project",
                "-l", "select=1:ncpus=4:mem=16gb:scratch_local=600gb",
                "-l", "walltime=24:00:00",
                "-v", "NEUROSNAKE_JOB_FILE=/data/study/batch_01.job",
                "/data/study/job.sh",
            ],
        ),
        (
            "slurm",
            SLURM_SITE,
            [
                "sbatch", "--parsable", "-J", "sg", "-p", "default", "-A", "my project",
                "--cpus-per-task=4", "--mem=16G", "--tmp=600G",
                "--time=24:00:00",
                "--export=ALL,NEUROSNAKE_JOB_FILE=/data/study/batch_01.job",
                "/data/study/job.sh",
            ],
        ),
    ],
    ids=["pbs", "slurm"],
)
def test_build_argv_matches_fake_scheduler_call(tmp_path, scheduler, site_text, expected):
    site = write(tmp_path / "site.sh", site_text)
    log = tmp_path / "argv.log"
    proc = run(
        f"""set -euo pipefail
{source_lib()}
cluster_load_site {shlex.quote(str(site))}
RES="$(cluster_render_resources "$SITE_RESOURCES" 4 16 600 0)"
sched_build_argv sg "$RES" 24:00:00 /data/study/batch_01.job /data/study/job.sh
"${{SCHED_ARGV[@]}}"
""",
        make_env(tmp_path, FAKE_SCHED_LOG=str(log)),
    )
    assert proc.returncode == 0, proc.stderr
    assert logged_argv(log) == [expected]


@pytest.mark.parametrize(
    ("site_text", "tokens"),
    [
        (
            "SITE_SCHEDULER=pbs\n"
            "SITE_QUEUE=q_SENTINEL\n"
            "SITE_SUBMIT_ARGS=(-W group_list=g_SENTINEL)\n"
            "SITE_RESOURCES='r_SENTINEL:ncpus={cpus}'\n",
            ["q_SENTINEL", "group_list=g_SENTINEL", "r_SENTINEL:ncpus=4"],
        ),
        (
            "SITE_SCHEDULER=slurm\n"
            "SITE_QUEUE=q_SENTINEL\n"
            "SITE_SUBMIT_ARGS=(--account=g_SENTINEL)\n"
            "SITE_RESOURCES='--comment=r_SENTINEL --cpus-per-task={cpus}'\n",
            ["q_SENTINEL", "--account=g_SENTINEL", "--comment=r_SENTINEL"],
        ),
    ],
    ids=["pbs", "slurm"],
)
def test_sentinel_values_reach_argv_and_code_holds_none(tmp_path, site_text, tokens):
    site = write(tmp_path / "site.sh", site_text)
    log = tmp_path / "argv.log"
    proc = run(
        f"""set -euo pipefail
{source_lib()}
cluster_load_site {shlex.quote(str(site))}
RES="$(cluster_render_resources "$SITE_RESOURCES" 4 16 600 0)"
sched_build_argv sg "$RES" 24:00:00 /data/study/batch_01.job /data/study/job.sh
"${{SCHED_ARGV[@]}}"
""",
        make_env(tmp_path, FAKE_SCHED_LOG=str(log)),
    )
    assert proc.returncode == 0, proc.stderr
    argv = logged_argv(log)[0]
    for token in tokens:
        assert token in argv

    leaks = [
        str(path.relative_to(REPO))
        for path in CLUSTER.rglob("*")
        if path.is_file() and b"SENTINEL" in path.read_bytes()
    ]
    assert leaks == []


@pytest.mark.parametrize(
    ("site_text", "resources", "expected"),
    [
        (
            "SITE_SCHEDULER=pbs\nSITE_QUEUE=default\nSITE_SUBMIT_ARGS=()\n",
            "select=1:ncpus=4",
            [
                "qsub", "-N", "sg", "-q", "default", "-l", "select=1:ncpus=4",
                "-l", "walltime=24:00:00",
                "-v", "NEUROSNAKE_JOB_FILE=/data/study/batch_01.job",
                "/data/study/job.sh",
            ],
        ),
        (
            "SITE_SCHEDULER=slurm\nSITE_QUEUE=default\nSITE_SUBMIT_ARGS=()\n",
            "--cpus-per-task=4",
            [
                "sbatch", "--parsable", "-J", "sg", "-p", "default",
                "--cpus-per-task=4", "--time=24:00:00",
                "--export=ALL,NEUROSNAKE_JOB_FILE=/data/study/batch_01.job",
                "/data/study/job.sh",
            ],
        ),
    ],
    ids=["pbs", "slurm"],
)
def test_empty_submit_args_build_argv_under_nounset(tmp_path, site_text, resources, expected):
    site = write(tmp_path / "site.sh", site_text)
    log = tmp_path / "argv.log"
    proc = run(
        f"""set -euo pipefail
{source_lib()}
cluster_load_site {shlex.quote(str(site))}
sched_build_argv sg {shlex.quote(resources)} 24:00:00 /data/study/batch_01.job /data/study/job.sh
"${{SCHED_ARGV[@]}}"
""",
        make_env(tmp_path, FAKE_SCHED_LOG=str(log)),
    )
    assert proc.returncode == 0, proc.stderr
    assert logged_argv(log) == [expected]


@pytest.mark.parametrize(
    ("site_text", "resources", "expected"),
    [
        (
            "SITE_SCHEDULER=pbs\nSITE_SUBMIT_ARGS=(-A 'my project')\n",
            "select=1:ncpus=4",
            ["qsub", "-N", "sg", "-A", "my project", "-l", "select=1:ncpus=4",
             "-l", "walltime=24:00:00", "-v", "NEUROSNAKE_JOB_FILE=/data/study/batch_01.job",
             "/data/study/job.sh"],
        ),
        (
            "SITE_SCHEDULER=slurm\nSITE_SUBMIT_ARGS=(-A 'my project')\n",
            "--cpus-per-task=4",
            ["sbatch", "--parsable", "-J", "sg", "-A", "my project", "--cpus-per-task=4",
             "--time=24:00:00", "--export=ALL,NEUROSNAKE_JOB_FILE=/data/study/batch_01.job",
             "/data/study/job.sh"],
        ),
    ],
    ids=["pbs", "slurm"],
)
def test_omitted_queue_adds_no_queue_flag(tmp_path, site_text, resources, expected):
    site = write(tmp_path / "site.sh", site_text)
    log = tmp_path / "argv.log"
    proc = run(
        f"""set -euo pipefail
{source_lib()}
cluster_load_site {shlex.quote(str(site))}
sched_build_argv sg {shlex.quote(resources)} 24:00:00 /data/study/batch_01.job /data/study/job.sh
"${{SCHED_ARGV[@]}}"
""",
        make_env(tmp_path, FAKE_SCHED_LOG=str(log)),
    )
    assert proc.returncode == 0, proc.stderr
    assert logged_argv(log) == [expected]


@pytest.mark.parametrize("site_text", [PBS_SITE, SLURM_SITE], ids=["pbs", "slurm"])
def test_parse_job_id_empty_stdout_fails(tmp_path, site_text):
    site = write(tmp_path / "s.sh", site_text)
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; sched_parse_job_id ''",
        make_env(tmp_path),
    )
    assert proc.returncode != 0
    assert proc.stdout == ""


def test_scratch_expression_expands_user(tmp_path):
    site = write(tmp_path / "s.sh", PBS_SITE + "SITE_SCRATCH='/scratch/$USER'\n")
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; cluster_resolve_scratch",
        make_env(tmp_path, USER="segtest-user"),
    )
    assert proc.returncode != 0
    assert "scratch is not a directory: /scratch/segtest-user" in proc.stderr


@pytest.mark.parametrize(
    ("site_text", "expected_id"),
    [(PBS_SITE, "1001.fake-server"), (SLURM_SITE, "2001")],
    ids=["pbs", "slurm"],
)
def test_submit_prints_job_id(tmp_path, site_text, expected_id):
    site = write(tmp_path / "site.sh", site_text)
    log = tmp_path / "argv.log"
    proc = run(
        f"""set -euo pipefail
{source_lib()}
cluster_load_site {shlex.quote(str(site))}
RES="$(cluster_render_resources "$SITE_RESOURCES" 4 16 600 0)"
sched_build_argv sg "$RES" 24:00:00 /data/study/batch_01.job /data/study/job.sh
out="$("${{SCHED_ARGV[@]}}")"
sched_parse_job_id "$out"
""",
        make_env(tmp_path, FAKE_SCHED_LOG=str(log)),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == expected_id


def test_parse_job_id_pbs(tmp_path):
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(write(tmp_path / 's.sh', PBS_SITE)))}; "
        "sched_parse_job_id $'\\n  1001.fake-server  \\n\\n'",
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "1001.fake-server\n"


def test_parse_job_id_slurm(tmp_path):
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(write(tmp_path / 's.sh', SLURM_SITE)))}; "
        "sched_parse_job_id $'2001;fake-cluster\\n'",
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "2001\n"


def test_job_id_inside_and_outside_job(tmp_path):
    site = write(tmp_path / "s.sh", PBS_SITE)
    loader = f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; "
    outside = run(loader + "sched_job_id", make_env(tmp_path))
    assert outside.stdout == "\n"
    inside = run(loader + "sched_job_id", make_env(tmp_path, PBS_JOBID="1001.fake-server"))
    assert inside.stdout == "1001.fake-server\n"


@pytest.mark.parametrize(
    ("site_text", "env", "expected"),
    [
        (PBS_SITE, {"PBS_NCPUS": "8"}, "8\n"),
        (PBS_SITE, {"PBS_NP": "4"}, "4\n"),
        (SLURM_SITE, {"SLURM_CPUS_PER_TASK": "6"}, "6\n"),
    ],
    ids=["pbs-ncpus", "pbs-np", "slurm"],
)
def test_cpus_from_scheduler(tmp_path, site_text, env, expected):
    site = write(tmp_path / "s.sh", site_text)
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; sched_cpus",
        make_env(tmp_path, **env),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == expected


@pytest.mark.parametrize("site_text", [PBS_SITE, SLURM_SITE], ids=["pbs", "slurm"])
def test_cpus_fall_back_to_nproc(tmp_path, site_text):
    site = write(tmp_path / "s.sh", site_text)
    expected = subprocess.run(["nproc"], capture_output=True, text=True, check=True).stdout
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; sched_cpus",
        make_env(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == expected


def test_scratch_from_site_expression(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    site = write(tmp_path / "s.sh", PBS_SITE + "SITE_SCRATCH='$MYSCRATCH'\n")
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; cluster_resolve_scratch",
        make_env(tmp_path, MYSCRATCH=str(scratch)),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{scratch}\n"


def test_scratch_default_pbs_uses_tmpdir(tmp_path):
    scratch = tmp_path / "tmpdir"
    scratch.mkdir()
    site = write(tmp_path / "s.sh", PBS_SITE)
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; cluster_resolve_scratch",
        make_env(tmp_path, TMPDIR=str(scratch)),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{scratch}\n"


def test_scratch_default_slurm_prefers_slurm_tmpdir(tmp_path):
    slurm_dir = tmp_path / "slurm-tmp"
    slurm_dir.mkdir()
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    site = write(tmp_path / "s.sh", SLURM_SITE)
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; cluster_resolve_scratch",
        make_env(tmp_path, SLURM_TMPDIR=str(slurm_dir), TMPDIR=str(tmp_dir)),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{slurm_dir}\n"


def test_scratch_empty_default_fails(tmp_path):
    site = write(tmp_path / "s.sh", PBS_SITE)
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; cluster_resolve_scratch",
        make_env(tmp_path),
    )
    assert proc.returncode != 0


def test_scratch_missing_directory_fails(tmp_path):
    site = write(tmp_path / "s.sh", PBS_SITE + "SITE_SCRATCH='/nonexistent/neurosnake-scratch'\n")
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; cluster_resolve_scratch",
        make_env(tmp_path),
    )
    assert proc.returncode != 0


@pytest.mark.parametrize(
    ("site_text", "command_name"),
    [(PBS_SITE, "qstat"), (SLURM_SITE, "scontrol")],
    ids=["pbs", "slurm"],
)
def test_status_snapshot_never_fails(tmp_path, site_text, command_name):
    site = write(tmp_path / "s.sh", site_text)
    log = tmp_path / "status.log"
    dest = tmp_path / "status.txt"
    job = "1001.fake-server" if command_name == "qstat" else "2001"
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; "
        f"sched_status_snapshot {job} {shlex.quote(str(dest))}; echo rc=$?",
        make_env(tmp_path, FAKE_SCHED_LOG=str(log), FAKE_SCHED_STATUS_EXIT="3"),
    )
    assert proc.returncode == 0, proc.stderr
    assert "rc=0" in proc.stdout
    assert logged_argv(log)[0][0] == command_name
    text = dest.read_text()
    assert job in text
    assert "exit 3" in text


def test_status_snapshot_success_records_fake_output(tmp_path):
    site = write(tmp_path / "s.sh", PBS_SITE)
    log = tmp_path / "status.log"
    dest = tmp_path / "status.txt"
    proc = run(
        f"{source_lib()}; cluster_load_site {shlex.quote(str(site))}; "
        f"sched_status_snapshot 1001.fake-server {shlex.quote(str(dest))}",
        make_env(tmp_path, FAKE_SCHED_LOG=str(log)),
    )
    assert proc.returncode == 0, proc.stderr
    assert "Job Id: 1001.fake-server" in dest.read_text()
    assert logged_argv(log)[0] == ["qstat", "-f", "1001.fake-server"]


@pytest.mark.parametrize("path", sorted(CLUSTER.rglob("*.sh")) + sorted(FAKES.glob("*")), ids=str)
def test_shell_syntax(path):
    proc = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
