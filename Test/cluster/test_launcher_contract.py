"""Launcher contract pinned against cluster/submit.sh and cluster/job.sh."""

# pytest resolves fixtures by name from this module. `job` depends on `study`, which depends on `fixture_tree`.
# ruff: noqa: F401, F811

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from test_job import (
    FAKES,
    JOB,
    JOB_KEY,
    REPO,
    RESUME_FILES,
    SITE,
    fake_cli_output,
    fixture_tree,
    job,
    launcher_context,
    study,
    write_tree,
)
from test_submit import (
    config_file,
    logged_argv,
    qsub_lines,
    record_dirs,
    run_submit,
    sourced,
)
from test_submit import study as submit_study

STRUCTURED_ARGV = '["--until", "rule,with,commas"]'


def _config_variant(job, name, edit):
    config = yaml.safe_load(job.config.read_text())
    edit(config)
    path = job.study / "config" / name
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _null_scope(config):
    config["execution_scope"] = None


def _unavailable_profile(config):
    config["parcellation_evaluation"] = {"profiles": ["thalamus"]}


def _boundary_scope(config):
    config["execution_scope"] = {"mode": "boundary", "boundary": "registered_masks"}


@pytest.mark.parametrize(
    "edit, extra, error_code",
    [
        (_null_scope, {}, "EXECUTION_SCOPE_NULL"),
        (_unavailable_profile, {}, "PROFILE_EXECUTION_NOT_AVAILABLE"),
        (
            _boundary_scope,
            {"EXTRA_SNAKEMAKE_ARGS_JSON": '["--until", "some_rule"]'},
            "EXECUTION_SELECTOR_CONFLICT",
        ),
    ],
)
def test_scope_rejection_stops_job_before_any_mutation(job, edit, extra, error_code):
    path = _config_variant(job, "scope.yaml", edit)

    result = job.run(mode="run", job={"NEUROSNAKE_CONFIG": str(path), **extra})

    assert result.returncode == 2, result.stderr
    assert f"[{error_code}]" in result.stderr
    assert list(job.scratch.iterdir()) == []
    assert not job.output.exists()


def test_scope_rejection_still_reports_submitter_commit(job):
    commit = "1" * 40
    path = _config_variant(job, "scope_commit.yaml", _null_scope)

    result = job.run(
        mode="run",
        job={"NEUROSNAKE_CONFIG": str(path), "EXPECTED_SOURCE_COMMIT": commit},
    )

    assert result.returncode == 2
    assert f"submitter-recorded commit: {commit} (informational only)" in result.stdout


def test_submitter_commit_is_recorded_as_informational_only(job):
    commit = "1" * 40

    result = job.run(mode="prepare", job={"EXPECTED_SOURCE_COMMIT": commit})

    assert result.returncode == 0, result.stderr
    assert f"submitter-recorded commit: {commit} (informational only)" in result.stdout
    context = launcher_context(job.record())
    assert context["expected_source_commit"] == commit
    assert context["source_commit_policy"] == "informational_only"


def test_source_identity_and_container_digests_are_recorded(job):
    result = job.run(mode="run", job={"REQUIRE_PROVENANCE": "1"})

    assert result.returncode == 0, result.stderr
    provenance = job.record() / "provenance"
    for name in (
        "source_git_metadata.tsv",
        "source_git_status.txt",
        "source_git_status.z",
        "source_git_diff.patch",
        "source_files.sha256.tsv",
        "source_manifest.sha256",
        "container_sha256.tsv",
        "container_sha256.near_final.tsv",
        "config.effective.sha256",
        "scheduler_status.near_final.txt",
    ):
        assert (provenance / name).is_file(), name
    assert "is_git_repository\ttrue" in (provenance / "source_git_metadata.tsv").read_text()
    subprocess.run(
        ["sha256sum", "-c", "source_manifest.sha256"],
        cwd=provenance,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["sha256sum", "-c", "config.effective.sha256"],
        cwd=provenance,
        check=True,
        capture_output=True,
    )
    near_final = (provenance / "container_sha256.near_final.tsv").read_text()
    assert "\tok\t" in near_final
    assert "fsl.sif" in near_final


def test_fsl_mrtrix_and_gpu_probes_are_wired_into_the_job():
    # Real FSL, MRtrix and NVIDIA tools only exist inside a GPU node with the containers.
    source = JOB.read_text()

    for contract in (
        "validate_fsl_container.py",
        '--expected-mrtrix "$REQUIRED_MRTRIX_COMMIT"',
        "fsl_container_versions.tsv",
        "--query-gpu=name,compute_cap,memory.total,driver_version",
        "eddy_cuda",
    ):
        assert contract in source


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    shutil.copytree(
        REPO,
        root,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", ".scratch", "Data", ".snakemake", "__pycache__"),
    )
    identity = ["-c", "user.name=neurosnake-test", "-c", "user.email=neurosnake-test@example.invalid"]
    for command in (
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        ["git", *identity, "commit", "-q", "-m", "snapshot"],
    ):
        subprocess.run(command, cwd=root, check=True, capture_output=True)
    return root


def test_clean_source_is_required_only_when_asked(job, checkout):
    result = job.run(
        mode="prepare",
        job={"NEUROSNAKE_SRC": str(checkout), "REQUIRE_CLEAN_SOURCE": "1"},
    )

    assert result.returncode == 0, result.stderr
    metadata = (job.record() / "provenance" / "source_git_metadata.tsv").read_text()
    assert "dirty\tfalse" in metadata


def test_dirty_source_is_refused_when_clean_source_is_required(job, checkout):
    (checkout / "untracked_note.txt").write_text("not committed\n")

    result = job.run(
        mode="prepare",
        job={"NEUROSNAKE_SRC": str(checkout), "REQUIRE_CLEAN_SOURCE": "1"},
    )

    assert result.returncode == 1, result.stderr
    assert "source checkout is dirty" in result.stderr
    assert list(job.scratch.iterdir()) == []


def test_target_parcellation_validation_without_artifacts_fails_the_job(job):
    result = job.run(mode="run", job={"VALIDATE_TARGET_PARCELLATIONS": "1"})

    assert result.returncode == 66, result.stderr
    provenance = job.record() / "provenance"
    assert (provenance / "target_parcellation_validation_exit_status.txt").read_text() == "66\n"
    log = (provenance / "target_parcellation_validation.log").read_text()
    assert "No completed canonical target-parcellation artifacts" in log
    copied = job.output / ".neurosnake/cluster/jobs" / JOB_KEY / "provenance"
    assert (copied / "target_parcellation_validation_exit_status.txt").read_text() == "66\n"


def _synthstrip_config(job, container):
    def edit(config):
        config.setdefault("pipeline_settings", {})["t1_brain_extraction"] = "synthstrip"
        config["singularity"]["synthstrip"] = str(container)

    return _config_variant(job, "synthstrip.yaml", edit)


def test_missing_selected_synthstrip_container_stops_before_staging(job):
    path = _synthstrip_config(job, job.study / "containers" / "absent.sif")

    result = job.run(mode="prepare", job={"NEUROSNAKE_CONFIG": str(path)})

    assert result.returncode != 0
    assert "absent.sif" in result.stderr
    assert not (job.scratch / "NeuroSnake").exists()
    assert not job.output.exists()


def test_synthstrip_image_without_mri_synthstrip_stops_before_staging(job):
    (job.bin / "apptainer").write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == exec && "$*" == *mri_synthstrip* ]]; then exit 1; fi\n'
        "exit 0\n"
    )
    path = _synthstrip_config(job, job.study / "containers" / "freesurfer.sif")

    result = job.run(mode="prepare", job={"NEUROSNAKE_CONFIG": str(path)})

    assert result.returncode != 0
    assert "does not provide mri_synthstrip" in result.stderr
    assert not (job.scratch / "NeuroSnake").exists()
    assert not (job.scratch / "Data" / "input").exists()


def test_default_container_runtime_is_apptainer(tmp_path):
    site = tmp_path / "site.sh"
    site.write_text("SITE_SCHEDULER=pbs\nsite_activate() { :; }\n")
    lib = REPO / "cluster" / "lib.sh"
    env = {key: value for key, value in os.environ.items() if not key.startswith("SITE_")}
    env["HOME"] = str(tmp_path)
    env["PATH"] = f"{FAKES}{os.pathsep}{os.environ['PATH']}"

    result = subprocess.run(
        ["bash", "-c", 'source "$1"; cluster_load_site "$2"; printf "%s" "$SITE_CONTAINER_RUNTIME"', "_", str(lib), str(site)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "apptainer"


SYSTEM_BIN_DIRS = ("/usr/local/bin", "/usr/bin", "/bin")


def _link_executables_except(destination: Path, directories, excluded: str) -> Path:
    """Link the entries of ``directories`` into ``destination``, first one wins as on PATH."""
    destination.mkdir()
    for directory in map(Path, directories):
        if not directory.is_dir():
            continue
        for entry in directory.iterdir():
            link = destination / entry.name
            if entry.name != excluded and not os.path.lexists(link):
                link.symlink_to(entry)
    return destination


def test_singularity_site_is_shimmed_as_apptainer_inside_scratch(job, tmp_path):
    job.site.write_text(SITE.format(scratch=job.scratch).replace(
        "SITE_CONTAINER_RUNTIME=apptainer", "SITE_CONTAINER_RUNTIME=singularity"
    ))
    runtime_bin = tmp_path / "runtime_bin"
    runtime_bin.mkdir()
    singularity = runtime_bin / "singularity"
    singularity.write_text("#!/usr/bin/env bash\nexit 0\n")
    singularity.chmod(0o755)
    # FAKES ships an apptainer stub, which would suppress the shim; link the other fakes only.
    fakes_bin = tmp_path / "fakes_bin"
    fakes_bin.mkdir()
    for entry in FAKES.iterdir():
        if entry.name != "apptainer":
            (fakes_bin / entry.name).symlink_to(entry)
    # A host with Apptainer installed would also suppress the shim, so the
    # system directories are linked without their apptainer.
    python_bin = Path(sys.executable).parent
    if (python_bin / "apptainer").exists():
        pytest.skip(f"{python_bin} holds an apptainer, so the shim cannot be exercised")
    system_bin = _link_executables_except(tmp_path / "system_bin", SYSTEM_BIN_DIRS, "apptainer")
    path = os.pathsep.join([str(runtime_bin), str(fakes_bin), str(python_bin), str(system_bin)])

    result = job.run(mode="run", env={"PATH": path}, job={})

    assert result.returncode == 0, result.stderr
    shim = job.scratch / "bin" / "apptainer"
    assert shim.is_symlink()
    assert os.readlink(shim) == str(singularity)
    assert len(job.cli_calls()) == 1


def test_copied_outputs_are_group_accessible_and_closed_to_others(job):
    result = job.run(mode="run", env=fake_cli_output(job, [["sub-01/eddy/dwi.txt", "e\n"]]))

    assert result.returncode == 0, result.stderr
    mode = (job.output / "sub-01/eddy/dwi.txt").stat().st_mode
    assert mode & 0o060 == 0o060
    assert mode & 0o007 == 0


def test_copy_back_merges_without_deleting_existing_output(job):
    stale = job.output / "sub-01" / "stale.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("earlier run\n")

    result = job.run(mode="run", env=fake_cli_output(job, [["sub-01/eddy/dwi.txt", "e\n"]]))

    assert result.returncode == 0, result.stderr
    assert (job.output / "sub-01/eddy/dwi.txt").is_file()
    assert stale.read_text() == "earlier run\n"


def test_copyback_helper_is_resumable_and_never_deletes():
    # Partial-dir resume and ownership flags only matter on a real remote or interrupted transfer.
    helper = (REPO / "workflow/scripts/sync_copyback.sh").read_text(encoding="utf-8")

    for flag in (
        "--partial-dir=.neurosnake-rsync-partial",
        "--no-owner",
        "--no-group",
        "--chmod=ug+rwX,o-rwx,Dg+s",
    ):
        assert flag in helper
    assert "--delete" not in helper


def test_seeded_manifests_are_rebased_before_the_cli_runs(job, tmp_path):
    seed = tmp_path / "seed"
    write_tree(seed / "sub-01", RESUME_FILES)
    manifest = job.scratch / "Data/output/sub-01/target_parcellation/fsl/target_manifest.tsv"
    seen_at_cli = tmp_path / "manifest_at_cli.tsv"
    wrapper = job.bin / "neurosnake-python"
    real = job.bin / "neurosnake-python-real"
    wrapper.rename(real)
    wrapper.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'if [[ "${1:-}" == -m && "${2:-}" == neurosnake ]]; then\n'
        f'    cp -- "{manifest}" "{seen_at_cli}"\n'
        "fi\n"
        f'exec "{real}" "$@"\n'
    )
    wrapper.chmod(0o755)

    result = job.run(mode="touch_then_run", job={"SEED_OUTPUT_DIR": str(seed)})

    assert result.returncode == 0, result.stderr
    out = job.scratch / "Data/output/sub-01"
    text = seen_at_cli.read_text()
    assert str(out) in text
    assert "/old/site" not in text
    assert len(job.cli_calls()) == 1


@pytest.fixture
def submit_study_config(submit_study):
    return config_file(submit_study)


def test_structured_expert_args_reach_the_job_file_not_the_qsub_line(submit_study, submit_study_config):
    args = [
        "--config", str(submit_study_config),
        "--subjects", "sub-01",
        "--snakemake-args-json", STRUCTURED_ARGV,
    ]

    preview = run_submit(submit_study, *args, "--preview")
    assert preview.returncode == 0, preview.stderr
    assert "rule,with,commas" not in preview.stdout

    result = run_submit(submit_study, *args)
    assert result.returncode == 0, result.stderr
    job_file = record_dirs(submit_study)[0] / "batch_01.job"
    assert sourced(job_file, 'printf "%s" "$EXTRA_SNAKEMAKE_ARGS_JSON"') == STRUCTURED_ARGV
    argv = qsub_lines(submit_study)[0]
    assert all("rule,with,commas" not in item for item in argv)


def test_boundary_conflicts_with_structured_expert_args_without_record(submit_study, submit_study_config):
    result = run_submit(
        submit_study,
        "--config", str(submit_study_config),
        "--subjects", "all",
        "--boundary", "registered_masks",
        "--snakemake-args-json", '["--until", "all"]',
    )

    assert result.returncode == 2
    assert "EXECUTION_SELECTOR_CONFLICT" in result.stderr
    assert record_dirs(submit_study) == []
    assert logged_argv(submit_study["log"]) == []
