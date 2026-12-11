"""Tests for the demo runner: container record, phantom freshness, resolved config and plan.

run_demo.sh is exercised two ways. The dry run uses the real Snakemake and a
clean temporary git checkout, because the traversal selector refuses to build
from a dirty or archived tree. The execute path uses fake snakemake, singularity
and images, so the post-run steps (containers.json, timing.json, verifier, audit)
can be checked without containers.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
RUN_DEMO = DEMO / "run_demo.sh"
RUN_DEMO_PBS = DEMO / "run_demo_pbs.sh"
MAKE_PHANTOM = DEMO / "make_phantom.py"
RECORD = DEMO / "record_containers.py"
RENDER = DEMO / "render_config.py"
COPIED_TREE = ("workflow", "demo", "profiles", "VERSION")
REQUIRED_IMAGES = ("fsl", "ants", "bash_python", "mrtrix_with_fsl", "mrtrix_with_ants")
FULL_REQUIRED_IMAGES = (*REQUIRED_IMAGES, "freesurfer_fsl_ants")
PLACEHOLDERS = (
    "DEMO_DIR",
    "DEMO_OUTPUT",
    "CONTAINER_RUNTIME",
    "NEUROSNAKE_ROOT",
    "IMAGE_FSL",
    "IMAGE_ANTS",
    "IMAGE_BASH_PYTHON",
    "IMAGE_MRTRIX_WITH_FSL",
    "IMAGE_MRTRIX_WITH_ANTS",
)
BUILD_CONTAINERS = ROOT / "workflow" / "scripts" / "build_containers.sh"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_phantom = _load("make_phantom_runner_test", MAKE_PHANTOM)
container_set = _load("container_set_runner_test", DEMO / "container_set.py")


def _fake_images(directory, full: bool = False, image_set: str = "core"):
    """Write the image files of ``image_set`` (core by default, as run_demo.sh)."""
    directory.mkdir(parents=True, exist_ok=True)
    images = container_set.role_images(directory, image_set, "full" if full else "fast")
    for path in set(images.values()):
        path.write_bytes(f"fake image {path.stem}\n".encode())
    return directory


def _fake_fs_license(root: Path) -> Path:
    lic = root / "fs_license.txt"
    lic.write_text("test@example.invalid\n00000\n*synthetic\n", encoding="utf-8")
    return lic


def _env(bin_dirs, **extra):
    """Environment with ``bin_dirs`` first on PATH, so `python` and `snakemake` resolve."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("PBS_")}
    env["PATH"] = os.pathsep.join([*map(str, bin_dirs), env.get("PATH", "")])
    env.update({key: str(value) for key, value in extra.items()})
    return env


def _python_bin():
    return str(Path(sys.executable).parent)


# --- containers.json -----------------------------------------------------------


def test_record_containers_writes_one_record_per_image(tmp_path):
    images = _fake_images(tmp_path / "containers", image_set="split")
    output = tmp_path / "run" / "containers.json"
    pairs = [f"{name}={images / f'{name}.sif'}" for name in REQUIRED_IMAGES]

    completed = subprocess.run(
        [sys.executable, str(RECORD), "--output", str(output), *pairs],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    records = json.loads(output.read_text(encoding="utf-8"))
    assert [record["name"] for record in records] == list(REQUIRED_IMAGES)
    for record in records:
        assert set(record) == {"name", "path", "sha256", "size_bytes"}
        path = Path(record["path"])
        assert path.is_absolute()
        assert path == images / f"{record['name']}.sif"
        data = path.read_bytes()
        assert record["sha256"] == hashlib.sha256(data).hexdigest()
        assert record["size_bytes"] == len(data)


@pytest.mark.parametrize(
    "arguments",
    [
        ["fsl=/does/not/exist.sif"],
        ["fsl"],
        ["=/tmp/x.sif"],
        ["fsl="],
    ],
)
def test_record_containers_rejects_bad_pairs_and_writes_nothing(tmp_path, arguments):
    output = tmp_path / "containers.json"

    completed = subprocess.run(
        [sys.executable, str(RECORD), "--output", str(output), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert completed.stderr.startswith("ERROR:")
    assert not output.exists()


def test_record_containers_rejects_a_repeated_name(tmp_path):
    image = _fake_images(tmp_path / "containers", image_set="split") / "fsl.sif"
    output = tmp_path / "containers.json"

    completed = subprocess.run(
        [sys.executable, str(RECORD), "--output", str(output), f"fsl={image}", f"fsl={image}"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "repeated" in completed.stderr
    assert not output.exists()


# --- config rendering -------------------------------------------------------------

RENDER_TEMPLATE = """\
input_path: "DEMO_DIR/input"
output_path: "DEMO_OUTPUT"
singularity:
  runtime: CONTAINER_RUNTIME
  fsl: "IMAGE_FSL"
  env_file_setter: "NEUROSNAKE_ROOT/workflow/scripts/export_vars.sh"
"""

TRICKY = 'with "quotes", back\\slash, a | pipe, an & amp, a # hash and a DEMO_DIR word'


def _render_values(prefix):
    return [
        f"DEMO_DIR={prefix}/phantom",
        f"DEMO_OUTPUT={prefix}/run/output",
        "CONTAINER_RUNTIME=apptainer",
        f"NEUROSNAKE_ROOT={prefix}/repo",
        f"IMAGE_FSL={prefix}/containers/fsl.sif",
    ]


def test_render_config_writes_yaml_safe_values_for_awkward_paths(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(RENDER_TEMPLATE, encoding="utf-8")
    output = tmp_path / "run" / "config.yaml"
    odd = tmp_path / TRICKY.replace("/", "_")
    values = _render_values(str(odd))

    completed = subprocess.run(
        [sys.executable, str(RENDER), str(template), str(output), *values],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    config = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert config["input_path"] == f"{odd}/phantom/input"
    assert config["output_path"] == f"{odd}/run/output"
    assert config["singularity"]["fsl"] == f"{odd}/containers/fsl.sif"
    assert config["singularity"]["runtime"] == "apptainer"
    assert config["singularity"]["env_file_setter"] == f"{odd}/repo/workflow/scripts/export_vars.sh"


def test_render_config_substitutes_a_value_that_names_another_placeholder_literally(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(RENDER_TEMPLATE, encoding="utf-8")
    output = tmp_path / "config.yaml"
    values = _render_values("/data")
    values[1] = "DEMO_OUTPUT=/data/DEMO_DIR/run/output"

    completed = subprocess.run(
        [sys.executable, str(RENDER), str(template), str(output), *values],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    config = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert config["output_path"] == "/data/DEMO_DIR/run/output"


@pytest.mark.parametrize(
    "arguments",
    [
        ["DEMO_DIR=/x"],
        ["DEMO_DIR=/x", "DEMO_DIR=/y", "DEMO_OUTPUT=/o", "IMAGE_FSL=/c/fsl.sif", "CONTAINER_RUNTIME=singularity", "NEUROSNAKE_ROOT=/r"],
        ["NOT_A_PLACEHOLDER=/x"],
        ["DEMO_DIR"],
    ],
)
def test_render_config_rejects_missing_unknown_or_repeated_values(tmp_path, arguments):
    template = tmp_path / "template.yaml"
    template.write_text(RENDER_TEMPLATE, encoding="utf-8")
    output = tmp_path / "config.yaml"

    completed = subprocess.run(
        [sys.executable, str(RENDER), str(template), str(output), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert completed.stderr.startswith("ERROR:")
    assert not output.exists()


def test_render_config_supports_optional_full_profile_placeholders(tmp_path):
    template = tmp_path / "full.yaml"
    template.write_text(
        'singularity:\n  freesurfer_fsl_ants: "IMAGE_FREESURFER_FSL_ANTS"\n'
        '  synthmorph: "SYNTHMORPH_SIF"\n  fs_license: "FS_LICENSE_PATH"\n',
        encoding="utf-8",
    )
    output = tmp_path / "full.resolved.yaml"
    values = [
        *_render_values("/work"),
        "IMAGE_FREESURFER_FSL_ANTS=/work/containers/freesurfer_fsl_ants.sif",
        "SYNTHMORPH_SIF=/work/containers/synthmorph_latest.sif",
        "FS_LICENSE_PATH=/work/licenses/license.txt",
    ]
    completed = subprocess.run(
        [sys.executable, str(RENDER), str(template), str(output), *values],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    rendered = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert rendered["singularity"] == {
        "freesurfer_fsl_ants": "/work/containers/freesurfer_fsl_ants.sif",
        "synthmorph": "/work/containers/synthmorph_latest.sif",
        "fs_license": "/work/licenses/license.txt",
    }


def test_build_containers_demo_full_profile_includes_freesurfer_fsl_ants_without_breaking_demo(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_apptainer = fake_bin / "apptainer"
    fake_apptainer.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "build" ]; then\n'
        "  shift\n"
        "  while [ $# -gt 2 ]; do shift; done\n"
        '  printf "fake sif" > "$1"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_apptainer.chmod(0o755)
    # Pre-populate all target SIFs so build_containers.sh skips actual container builds and prints Requested stems.
    out_dir = tmp_path / "sifs"
    out_dir.mkdir()
    for stem in (*FULL_REQUIRED_IMAGES, "neurosnake-core", "freesurfer", "synthstrip"):
        (out_dir / f"{stem}.sif").write_bytes(b"existing sif")

    # build_containers.sh delegates the fsl pair to build_fsl_containers.sh, so the profile mapping is
    # exercised on a copy with a stubbed fsl builder.
    scripts_dir = tmp_path / "workflow" / "scripts"
    defs_dir = tmp_path / "profiles" / "definitions"
    scripts_dir.mkdir(parents=True)
    defs_dir.mkdir(parents=True)
    shutil.copy2(BUILD_CONTAINERS, scripts_dir / "build_containers.sh")
    (scripts_dir / "build_fsl_containers.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    for def_file in (ROOT / "profiles" / "definitions").glob("*.def"):
        shutil.copy2(def_file, defs_dir / def_file.name)

    env = _env([fake_bin], OUTPUT_DIR=out_dir, APPTAINER=fake_apptainer, SYNTHSTRIP_VERSION="1.7")
    demo_res = subprocess.run(
        ["bash", str(scripts_dir / "build_containers.sh"), "--profile", "demo"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert demo_res.returncode == 0, demo_res.stderr
    assert "Requested: neurosnake-core\n" in demo_res.stdout

    full_res = subprocess.run(
        ["bash", str(scripts_dir / "build_containers.sh"), "--profile", "demo-full"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert full_res.returncode == 0, full_res.stderr
    assert "Requested: neurosnake-core freesurfer_fsl_ants\n" in full_res.stdout

    for profile, requested in (
        ("split", "bash_python ants fsl mrtrix_with_fsl mrtrix_with_ants"),
        ("split-full", "bash_python ants fsl mrtrix_with_fsl mrtrix_with_ants freesurfer_fsl_ants"),
    ):
        result = subprocess.run(
            ["bash", str(scripts_dir / "build_containers.sh"), "--profile", profile],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert f"Requested: {requested}\n" in result.stdout


# --- phantom freshness -----------------------------------------------------------


def test_manifest_records_the_digest_of_its_generator(tmp_path):
    manifest = make_phantom.write_outputs(tmp_path / "phantom", seed=20260804)

    digest = hashlib.sha256(MAKE_PHANTOM.read_bytes()).hexdigest()
    assert manifest["generator_sha256"] == digest
    assert make_phantom.is_current(tmp_path / "phantom")


def test_is_current_is_false_without_a_manifest_or_with_another_digest(tmp_path):
    assert not make_phantom.is_current(tmp_path / "missing")

    make_phantom.write_outputs(tmp_path / "phantom", seed=20260804)
    manifest_path = tmp_path / "phantom" / "phantom_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["generator_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert not make_phantom.is_current(tmp_path / "phantom")


def test_if_stale_reuses_a_current_phantom_and_regenerates_a_stale_one(tmp_path):
    output = tmp_path / "phantom"
    manifest_path = output / "phantom_manifest.json"

    def run_if_stale():
        return subprocess.run(
            [sys.executable, str(MAKE_PHANTOM), "--output", str(output), "--if-stale"],
            capture_output=True,
            text=True,
            check=False,
        )

    first = run_if_stale()
    assert first.returncode == 0, first.stderr
    assert "phantom written" in first.stdout
    written = manifest_path.stat().st_mtime_ns

    reused = run_if_stale()
    assert reused.returncode == 0, reused.stderr
    assert "reusing" in reused.stdout
    assert manifest_path.stat().st_mtime_ns == written

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["generator_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    regenerated = run_if_stale()
    assert regenerated.returncode == 0, regenerated.stderr
    assert "phantom written" in regenerated.stdout
    assert make_phantom.is_current(output)


# --- wrappers ----------------------------------------------------------------------


def test_run_demo_help_prints_the_header_and_unknown_flags_fail():
    helped = subprocess.run(["bash", str(RUN_DEMO), "-h"], capture_output=True, text=True, check=False)
    assert helped.returncode == 0
    assert "Environment:" in helped.stdout
    assert "CONTAINER_RUNTIME" in helped.stdout

    unknown = subprocess.run(
        ["bash", str(RUN_DEMO), "--bogus"], capture_output=True, text=True, check=False
    )
    assert unknown.returncode == 2
    assert "unknown argument" in unknown.stderr


@pytest.mark.parametrize(
    "missing, message",
    [
        ("NEUROSNAKE_CONDA_ENV", "NEUROSNAKE_CONDA_ENV"),
        ("CONTAINER_DIR", "CONTAINER_DIR"),
    ],
)
def test_pbs_wrapper_fails_clearly_when_an_environment_variable_is_missing(missing, message):
    env = _env([], NEUROSNAKE_CONDA_ENV="/unused/env", CONTAINER_DIR="/unused/containers")
    del env[missing]

    completed = subprocess.run(
        ["bash", str(RUN_DEMO_PBS)], capture_output=True, text=True, env=env, check=False
    )

    assert completed.returncode == 1
    assert message in completed.stderr
    assert "is not set" in completed.stderr


# --- dry run on the real Snakemake ----------------------------------------------------


def _git(repo, *arguments):
    subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True)


def _copy_tree(destination):
    """Copy the workflow, demo, profiles and VERSION, without any git metadata."""
    destination.mkdir(parents=True)
    for name in COPIED_TREE:
        source = ROOT / name
        target = destination / name
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(source, target)
    return destination


def _copy_checkout(destination):
    """A clean git copy of the workflow and demo, so the traversal preflight passes."""
    _copy_tree(destination)
    _git(destination, "init", "-q", "-b", "main")
    _git(destination, "config", "user.email", "test@example.invalid")
    _git(destination, "config", "user.name", "test")
    _git(destination, "add", "-A")
    _git(destination, "commit", "-q", "-m", "snapshot")
    return destination


def _job_table(text):
    lines = text.splitlines()
    start = lines.index("Job stats:")
    rows = {}
    for line in lines[start + 3 :]:
        if not line.strip() or line.startswith("Reasons:"):
            break
        match = re.fullmatch(r"(\S+)\s+(\d+)", line.strip())
        if match:
            rows[match.group(1)] = int(match.group(2))
    return rows


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory):
    """Run `run_demo.sh` (dry run) once from a clean checkout; return its run directory."""
    if shutil.which("snakemake", path=_env([_python_bin()])["PATH"]) is None:
        pytest.skip("snakemake not on PATH")
    base = tmp_path_factory.mktemp("demo-dry-run")
    checkout = _copy_checkout(base / "checkout")
    run_dir = base / "run"
    completed = subprocess.run(
        ["bash", str(checkout / "demo" / "run_demo.sh")],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [_python_bin()],
            DEMO_DIR=base / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=base / "no-containers",
            CONTAINER_RUNTIME="singularity",
        ),
    )
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-4000:]
    assert "Job stats:" in completed.stdout
    assert (run_dir / "output").is_dir()
    assert list((run_dir / "output").iterdir()) == []
    return run_dir


def test_resolved_config_has_no_placeholders_and_records_the_runtime(dry_run):
    text = (dry_run / "config.resolved.yaml").read_text(encoding="utf-8")
    for placeholder in PLACEHOLDERS:
        assert placeholder not in text, placeholder

    config = yaml.safe_load(text)
    assert config["singularity"]["runtime"] == "singularity"
    assert config["singularity"]["fsl"].endswith("/neurosnake-core.sif")
    assert os.path.realpath(config["output_path"]) == os.path.realpath(dry_run / "output")
    assert config["stochastic_control"]["mode"] == "regression"
    assert config["stochastic_control"]["master_seed"] == 20260804
    assert config["random_seed"] == 42
    traversal = config["WTA_tractography"]["mrtrix_traversal"]
    assert traversal["enabled"] is True
    assert traversal["starts_per_voxel"] == 1000


def test_dry_run_goes_through_neurosnake_plan(dry_run):
    text = (dry_run / "dryrun.log").read_text(encoding="utf-8")
    assert text.startswith("PLAN:")
    assert "Job stats:" in text

    plan = json.loads((dry_run / "plan.json").read_text(encoding="utf-8"))
    assert plan["total_jobs"] > 0
    assert "Job stats:" in plan["dry_run_output"]


def test_dry_run_works_from_a_symlinked_checkout_and_resolves_every_path(tmp_path):
    checkout = _copy_checkout(tmp_path / "checkout")
    link = tmp_path / "tmp" / "link"
    link.parent.mkdir()
    link.symlink_to(checkout, target_is_directory=True)
    run_dir = tmp_path / "run"

    completed = subprocess.run(
        ["bash", str(link / "demo" / "run_demo.sh")],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [_python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=tmp_path / "no-containers",
            CONTAINER_RUNTIME="singularity",
        ),
    )

    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-4000:]
    text = (run_dir / "config.resolved.yaml").read_text(encoding="utf-8")
    assert str(link) not in text
    config = yaml.safe_load(text)
    real_checkout = os.path.realpath(checkout)
    assert config["singularity"]["env_file_setter"].startswith(real_checkout + os.sep)
    assert config["output_path"] == os.path.realpath(run_dir / "output")


def test_dry_run_plans_from_a_tree_without_git(tmp_path):
    tree = _copy_tree(tmp_path / "archive")
    assert not (tree / ".git").exists()
    run_dir = tmp_path / "run"

    completed = subprocess.run(
        ["bash", str(tree / "demo" / "run_demo.sh")],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [_python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=tmp_path / "no-containers",
            CONTAINER_RUNTIME="singularity",
        ),
    )

    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-4000:]
    rows = _job_table((run_dir / "dryrun.log").read_text(encoding="utf-8"))
    assert rows["traversal_cell_mrtrix_st"] == 2
    assert rows["traversal_postanalysis_mrtrix_st"] == 2


def test_dry_run_plan_has_both_engines_and_one_tckgen_per_hemisphere(dry_run):
    rows = _job_table((dry_run / "dryrun.log").read_text(encoding="utf-8"))

    assert rows["bedpostx_cpu_fsl"] == 1
    assert rows["run_weighted_single_target_prob_tractography_fsl_competitive"] == 2
    assert rows["fod_mrtrix_ss"] == 1
    assert rows["traversal_cell_mrtrix_st"] == 2
    assert rows["traversal_postanalysis_mrtrix_st"] == 2
    forbidden = [
        name
        for name in rows
        if "tt5" in name or "gmwmi" in name or name.startswith("tckgen")
    ]
    assert forbidden == []


# --- execute path with fake snakemake and singularity ---------------------------------


FAKE_SNAKEMAKE = """#!/bin/sh
case " $* " in
  *" -n "*)
    printf 'Job stats:\\njob count min threads max threads\\n----------\\nall 1 1 1\\ntotal 1 1 1\\n\\nReasons:\\n'
    ;;
  *)
    echo "fake snakemake run: $*"
    echo "bind env: APPTAINER_BIND=${APPTAINER_BIND:-} SINGULARITY_BIND=${SINGULARITY_BIND:-}"
    echo "fs_lic env: APPTAINERENV_FS_LICENSE=${APPTAINERENV_FS_LICENSE:-} SINGULARITYENV_FS_LICENSE=${SINGULARITYENV_FS_LICENSE:-}"
    ;;
esac
exit 0
"""


def _fake_tools(root, name="fake-bin"):
    bin_dir = root / name
    bin_dir.mkdir(parents=True)
    for name, body in (("snakemake", FAKE_SNAKEMAKE), ("singularity", "#!/bin/sh\nexit 0\n")):
        tool = bin_dir / name
        tool.write_text(body, encoding="utf-8")
        tool.chmod(0o755)
    return bin_dir


def test_execute_records_runs_verifies_and_audits_even_when_verification_fails(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"
    completed = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=_fake_images(tmp_path / "containers"),
            CONTAINER_RUNTIME="singularity",
            CORES="2",
        ),
    )

    # The phantom has no outputs, so the verifier fails. Its status is the script's.
    assert completed.returncode != 0
    assert "[demo] summary:" in completed.stdout
    assert (run_dir / "dryrun.log").is_file()
    assert (run_dir / "snakemake.log").is_file()
    assert "fake snakemake run" in (run_dir / "snakemake.log").read_text(encoding="utf-8")

    containers = json.loads((run_dir / "containers.json").read_text(encoding="utf-8"))
    assert [record["name"] for record in containers] == list(REQUIRED_IMAGES)

    timing = json.loads((run_dir / "timing.json").read_text(encoding="utf-8"))
    assert {
        "start_utc",
        "end_utc",
        "elapsed_seconds",
        "snakemake_exit_status",
        "resumed",
        "companion_seconds",
        "companion_exit_status",
    } <= set(timing)
    assert timing["resumed"] is False
    assert timing["snakemake_exit_status"] == 0
    assert "--keep-going" in (run_dir / "snakemake.log").read_text(encoding="utf-8")
    assert timing["elapsed_seconds"] >= 0

    assert (run_dir / "verification.json").is_file()
    assert (run_dir / "verifier_thresholds.json").is_file()
    assert (run_dir / "verifier_thresholds.md").is_file()

    attempts = list((run_dir / "output" / ".neurosnake" / "attempts").iterdir())
    assert len(attempts) == 1
    attempt = attempts[0]
    assert Path((run_dir / "attempt.txt").read_text(encoding="utf-8").strip()).resolve() == attempt.resolve()
    assert (run_dir / "snakemake.log").read_bytes() == (attempt / "snakemake.log").read_bytes()
    # Full validation lists the input files; static validation would record none.
    assert json.loads((attempt / "attempt.json").read_text(encoding="utf-8"))["run_identity"]["inputs"] > 0

    config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert os.path.realpath(config["output_path"]) == os.path.realpath(run_dir / "output")


def _execute(tmp_path, run_dir, fake_bin, **extra):
    is_full = extra.get("DEMO_PROFILE") == "full"
    default_env = {}
    if is_full and "FS_LICENSE" not in extra:
        default_env["FS_LICENSE"] = _fake_fs_license(tmp_path)
    return subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=_fake_images(tmp_path / "containers", full=is_full),
            CONTAINER_RUNTIME="singularity",
            **default_env,
            **extra,
        ),
    )


def test_execute_binds_the_same_paths_through_the_environment_and_a_run_profile(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"
    _execute(tmp_path, run_dir, fake_bin)

    expected = [
        str(ROOT),
        os.path.realpath(tmp_path / "phantom"),
        os.path.realpath(run_dir / "output"),
        os.path.realpath(run_dir),
    ]
    log = (run_dir / "snakemake.log").read_text(encoding="utf-8")
    assert "--software-deployment-method apptainer" in log
    assert f"--profile {os.path.realpath(run_dir / 'profile')}" in log

    profile = yaml.safe_load((run_dir / "profile" / "config.yaml").read_text(encoding="utf-8"))
    assert profile["software-deployment-method"] == "apptainer"
    assert profile["printshellcmds"] is True
    args = profile["apptainer-args"]
    assert args.split()[0] == "--cleanenv"
    for path in expected:
        assert f"-B {path}" in args

    match = re.search(r"bind env: APPTAINER_BIND=(\S*) SINGULARITY_BIND=(\S*)", log)
    assert match, log
    assert match.group(1) == match.group(2) == ",".join(expected)


FULL_MODE_PINNED_THREADS = {
    "denoise_mri3": 4,
    "bias_correction_mri3": 4,
    "eddy_and_topup_singleshell": 4,
    "t1_bias_correction_ants": 4,
    "t1_brain_correction_with_mask_ants": 4,
    "mni_to_t1_ants": 4,
    "rigid_t1_2dwi_ants": 4,
    "fod_mrtrix_ss": 4,
}


def test_full_mode_run_profile_pins_the_threads_of_the_rules_shared_with_fast_mode(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"
    _execute(tmp_path, run_dir, fake_bin, DEMO_PROFILE="full", CORES="18")

    profile = yaml.safe_load((run_dir / "profile" / "config.yaml").read_text(encoding="utf-8"))
    assert profile["set-threads"] == FULL_MODE_PINNED_THREADS
    # The MRtrix3 engine keeps its own thread count (tckgen 18).
    assert not any("mrtrix_ct" in name or name.startswith("tt5_") for name in profile["set-threads"])


def test_every_pinned_rule_exists_and_declares_more_threads_than_fast_mode_gives_it():
    """A renamed rule would make its pin a silent no-op (Snakemake only warns)."""
    sources = "\n".join(path.read_text(encoding="utf-8")
                         for path in (ROOT / "workflow/rules_singularity").rglob("*.smk"))
    for name, pinned in FULL_MODE_PINNED_THREADS.items():
        blocks = re.findall(rf"^\s*rule {name}:\n(.*?)(?=^\s*(?:rule|checkpoint) \w+:|\Z)",
                            sources, flags=re.M | re.S)
        assert blocks, f"no rule {name}"
        for block in blocks:
            declared = re.search(r"^\s*threads:\s*(.+)$", block, flags=re.M)
            assert declared, f"rule {name} declares no threads"
            literal = re.fullmatch(r"\d+", declared.group(1).strip())
            default = re.search(r",\s*(\d+)\)\s*$", declared.group(1))
            value = int(literal.group(0)) if literal else int(default.group(1))
            assert value > pinned, (name, value)


def test_fast_mode_run_profile_pins_no_threads(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"
    _execute(tmp_path, run_dir, fake_bin)

    profile = yaml.safe_load((run_dir / "profile" / "config.yaml").read_text(encoding="utf-8"))
    assert "set-threads" not in profile


def test_demo_config_reads_the_phantom_5tt_instead_of_running_5ttgen():
    config = yaml.safe_load((ROOT / "demo/config_demo.yaml").read_text(encoding="utf-8"))
    assert config["five_tt"] == {"source": "provided", "path": "DEMO_DIR/5TT.nii.gz"}


def test_execute_from_a_symlinked_checkout_binds_the_resolved_checkout(tmp_path):
    checkout = _copy_checkout(tmp_path / "checkout")
    link = tmp_path / "tmp" / "link"
    link.parent.mkdir()
    link.symlink_to(checkout, target_is_directory=True)
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"

    completed = subprocess.run(
        ["bash", str(link / "demo" / "run_demo.sh"), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=_fake_images(tmp_path / "containers"),
            CONTAINER_RUNTIME="singularity",
        ),
    )

    assert "[demo] summary:" in completed.stdout, completed.stderr
    profile = (run_dir / "profile" / "config.yaml").read_text(encoding="utf-8")
    assert str(link) not in profile
    assert f"-B {os.path.realpath(checkout)}" in profile
    assert str(link) not in (run_dir / "snakemake.log").read_text(encoding="utf-8")


def test_snakemake_extra_args_variable_is_not_read(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"
    completed = _execute(tmp_path, run_dir, fake_bin, SNAKEMAKE_EXTRA_ARGS="--latency-wait 7")

    assert "[demo] summary:" in completed.stdout, completed.stderr
    log = (run_dir / "snakemake.log").read_text(encoding="utf-8")
    assert "--latency-wait" not in log
    assert "--allow-expert-snakemake-args" not in log


def test_execute_refuses_a_run_dir_whose_output_already_holds_files(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "output").mkdir(parents=True)
    (run_dir / "output" / "stale.txt").write_text("old run\n", encoding="utf-8")

    completed = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=_fake_images(tmp_path / "containers"),
            CONTAINER_RUNTIME="singularity",
        ),
    )

    assert completed.returncode == 1
    assert "already holds files" in completed.stderr
    assert (run_dir / "output" / "stale.txt").read_text(encoding="utf-8") == "old run\n"
    assert not (run_dir / "snakemake.log").exists()


def test_execute_refuses_to_start_without_all_five_images(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    containers = _fake_images(tmp_path / "containers", image_set="split")
    (containers / "ants.sif").unlink()

    completed = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=tmp_path / "run",
            CONTAINER_DIR=containers,
            CONTAINER_SET="split",
            CONTAINER_RUNTIME="singularity",
        ),
    )

    assert completed.returncode == 1
    assert "missing container" in completed.stderr
    assert "ants.sif" in completed.stderr
    assert "--profile split" in completed.stderr
    assert not (tmp_path / "run" / "snakemake.log").exists()
    # The checks run before the phantom is generated or any output is written.
    assert not (tmp_path / "phantom").exists()


def _argv_logging_python(directory):
    """A `python` that appends its arguments to a log, then runs the real interpreter."""
    bin_dir = directory / "logging-python-bin"
    bin_dir.mkdir(parents=True)
    tool = bin_dir / "python"
    tool.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$DEMO_ARGV_LOG"\n'
        f"exec {shlex.quote(sys.executable)} \"$@\"\n",
        encoding="utf-8",
    )
    tool.chmod(0o755)
    return bin_dir


def test_execute_runs_neurosnake_with_full_validation_and_the_dry_run_with_static(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    logging_bin = _argv_logging_python(tmp_path)
    argv_log = tmp_path / "argv.log"
    env = _env(
        [fake_bin, logging_bin],
        DEMO_ARGV_LOG=argv_log,
        DEMO_DIR=tmp_path / "phantom",
        CONTAINER_RUNTIME="singularity",
        CORES="2",
    )

    dry = subprocess.run(
        ["bash", str(RUN_DEMO)],
        capture_output=True,
        text=True,
        check=False,
        env={**env, "RUN_DIR": str(tmp_path / "dry-run"), "CONTAINER_DIR": str(tmp_path / "no-containers")},
    )
    assert dry.returncode == 0, dry.stderr
    dry_calls = [line for line in argv_log.read_text(encoding="utf-8").splitlines() if "-m neurosnake" in line]
    plan_calls = [call for call in dry_calls if "neurosnake plan" in call]
    assert plan_calls and all("--static-validation" in call for call in plan_calls)
    argv_log.unlink()

    run_dir = tmp_path / "run"
    completed = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env={**env, "RUN_DIR": str(run_dir), "CONTAINER_DIR": str(_fake_images(tmp_path / "containers"))},
    )
    assert "[demo] summary:" in completed.stdout, completed.stderr
    calls = [line for line in argv_log.read_text(encoding="utf-8").splitlines() if "-m neurosnake" in line]
    assert [call for call in calls if "neurosnake run" in call]
    assert [call for call in calls if "neurosnake plan" in call]
    assert not [call for call in calls if "--static-validation" in call]


# --- PBS wrapper ------------------------------------------------------------------


def _pbs_env(checkout, base, mode=None, **extra):
    """PBS environment for run_demo_pbs.sh: a fake conda env with fake snakemake, output under ``base``."""
    conda = base / "conda"
    if not (conda / "bin").exists():
        _fake_tools(conda, "bin")
    env = _env(
        [conda / "bin", _python_bin()],
        PBS_O_WORKDIR=checkout,
        PBS_JOBID="4242.pbs",
        PBS_NCPUS="2",
        NEUROSNAKE_CONDA_ENV=conda,
        CONTAINER_DIR=base / "no-containers" if mode == "dryrun" else _fake_images(base / "containers"),
        CONTAINER_RUNTIME="singularity",
        DEMO_DIR=base / "phantom",
        RUN_DIR=base / "run",
    )
    if mode is not None:
        env["DEMO_MODE"] = mode
    env.update({key: str(value) for key, value in extra.items()})
    return env


def _run_pbs(env):
    return subprocess.run(
        ["bash", str(RUN_DEMO_PBS)], capture_output=True, text=True, env=env, check=False
    )


def _pbs_checkout(base):
    return _copy_checkout(base / "checkout")


@pytest.mark.parametrize("mode", ["dryrun", "execute", "both"])
def test_pbs_mode_selects_dry_run_execute_or_both(tmp_path, mode):
    checkout = _pbs_checkout(tmp_path)
    completed = _run_pbs(_pbs_env(checkout, tmp_path, mode=mode))
    stdout = completed.stdout
    planned = stdout.count("[demo] planning the run")

    if mode == "dryrun":
        assert completed.returncode == 0, completed.stderr
        assert planned == 1
        assert "dry run complete" in stdout
        assert "executing with" not in stdout
        assert (tmp_path / "run" / "dryrun.log").is_file()
        assert not (tmp_path / "run" / "snakemake.log").exists()
    elif mode == "execute":
        assert planned == 1
        assert "dry run complete" not in stdout
        assert "executing with" in stdout
        assert (tmp_path / "run" / "snakemake.log").is_file()
        assert (tmp_path / "run" / "timing.json").is_file()
    else:
        assert planned == 2
        assert "dry run complete" in stdout
        assert "executing with" in stdout
        assert (tmp_path / "run" / "snakemake.log").is_file()


def test_pbs_rejects_an_unknown_demo_mode_before_doing_anything(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    completed = _run_pbs(_pbs_env(checkout, tmp_path, mode="sometimes"))

    assert completed.returncode == 1
    assert "DEMO_MODE must be dryrun, execute or both" in completed.stderr
    assert not (tmp_path / "run").exists()


def test_pbs_keeps_a_run_dir_given_by_the_site(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    site_run = tmp_path / "scratch" / "demo-run"
    env = _pbs_env(checkout, tmp_path, mode="dryrun", RUN_DIR=site_run)

    completed = _run_pbs(env)

    assert completed.returncode == 0, completed.stderr
    assert (site_run / "dryrun.log").is_file()


def test_pbs_runs_from_an_unpacked_tree_without_git(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    shutil.rmtree(checkout / ".git")

    completed = _run_pbs(_pbs_env(checkout, tmp_path, mode="dryrun"))

    assert completed.returncode == 0, completed.stderr
    assert "dry run complete" in completed.stdout
    assert (tmp_path / "run" / "dryrun.log").is_file()


def test_pbs_refuses_a_git_entry_that_git_cannot_read(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    shutil.rmtree(checkout / ".git")
    (checkout / ".git").mkdir()

    completed = _run_pbs(_pbs_env(checkout, tmp_path, mode="dryrun"))

    assert completed.returncode == 1
    assert "git cannot read" in completed.stderr
    assert not (tmp_path / "run").exists()


def test_pbs_refuses_a_detached_head(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    _git(checkout, "checkout", "-q", "--detach")

    completed = _run_pbs(_pbs_env(checkout, tmp_path, mode="dryrun"))

    assert completed.returncode == 1
    assert "detached HEAD" in completed.stderr
    assert not (tmp_path / "run").exists()


def test_pbs_refuses_uncommitted_tracked_changes_but_not_untracked_files(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    (checkout / "untracked.txt").write_text("scratch\n", encoding="utf-8")

    untracked = _run_pbs(_pbs_env(checkout, tmp_path, mode="dryrun"))
    assert untracked.returncode == 0, untracked.stderr

    (checkout / "demo" / "README.md").write_text("edited\n", encoding="utf-8")
    dirty = _run_pbs(_pbs_env(checkout, tmp_path, mode="dryrun", RUN_DIR=tmp_path / "dirty-run"))

    assert dirty.returncode == 1
    assert "uncommitted tracked changes" in dirty.stderr
    assert not (tmp_path / "dirty-run").exists()


@pytest.mark.parametrize("cpus", ["18", "19"])
def test_pbs_full_mode_refuses_fewer_than_20_cpus_before_planning(tmp_path, cpus):
    checkout = _pbs_checkout(tmp_path)
    completed = _run_pbs(_pbs_env(checkout, tmp_path, mode="dryrun", DEMO_PROFILE="full", PBS_NCPUS=cpus))

    assert completed.returncode == 1
    assert f"PBS_NCPUS is '{cpus}'" in completed.stderr
    assert "DEMO_PROFILE=full needs at least 20 CPUs" in completed.stderr
    assert not (tmp_path / "run").exists()


def test_pbs_full_mode_accepts_20_cpus_and_plans_the_full_profile(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    completed = _run_pbs(_pbs_env(checkout, tmp_path, mode="dryrun", DEMO_PROFILE="full", PBS_NCPUS="20"))

    assert completed.returncode == 0, completed.stderr
    plan = json.loads((tmp_path / "run" / "plan.json").read_text(encoding="utf-8"))
    assert plan["cores"] == 20
    assert any(layer.endswith("config_full.resolved.yaml") for layer in plan["config_layers"])


def test_pbs_full_execute_requires_fs_license_before_running(tmp_path):
    checkout = _pbs_checkout(tmp_path)
    env = _pbs_env(checkout, tmp_path, mode="execute", DEMO_PROFILE="full", PBS_NCPUS="20")
    env.pop("FS_LICENSE", None)
    completed = _run_pbs(env)

    assert completed.returncode == 1
    assert "FS_LICENSE" in completed.stderr
    assert not (tmp_path / "run").exists()


def test_full_execute_requires_fs_license_and_freesurfer_fsl_ants_before_compute(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    containers = _fake_images(tmp_path / "containers", full=True)

    # 1) Missing FS_LICENSE fails fast before phantom generation
    no_lic = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env={
            k: v
            for k, v in _env(
                [fake_bin, _python_bin()],
                DEMO_PROFILE="full",
                CORES="18",
                DEMO_DIR=tmp_path / "phantom-nolic",
                RUN_DIR=tmp_path / "run-nolic",
                CONTAINER_DIR=containers,
                CONTAINER_RUNTIME="singularity",
            ).items()
            if k != "FS_LICENSE"
        },
    )
    assert no_lic.returncode == 1
    assert "FS_LICENSE" in no_lic.stderr
    assert not (tmp_path / "phantom-nolic").exists()

    # 2) Missing freesurfer_fsl_ants.sif fails fast
    lic = _fake_fs_license(tmp_path)
    (containers / "freesurfer_fsl_ants.sif").unlink()
    no_fs_sif = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_PROFILE="full",
            CORES="18",
            FS_LICENSE=lic,
            DEMO_DIR=tmp_path / "phantom-nosif",
            RUN_DIR=tmp_path / "run-nosif",
            CONTAINER_DIR=containers,
            CONTAINER_RUNTIME="singularity",
        ),
    )
    assert no_fs_sif.returncode == 1
    assert "freesurfer_fsl_ants.sif" in no_fs_sif.stderr
    assert not (tmp_path / "phantom-nosif").exists()


def test_full_mode_resolves_synthmorph_override_and_fallback_order(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    containers = _fake_images(tmp_path / "containers", full=True)
    lic = _fake_fs_license(tmp_path)

    # Default fallback -> freesurfer_fsl_ants.sif
    run_default = tmp_path / "run-default"
    subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_PROFILE="full",
            CORES="18",
            FS_LICENSE=lic,
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_default,
            CONTAINER_DIR=containers,
            CONTAINER_RUNTIME="singularity",
        ),
    )
    cfg_default = yaml.safe_load((run_default / "config_full.resolved.yaml").read_text(encoding="utf-8"))
    assert cfg_default["singularity"]["synthmorph"].endswith("/freesurfer_fsl_ants.sif")
    assert os.path.realpath(cfg_default["singularity"]["fs_license"]) == os.path.realpath(lic)
    full_log = (run_default / "snakemake.log").read_text(encoding="utf-8")
    lic_match = re.search(
        r"fs_lic env: APPTAINERENV_FS_LICENSE=(\S+) SINGULARITYENV_FS_LICENSE=(\S+)",
        full_log,
    )
    assert lic_match, full_log
    assert lic_match.group(1) == lic_match.group(2) == "/opt/fs_license.txt"
    assert f"{os.path.realpath(lic)}:/opt/fs_license.txt" in full_log
    run_demo_text = RUN_DEMO.read_text(encoding="utf-8")
    assert 'export APPTAINERENV_FS_LICENSE="$fs_license_path"' in run_demo_text
    assert 'export SINGULARITYENV_FS_LICENSE="$fs_license_path"' in run_demo_text
    rec_names = [r["name"] for r in json.loads((run_default / "containers.json").read_text(encoding="utf-8"))]
    assert "freesurfer_fsl_ants" in rec_names and "synthmorph" in rec_names

    # synthmorph_latest.sif in CONTAINER_DIR takes precedence over default
    (containers / "synthmorph_latest.sif").write_bytes(b"fake synthmorph latest")
    run_latest = tmp_path / "run-latest"
    subprocess.run(
        ["bash", str(RUN_DEMO)],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_PROFILE="full",
            CORES="18",
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_latest,
            CONTAINER_DIR=containers,
            CONTAINER_RUNTIME="singularity",
        ),
    )
    cfg_latest = yaml.safe_load((run_latest / "config_full.resolved.yaml").read_text(encoding="utf-8"))
    assert cfg_latest["singularity"]["synthmorph"].endswith("/synthmorph_latest.sif")

    # Explicit SYNTHMORPH_SIF env override wins
    custom_sm = tmp_path / "custom_sm.sif"
    custom_sm.write_bytes(b"custom synthmorph")
    run_override = tmp_path / "run-override"
    subprocess.run(
        ["bash", str(RUN_DEMO)],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_PROFILE="full",
            CORES="18",
            SYNTHMORPH_SIF=custom_sm,
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_override,
            CONTAINER_DIR=containers,
            CONTAINER_RUNTIME="singularity",
        ),
    )
    cfg_override = yaml.safe_load((run_override / "config_full.resolved.yaml").read_text(encoding="utf-8"))
    assert os.path.realpath(cfg_override["singularity"]["synthmorph"]) == os.path.realpath(custom_sm)


def test_execute_invokes_companion_fsl_first_entry_ftb_and_agreement_steps(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    logging_bin = _argv_logging_python(tmp_path)
    argv_log = tmp_path / "companion-argv.log"
    run_dir = tmp_path / "run-companion"
    subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, logging_bin],
            DEMO_ARGV_LOG=argv_log,
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=_fake_images(tmp_path / "containers"),
            CONTAINER_RUNTIME="singularity",
            CORES="2",
        ),
    )
    logged = argv_log.read_text(encoding="utf-8")
    assert "run_fsl_first_entry.py" in logged
    ftb_lines = [line for line in logged.splitlines() if "check_find_the_biggest.py" in line]
    assert ftb_lines and "--require-measured-container" in ftb_lines[0]
    assert "verify_demo.py" in logged
    assert "audit_summary.py" in logged
    assert "compute_demo_agreement.py" in logged


def test_build_containers_help_lists_demo_full_and_all_version_variables():
    completed = subprocess.run(
        ["bash", str(BUILD_CONTAINERS), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    for token in ("demo-full", "FREESURFER_VERSION", "SYNTHSTRIP_VERSION"):
        assert token in completed.stdout, token


def test_resume_keeps_the_earlier_log_and_marks_the_run_as_not_clean(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "output" / "demo").mkdir(parents=True)
    (run_dir / "output" / "demo" / "partial.txt").write_text("x", encoding="utf-8")
    (run_dir / "snakemake.log").write_text("attempt 1\n", encoding="utf-8")
    env = _env(
        [fake_bin, _python_bin()],
        DEMO_DIR=tmp_path / "phantom",
        RUN_DIR=run_dir,
        CONTAINER_DIR=_fake_images(tmp_path / "containers"),
        CONTAINER_RUNTIME="singularity",
        CORES="2",
    )

    refused = subprocess.run(["bash", str(RUN_DEMO), "--execute"], capture_output=True, text=True, env=env)
    assert refused.returncode != 0
    assert "already holds files" in refused.stderr

    env["DEMO_RESUME"] = "1"
    resumed = subprocess.run(["bash", str(RUN_DEMO), "--execute"], capture_output=True, text=True, env=env)
    assert "RESUMING" in resumed.stdout
    attempts = list(run_dir.glob("snakemake.attempt-*.log"))
    assert len(attempts) == 1 and attempts[0].read_text(encoding="utf-8") == "attempt 1\n"
    timing = json.loads((run_dir / "timing.json").read_text(encoding="utf-8"))
    assert timing["resumed"] is True


def test_audit_timing_line_flags_a_resumed_run():
    sys.path.insert(0, str(RUN_DEMO.parent))
    import audit_summary

    clean = {"elapsed_seconds": 12, "start_utc": "a", "end_utc": "b", "snakemake_exit_status": 0, "resumed": False}
    assert "12 s" in audit_summary._timing_line(clean)
    assert "not a clean run" not in audit_summary._timing_line(clean)
    assert "not a clean run" in audit_summary._timing_line({**clean, "resumed": True})
    assert "not recorded" in audit_summary._timing_line(None)


# --- full mode (DEMO_PROFILE=full) ----------------------------------------------------

FULL_OVERLAY = DEMO / "config_demo_full.yaml"
THALAMUS_PRESET = ROOT / "workflow/configs/combos/thalamus.yaml"


STRIOSOME_PRESET = ROOT / "workflow/configs/combos/striosome_matrix.yaml"

# The only MRtrix3 engine keys that differ from each preset, by design (docs/demo.md).
OVERLAY_ENGINE_DIFFERENCES = {
    "thalamus": {"target_types"},
    "striosome_matrix": set(),
}


@pytest.mark.parametrize(
    "preset_name, preset_path",
    [("thalamus", THALAMUS_PRESET), ("striosome_matrix", STRIOSOME_PRESET)],
)
def test_full_overlay_mrtrix_engine_and_tckgen_match_each_preset_except_the_named_keys(preset_name, preset_path):
    preset = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
    overlay = yaml.safe_load(FULL_OVERLAY.read_text(encoding="utf-8"))
    engine = overlay["WTA_tractography"]["engines"]["mrtrix"]
    preset_engine = preset["WTA_tractography"]["engines"]["mrtrix"]

    differing = {key for key in engine.keys() | preset_engine.keys() if engine.get(key) != preset_engine.get(key)}
    assert differing == OVERLAY_ENGINE_DIFFERENCES[preset_name]
    assert engine["enabled"] is True
    assert engine["modes"] == ["competitive"]
    assert overlay["tckgen"] == preset["tckgen"]
    assert overlay["tckgen"]["profile"] == "p3_native_union_stop"
    assert overlay["mrtrix_nifti_export"] is True


def test_full_profile_refuses_fewer_than_18_cores_before_planning(tmp_path):
    run_dir = tmp_path / "run"
    completed = subprocess.run(
        ["bash", str(RUN_DEMO)],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [_python_bin()],
            DEMO_PROFILE="full",
            CORES="17",
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=tmp_path / "no-containers",
            CONTAINER_RUNTIME="singularity",
        ),
    )

    assert completed.returncode == 1
    assert "DEMO_PROFILE=full needs at least 18 cores" in completed.stderr
    assert not (tmp_path / "phantom").exists()
    assert not (run_dir / "dryrun.log").exists()


def test_demo_profile_must_name_a_known_mode(tmp_path):
    completed = subprocess.run(
        ["bash", str(RUN_DEMO)],
        capture_output=True,
        text=True,
        check=False,
        env=_env([_python_bin()], DEMO_PROFILE="turbo", DEMO_DIR=tmp_path / "phantom", RUN_DIR=tmp_path / "run"),
    )

    assert completed.returncode == 1
    assert "DEMO_PROFILE must be fast or full, got 'turbo'" in completed.stderr


@pytest.fixture(scope="module")
def full_dry_run(tmp_path_factory):
    """Run `run_demo.sh` in full mode (dry run) on 18 cores; return its run directory."""
    if shutil.which("snakemake", path=_env([_python_bin()])["PATH"]) is None:
        pytest.skip("snakemake not on PATH")
    base = tmp_path_factory.mktemp("demo-full-dry-run")
    checkout = _copy_checkout(base / "checkout")
    run_dir = base / "run"
    completed = subprocess.run(
        ["bash", str(checkout / "demo" / "run_demo.sh")],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [_python_bin()],
            DEMO_PROFILE="full",
            CORES="18",
            DEMO_DIR=base / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=base / "no-containers",
            CONTAINER_RUNTIME="singularity",
        ),
    )
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-4000:]
    return run_dir


def test_full_dry_run_adds_all_three_backends_and_mrtrix_p3_and_traversal_routes(full_dry_run):
    rows = _job_table((full_dry_run / "dryrun.log").read_text(encoding="utf-8"))
    plan = json.loads((full_dry_run / "plan.json").read_text(encoding="utf-8"))

    assert plan["total_jobs"] == 256
    assert any(layer.endswith("config_full.resolved.yaml") for layer in plan["config_layers"])
    assert plan["cores"] == 18
    # 2 hemispheres * 3 registration backends (ants, fsl, fs) = 6 jobs per tractography producer/consumer
    assert rows["tckgen_composite_mrtrix_ct_competitive_weighted"] == 6
    assert rows["postanalysis_native_target_stop_mrtrix_ct_competitive"] == 6
    assert rows["build_connectivity_target_parcellation"] == 6
    assert rows["mrtrix_competitive_results_to_nifti"] == 6
    assert rows["run_weighted_single_target_prob_tractography_fsl_competitive"] == 6
    assert rows["traversal_cell_mrtrix_st"] == 6
    assert rows["traversal_postanalysis_mrtrix_st"] == 6
    # All 3 registration families present (ANTs, FSL, license-free SynthMorph rigid + ANTs T1->DWI)
    assert rows["mni_to_t1_ants"] == 1
    assert rows["t12mni_nonlinear_fsl"] == 1
    assert rows["mni_to_t1_synthmorph_fs"] == 1
    assert rows["mni2dwi_seeds_ants"] == 2
    assert rows["t1_2dwi_seeds_fsl"] == 2
    assert rows["t1_2dwi_seed_fs"] == 2
    assert rows["merge_exclusions_ants"] == 1
    assert rows["merge_exclusions"] == 1
    assert rows["merge_exclusions_fs"] == 1
    assert "t1_to_dwi_synthmorph_fs" not in rows
    # FSL FIRST cannot segment the phantom T1, so 5TT comes from the phantom (`five_tt`).
    assert rows["tt5_mrtrix_provided"] == 1
    assert "tt5_mrtrix" not in rows


def test_fast_dry_run_keeps_the_four_core_plan_without_the_mrtrix_engine(dry_run):
    plan = json.loads((dry_run / "plan.json").read_text(encoding="utf-8"))
    rows = _job_table((dry_run / "dryrun.log").read_text(encoding="utf-8"))

    assert plan["total_jobs"] == 66
    assert plan["cores"] == 4
    assert not any("mrtrix_ct" in name for name in rows)
    assert not any("synthmorph" in name or name.endswith("_fs") for name in rows)
    assert not any(
        layer.endswith(("config_demo_full.yaml", "config_full.resolved.yaml"))
        for layer in plan["config_layers"]
    )


# --- image sets -------------------------------------------------------------------


def test_unknown_container_set_is_rejected_before_anything_runs(tmp_path):
    completed = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env([_python_bin()], DEMO_DIR=tmp_path / "phantom", CONTAINER_SET="bogus"),
    )

    assert completed.returncode == 2
    assert "CONTAINER_SET must be core or split" in completed.stderr
    assert not (tmp_path / "phantom").exists()


def test_execute_without_the_core_image_names_it_and_its_build_profile(tmp_path):
    fake_bin = _fake_tools(tmp_path)
    containers = _fake_images(tmp_path / "containers", image_set="split")

    completed = subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=tmp_path / "run",
            CONTAINER_DIR=containers,
            CONTAINER_RUNTIME="singularity",
        ),
    )

    assert completed.returncode == 1
    assert "neurosnake-core.sif" in completed.stderr
    assert "--profile demo " in completed.stderr or completed.stderr.rstrip().endswith("--profile demo")
    assert "CONTAINER_SET=split" in completed.stderr
    assert not (tmp_path / "phantom").exists()


@pytest.mark.parametrize("image_set", ["core", "split"])
def test_execute_renders_and_records_the_images_of_the_chosen_set(tmp_path, image_set):
    fake_bin = _fake_tools(tmp_path)
    containers = _fake_images(tmp_path / "containers", image_set=image_set)
    run_dir = tmp_path / "run"

    subprocess.run(
        ["bash", str(RUN_DEMO), "--execute"],
        capture_output=True,
        text=True,
        check=False,
        env=_env(
            [fake_bin, _python_bin()],
            DEMO_DIR=tmp_path / "phantom",
            RUN_DIR=run_dir,
            CONTAINER_DIR=containers,
            CONTAINER_SET=image_set,
            CONTAINER_RUNTIME="singularity",
            CORES="2",
        ),
    )

    expected = container_set.role_images(containers, image_set, "fast")
    singularity = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))["singularity"]
    assert singularity["fsl"] == str(expected["fsl"])
    assert singularity["mrtrix"] == str(expected["mrtrix_with_fsl"])
    assert singularity["mrtrix_ants"] == str(expected["mrtrix_with_ants"])
    records = json.loads((run_dir / "containers.json").read_text(encoding="utf-8"))
    assert {record["name"]: record["path"] for record in records} == {
        role: str(path.resolve()) for role, path in expected.items()
    }
