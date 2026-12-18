"""Contracts for the typed RunSpec and public NeuroSnake command surface."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake.config import ConfigError, resolve_run_spec, write_run_spec_schema  # noqa: E402
from neurosnake.planning import snakemake_command  # noqa: E402
from neurosnake.tool_options import render_argv, resolve_options  # noqa: E402
import neurosnake.cli as neurosnake_cli  # noqa: E402


def test_maintained_monolithic_configs_satisfy_the_whole_schema():
    resolved = resolve_run_spec([ROOT / "workflow/configs/config.yaml"])
    assert resolved.schema_version == "1.0.0"
    assert resolved.config.enabled_stages


@pytest.mark.parametrize("model", ["rigid", "affine", "deform", "joint"])
@pytest.mark.parametrize("backend", ["fsl", "fs", "ants"])
def test_runspec_accepts_every_supported_synthmorph_route(
    tmp_path: Path, model: str, backend: str
):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["mask_registration_fs"].update({"model": model, "t1_to_dwi_backend": backend})
    path = tmp_path / "synthmorph-route.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    resolved = resolve_run_spec([path])

    assert resolved.config.mask_registration_fs.model == model
    assert resolved.config.mask_registration_fs.t1_to_dwi_backend == backend


def test_supported_overlay_composition_is_typed_and_source_tracked():
    config = ROOT / "workflow/configs"
    resolved = resolve_run_spec(
        [
            config / "base.yaml",
            config / "datasets/hcp.yaml",
            config / "environments/wsl.yaml",
            config / "resources.yaml",
            config / "combos/thalamus.yaml",
        ]
    )
    assert resolved.config.pipeline_settings.compartments == ["thalamus"]
    assert resolved.sources["/pipeline_settings/compartments"].layer.endswith(
        "combos/thalamus.yaml"
    )
    assert resolved.sources["/schema_version"].kind == "neurosnake_default"


def test_atropos_ventricle_mask_defaults_to_all_interior_csf(tmp_path: Path):
    resolved = resolve_run_spec([ROOT / "workflow/configs/config.yaml"])
    selection = resolved.config.pipeline_settings.atropos_csf_selection
    assert selection.ventricle_mask == "interior_csf"

    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["pipeline_settings"]["atropos_csf_selection"] = {
        "ventricle_mask": "largest_component"
    }
    path = tmp_path / "largest.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    selection = resolve_run_spec([path]).config.pipeline_settings.atropos_csf_selection
    assert selection.ventricle_mask == "largest_component"

    raw["pipeline_settings"]["atropos_csf_selection"] = {"ventricle_mask": "largest"}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="CONFIG_SCHEMA_INVALID"):
        resolve_run_spec([path])


def test_unknown_whole_config_key_fails_closed(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["typo_threads"] = 12
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="CONFIG_SCHEMA_INVALID") as caught:
        resolve_run_spec([path])
    assert caught.value.record.path == "/typo_threads"


def test_legacy_stage_selector_is_normalized_per_layer(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["enabled_rules"] = raw.pop("enabled_stages")
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    resolved = resolve_run_spec([path])
    assert resolved.config.enabled_stages
    assert "deprecated" in resolved.warnings[0]


def test_tool_options_are_allowlisted_and_contextual(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["tool_options"] = {
        "mrtrix": {
            "tckgen": {
                "defaults": {"step_size_mm": 0.75},
                "contexts": {"single_target": {"stop": True}},
            }
        }
    }
    path = tmp_path / "options.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    resolved = resolve_run_spec([path])
    configured = resolved.config.tool_options.mrtrix.root["tckgen"].model_dump()
    values, sources = resolve_options("mrtrix", "tckgen", configured, "single_target")
    argv = render_argv("mrtrix", "tckgen", values)
    assert argv[argv.index("-step") + 1] == "0.75"
    assert "-stop" in argv
    assert sources["stop"] == "user_context:single_target"

    raw["tool_options"]["mrtrix"]["tckgen"]["defaults"]["raw_args"] = "--unsafe"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="CONFIG_SCHEMA_INVALID"):
        resolve_run_spec([path])


def test_emitted_json_schema_closes_tool_command_and_option_boundaries(tmp_path: Path):
    destination = tmp_path / "run-spec.schema.json"
    write_run_spec_schema(destination)
    schema = json.loads(destination.read_text())
    assert schema["$schema"].endswith("2020-12/schema")
    tools = schema["$defs"]["ToolOptions"]
    assert tools["additionalProperties"] is False
    tckgen = tools["properties"]["mrtrix"]["properties"]["tckgen"]
    assert tckgen["additionalProperties"] is False
    assert tckgen["properties"]["defaults"]["additionalProperties"] is False
    assert schema["$defs"]["QualityControl"]["additionalProperties"] is False


def test_quality_control_threshold_direction_is_typed(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["quality_control"] = {
        "thresholds": {"eddy_max_absolute_motion_mm": {"warning": 3.0, "fail": 2.0}}
    }
    path = tmp_path / "bad-qc.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="CONFIG_SCHEMA_INVALID"):
        resolve_run_spec([path])


def test_validate_command_has_machine_readable_output():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(LIB)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "neurosnake",
            "validate",
            "--static",
            "--format",
            "json",
            "--config",
            str(ROOT / "workflow/configs/config.yaml"),
        ],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["schema_version"] == "1.0.0"


def test_eddy_gpu_scheduling_is_opt_in():
    resolved = resolve_run_spec([ROOT / "workflow/configs/config.yaml"])
    assert resolved.config.dwi_preprocessing.eddy_gpu_slots == 0


def test_eddy_initrand_is_on_by_default():
    resolved = resolve_run_spec([ROOT / "workflow/configs/config.yaml"])
    assert resolved.config.dwi_preprocessing.eddy_initrand is True


def test_eddy_initrand_can_be_disabled(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["dwi_preprocessing"]["eddy_initrand"] = False
    path = tmp_path / "eddy-unseeded.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    resolved = resolve_run_spec([path])
    assert resolved.config.dwi_preprocessing.eddy_initrand is False


def test_cli_uses_cpu_profile_and_zero_gpus_by_default(monkeypatch):
    monkeypatch.delenv("GPU_COUNT", raising=False)
    args = neurosnake_cli.build_parser().parse_args(["plan"])
    assert args.gpu_count == 0
    assert neurosnake_cli._profile(args, ROOT).endswith("profiles/singularity/cpu")


def test_cli_gpu_profile_is_an_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("GPU_COUNT", raising=False)
    args = neurosnake_cli.build_parser().parse_args(["plan", "--gpu-count", "1"])
    assert neurosnake_cli._profile(args, ROOT).endswith("profiles/singularity/gpu")


def test_eddy_gpu_scheduling_accepts_only_zero_or_one(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["dwi_preprocessing"]["eddy_gpu_slots"] = 2
    path = tmp_path / "invalid-eddy-slots.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="CONFIG_SCHEMA_INVALID"):
        resolve_run_spec([path])


@pytest.mark.parametrize(
    "values",
    [
        {"cores": 0, "gpu_count": 1, "gpu_slots": None, "memory_mb": None},
        {"cores": 1, "gpu_count": -1, "gpu_slots": None, "memory_mb": None},
        {"cores": 1, "gpu_count": 1, "gpu_slots": -1, "memory_mb": None},
        {"cores": 1, "gpu_count": 1, "gpu_slots": None, "memory_mb": 0},
    ],
)
def test_execution_resource_arguments_fail_before_planning(values):
    args = type("Args", (), values)()
    with pytest.raises(ConfigError, match="RESOURCE_ARGUMENT_INVALID"):
        neurosnake_cli._validate_execution_resources(args)


def test_failed_identity_hash_leaves_no_attempt_directory(tmp_path: Path, monkeypatch):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    output = tmp_path / "output"
    raw["output_path"] = str(output)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    def fail(*args, **kwargs):
        raise neurosnake_cli.ExecutionError("RUN_IDENTITY_HASH_FAILED", "unreadable input")

    monkeypatch.setattr(neurosnake_cli, "build_run_identity", fail)
    monkeypatch.setattr(neurosnake_cli, "_run_stream", lambda *args, **kwargs: 0)
    status = neurosnake_cli.main(
        ["run", "--config", str(path), "--static-validation", "--profile", str(ROOT / "profiles/singularity/gpu")]
    )
    assert status != 0
    assert not (output / ".neurosnake/attempts").exists() or not any((output / ".neurosnake/attempts").iterdir())


def test_run_records_attempt_and_report_reads_it(tmp_path: Path, monkeypatch, capsys):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    output = tmp_path / "output"
    raw["output_path"] = str(output)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr(neurosnake_cli, "_run_stream", lambda *args, **kwargs: 0)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    status = neurosnake_cli.main(
        [
            "run",
            "--config",
            str(path),
            "--static-validation",
            "--profile",
            str(ROOT / "profiles/singularity/gpu"),
        ]
    )
    assert status == 0
    attempts = list((output / ".neurosnake/attempts").iterdir())
    assert len(attempts) == 1
    record = json.loads((attempts[0] / "attempt.json").read_text())
    assert record["status"] == "succeeded"
    assert record["exit_code"] == 0
    effective = yaml.safe_load((attempts[0] / "effective-config.yaml").read_text())
    assert "_input_manifest_path" not in effective

    identity = json.loads((attempts[0] / "run-identity.json").read_text())
    assert identity["schema_version"] == "neurosnake.run-identity.v1"
    assert identity["inputs"] == []
    assert identity["config_layers"][0]["sha256"]
    assert record["run_identity"] == {
        "path": "run-identity.json",
        "containers": len(identity["containers"]),
        "inputs": 0,
        "git_dirty": identity["git_dirty"],
    }

    receipt = (
        output / "merged/mrtrix_tract_ct/left_ants_results/artifact_validation.json"
    )
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.artifact-validation.v1",
                "status": "passed",
                "engine": "mrtrix",
                "identity": {"subject": "merged"},
                "inventory": [],
                "metrics": {
                    "streamline_count": 3,
                    "accepted_seed_count": 3,
                    "target_hit_voxels": 0,
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    capsys.readouterr()
    status = neurosnake_cli.main(
        ["report", "--output-path", str(output), "--format", "json"]
    )
    assert status == 0
    report = json.loads(capsys.readouterr().out)
    assert report["attempt"]["attempt_id"] == record["attempt_id"]
    assert report["artifact_validation"]["receipt_count"] == 1
    assert report["artifact_validation"]["streamline_count"] == 3


def test_report_returns_nonzero_for_failed_subject_qc(tmp_path: Path, capsys):
    output = tmp_path / "output"
    attempt = output / ".neurosnake/attempts/20260807T120000Z-test"
    attempt.mkdir(parents=True)
    (attempt / "attempt.json").write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.attempt.v1",
                "attempt_id": attempt.name,
                "status": "failed",
                "started_at": "2026-08-07T12:00:00+00:00",
                "finished_at": "2026-08-07T12:01:00+00:00",
                "exit_code": 1,
                "output_path": str(output),
            }
        ),
        encoding="utf-8",
    )
    report = output / "sub-01/qc/subject-report/report.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.subject-qc.v1",
                "subject": "sub-01",
                "overall_status": "FAIL",
            }
        ),
        encoding="utf-8",
    )

    status = neurosnake_cli.main(
        ["report", "--output-path", str(output), "--format", "json"]
    )
    assert status == 6
    payload = json.loads(capsys.readouterr().out)
    assert payload["subject_qc"]["counts"]["FAIL"] == 1


def test_deployment_method_is_passed_only_to_real_runs():
    arguments = dict(
        project_root=ROOT,
        config_file=Path("effective-config.yaml"),
        profile="",
        cores=1,
        gpu_count=0,
        gpu_slots=0,
        memory_mb=None,
        debug=False,
    )
    dry = snakemake_command(dry_run=True, **arguments)
    real = snakemake_command(dry_run=False, **arguments)
    assert "--software-deployment-method" not in dry
    assert real[real.index("--software-deployment-method") + 1] == "apptainer"


def test_plan_profile_drops_only_container_deployment_keys(tmp_path: Path):
    for name in ("cpu", "gpu"):
        source = ROOT / "profiles/singularity" / name
        work = tmp_path / name
        work.mkdir()
        planned = Path(neurosnake_cli._plan_profile(str(source), work))
        original = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
        kept = yaml.safe_load((planned / "config.yaml").read_text(encoding="utf-8"))
        assert "software-deployment-method" in original
        assert not set(kept) & neurosnake_cli._DEPLOYMENT_PROFILE_KEYS
        assert kept == {k: v for k, v in original.items() if k not in neurosnake_cli._DEPLOYMENT_PROFILE_KEYS}


def test_plan_profile_drops_underscore_spellings(tmp_path: Path):
    source = tmp_path / "profile"
    source.mkdir()
    (source / "config.yaml").write_text("use_apptainer: true\napptainer_args: --nv\nrerun-triggers: mtime\n", encoding="utf-8")
    planned = Path(neurosnake_cli._plan_profile(str(source), tmp_path))
    assert yaml.safe_load((planned / "config.yaml").read_text(encoding="utf-8")) == {"rerun-triggers": "mtime"}


def test_sealed_input_manifest_is_an_internal_snakemake_override(tmp_path: Path):
    manifest = tmp_path / "input-manifest.json"
    command = snakemake_command(
        project_root=ROOT,
        config_file=tmp_path / "effective-config.yaml",
        profile="",
        cores=1,
        gpu_count=0,
        gpu_slots=0,
        memory_mb=None,
        dry_run=True,
        debug=False,
        input_manifest=manifest,
    )
    assert "--config" in command
    assert f"_input_manifest_path={manifest}" in command


def test_rendered_demo_config_passes_static_validation(tmp_path: Path):
    rendered = tmp_path / "config_demo.yaml"
    core = tmp_path / "containers" / "neurosnake-core.sif"
    images = [
        f"IMAGE_{role}={core}"
        for role in ("FSL", "ANTS", "BASH_PYTHON", "MRTRIX_WITH_FSL", "MRTRIX_WITH_ANTS")
    ]
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "demo/render_config.py"),
            str(ROOT / "demo/config_demo.yaml"),
            str(rendered),
            f"DEMO_DIR={tmp_path / 'phantom'}",
            f"DEMO_OUTPUT={tmp_path / 'output'}",
            "CONTAINER_RUNTIME=apptainer",
            f"NEUROSNAKE_ROOT={ROOT}",
            *images,
        ],
        check=True,
        capture_output=True,
    )
    spec = resolve_run_spec([rendered])
    assert spec.config.singularity.runtime == "apptainer"
    assert spec.config.singularity.fsl == str(core)


def test_sigterm_during_run_records_interrupted_attempt(tmp_path: Path, monkeypatch):
    """A scheduler deadline sends SIGTERM; the run must stop like Ctrl-C and still record the attempt."""
    import signal

    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    output = tmp_path / "output"
    raw["output_path"] = str(output)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    previous = signal.getsignal(signal.SIGTERM)

    def terminated_stream(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        return 0

    monkeypatch.setattr(neurosnake_cli, "_run_stream", terminated_stream)
    status = neurosnake_cli.main(
        ["run", "--config", str(path), "--static-validation", "--profile", str(ROOT / "profiles/singularity/gpu")]
    )

    assert status == 5  # WORKFLOW_FAILED, the same as an interrupted run
    (attempt,) = list((output / ".neurosnake/attempts").iterdir())
    record = json.loads((attempt / "attempt.json").read_text())
    assert record["status"] == "interrupted"
    assert record["exit_code"] == 130
    assert record["interrupt_signal"] == "SIGTERM"
    assert signal.getsignal(signal.SIGTERM) == previous


def test_interrupted_stream_stops_the_whole_snakemake_process_group(tmp_path: Path, monkeypatch):
    """Job processes that outlive Snakemake must not keep writing while the cluster job copies back."""
    import signal
    import time

    pid_file = tmp_path / "grandchild.pid"
    script = f"trap '' TERM; sleep 300 & echo $! > {pid_file}; echo started; wait"

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    monkeypatch.setattr(neurosnake_cli, "_STOP_GRACE_SECONDS", 2)
    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 1.0)
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            neurosnake_cli._run_stream(
                ["bash", "-c", script], cwd=tmp_path, log=tmp_path / "run.log", environment=dict(os.environ)
            )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

    grandchild = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(grandchild, signal.SIGKILL)
        pytest.fail("a process of the interrupted run survived")
    assert time.monotonic() - started < 60


@pytest.mark.parametrize(
    "block, message",
    [
        ({"source": "provided"}, "five_tt.source 'provided' requires five_tt.path"),
        ({"source": "provided", "path": "  "}, "five_tt.source 'provided' requires five_tt.path"),
        ({"source": "fsl", "path": "/data/5TT.nii.gz"}, "five_tt.path is read only"),
        ({"source": "provided", "path": "sub-01/5TT.nii.gz"}, "five_tt.path must be an absolute path"),
        ({"source": "freesurfer"}, "CONFIG_SCHEMA_INVALID"),
    ],
)
def test_five_tt_block_rejects_inconsistent_sources(tmp_path: Path, block, message):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["five_tt"] = block
    path = tmp_path / "five-tt.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        resolve_run_spec([path])


def test_five_tt_block_is_optional_and_accepts_a_provided_image(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    assert "five_tt" not in raw
    assert resolve_run_spec([ROOT / "workflow/configs/config.yaml"]).config.five_tt is None
    raw["five_tt"] = {"source": "provided", "path": "/data/sub-01/5TT.nii.gz"}
    path = tmp_path / "five-tt.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    spec = resolve_run_spec([path]).config
    assert spec.five_tt.source == "provided"
    assert spec.five_tt.path == "/data/sub-01/5TT.nii.gz"


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"t1_brain_extraction": "provided"}, "t1_brain_extraction 'provided' requires pipeline_settings.t1_brain_mask"),
        ({"t1_brain_extraction": "provided", "t1_brain_mask": " "}, "t1_brain_extraction 'provided' requires"),
        ({"t1_brain_extraction": "ants", "t1_brain_mask": "/data/mask.nii.gz"}, "t1_brain_mask is read only"),
        ({"t1_brain_extraction": "provided", "t1_brain_mask": "sub-01/mask.nii.gz"}, "t1_brain_mask must be an absolute path"),
    ],
)
def test_provided_t1_brain_mask_rejects_inconsistent_settings(tmp_path: Path, settings, message):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    raw["pipeline_settings"].update(settings)
    path = tmp_path / "t1-mask.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        resolve_run_spec([path])


def test_provided_t1_brain_mask_is_optional_and_accepted(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    assert "t1_brain_mask" not in raw["pipeline_settings"]
    assert resolve_run_spec([ROOT / "workflow/configs/config.yaml"]).config.pipeline_settings.t1_brain_mask is None
    raw["pipeline_settings"].update({"t1_brain_extraction": "provided", "t1_brain_mask": "/data/sub-01/brain.nii.gz"})
    path = tmp_path / "t1-mask.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    settings = resolve_run_spec([path]).config.pipeline_settings
    assert settings.t1_brain_extraction == "provided"
    assert settings.t1_brain_mask == "/data/sub-01/brain.nii.gz"
