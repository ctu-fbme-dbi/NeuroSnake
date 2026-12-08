"""Public ``neurosnake validate|plan|run|report`` command interface."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from .attempts import RECORD_DIR, atomic_json, find_attempt, new_attempt, utc_now, write_yaml
from .artifact_validation import collect_artifact_validation
from .config import ResolvedRunSpec, resolve_run_spec, write_run_spec_schema
from . import subject_skip
from .errors import (
    ConfigError, EnvironmentUnavailableError, ExecutionError, NeuroSnakeError, PlanningError, PreflightError, ReportError,
    SubjectsSkippedError,
)
from .inputs import CohortInputManifest, resolve_input_cohort_with_skips
from .p3_maps import p3_tckgen_cores_error, p3_tckgen_threads_required
from .planning import ExecutionPlan, parse_job_counts, snakemake_command
from .preflight import Check, errors as check_errors, full_checks, static_checks
from .project import discover_project_root
from .run_identity import build_run_identity
from .subject_qc import collect_subject_qc, finalize_subject_reports, recorded_plan_configuration
from .tool_options import REGISTRY, command_catalog


VERSION = "1.0.0"


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("configuration")
    group.add_argument("config_positional", nargs="?", help=argparse.SUPPRESS)
    group.add_argument("--config", "-c", help="effective YAML configuration")
    group.add_argument("--dataset", help="dataset overlay name or YAML path")
    group.add_argument("--environment", help="environment overlay name or YAML path")
    group.add_argument("--combo", help="anatomy/profile overlay name or YAML path")
    group.add_argument("--resources", dest="resource_config", help="resource overlay path (default: configs/resources.yaml)")
    group.add_argument("--overlay", action="append", default=[], help="additional YAML layer; repeatable")
    group.add_argument("--project-root", help="NeuroSnake checkout root")


def _add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", help="Snakemake profile directory")
    parser.add_argument(
        "--wsl",
        action="store_true",
        help="use the bundled WSL GPU profile (explicit GPU compatibility option)",
    )
    parser.add_argument("--cores", type=int, default=int(os.environ.get("CORES", "15")))
    parser.add_argument("--gpu-count", type=int, default=int(os.environ.get("GPU_COUNT", "0")))
    parser.add_argument("--gpu-slots", type=int, default=None)
    parser.add_argument("--memory-mb", type=int, default=None, help="total local scheduling memory budget")
    parser.add_argument("--static-validation", action="store_true", help="skip host path/container preflight")
    parser.add_argument(
        "--fail-on-skip", action="store_true",
        help="exit 65 when a subject was skipped for its input data; the other subjects are still processed "
        "(also NEUROSNAKE_FAIL_ON_SKIP=1)",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--allow-expert-snakemake-args", action="store_true", help=argparse.SUPPRESS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neurosnake", description=__doc__)
    parser.add_argument("--version", action="version", version=f"NeuroSnake {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="validate the complete configuration and environment")
    _add_config_arguments(validate)
    validate.add_argument("--static", action="store_true", help="schema/dependency validation only")
    validate.add_argument("--format", choices=("text", "json"), default="text")
    validate.add_argument("--schema-output", help="write the versioned JSON Schema")
    validate.add_argument("--show-options", metavar="SUITE.COMMAND", help="show exposed options for one external command")

    plan = sub.add_parser("plan", help="validate and render the concrete Snakemake DAG")
    _add_config_arguments(plan)
    _add_execution_arguments(plan)
    plan.add_argument("--format", choices=("text", "json"), default="text")
    plan.add_argument("--save", help="write the plan JSON to this path")

    run = sub.add_parser("run", help="execute a validated local workflow attempt")
    _add_config_arguments(run)
    _add_execution_arguments(run)
    run.add_argument("--seed-output-dir", help="copy a prior output tree before running")
    run.add_argument("--touch-then-run", action="store_true", help="touch existing products, then compute missing work")
    run.add_argument(
        "--skip-limits-canary", action="store_true",
        help="do not measure that Snakemake respects --cores/--resources before the run (also NEUROSNAKE_LIMITS_CANARY=0)",
    )
    run.add_argument("--touch", action="store_true", help=argparse.SUPPRESS)

    report = sub.add_parser("report", help="summarize run-attempt and per-subject QC records")
    _add_config_arguments(report)
    report.add_argument("--output-path", help="output root (alternative to a config)")
    report.add_argument("--attempt", help="attempt ID or directory (default: latest)")
    report.add_argument("--format", choices=("text", "json"), default="text")
    report.add_argument("--no-scan", action="store_true", help="do not count result files and bytes")
    report.add_argument(
        "--rebuild-qc",
        action="store_true",
        help="regenerate subject QC reports and the cohort page from existing outputs (no pipeline jobs)",
    )
    report.add_argument(
        "--subject",
        action="append",
        default=[],
        help="with --rebuild-qc: limit to this subject; repeatable",
    )
    report.add_argument(
        "--recompute-stages",
        action="store_true",
        help="with --rebuild-qc: recompute every stage's figures and values, not only missing or stale ones",
    )
    return parser


def _named_layer(root: Path, category: str | tuple[str, ...], value: str) -> Path:
    """Resolve a layer name; with several categories the first existing file wins.

    When none exists, the path under the last category is returned so that the
    caller reports it as missing.
    """
    path = Path(value).expanduser()
    if path.suffix in {".yaml", ".yml"} or "/" in value:
        return path.resolve()
    categories = (category,) if isinstance(category, str) else category
    candidates = [(root / "workflow/configs" / name / f"{value}.yaml").resolve() for name in categories]
    return next((candidate for candidate in candidates if candidate.is_file()), candidates[-1])


def config_paths(args: argparse.Namespace, root: Path) -> list[Path]:
    direct = args.config or getattr(args, "config_positional", None)
    composed = [args.dataset, args.environment, args.combo]
    if direct and any(composed):
        raise ConfigError("CONFIG_SOURCE_CONFLICT", "--config cannot be combined with --dataset, --environment, or --combo.")
    if any(composed) and not all(composed):
        raise ConfigError("CONFIG_COMPOSITION_INCOMPLETE", "Composed configuration requires --dataset, --environment, and --combo.")
    if direct:
        paths = [Path(direct).expanduser().resolve()]
    elif all(composed):
        paths = [
            root / "workflow/configs/base.yaml",
            _named_layer(root, "datasets", args.dataset),
            _named_layer(root, "environments", args.environment),
            Path(args.resource_config).expanduser().resolve() if args.resource_config else root / "workflow/configs/resources.yaml",
            _named_layer(root, ("defaults", "combos"), args.combo),
        ]
    else:
        paths = [root / "workflow/configs/config.yaml"]
    paths.extend(Path(path).expanduser().resolve() for path in args.overlay)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ConfigError("CONFIG_FILE_NOT_FOUND", "Configuration layer does not exist.", path=missing[0], details=missing)
    return [path.resolve() for path in paths]


def _resolve(args: argparse.Namespace) -> tuple[Path, ResolvedRunSpec]:
    root = discover_project_root(args.project_root)
    return root, resolve_run_spec(config_paths(args, root))


def _checks(
    resolved: ResolvedRunSpec, root: Path, static: bool
) -> tuple[list[Check], CohortInputManifest | None, list[dict[str, Any]]]:
    """Preflight checks, the manifest of the subjects that stay, and one issue per skipped subject.

    A subject whose own input data are unfit is left out (``failure_taxonomy.SUBJECT_SKIPPABLE``);
    the manifest is ``None`` with a non-empty skip list when no subject remains.
    """
    readable = None if static else _environment_readable(resolved)
    manifest, skipped = (None, []) if static else resolve_input_cohort_with_skips(
        resolved.config, validate_content=True
    )
    if skipped and manifest is None:
        return [], None, skipped
    checks = (
        static_checks(resolved.config)
        if static
        else full_checks(
            resolved.config, project_root=root, input_manifest=manifest
        )
    )
    if readable is not None:
        checks.append(readable)
    checks.extend(
        Check("inputs:skipped", "warn", f"{issue['subject']} is skipped: [{issue['code']}] {issue['message']}")
        for issue in skipped
    )
    failed = check_errors(checks)
    if failed:
        raise PreflightError(
            "PREFLIGHT_FAILED", f"{len(failed)} preflight check(s) failed.",
            hint="Use --static/--static-validation only when host resources intentionally are not available.",
            details=[check.as_dict() for check in checks],
        )
    return checks, manifest, skipped


def _scheduler_job() -> str | None:
    for name in ("PBS_JOBID", "SLURM_JOB_ID"):
        if os.environ.get(name, "").strip():
            return os.environ[name].strip()
    return None


def _announce_skips(
    skipped: list[dict[str, Any]], resolved: ResolvedRunSpec, root: Path, *, mode: str,
    json_format: bool = False, record: str = "required",
) -> list[dict[str, Any]]:
    """Log every skipped subject and store its record in the output root.

    ``record``: ``required`` (a run never leaves a subject out without a record), ``best_effort``
    (a plan must work against a protected output root) or ``none`` (validate writes nothing).
    """
    if not skipped:
        return []
    commit = subject_skip.source_commit(root)
    records = [
        subject_skip.build_record(
            subject_skip.item_from_issue(issue), detected_at="run_preflight", mode=mode,
            job=_scheduler_job(), source_commit=commit,
        )
        for issue in skipped
    ]
    stream = sys.stderr if json_format else sys.stdout
    for item in records:
        for line in subject_skip.log_lines(item):
            print(line, file=stream, flush=True)
    if record != "none":
        try:
            subject_skip.write_records(resolved.config.output_path, records)
        except OSError as exc:
            if record == "required":
                raise PreflightError(
                    "ENV_SKIP_RECORD_NOT_WRITTEN",
                    f"{len(records)} subject(s) would be skipped, but the skip record cannot be written: {exc}.",
                    path=str(Path(resolved.config.output_path).expanduser()),
                    hint="Make the output root writable; a run never leaves a subject out without a record.",
                ) from exc
            print(f"WARNING: skip record could not be written to the output root ({exc}); the lines above are the record.", file=sys.stderr)
    return records


def _skipped_before_staging() -> int:
    """Subjects the cluster launcher already skipped at job start (it recorded them itself)."""
    raw = os.environ.get("NEUROSNAKE_SKIPPED_BEFORE_STAGING", "").strip()
    return int(raw) if raw.isdigit() else 0


def _skip_details(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"code": item["code"], "message": f"{item['subject']}: {item['message']}"} for item in records]


def _require_a_subject(manifest: CohortInputManifest | None, records: list[dict[str, Any]], *, json_format: bool = False) -> None:
    """Stop with exit 65 when every selected subject was skipped; nothing has been computed."""
    if manifest is not None or not records:
        return
    print(
        subject_skip.summary_line(processed=0, skipped=len(records) + _skipped_before_staging()),
        file=sys.stderr if json_format else sys.stdout, flush=True,
    )
    raise SubjectsSkippedError(
        subject_skip.NO_SUBJECT_LEFT, subject_skip.no_subject_left_message(records),
        hint="See .neurosnake/skipped_subjects.json in the output root; remove these subjects from the list.",
        details=_skip_details(records),
    )


def _finish_skips(
    args: argparse.Namespace, manifest: CohortInputManifest | None, records: list[dict[str, Any]],
    *, json_format: bool = False, completed: bool = True,
) -> None:
    """Final summary line; exit 65 under --fail-on-skip when the rest was processed and a subject was skipped."""
    if manifest is None:
        return  # static validation: the inputs were not audited
    print(
        subject_skip.summary_line(processed=len(manifest.subjects), skipped=len(records) + _skipped_before_staging()),
        file=sys.stderr if json_format else sys.stdout, flush=True,
    )
    if completed and records and subject_skip.fail_on_skip_requested(getattr(args, "fail_on_skip", False)):
        raise SubjectsSkippedError(
            subject_skip.SUBJECT_SKIPPED,
            f"{len(records)} subject(s) were skipped for their own input data and --fail-on-skip is set; "
            f"the other {len(manifest.subjects)} were processed.",
            hint="See .neurosnake/skipped_subjects.json in the output root.",
            details=_skip_details(records),
        )


def _drop_skipped(runtime_config: dict[str, Any], manifest: CohortInputManifest | None, records: list[dict[str, Any]]) -> None:
    """Keep the effective configuration in step with the sealed manifest when subjects were skipped."""
    settings = runtime_config.get("pipeline_settings")
    if records and manifest is not None and isinstance(settings, dict) and settings.get("subjects"):
        settings["subjects"] = list(manifest.subjects)


def _environment_readable(resolved: ResolvedRunSpec) -> Check:
    """Read one byte of every container, licence, mask and input root before anything else touches them.

    A storage fault is tried again a bounded number of times; one that stays stops the run in seconds
    with exit 75 and failure class ``environment``, before the inputs are validated or hashed.
    """
    from . import environment_check

    def _setting(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        try:
            return float(raw) if raw else default
        except ValueError as exc:
            raise ConfigError("RESOURCE_ARGUMENT_INVALID", f"{name} must be a number.") from exc

    record = environment_check.check_environment(
        environment_check.config_targets(resolved.runtime_dict()),
        attempts=int(_setting("NEUROSNAKE_ENVIRONMENT_CHECK_ATTEMPTS", environment_check.DEFAULT_ATTEMPTS)),
        wait=_setting("NEUROSNAKE_ENVIRONMENT_CHECK_WAIT", environment_check.DEFAULT_WAIT_SECONDS),
    )
    if record["verdict"] != "pass":
        error = EnvironmentUnavailableError if record["retriable"] else PreflightError
        raise error(
            record["code"], environment_check.failure_message(record),
            hint="Run the same command again; if it repeats, the storage or the environment needs the "
            "administrator." if record["retriable"] else "Fix the permissions of the named paths.",
            details=[
                {"code": record["code"], "message": f"{probe['label']}: {probe.get('error')}", "path": probe["path"]}
                for probe in record["probes"] if probe["outcome"] in ("transient", "denied")
            ],
        )
    message = f"{len(record['probes'])} host paths are readable"
    if record["recovered"]:
        message += f"; {len(record['recovered'])} answered only after a retry"
    return Check("environment:readable", "warn" if record["recovered"] else "ok", message)


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def _option_payload(identifier: str | None) -> dict[str, Any] | None:
    if not identifier:
        return None
    try:
        suite, command = identifier.split(".", 1)
        return command_catalog()[suite][command]
    except (ValueError, KeyError) as exc:
        known = [f"{suite}.{command}" for suite, commands in REGISTRY.items() for command in commands]
        raise ConfigError("TOOL_COMMAND_UNKNOWN", f"Unknown tool command {identifier!r}.", hint="Known commands: " + ", ".join(known)) from exc


def command_validate(args: argparse.Namespace) -> int:
    root, resolved = _resolve(args)
    checks, manifest, skipped = _checks(resolved, root, args.static)
    records = _announce_skips(skipped, resolved, root, mode="validate", json_format=args.format == "json", record="none")
    _require_a_subject(manifest, records, json_format=args.format == "json")
    if args.schema_output:
        write_run_spec_schema(args.schema_output)
    payload = {
        "valid": True, "schema_version": resolved.schema_version,
        "layers": resolved.layers, "warnings": resolved.warnings,
        "checks": [check.as_dict() for check in checks],
        "input_manifest": manifest.as_dict() if manifest else None,
        "option_registry": _option_payload(args.show_options),
        "schema_output": str(Path(args.schema_output).resolve()) if args.schema_output else None,
    }
    if records:
        payload["skipped_subjects"] = records
    if args.format == "json":
        print(_json(payload))
    else:
        print(f"VALID: RunSpec {resolved.schema_version}")
        for check in checks:
            print(f"  {check.status.upper():5} {check.name}: {check.message}" + (f" [{check.path}]" if check.path else ""))
        for warning in resolved.warnings:
            print(f"  WARN  {warning}")
        if payload["option_registry"]:
            print(_json(payload["option_registry"]))
        if args.schema_output:
            print(f"Schema: {payload['schema_output']}")
    return 0


def _profile(args: argparse.Namespace, root: Path) -> str:
    if args.wsl and args.profile:
        raise ConfigError("PROFILE_CONFLICT", "--wsl and --profile are mutually exclusive.")
    default_profile = "gpu_wsl" if args.wsl else ("gpu" if args.gpu_count else "cpu")
    raw = args.profile or str(root / "profiles/singularity" / default_profile)
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise PreflightError("PROFILE_NOT_FOUND", "Snakemake profile directory does not exist.", path=str(path))
    return str(path)


# Container keys of a profile. Snakemake refuses to build a DAG for container
# deployment without a runtime, and a plan needs only the DAG.
_DEPLOYMENT_PROFILE_KEYS = frozenset({
    "software-deployment-method", "sdm", "use-apptainer", "use-singularity",
    "apptainer-args", "singularity-args",
})


def _plan_profile(profile: str, directory: Path) -> str:
    source = Path(profile) / "config.yaml"
    try:
        values = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise PreflightError("PROFILE_INVALID", "Snakemake profile cannot be read.", path=str(source)) from exc
    if not isinstance(values, dict):
        raise PreflightError("PROFILE_INVALID", "Snakemake profile must be a mapping.", path=str(source))
    target = directory / "plan-profile"
    target.mkdir()
    write_yaml(target / "config.yaml", {k: v for k, v in values.items() if str(k).replace("_", "-") not in _DEPLOYMENT_PROFILE_KEYS})
    return str(target)


def _make_plan(
    args: argparse.Namespace,
    root: Path,
    resolved: ResolvedRunSpec,
    effective: Path,
    input_manifest: Path | None = None,
) -> ExecutionPlan:
    profile = _profile(args, root)
    slots = _validate_execution_resources(args)
    _validate_p3_tckgen_cores(args.cores, resolved.runtime_dict())
    argv = snakemake_command(
        project_root=root, config_file=effective, profile=_plan_profile(profile, effective.parent), cores=args.cores,
        gpu_count=args.gpu_count, gpu_slots=slots, memory_mb=args.memory_mb,
        dry_run=True, debug=args.debug, input_manifest=input_manifest,
    )
    argv.extend(_expert_args(args, root, effective))
    try:
        environment = os.environ.copy()
        cache = effective.parent / "cache"
        cache.mkdir(exist_ok=True)
        environment["XDG_CACHE_HOME"] = str(cache)
        process = subprocess.run(
            argv, cwd=root, env=environment, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False,
        )
    except OSError as exc:
        raise PlanningError("SNAKEMAKE_NOT_FOUND", "Could not execute Snakemake.", hint="Install the NeuroSnake environment and activate it.") from exc
    if process.returncode:
        raise PlanningError("DAG_PLANNING_FAILED", "Snakemake rejected the resolved workflow DAG.", details={"command": argv, "returncode": process.returncode, "output": process.stdout})
    counts = parse_job_counts(process.stdout)
    return ExecutionPlan(
        snakefile=str(root / "workflow/NeuroSnake.smk"), config_layers=resolved.layers,
        profile=profile, cores=args.cores, enabled_stages=resolved.config.enabled_stages,
        execution_scope=resolved.config.execution_scope.model_dump(), command=argv,
        job_counts=counts, total_jobs=sum(counts.values()), dry_run_output=process.stdout,
    )


def command_plan(args: argparse.Namespace) -> int:
    root, resolved = _resolve(args)
    json_format = args.format == "json"
    _, manifest, skipped = _checks(resolved, root, args.static_validation)
    records = _announce_skips(skipped, resolved, root, mode="plan", json_format=json_format, record="best_effort")
    _require_a_subject(manifest, records, json_format=json_format)
    with tempfile.TemporaryDirectory(prefix="neurosnake-plan-") as directory:
        effective = Path(directory) / "effective.yaml"
        # A plan must be read-only even when the configured output contains
        # protected products.  Build the same DAG against an isolated output
        # root so Snakemake never interprets host permissions as a planning
        # failure or mutates workflow metadata beside real results.
        runtime_config = _runtime_config(args, resolved)
        _drop_skipped(runtime_config, manifest, records)
        runtime_config["output_path"] = str(Path(directory) / "planned-output")
        if manifest:
            manifest_path = Path(directory) / "input-manifest.json"
            atomic_json(manifest_path, manifest.as_dict())
        write_yaml(effective, runtime_config)
        plan = _make_plan(
            args,
            root,
            resolved,
            effective,
            manifest_path if manifest else None,
        )
    payload = plan.as_dict()
    payload["input_manifest"] = manifest.as_dict() if manifest else None
    if records:
        payload["skipped_subjects"] = records
    if args.save:
        atomic_json(Path(args.save).expanduser().resolve(), payload)
    if args.format == "json":
        print(_json(payload))
    else:
        print(f"PLAN: {plan.total_jobs} jobs across {len(plan.job_counts)} rules")
        for rule, count in sorted(plan.job_counts.items()):
            print(f"  {count:5d}  {rule}")
        print(f"Scope: {plan.execution_scope['boundary']}")
        print("Command: " + " ".join(plan.command))
    _finish_skips(args, manifest, records, json_format=json_format)
    return 0


def _seed_output(seed: str, output: str) -> None:
    source, destination = Path(seed).expanduser().resolve(), Path(output).expanduser().resolve()
    if not source.is_dir():
        raise ExecutionError("SEED_NOT_FOUND", "Seed output directory does not exist.", path=str(source))
    if destination == source:
        return
    if source in destination.parents:
        raise ExecutionError("SEED_DESTINATION_NESTED", "output_path cannot be inside the seed directory.")
    if destination.exists() and any(destination.iterdir()):
        raise ExecutionError("SEED_DESTINATION_NOT_EMPTY", "output_path already contains files; seed only into an empty directory.", path=str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True, copy_function=shutil.copy2)


# Seconds Snakemake gets to stop its running jobs after an interrupt before its process group is killed.
_STOP_GRACE_SECONDS = 120


def _signal_group(process: subprocess.Popen, signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def _run_stream(argv: list[str], *, cwd: Path, log: Path, environment: dict[str, str]) -> int:
    with log.open("a", encoding="utf-8") as handle:
        # Own process group: on interrupt every job process is stopped, so none keeps writing
        # into the output tree while a cluster job copies it back.
        process = subprocess.Popen(
            argv, cwd=cwd, env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                handle.write(line)
                handle.flush()
            return process.wait()
        except KeyboardInterrupt:
            ignored = {signum: signal.signal(signum, signal.SIG_IGN) for signum in (signal.SIGINT, signal.SIGTERM)}
            try:
                _signal_group(process, signal.SIGTERM)

                def _drain() -> None:
                    # Keep reading, or Snakemake blocks on a full pipe while it shuts down.
                    try:
                        for line in process.stdout:
                            handle.write(line)
                    except (OSError, ValueError):
                        pass

                reader = threading.Thread(target=_drain, daemon=True)
                reader.start()
                try:
                    process.wait(timeout=_STOP_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
                reader.join(timeout=5)
            finally:
                _signal_group(process, signal.SIGKILL)
                process.wait()
                for signum, handler in ignored.items():
                    signal.signal(signum, handler)
            raise


def _license_environment(resolved: ResolvedRunSpec) -> dict[str, str]:
    environment = os.environ.copy()
    license_path = resolved.config.singularity.fs_license.strip()
    if license_path:
        absolute = str(Path(license_path).expanduser().resolve())
        for prefix in ("APPTAINER", "SINGULARITY"):
            key = f"{prefix}_BIND"
            environment[key] = f"{environment[key]}," if environment.get(key) else ""
            environment[key] += f"{absolute}:/opt/fs_license.txt"
            environment[f"{prefix}ENV_FS_LICENSE"] = "/opt/fs_license.txt"
    environment["NEUROSNAKE_ENV_VALIDATED"] = "1"
    return environment


def _runtime_config(args: argparse.Namespace, resolved: ResolvedRunSpec) -> dict[str, Any]:
    """Runtime mapping for Snakemake.

    The run spec always fills ``execution_scope`` with its default. The
    Snakefile treats any present ``execution_scope`` as explicit and refuses it
    together with expert Snakemake arguments, so with expert arguments the
    default is left out (absence means the same ``configured_outputs`` scope).
    A scope set by a config layer stays and still conflicts, as documented.
    """

    runtime_config = resolved.runtime_dict()
    if _expert_values(args) and not any(
        pointer == "/execution_scope" or pointer.startswith("/execution_scope/")
        for pointer, source in resolved.sources.items()
        if source.kind == "layer"
    ):
        runtime_config.pop("execution_scope", None)
    return runtime_config


def _expert_values(args: argparse.Namespace) -> list[str]:
    if not getattr(args, "allow_expert_snakemake_args", False):
        return []
    raw_json = os.environ.get("EXTRA_SNAKEMAKE_ARGS_JSON", "").strip()
    raw_legacy = os.environ.get("EXTRA_SNAKEMAKE_ARGS", "").strip()
    if raw_json and raw_legacy:
        raise ConfigError("EXECUTION_ARGV_CONFLICT", "Set only EXTRA_SNAKEMAKE_ARGS_JSON or deprecated EXTRA_SNAKEMAKE_ARGS.")
    try:
        values = json.loads(raw_json) if raw_json else shlex.split(raw_legacy)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ConfigError("EXECUTION_ARGV_INVALID", "Expert Snakemake arguments are not a valid JSON array/argv string.") from exc
    if not isinstance(values, list) or not all(isinstance(item, str) and item for item in values):
        raise ConfigError("EXECUTION_ARGV_INVALID", "Expert Snakemake arguments must be a JSON string array.")
    return values


def _expert_args(args: argparse.Namespace, root: Path, effective: Path) -> list[str]:
    values = _expert_values(args)
    if not values:
        return []
    helper = root / "workflow/scripts/execution_scope.py"
    inspect = [sys.executable, str(helper), "inspect", str(effective), "--extra-args-json", json.dumps(values)]
    if os.environ.get("NEUROSNAKE_STRICT_CONFIRMATORY", "").lower() in {"1", "true", "yes"}:
        inspect.append("--strict-confirmatory")
    checked = subprocess.run(inspect, cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if checked.returncode:
        raise ConfigError("EXECUTION_ARGV_REJECTED", checked.stderr.strip() or "Expert Snakemake arguments conflict with execution_scope.")
    return values


_CGROUP_UNLIMITED_BYTES = 1 << 62


def _cgroup_limit_bytes(path: Path) -> int | None:
    try:
        raw = path.read_text().strip()
    except OSError:
        return None
    if not raw.isdigit() or int(raw) >= _CGROUP_UNLIMITED_BYTES:
        return None
    return int(raw)


def _cgroup_memory_limit_kib(root: Path) -> int | None:
    """Smallest finite memory limit on the path from this process's cgroup up to the mount root."""
    mount = root / "sys/fs/cgroup"
    try:
        entries = [entry.split(":", 2) for entry in (root / "proc/self/cgroup").read_text().splitlines()]
    except OSError:
        entries = []
    entries = [entry for entry in entries if len(entry) == 3]
    base, limit_name, relative = mount, "memory.max", ""
    for _, controllers, path in entries:
        if "memory" in controllers.split(","):
            base, limit_name, relative = mount / "memory", "memory.limit_in_bytes", path
            break
    else:
        for hierarchy, controllers, path in entries:
            if hierarchy == "0" and controllers == "":
                relative = path
                break
    own = base / relative.lstrip("/")
    chain = [own, *own.parents]
    chain = chain[: chain.index(base) + 1] if base in chain else [base]
    limits = [value for directory in chain if (value := _cgroup_limit_bytes(directory / limit_name)) is not None]
    return min(limits) // 1024 if limits else None


def _scheduler_memory_limit_kib() -> int | None:
    """Memory the batch scheduler granted this job (PBS exports bytes in PBS_RESC_MEM)."""
    raw = os.environ.get("PBS_RESC_MEM", "").strip()
    if raw.isdigit() and 0 < int(raw) < _CGROUP_UNLIMITED_BYTES:
        return int(raw) // 1024
    return None


def _cluster_memory_budget(spec: ResolvedRunSpec, explicit: int | None, root: Path = Path("/")) -> int | None:
    """Snakemake mem_mb budget inside a cluster job.

    95% of the smallest of: the job's own memory cgroup limit, the scheduler grant and
    MemTotal. The root cgroup alone is not the job limit: on a PBS node it reads
    "unlimited", and the budget would be the whole node.
    """
    if explicit is not None or spec.config.runtime.mode != "cluster":
        return explicit
    override = os.environ.get("SNAKEMAKE_MEM_MB", "").strip()
    if override:
        try:
            value = int(override)
        except ValueError as exc:
            raise ConfigError(
                "RESOURCE_ARGUMENT_INVALID",
                "SNAKEMAKE_MEM_MB must be a positive integer.",
            ) from exc
        if value < 1:
            raise ConfigError("RESOURCE_ARGUMENT_INVALID", "SNAKEMAKE_MEM_MB must be a positive integer.")
        return value
    mem_total = 0
    try:
        for line in (root / "proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1])
                break
    except OSError:
        return None
    limits = [mem_total]
    for candidate in (_cgroup_memory_limit_kib(root), _scheduler_memory_limit_kib()):
        if candidate is not None:
            limits.append(candidate)
    finite = [value for value in limits if value > 0]
    if not finite:
        return None
    usable_kib = min(finite)
    return max(1, usable_kib // 1024 * 95 // 100)


def _validate_execution_resources(args: argparse.Namespace) -> int:
    slots = args.gpu_count if args.gpu_slots is None else args.gpu_slots
    if args.cores < 1 or args.gpu_count < 0 or slots < 0 or (args.memory_mb is not None and args.memory_mb < 1):
        raise ConfigError(
            "RESOURCE_ARGUMENT_INVALID",
            "cores and memory-mb must be positive; GPU counts must be non-negative.",
        )
    return slots


def _validate_p3_tckgen_cores(cores: int, runtime: dict[str, Any]) -> None:
    if p3_tckgen_threads_required(runtime) is None:
        return
    message = p3_tckgen_cores_error(cores)
    if message:
        raise ConfigError("P3_TCKGEN_CORES_INSUFFICIENT", message)


def _prove_scheduler_limits(
    args: argparse.Namespace, attempt: Path, memory_mb: int | None, metadata: dict[str, Any]
) -> dict[str, str]:
    """Measure that the installed Snakemake keeps --cores/--resources; stop the run if it does not.

    Returns the environment additions for the workflow. The measurement is skipped for
    static validation (tests, planning hosts) and on explicit request, and that is recorded.
    """
    from . import limits_canary, snakemake_compat

    requested_off = os.environ.get("NEUROSNAKE_LIMITS_CANARY", "").strip().lower() in {"0", "false", "no", "off"}
    if args.static_validation or getattr(args, "skip_limits_canary", False) or requested_off:
        metadata["limits_canary"] = {"status": "skipped"}
        return {}
    record = limits_canary.run_limits_canary(cores=args.cores, memory_mb=memory_mb, workdir=attempt)
    atomic_json(attempt / "limits-canary.json", record)
    metadata["limits_canary"] = {"status": "passed" if record["passed"] else "failed", "peak": record.get("peak")}
    print(
        "NEUROSNAKE_LIMITS_CANARY="
        + ("passed" if record["passed"] else "FAILED")
        + f" snakemake={record.get('snakemake_version')} fix={record.get('scheduler_fix', 'none')} peak={record.get('peak')}",
        flush=True,
    )
    if not record["passed"]:
        metadata.update({"status": "failed", "finished_at": utc_now(), "exit_code": PreflightError.exit_code})
        atomic_json(attempt / "attempt.json", metadata)
        raise PreflightError(
            "ENV_LIMITS_NOT_ENFORCED",
            "The installed Snakemake did not keep --cores/--resources in a test workflow: "
            + "; ".join(record["problems"]),
            path=str(attempt / "limits-canary.json"),
            hint="Use the pinned environment with the scheduler workaround or a Snakemake release from 9.17.1. "
            "Concurrency limits are what keeps a cluster job inside its CPU, memory and GPU grant.",
            details=record,
        )
    return {snakemake_compat.LIMITS_PROVEN_ENV: "1"}


def _write_run_contract(args, attempt: Path, checks, manifest, slots: int, memory_mb, runtime_config, metadata) -> None:
    """Record what this run was started under: checks by failure class, limits, frozen parameters."""
    from .p3_maps import P3_ANALYSIS_PARAMETERS
    from .run_contract import build_run_contract

    canary_path = attempt / "limits-canary.json"
    canary = _read_json(canary_path) if canary_path.is_file() else metadata.get("limits_canary")
    quality = runtime_config.get("quality_control") or {}
    record = build_run_contract(
        preflight_checks=[check.as_dict() for check in checks],
        subjects=len(manifest.subjects) if manifest else None,
        cores=args.cores, memory_mb=memory_mb, gpu_count=args.gpu_count, gpu_slots=slots,
        limits_canary=canary,
        frozen={
            "p3_seed_mask_boundary_tolerance_mm": P3_ANALYSIS_PARAMETERS["seed_mask_boundary_tolerance_mm"],
            "p3_tckgen_threads": p3_tckgen_threads_required(runtime_config),
            "qform_quaternion_precision": str(quality.get("qform_quaternion_precision", "error")),
            "connectivity_weighting": runtime_config.get("connectivity_weighting"),
        },
        git_commit=metadata.get("git_commit"), version=VERSION,
    )
    atomic_json(attempt / "run-contract.json", record)


def command_run(args: argparse.Namespace) -> int:
    root, resolved = _resolve(args)
    checks, manifest, skipped = _checks(resolved, root, args.static_validation)
    slots = _validate_execution_resources(args)
    _validate_p3_tckgen_cores(args.cores, resolved.runtime_dict())
    runtime = resolved.config.runtime
    seed = args.seed_output_dir or os.environ.get("SEED_OUTPUT_DIR", "").strip() or runtime.seed_output_dir
    touch_environment = os.environ.get("TOUCH_THEN_RUN", "").strip().lower() in {"1", "true", "yes", "y"}
    touch_then_run = args.touch_then_run or touch_environment or runtime.touch_then_run
    mark_done = args.touch or runtime.mark_done
    if mark_done and touch_then_run:
        raise ConfigError("RUNTIME_MODE_CONFLICT", "mark_done and touch-then-run are mutually exclusive.")
    # Before the first mutation of the output tree: log and record the skipped subjects, and stop
    # here when none is left.
    records = _announce_skips(
        skipped, resolved, root, mode="touch" if mark_done else ("touch_then_run" if touch_then_run else "run"),
    )
    _require_a_subject(manifest, records)
    if seed:
        _seed_output(seed, resolved.config.output_path)

    # Hashing can take minutes; a failure or interrupt here must not leave an
    # attempt directory without attempt.json.
    identity = build_run_identity(resolved, manifest, root)
    profile = _profile(args, root)
    attempt = new_attempt(resolved.config.output_path)
    effective = attempt / "effective-config.yaml"
    runtime_config = _runtime_config(args, resolved)
    _drop_skipped(runtime_config, manifest, records)
    if manifest:
        manifest_path = attempt / "input-manifest.json"
        atomic_json(manifest_path, manifest.as_dict())
    write_yaml(effective, runtime_config)
    atomic_json(attempt / "resolved-run-spec.json", resolved.model_dump(mode="json"))
    atomic_json(attempt / "preflight.json", [check.as_dict() for check in checks])
    atomic_json(attempt / "run-identity.json", identity)
    memory_mb = _cluster_memory_budget(resolved, args.memory_mb)
    common = snakemake_command(
        project_root=root, config_file=effective, profile=profile, cores=args.cores,
        gpu_count=args.gpu_count, gpu_slots=slots, memory_mb=memory_mb,
        dry_run=False, debug=args.debug,
        input_manifest=manifest_path if manifest else None,
    )
    common.extend(_expert_args(args, root, effective))
    metadata = {
        "schema_version": "neurosnake.attempt.v1", "attempt_id": attempt.name,
        "status": "running", "started_at": utc_now(), "finished_at": None,
        "exit_code": None, "project_root": str(root), "config_layers": resolved.layers,
        "output_path": str(Path(resolved.config.output_path).expanduser().resolve()),
        "profile": profile, "command": common, "mode": "run",
        "release_version": identity["release_version"],
        "git_commit": identity["git_commit"],
        "run_identity": {
            "path": "run-identity.json",
            "containers": len(identity["containers"]),
            "inputs": len(identity["inputs"]),
            "git_dirty": identity["git_dirty"],
        },
    }
    if records:
        metadata["skipped_subjects"] = [item["subject"] for item in records]
    atomic_json(attempt / "attempt.json", metadata)
    log = attempt / "snakemake.log"
    environment = _license_environment(resolved)
    if not mark_done:
        try:
            environment.update(_prove_scheduler_limits(args, attempt, memory_mb, metadata))
        finally:
            _write_run_contract(args, attempt, checks, manifest, slots, memory_mb, runtime_config, metadata)
    started = time.monotonic()
    exit_code = 1
    received: list[str] = []

    def _terminate(signum, _frame):
        # A scheduler deadline or signal (cluster/job.sh) stops the run with SIGTERM; treat it like
        # Ctrl-C. The scheduler and the launcher may both signal; only the first one interrupts.
        first = not received
        received.append(signal.Signals(signum).name)
        if first:
            raise KeyboardInterrupt

    previous_sigterm = signal.signal(signal.SIGTERM, _terminate)
    try:
        if mark_done:
            argv = [*common, "--touch"]
            if runtime.mark_done_until:
                argv.extend(["--until", runtime.mark_done_until])
            exit_code = _run_stream(argv, cwd=root, log=log, environment=environment)
        elif touch_then_run:
            exit_code = _run_stream([*common, "--touch"], cwd=root, log=log, environment=environment)
            if exit_code == 0:
                exit_code = _run_stream([*common, "--rerun-triggers", "mtime"], cwd=root, log=log, environment=environment)
        else:
            exit_code = _run_stream(common, cwd=root, log=log, environment=environment)
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        metadata["interrupt_signal"] = received[0] if received else "SIGINT"
        exit_code = 130
    except OSError as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        exit_code = 5
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
    metadata.update({
        "status": metadata.get("status") if metadata.get("status") == "interrupted" else ("succeeded" if exit_code == 0 else "failed"),
        "finished_at": utc_now(), "duration_seconds": round(time.monotonic() - started, 3), "exit_code": exit_code,
    })
    metadata["artifact_validation"] = collect_artifact_validation(
        resolved.config.output_path
    )
    atomic_json(attempt / "attempt.json", metadata)
    if not mark_done:
        # Always (re)assemble each subject report after Snakemake exits: finished
        # stages keep their figures/values even when a later job failed, and the
        # attempt's planned-vs-executed record is added.
        finalize_subject_reports(
            output_root=resolved.config.output_path,
            attempt_dir=attempt,
            workflow_failure=(
                f"Snakemake exited with status {exit_code} before mandatory QC completed."
                if exit_code
                else ""
            ),
            fallback_config=runtime_config,
            fallback_manifests=(
                {
                    subject: value.as_dict()
                    for subject, value in manifest.subject_manifests.items()
                }
                if manifest is not None
                else None
            ),
        )
    metadata["subject_qc"] = collect_subject_qc(resolved.config.output_path)
    atomic_json(attempt / "attempt.json", metadata)
    print(f"Attempt: {attempt}")
    if exit_code:
        _finish_skips(args, manifest, records, completed=False)
        raise ExecutionError("WORKFLOW_FAILED", f"Snakemake exited with status {exit_code}.", path=str(log), details=metadata)
    _finish_skips(args, manifest, records)
    return 0


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError("REPORT_RECORD_INVALID", "Attempt metadata cannot be read.", path=str(path)) from exc


def _explicit_configuration(args: argparse.Namespace) -> bool:
    return bool(
        args.config or args.config_positional or args.dataset or args.environment or args.combo or args.overlay
    )


def _rebuild_configuration(
    output: str | Path, attempt_dir: Path | None, explicit: dict | None
) -> tuple[str, dict[str, Any]]:
    """Configuration source for a rebuild: --config, the attempt, plan.json, or none."""

    import yaml

    if explicit is not None:
        return "--config", dict(explicit)
    if attempt_dir is not None:
        effective = attempt_dir / "effective-config.yaml"
        if effective.is_file():
            loaded = yaml.safe_load(effective.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return "attempt", loaded
    if recorded_plan_configuration(output) is not None:
        return "plan.json", {}
    return "none", {}


def _rebuild_qc(args: argparse.Namespace, output: str | Path, resolved_config: dict | None) -> list[Path]:
    """Regenerate subject reports from an existing output tree (no pipeline jobs)."""

    attempt_dir: Path | None
    try:
        attempt_dir = find_attempt(output, args.attempt)
    except ReportError:
        attempt_dir = None
    manifests: dict[str, Any] = {}
    failure = ""
    if attempt_dir is not None:
        cohort = attempt_dir / "input-manifest.json"
        if cohort.is_file():
            try:
                manifests = dict(json.loads(cohort.read_text(encoding="utf-8")).get("subject_manifests") or {})
            except (OSError, json.JSONDecodeError):
                manifests = {}
        try:
            metadata = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        if metadata.get("status") in {"failed", "interrupted"}:
            failure = f"The recorded attempt {metadata.get('attempt_id', attempt_dir.name)} ended with status {metadata.get('status')} (exit {metadata.get('exit_code')})."
    source, config = _rebuild_configuration(output, attempt_dir, resolved_config)
    print(f"report: configuration from {source}")
    config.setdefault("output_path", str(output))
    written = finalize_subject_reports(
        output_root=output,
        attempt_dir=attempt_dir,
        workflow_failure=failure,
        subjects=args.subject or None,
        recompute_stages=args.recompute_stages,
        fallback_config=config,
        fallback_manifests=manifests or None,
        discover=True,
    )
    print(f"Rebuilt {len(written)} subject QC report(s); cohort page: {Path(output) / 'qc/index.html'}")
    return written


def command_report(args: argparse.Namespace) -> int:
    # The default layer only locates the output root; it is a run configuration
    # solely when the user named one.
    explicit = _explicit_configuration(args)
    resolved_config = None
    if args.output_path and not explicit:
        output = args.output_path
    else:
        _, resolved = _resolve(args)
        output = args.output_path or resolved.config.output_path
        resolved_config = resolved.runtime_dict() if explicit else None
    if (args.subject or args.recompute_stages) and not args.rebuild_qc:
        raise ConfigError("REPORT_ARGUMENT_INVALID", "--subject and --recompute-stages require --rebuild-qc.")
    if args.rebuild_qc:
        _rebuild_qc(args, output, resolved_config)
        try:
            find_attempt(output, args.attempt)
        except ReportError:
            subject_qc = collect_subject_qc(output)
            if args.format == "json":
                print(_json({"subject_qc": subject_qc}))
            return ReportError.exit_code if subject_qc["counts"].get("FAIL") or subject_qc["invalid_report_count"] else 0
    attempt = find_attempt(output, args.attempt)
    metadata = _read_json(attempt / "attempt.json")
    payload: dict[str, Any] = {"attempt": metadata, "attempt_directory": str(attempt)}
    log = attempt / "snakemake.log"
    payload["log"] = {"path": str(log), "exists": log.is_file(), "size_bytes": log.stat().st_size if log.is_file() else 0}
    if not args.no_scan:
        root = Path(metadata["output_path"])
        files = [path for path in root.rglob("*") if path.is_file() and RECORD_DIR not in path.parts]
        payload["outputs"] = {"file_count": len(files), "size_bytes": sum(path.stat().st_size for path in files)}
        payload["artifact_validation"] = collect_artifact_validation(root)
        payload["subject_qc"] = collect_subject_qc(root)
    elif "artifact_validation" in metadata:
        payload["artifact_validation"] = metadata["artifact_validation"]
        if "subject_qc" in metadata:
            payload["subject_qc"] = metadata["subject_qc"]
    if args.format == "json":
        print(_json(payload))
    else:
        print(f"Attempt: {metadata['attempt_id']}")
        print(f"Status:  {metadata['status']} (exit {metadata.get('exit_code')})")
        print(f"Started: {metadata['started_at']}")
        print(f"Ended:   {metadata.get('finished_at') or '<running>'}")
        print(f"Log:     {log}")
        if "outputs" in payload:
            print(f"Outputs: {payload['outputs']['file_count']} files, {payload['outputs']['size_bytes']} bytes")
        if "artifact_validation" in payload:
            validation = payload["artifact_validation"]
            print(
                "Validation: "
                f"{validation['receipt_count']} receipts, "
                f"{validation['warning_count']} warnings, "
                f"{validation['invalid_receipt_count']} invalid"
            )
        if "subject_qc" in payload:
            subject_qc = payload["subject_qc"]
            counts = subject_qc["counts"]
            print(
                "Subject QC: "
                f"{counts['PASS']} PASS, {counts['WARNING']} WARNING, "
                f"{counts['FAIL']} FAIL, "
                f"{subject_qc['invalid_report_count']} invalid"
            )
            for report in subject_qc["reports"]:
                print(
                    f"  {report['subject']}: {report['overall_status']} "
                    f"({Path(report['path']).with_name('index.html')})"
                )
    subject_qc = payload.get("subject_qc") or {}
    if int(subject_qc.get("invalid_report_count", 0)) > 0:
        return ReportError.exit_code
    if int((subject_qc.get("counts") or {}).get("FAIL", 0)) > 0:
        return ReportError.exit_code
    return 0


COMMANDS = {"validate": command_validate, "plan": command_plan, "run": command_run, "report": command_report}


def _failure_class(error: NeuroSnakeError) -> str:
    """Class of the root cause: an envelope such as INPUT_SUBJECT_INCOMPLETE takes its first detail's."""
    from . import failure_taxonomy

    codes = [error.record.code]
    if isinstance(error.details, list):
        codes = [str(item["code"]) for item in error.details if isinstance(item, dict) and item.get("code")] + codes
    for code in codes:
        found = failure_taxonomy.classify(code)
        if found not in (failure_taxonomy.UNCLASSIFIED, failure_taxonomy.WORKFLOW):
            return found
    return failure_taxonomy.classify(error.record.code)


def _is_retriable(error: NeuroSnakeError) -> bool:
    from . import failure_taxonomy

    return failure_taxonomy.is_retriable(error.record.code)


def _print_error(error: NeuroSnakeError, *, json_format: bool) -> None:
    payload = {
        "ok": False, "error": error.record.as_dict(), "failure_class": _failure_class(error),
        "retriable": _is_retriable(error), "details": error.details,
    }
    if json_format:
        print(_json(payload), file=sys.stderr)
        return
    print(f"ERROR [{error.record.code}]: {error.record.message}", file=sys.stderr)
    retriable = " (retriable infrastructure fault, not a data or method error)" if _is_retriable(error) else ""
    print(f"  failure class: {_failure_class(error)}{retriable}", file=sys.stderr)
    if error.record.path:
        print(f"  path: {error.record.path}", file=sys.stderr)
    if error.record.hint:
        print(f"  hint: {error.record.hint}", file=sys.stderr)
    if isinstance(error.details, dict) and error.details.get("output"):
        print(error.details["output"], file=sys.stderr)
    elif isinstance(error.details, list):
        for detail in error.details:
            if isinstance(detail, dict) and detail.get("status") in {"error", "warn"}:
                print(
                    f"  {detail['status'].upper():5} {detail.get('name', '')}: "
                    f"{detail.get('message', '')}"
                    + (f" [{detail['path']}]" if detail.get("path") else ""),
                    file=sys.stderr,
                )
            elif isinstance(detail, dict) and detail.get("status") in {"ok", "skip"}:
                continue  # a passing check is not an error
            elif isinstance(detail, dict) and detail.get("msg"):
                path = "/" + "/".join(str(part) for part in detail.get("loc", ()))
                print(f"  ERROR {path}: {detail['msg']}", file=sys.stderr)
            elif isinstance(detail, dict) and detail.get("message"):
                code = detail.get("code", "DETAIL")
                suffix = f" [{detail['path']}]" if detail.get("path") else ""
                print(
                    f"  ERROR [{code}]: {detail['message']}{suffix}",
                    file=sys.stderr,
                )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except NeuroSnakeError as error:
        _print_error(error, json_format=getattr(args, "format", "text") == "json")
        return error.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
