#!/usr/bin/env python3
"""Normalize and assert a NeuroSnake Snakemake dry-run job inventory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


JOB_HEADER = re.compile(r"^(?:rule|checkpoint) ([A-Za-z0-9_]+):\s*$")
WILDCARDS = re.compile(r"^\s+wildcards:\s*(.*)$")
SHELL_COMMAND = re.compile(r"^Shell command:\s*(.*)$")
SCOPE_RECORD_PREFIX = "NEUROSNAKE_EXECUTION_SCOPE_RECORD="
STAGES_RECORD_PREFIX = "NEUROSNAKE_ENABLED_STAGES_RECORD="


def _environment_path_replacements(
    environment_prefix: str | Path = sys.prefix,
) -> dict[str, str]:
    """Canonicalize the active Python environment without hiding its contents.

    Snakemake may render an absolute ``sys.executable`` in a shell command.  The
    same locked environment lives below different prefixes on developer and CI
    machines, so hashing that installation root makes the command inventory
    host-dependent.  Replacing only the environment prefix keeps the executable
    name (and therefore its Python version) visible in the frozen contract.
    """
    prefix = Path(environment_prefix)
    replacements = {str(prefix): "<PYTHON_ENV>"}
    replacements[str(prefix.resolve())] = "<PYTHON_ENV>"
    return replacements


def _normalize_wildcards(raw: str, replacements: dict[str, str]) -> str:
    value = raw.strip()
    for original, replacement in sorted(
        replacements.items(), key=lambda item: len(item[0]), reverse=True
    ):
        value = value.replace(original, replacement)
    if not value or value == "None":
        return "-"
    parts = [part.strip() for part in value.split(",") if part.strip()]
    return ",".join(sorted(parts)) if parts else "-"


def parse_inventory(
    log_text: str, replacements: dict[str, str]
) -> list[tuple[str, str]]:
    """Extract sorted ``(rule, normalized wildcards)`` rows from dry-run output."""
    rows: list[tuple[str, str]] = []
    current_rule: str | None = None
    current_wildcards = "-"

    def flush() -> None:
        nonlocal current_rule, current_wildcards
        if current_rule is not None:
            rows.append((current_rule, current_wildcards))
        current_rule = None
        current_wildcards = "-"

    for line in log_text.splitlines():
        header = JOB_HEADER.match(line)
        if header:
            flush()
            current_rule = header.group(1)
            continue
        wildcard_match = WILDCARDS.match(line)
        if wildcard_match and current_rule is not None:
            current_wildcards = _normalize_wildcards(
                wildcard_match.group(1), replacements
            )
    flush()
    return sorted(rows)


def _normalize_text(raw: str, replacements: dict[str, str]) -> str:
    value = raw
    for original, replacement in sorted(
        replacements.items(), key=lambda item: len(item[0]), reverse=True
    ):
        value = value.replace(original, replacement)
    return " ".join(value.split())


def parse_command_inventory(
    log_text: str, replacements: dict[str, str]
) -> list[tuple[str, str, str, str]]:
    """Extract normalized commands associated with each dry-run job block.

    Snakemake renders ``run:``, ``script:``, and wrapper jobs as
    ``Shell command: None`` during a dry-run. Those remain explicit ``none``
    rows rather than being silently dropped.
    """
    rows: list[tuple[str, str, str, str]] = []
    lines = log_text.splitlines()
    current_rule: str | None = None
    current_wildcards = "-"
    command_kind: str | None = None
    command_text = ""

    def flush() -> None:
        nonlocal current_rule, current_wildcards, command_kind, command_text
        if current_rule is not None and command_kind is not None:
            rows.append((current_rule, current_wildcards, command_kind, command_text))
        current_rule = None
        current_wildcards = "-"
        command_kind = None
        command_text = ""

    index = 0
    while index < len(lines):
        line = lines[index]
        header = JOB_HEADER.match(line)
        if header:
            flush()
            current_rule = header.group(1)
            index += 1
            continue

        wildcard_match = WILDCARDS.match(line)
        if wildcard_match and current_rule is not None:
            current_wildcards = _normalize_wildcards(
                wildcard_match.group(1), replacements
            )
            index += 1
            continue

        shell_match = SHELL_COMMAND.match(line)
        if shell_match and current_rule is not None:
            inline = shell_match.group(1).strip()
            if inline == "None":
                command_kind = "none"
                command_text = "<NONE>"
                index += 1
                continue

            command_lines = [inline] if inline else []
            index += 1
            while index < len(lines):
                candidate = lines[index]
                if candidate and not candidate[0].isspace():
                    break
                command_lines.append(candidate)
                index += 1
            normalized = _normalize_text("\n".join(command_lines), replacements)
            command_kind = "shell"
            command_text = normalized or "<EMPTY>"
            continue
        index += 1

    flush()
    return sorted(rows)


def inventory_digest(rows: list[tuple[str, str]]) -> str:
    payload = "".join(f"{rule}\t{wildcards}\n" for rule, wildcards in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def command_inventory_digest(rows: list[tuple[str, str, str, str]]) -> str:
    payload = "".join(
        f"{rule}\t{wildcards}\t{kind}\t{command}\n"
        for rule, wildcards, kind, command in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _command_coverage_errors(
    job_rows: list[tuple[str, str]],
    command_rows: list[tuple[str, str, str, str]],
) -> list[str]:
    """Require one rendered-command record for every planned job block."""
    job_keys = Counter(job_rows)
    command_keys = Counter((rule, wildcards) for rule, wildcards, _, _ in command_rows)
    if job_keys == command_keys:
        return []
    missing = list((job_keys - command_keys).elements())
    unexpected = list((command_keys - job_keys).elements())
    return [
        "rendered-command coverage differs from planned jobs: "
        f"missing={missing!r}, unexpected={unexpected!r}"
    ]


def write_inventory(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["rule", "wildcards"])
        writer.writerows(rows)


def write_command_inventory(path: Path, rows: list[tuple[str, str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["rule", "wildcards", "command_kind", "command"])
        writer.writerows(rows)


def load_baselines(
    path: Path,
) -> dict[tuple[str, str], tuple[int, str, int | None, str | None]]:
    if not path.is_file():
        return {}
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        baselines = {}
        for row in reader:
            command_count = str(row.get("command_count", "") or "").strip()
            command_digest = str(row.get("command_sha256", "") or "").strip()
            baselines[(row["scenario"], row["runtime"])] = (
                int(row["job_count"]),
                row["inventory_sha256"],
                int(command_count) if command_count else None,
                command_digest or None,
            )
        return baselines


def _semantic_errors(
    *,
    expectation: dict,
    log_text: str,
    rows: list[tuple[str, str]],
    expected_process_argv: list[str],
) -> list[str]:
    errors: list[str] = []
    counts = Counter(rule for rule, _ in rows)
    wrapper = expectation["wrapper_rule"]
    wrapper_count = int(expectation.get("wrapper_count", 1))
    if counts[wrapper] != wrapper_count:
        errors.append(
            f"expected {wrapper_count} {wrapper} jobs, observed {counts[wrapper]}"
        )

    for rule in expectation.get("required_rules", []):
        if counts[rule] < 1:
            errors.append(f"required rule absent: {rule}")
    for rule in expectation.get("forbidden_rules", []):
        if counts[rule] > 0:
            errors.append(f"forbidden rule present ({counts[rule]} jobs): {rule}")
    errors.extend(_log_pattern_errors(expectation, log_text))
    errors.extend(_stage_record_errors(expectation, log_text))
    errors.extend(_scope_record_errors(expectation, log_text, expected_process_argv))

    for requirement in expectation.get("required_wildcards", []):
        candidates = [
            wildcards for rule, wildcards in rows if rule == requirement["rule"]
        ]
        for token in requirement.get("contains", []):
            if not any(token in wildcards for wildcards in candidates):
                errors.append(
                    f"rule {requirement['rule']} has no wildcard inventory containing {token!r}"
                )
    return errors


def _log_pattern_errors(expectation: dict, log_text: str) -> list[str]:
    errors: list[str] = []
    for pattern in expectation.get("required_log_patterns", []):
        if pattern not in log_text:
            errors.append(f"required log pattern absent: {pattern!r}")
    for pattern in expectation.get("forbidden_log_patterns", []):
        if pattern in log_text:
            errors.append(f"forbidden log pattern present: {pattern!r}")
    return errors


def _stage_record_errors(expectation: dict, log_text: str) -> list[str]:
    payloads = [
        line[len(STAGES_RECORD_PREFIX) :]
        for line in log_text.splitlines()
        if line.startswith(STAGES_RECORD_PREFIX)
    ]
    if len(payloads) != 1:
        return [
            f"expected exactly one {STAGES_RECORD_PREFIX} marker, observed "
            f"{len(payloads)}"
        ]
    try:
        record = json.loads(payloads[0])
    except json.JSONDecodeError as exc:
        return [f"invalid enabled-stages JSON marker: {exc.msg}"]

    errors: list[str] = []
    if record.get("record_version") != "1":
        errors.append(
            "enabled-stages marker version mismatch: "
            f"expected '1', observed {record.get('record_version')!r}"
        )
    if record.get("canonical_key") != "enabled_stages":
        errors.append(
            "enabled-stages marker canonical key mismatch: "
            f"observed {record.get('canonical_key')!r}"
        )
    for field in ("raw", "expanded", "normalized"):
        if not isinstance(record.get(field), list):
            errors.append(f"enabled-stages marker {field} is not a list")
    expected_stages = expectation.get("expected_normalized_stages")
    if record.get("normalized") != expected_stages:
        errors.append(
            "enabled-stages marker normalized list mismatch: "
            f"expected {expected_stages!r}, observed {record.get('normalized')!r}"
        )
    return errors


def _scope_record_errors(
    expectation: dict, log_text: str, expected_process_argv: list[str]
) -> list[str]:
    expected_mode = expectation.get("execution_mode", "boundary")
    expected_boundary = expectation.get("execution_boundary")
    expected_portable = bool(expectation.get("portable_boundary_complete", True))
    payloads = [
        line[len(SCOPE_RECORD_PREFIX) :]
        for line in log_text.splitlines()
        if line.startswith(SCOPE_RECORD_PREFIX)
    ]
    if len(payloads) != 1:
        return [
            f"expected exactly one {SCOPE_RECORD_PREFIX} marker, observed {len(payloads)}"
        ]
    try:
        record = json.loads(payloads[0])
    except json.JSONDecodeError as exc:
        return [f"invalid execution-scope JSON marker: {exc.msg}"]

    errors: list[str] = []
    if record.get("mode") != expected_mode:
        errors.append(
            "execution-scope marker mode mismatch: "
            f"expected {expected_mode!r}, observed {record.get('mode')!r}"
        )
    if record.get("registry_version") != "2":
        errors.append(
            "execution-scope marker registry version mismatch: "
            f"expected '2', observed {record.get('registry_version')!r}"
        )
    if record.get("boundary") != expected_boundary:
        errors.append(
            "execution-scope marker boundary mismatch: "
            f"expected {expected_boundary!r}, observed {record.get('boundary')!r}"
        )
    if record.get("portable_boundary_complete") is not expected_portable:
        errors.append(
            "execution-scope marker portability mismatch: "
            f"expected {expected_portable!r}, observed "
            f"{record.get('portable_boundary_complete')!r}"
        )
    if record.get("argv") != expected_process_argv:
        errors.append(
            "execution-scope marker argv mismatch: "
            f"expected {expected_process_argv!r}, observed {record.get('argv')!r}"
        )
    expected_source = expectation.get("execution_source")
    if expected_source is not None and record.get("source") != expected_source:
        errors.append(
            "execution-scope marker source mismatch: "
            f"expected {expected_source!r}, observed {record.get('source')!r}"
        )
    for field in ("registry_hash", "execution_plan_id"):
        if not str(record.get(field, "")).strip():
            errors.append(f"execution-scope marker missing {field}")
    expected_registry_hash = expectation.get("execution_registry_hash")
    if (
        expected_registry_hash is not None
        and record.get("registry_hash") != expected_registry_hash
    ):
        errors.append(
            "execution-scope marker registry hash mismatch: "
            f"expected {expected_registry_hash!r}, "
            f"observed {record.get('registry_hash')!r}"
        )
    if not record.get("configured_boundary_root_roles"):
        errors.append("execution-scope marker has no configured_boundary_root_roles")
    if not record.get("selected_boundary_root_roles"):
        errors.append("execution-scope marker has no selected_boundary_root_roles")
    for field in (
        "unselected_boundary_root_roles",
        "resolved_root_producer_rule_families",
        "resolved_wildcard_dimensions",
    ):
        if not isinstance(record.get(field), list):
            errors.append(f"execution-scope marker {field} is not a list")
    if (
        expected_mode == "boundary"
        and expected_boundary != "configured_outputs"
        and expected_portable
    ):
        for field in (
            "resolved_root_producer_rule_families",
            "resolved_wildcard_dimensions",
        ):
            if not record.get(field):
                errors.append(f"portable partial boundary has no resolved {field}")

    exact_field_expectations = {
        "expected_selected_boundary_root_roles": "selected_boundary_root_roles",
        "expected_resolved_producer_rule_families": (
            "resolved_root_producer_rule_families"
        ),
        "expected_resolved_wildcard_dimensions": "resolved_wildcard_dimensions",
    }
    for expectation_field, record_field in exact_field_expectations.items():
        if expectation_field not in expectation:
            continue
        expected_values = expectation[expectation_field]
        if record.get(record_field) != expected_values:
            errors.append(
                f"execution-scope marker {record_field} mismatch: "
                f"expected {expected_values!r}, observed {record.get(record_field)!r}"
            )

    forbidden_field_expectations = {
        "forbidden_resolved_producer_rule_families": (
            "resolved_root_producer_rule_families"
        ),
        "forbidden_resolved_wildcard_dimensions": "resolved_wildcard_dimensions",
    }
    for expectation_field, record_field in forbidden_field_expectations.items():
        forbidden_values = expectation.get(expectation_field, [])
        observed_values = record.get(record_field, [])
        present = [value for value in forbidden_values if value in observed_values]
        if present:
            errors.append(
                f"execution-scope marker {record_field} contains forbidden values: "
                f"{present!r}"
            )
    if not record.get("targets"):
        errors.append("execution-scope marker has no concrete targets")
    return errors


def _expected_process_argv(
    expectation: dict, expectation_path: Path, log_path: Path
) -> list[str]:
    extra_argv = expectation.get("snakemake_argv", [])
    if not extra_argv:
        return []
    if not isinstance(extra_argv, list) or not all(
        isinstance(value, str) for value in extra_argv
    ):
        raise ValueError("snakemake_argv must be a JSON array of strings")

    runtime = expectation["runtime"]
    snakefile_name = (
        "Snakefile_sing.smk" if runtime == "local" else "Snakefile_sing_cluster.smk"
    )
    expectation_suffix = ".expect.json"
    if not expectation_path.name.endswith(expectation_suffix):
        raise ValueError(
            f"expectation path must end in {expectation_suffix}: {expectation_path}"
        )
    config_name = expectation_path.name[: -len(expectation_suffix)] + ".yaml"
    config_path = expectation_path.with_name(config_name).resolve()
    work_dir = (log_path.parent.parent / "workdir").resolve()
    repo_root = Path(__file__).resolve().parents[2]
    return [
        "--snakefile",
        str(repo_root / "workflow" / snakefile_name),
        "--configfile",
        str(config_path),
        "--directory",
        str(work_dir),
        "--dry-run",
        "--printshellcmds",
        "--cores",
        "1",
        "--nolock",
        *extra_argv,
    ]


def validate(
    *,
    log_path: Path,
    expectation_path: Path,
    inventory_path: Path,
    command_inventory_path: Path,
    baseline_path: Path,
    fixture_root: Path,
    allow_missing_baseline: bool,
    snakemake_exit_code: int = 0,
) -> tuple[str, int, str, int, str, list[str]]:
    log_text = log_path.read_text()
    expectation = json.loads(expectation_path.read_text())
    scenario = expectation["scenario"]
    runtime = expectation["runtime"]
    replacements = {
        str(Path(__file__).resolve().parents[2]): "<REPO>",
        str(fixture_root.resolve()): "<FIXTURES>",
        str(log_path.parent.parent.resolve()): "<RUN_ROOT>",
    }
    replacements.update(_environment_path_replacements())
    if expectation.get("output_path"):
        replacements[str(Path(expectation["output_path"]).resolve())] = "<OUTPUT>"
    rows = parse_inventory(log_text, replacements)
    command_rows = parse_command_inventory(log_text, replacements)
    write_inventory(inventory_path, rows)
    write_command_inventory(command_inventory_path, command_rows)
    digest = inventory_digest(rows)
    command_digest = command_inventory_digest(command_rows)
    expected_process_argv = _expected_process_argv(
        expectation, expectation_path, log_path
    )

    expected_exit = int(expectation.get("expected_snakemake_exit", 0))
    if expected_exit != 0:
        errors = _log_pattern_errors(expectation, log_text)
        if snakemake_exit_code == 0:
            errors.append(
                "expected Snakemake configuration/DAG failure, observed exit 0"
            )
        if rows:
            errors.append(
                f"expected parse-time failure before job planning, observed {len(rows)} jobs"
            )
        return (
            "FAIL" if errors else "EXPECTED_FAILURE",
            len(rows),
            digest,
            len(command_rows),
            command_digest,
            errors,
        )

    errors: list[str] = []
    if snakemake_exit_code != 0:
        errors.append(f"expected Snakemake exit 0, observed exit {snakemake_exit_code}")
    if not rows:
        errors.append(f"no Snakemake job blocks found in {log_path}")
    else:
        errors.extend(
            _semantic_errors(
                expectation=expectation,
                log_text=log_text,
                rows=rows,
                expected_process_argv=expected_process_argv,
            )
        )
    if not command_rows:
        errors.append(f"no Shell command blocks found in {log_path}")
    errors.extend(_command_coverage_errors(rows, command_rows))

    expected_outcome = expectation.get("expected_outcome", "pass")
    if expected_outcome == "xfail":
        expected_xfail_errors = expectation.get("expected_xfail_errors")
        if not isinstance(expected_xfail_errors, list) or not expected_xfail_errors or not all(
            isinstance(value, str) for value in expected_xfail_errors
        ):
            errors.append(
                "xfail expectation must pin expected_xfail_errors as strings"
            )
            return (
                "FAIL",
                len(rows),
                digest,
                len(command_rows),
                command_digest,
                errors,
            )
        if errors == expected_xfail_errors:
            return (
                "XFAIL",
                len(rows),
                digest,
                len(command_rows),
                command_digest,
                errors,
            )
        if not errors:
            return (
                "XPASS",
                len(rows),
                digest,
                len(command_rows),
                command_digest,
                [
                    "known-defect scenario unexpectedly passed; remove xfail and freeze baseline"
                ],
            )
        return (
            "FAIL",
            len(rows),
            digest,
            len(command_rows),
            command_digest,
            [
                "known-defect failure signature changed: "
                f"expected {expected_xfail_errors!r}, observed {errors!r}"
            ],
        )

    baseline = load_baselines(baseline_path).get((scenario, runtime))
    if baseline is None:
        if not allow_missing_baseline:
            errors.append(
                f"missing frozen inventory baseline for {scenario}/{runtime}: {baseline_path}"
            )
    else:
        (
            expected_count,
            expected_digest,
            expected_command_count,
            expected_command_digest,
        ) = baseline
        if len(rows) != expected_count:
            errors.append(
                f"inventory job count changed: expected {expected_count}, observed {len(rows)}"
            )
        if digest != expected_digest:
            errors.append(
                "normalized rule/wildcard inventory digest changed: "
                f"expected {expected_digest}, observed {digest}"
            )
        if expected_command_count is None or expected_command_digest is None:
            if not allow_missing_baseline:
                errors.append(
                    f"missing frozen command baseline for {scenario}/{runtime}: "
                    f"{baseline_path}"
                )
        else:
            if len(command_rows) != expected_command_count:
                errors.append(
                    "command inventory count changed: "
                    f"expected {expected_command_count}, observed {len(command_rows)}"
                )
            if command_digest != expected_command_digest:
                errors.append(
                    "normalized rendered-command inventory digest changed: "
                    f"expected {expected_command_digest}, observed {command_digest}"
                )

    return (
        "FAIL" if errors else "PASS",
        len(rows),
        digest,
        len(command_rows),
        command_digest,
        errors,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--expectation", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--commands", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--fixture-root", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--allow-missing-baseline", action="store_true")
    parser.add_argument("--snakemake-exit-code", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    status, count, digest, command_count, command_digest, errors = validate(
        log_path=args.log,
        expectation_path=args.expectation,
        inventory_path=args.inventory,
        command_inventory_path=args.commands,
        baseline_path=args.baseline,
        fixture_root=args.fixture_root,
        allow_missing_baseline=args.allow_missing_baseline,
        snakemake_exit_code=args.snakemake_exit_code,
    )
    expectation = json.loads(args.expectation.read_text())
    record = {
        "scenario": expectation["scenario"],
        "runtime": expectation["runtime"],
        "status": status,
        "job_count": count,
        "inventory_sha256": digest,
        "command_count": command_count,
        "command_sha256": command_digest,
        "snakemake_exit_code": args.snakemake_exit_code,
        "errors": errors,
    }
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(
        f"{status} {record['scenario']}/{record['runtime']} "
        f"jobs={count} inventory_sha256={digest} "
        f"commands={command_count} command_sha256={command_digest}"
    )
    for error in errors:
        print(f"  - {error}")
    return 0 if status in {"PASS", "XFAIL", "EXPECTED_FAILURE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
