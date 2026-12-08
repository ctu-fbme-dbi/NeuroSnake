"""The contract a run was started under, as one versioned record.

``run-contract.json`` in the attempt directory answers, for a finished or a
failed run alike: what was checked before the compute, with which result, in
which software environment, with which limits and with which frozen method
parameters. Checks are grouped by failure class
(:mod:`neurosnake.failure_taxonomy`), so a reader sees at once whether a stop was
about the data, the environment, the method contract, the job's size or the
cluster.

The record is written before Snakemake starts. It holds no absolute input
path of a subject and no subject-level value.
"""

from __future__ import annotations

import platform
import sys
from typing import Any, Iterable, Mapping

from . import failure_taxonomy as taxonomy

SCHEMA = "neurosnake.run-contract.v1"

# Preflight check names (``preflight.Check.name``) to failure classes, by prefix.
_CHECK_CLASSES = (
    (("schema", "execution", "paths"), taxonomy.CONFIGURATION),
    (("inputs",), taxonomy.INPUT),
    (("python:", "container", "interface:", "singularity.", "snakefile", "output_path"), taxonomy.ENVIRONMENT),
)


def check_class(name: str) -> str:
    for prefixes, failure_class in _CHECK_CLASSES:
        if name.startswith(prefixes):
            return failure_class
    return taxonomy.ENVIRONMENT


def _status(value: str) -> str:
    return {"ok": "pass", "warn": "warning", "error": "fail", "skip": "skipped"}.get(value, value)


def build_run_contract(
    *,
    preflight_checks: Iterable[Mapping[str, Any]],
    subjects: int | None,
    cores: int,
    memory_mb: int | None,
    gpu_count: int,
    gpu_slots: int,
    limits_canary: Mapping[str, Any] | None,
    frozen: Mapping[str, Any],
    git_commit: str | None,
    version: str,
) -> dict[str, Any]:
    from . import snakemake_compat

    checks: list[dict[str, Any]] = []
    for item in preflight_checks:
        checks.append(
            {
                "class": check_class(str(item.get("name", ""))),
                "check": str(item.get("name", "")),
                "status": _status(str(item.get("status", ""))),
                "message": str(item.get("message", "")),
            }
        )
    snakemake = snakemake_compat.snakemake_version()
    canary = dict(limits_canary or {"status": "not_run"})
    canary_status = canary.get("status", "passed" if canary.get("passed") else "failed")
    checks.append(
        {
            "class": taxonomy.ENVIRONMENT,
            "check": "snakemake_limits_canary",
            "status": {"passed": "pass", "failed": "fail"}.get(canary_status, canary_status),
            "message": "measured that --cores/--resources hold" if canary_status == "passed" else str(canary_status),
        }
    )
    checks.append(
        {
            "class": taxonomy.RESOURCE,
            "check": "memory_budget",
            "status": "pass" if memory_mb else "warning",
            "message": f"mem_mb={memory_mb}" if memory_mb else "no memory budget is passed to Snakemake",
        }
    )
    by_class = {name: {"pass": 0, "warning": 0, "fail": 0, "skipped": 0} for name in taxonomy.CLASSES}
    for check in checks:
        counts = by_class.setdefault(check["class"], {"pass": 0, "warning": 0, "fail": 0, "skipped": 0})
        counts[check["status"]] = counts.get(check["status"], 0) + 1
    return {
        "schema_version": SCHEMA,
        "pipeline_version": version,
        "git_commit": git_commit,
        "environment": {
            "python": platform.python_version(),
            "snakemake": ".".join(map(str, snakemake)) if snakemake else None,
            "snakemake_in_affected_range": snakemake_compat.version_in_affected_range(snakemake),
            "interpreter": "conda" if "conda" in sys.prefix.lower() else "other",
        },
        "limits": {"cores": cores, "mem_mb": memory_mb, "gpu": gpu_count, "gpu_slots": gpu_slots},
        "limits_canary": canary,
        "frozen_parameters": dict(frozen),
        "subjects": subjects,
        "checks": checks,
        "summary_by_class": by_class,
        "verdict": "fail" if any(check["status"] == "fail" for check in checks) else "pass",
    }
