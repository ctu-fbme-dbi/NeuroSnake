"""Snakemake command construction and dry-run plan extraction."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExecutionPlan:
    snakefile: str
    config_layers: list[str]
    profile: str
    cores: int
    enabled_stages: list[Any]
    execution_scope: dict[str, Any]
    command: list[str]
    job_counts: dict[str, int] = field(default_factory=dict)
    total_jobs: int = 0
    dry_run_output: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def snakemake_command(
    *, project_root: Path, config_file: Path, profile: str, cores: int,
    gpu_count: int, gpu_slots: int, memory_mb: int | None, dry_run: bool, debug: bool,
    input_manifest: Path | None = None,
) -> list[str]:
    argv = [
        "snakemake", "--snakefile", str(project_root / "workflow/NeuroSnake.smk"),
        "--configfile", str(config_file), "--cores", str(cores),
        "--rerun-incomplete", "--keep-going",
    ]
    if profile:
        argv.extend(["--profile", profile])
    if dry_run:
        argv.extend(["--dry-run", "-p"])
    else:
        argv.extend(["--software-deployment-method", "apptainer"])
        resources = [f"gpu={gpu_count}", f"gpu_slots={gpu_slots}"]
        if memory_mb is not None:
            resources.append(f"mem_mb={memory_mb}")
        argv.extend(["--resources", *resources])
    overrides: list[str] = []
    if input_manifest is not None:
        overrides.append(f"_input_manifest_path={input_manifest}")
    if debug:
        overrides.append("neurosnake_debug=true")
    if overrides:
        argv.extend(["--config", *overrides])
    if debug:
        argv.append("-p")
    return argv


_JOB_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(\d+)\s*$")


def parse_job_counts(output: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    in_stats = False
    for line in output.splitlines():
        if line.strip().lower() == "job stats:":
            in_stats = True
            continue
        if not in_stats:
            continue
        match = _JOB_LINE.match(line)
        if match and match.group(1) != "total":
            counts[match.group(1)] = int(match.group(2))
        elif line.strip().startswith("total"):
            break
    return counts
