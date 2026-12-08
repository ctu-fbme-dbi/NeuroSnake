"""Measure that the installed Snakemake respects ``--cores`` and ``--resources``.

A version check says what a release should do; this canary measures what the
installed one does, in the environment of the run. It executes a small
workflow of ``sleep`` jobs with the run's interpreter and the same scheduler
workaround as the real workflow, records when every job starts and ends, and
compares the peaks with the limits:

* six ``heavy`` jobs, each asking for just over a third of the cores and of the
  memory budget, so that two fit and three do not;
* three ``counted`` jobs that each need the single unit of a counted resource
  (``gpu``), so that only one may run at a time.

The jobs become ready one at a time. That is the condition under which
Snakemake 9.10.0-9.16.3 over-commit, and the usual condition in a pipeline
whose steps finish at different moments.

The canary fails when a peak exceeds a limit, and also when the heavy jobs
never overlapped (then nothing was measured). It takes about half a minute on
a workstation and one to three minutes on a cluster node.

The jobs only sleep, so the canary's core limit need not be the machine's: it
uses the run's ``--cores`` but never fewer than ``MIN_CANARY_CORES``. With
fewer, the nine one-thread "ready" jobs would queue for cores, several jobs
would become ready together, and an affected scheduler would pass unnoticed
(measured: an unpatched 9.11.6 passed at 4 and at 12 cores, failed at 24 and 48).

Standard library only. ``python -m neurosnake.limits_canary --cores 48
--memory-mb 155648`` prints the record and exits 0 (limits held) or 3.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "neurosnake.limits-canary.v1"
HEAVY_JOBS = 6
COUNTED_JOBS = 3
# Durations at time scale 1. Starting a job costs seconds on a cluster node whose
# environment lives on network storage (measured: the whole canary took 53-133 s there
# with a third of these durations, 12 s on a workstation); the jobs must outlast that.
HEAVY_SECONDS = 8.0
COUNTED_SECONDS = 6.0
READY_STEP_SECONDS = 1.0
TIME_SCALE_ENV = "NEUROSNAKE_LIMITS_CANARY_SCALE"
DEFAULT_MEMORY_MB = 3000
# All nine "ready" jobs must run at once and still leave room for a heavy job, so that
# each heavy job is the only ready job when it becomes ready (see the module note).
MIN_CANARY_CORES = 24

_SNAKEFILE = """
import sys
sys.path.insert(0, {lib!r})
{header}
rule all:
    input:
        expand("heavy/{{i}}.done", i=range({heavy})),
        expand("counted/{{i}}.done", i=range({counted})),

rule ready:
    output: "ready/{{kind}}_{{i}}.txt"
    # Heavy and counted jobs become ready at different moments, never two at once.
    params: delay=lambda w: round((int(w.i) + 1) * {step} + ({step} / 2 if w.kind == "counted" else 0), 3)
    shell: "sleep {{params.delay}}; touch {{output}}"

rule heavy:
    input: "ready/heavy_{{i}}.txt"
    output: "heavy/{{i}}.done"
    threads: {threads}
    resources: mem_mb={mem_mb}
    shell:
        "echo heavy start $(date +%s.%N) >> events.txt; sleep {heavy_seconds}; "
        "echo heavy end $(date +%s.%N) >> events.txt; touch {{output}}"

rule counted:
    input: "ready/counted_{{i}}.txt"
    output: "counted/{{i}}.done"
    threads: 1
    resources: gpu=1, mem_mb=1
    shell:
        "echo counted start $(date +%s.%N) >> events.txt; sleep {counted_seconds}; "
        "echo counted end $(date +%s.%N) >> events.txt; touch {{output}}"
"""
_PATCH_HEADER = (
    "from neurosnake.snakemake_compat import install_scheduler_resource_fix\n"
    "install_scheduler_resource_fix()"
)


def heavy_request(limit: int) -> int:
    """Just over a third of a limit: two requests fit, three do not."""
    return limit // 3 + 1


def measure_peaks(events_text: str, *, threads: int, mem_mb: int) -> dict[str, Any]:
    """Peak concurrent use from ``<kind> start|end <unix time>`` lines."""

    events = []
    for line in events_text.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[1] not in ("start", "end"):
            continue
        events.append((float(parts[2]), 0 if parts[1] == "end" else 1, parts[0]))
    running = {"heavy": 0, "counted": 0}
    peak = {"heavy_jobs": 0, "counted_jobs": 0, "threads": 0, "mem_mb": 0, "gpu": 0}
    started = {"heavy": 0, "counted": 0}
    # At equal time stamps an end is applied before a start.
    for _, is_start, kind in sorted(events):
        if kind not in running:
            continue
        running[kind] += 1 if is_start else -1
        started[kind] += is_start
        peak["heavy_jobs"] = max(peak["heavy_jobs"], running["heavy"])
        peak["counted_jobs"] = max(peak["counted_jobs"], running["counted"])
        peak["threads"] = max(peak["threads"], running["heavy"] * threads + running["counted"])
        peak["mem_mb"] = max(peak["mem_mb"], running["heavy"] * mem_mb + running["counted"])
        peak["gpu"] = max(peak["gpu"], running["counted"])
    peak["started"] = started
    return peak


def evaluate(peak: dict[str, Any], *, cores: int, memory_mb: int, threads: int) -> list[str]:
    """Reasons the measurement does not show enforcement; empty when it does."""

    problems = []
    if peak["started"] != {"heavy": HEAVY_JOBS, "counted": COUNTED_JOBS}:
        problems.append(f"not every canary job ran (started: {peak['started']})")
    if peak["threads"] > cores:
        problems.append(f"{peak['threads']} threads ran together on --cores {cores}")
    if peak["mem_mb"] > memory_mb:
        problems.append(f"{peak['mem_mb']} MB of declared memory ran together on mem_mb={memory_mb}")
    if peak["gpu"] > 1:
        problems.append(f"{peak['gpu']} jobs held the single unit of the counted resource (gpu=1) together")
    expected_overlap = min(2, cores // threads)
    if not problems and peak["heavy_jobs"] < expected_overlap:
        problems.append(
            f"the heavy jobs never ran {expected_overlap} at a time, so the limit was not exercised; rerun the canary"
        )
    return problems


def run_limits_canary(
    *,
    cores: int,
    memory_mb: int | None = None,
    workdir: str | os.PathLike | None = None,
    python: str | None = None,
    apply_fix: bool = True,
    timeout: int = 900,
    time_scale: float | None = None,
) -> dict[str, Any]:
    """Run the canary workflow and return its record (``passed`` is the verdict)."""

    from . import snakemake_compat

    python = python or sys.executable
    if time_scale is None:
        time_scale = float(os.environ.get(TIME_SCALE_ENV, "1") or 1)
    requested_cores, cores = cores, max(int(cores), MIN_CANARY_CORES)
    memory = int(memory_mb) if memory_mb else DEFAULT_MEMORY_MB
    threads = min(cores, heavy_request(cores)) if cores > 1 else 1
    mem_each = heavy_request(memory)
    lib = str(Path(__file__).resolve().parents[1])
    version = snakemake_compat.snakemake_version()
    record: dict[str, Any] = {
        "schema_version": SCHEMA,
        "snakemake_version": ".".join(map(str, version)) if version else None,
        "version_in_affected_range": snakemake_compat.version_in_affected_range(version),
        "scheduler_fix_requested": apply_fix,
        "run_cores": requested_cores,
        "limits": {"cores": cores, "mem_mb": memory, "gpu": 1},
        "request_per_heavy_job": {"threads": threads, "mem_mb": mem_each},
        "passed": False,
        "problems": [],
    }
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="limits_canary_", dir=workdir) as tmp:
        root = Path(tmp)
        (root / "Snakefile").write_text(
            textwrap.dedent(_SNAKEFILE).format(
                lib=lib, header=_PATCH_HEADER if apply_fix else "", heavy=HEAVY_JOBS, counted=COUNTED_JOBS,
                step=round(READY_STEP_SECONDS * time_scale, 3), threads=threads, mem_mb=mem_each,
                heavy_seconds=round(HEAVY_SECONDS * time_scale, 3),
                counted_seconds=round(COUNTED_SECONDS * time_scale, 3),
            )
        )
        environment = {key: value for key, value in os.environ.items() if not key.startswith("SNAKEMAKE")}
        environment["PATH"] = f"{Path(python).parent}{os.pathsep}{environment.get('PATH', '')}"
        argv = [
            python, "-m", "snakemake", "all", "--snakefile", "Snakefile", "--cores", str(cores),
            "--resources", f"mem_mb={memory}", "gpu=1",
        ]
        try:
            done = subprocess.run(argv, cwd=root, env=environment, text=True, capture_output=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            record["problems"] = [f"the canary workflow could not run: {type(exc).__name__}"]
            record["duration_seconds"] = round(time.monotonic() - started, 1)
            return record
        output = done.stdout + done.stderr
        for line in output.splitlines():
            if line.startswith("NEUROSNAKE_SCHEDULER_RESOURCE_FIX="):
                record["scheduler_fix"] = line.split("=", 1)[1].strip()
        events = (root / "events.txt").read_text() if (root / "events.txt").is_file() else ""
        peak = measure_peaks(events, threads=threads, mem_mb=mem_each)
        record["peak"] = peak
        if done.returncode != 0:
            tail = [line for line in output.splitlines() if line.strip()][-3:]
            record["problems"] = [f"the canary workflow exited {done.returncode}: " + " | ".join(tail)]
        else:
            record["problems"] = evaluate(peak, cores=cores, memory_mb=memory, threads=threads)
    record["passed"] = not record["problems"]
    record["duration_seconds"] = round(time.monotonic() - started, 1)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--memory-mb", type=int, default=None)
    parser.add_argument("--workdir", help="directory for the temporary workflow (default: system temp)")
    parser.add_argument("--json", help="write the record here")
    parser.add_argument("--without-fix", action="store_true", help="measure the installed Snakemake as it is")
    args = parser.parse_args(argv)
    record = run_limits_canary(
        cores=args.cores, memory_mb=args.memory_mb, workdir=args.workdir, apply_fix=not args.without_fix
    )
    if args.json:
        Path(args.json).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print("NEUROSNAKE_LIMITS_CANARY=" + json.dumps(record, sort_keys=True))
    return 0 if record["passed"] else 3


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from neurosnake.limits_canary import main as _main  # noqa: PLC0415

        raise SystemExit(_main())
    raise SystemExit(main())
