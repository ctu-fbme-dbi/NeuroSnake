"""Workarounds for Snakemake defects and host conditions that break runs.

Scheduler resource accounting
-----------------------------
Snakemake 9.10.0 to 9.16.3 (``snakemake/scheduling/job_scheduler.py``; the
pinned 9.11.6 is in this range) starts a job without subtracting its resources
whenever exactly one job is ready::

    if len(jobs) == 1:
        return self.job_selector_greedy(...)      # no update_available_resources
    ...
    self.update_available_resources(selected)

The job's resources are still added back when it finishes, so the free
``_cores``, ``mem_mb``, ``gpu`` ... only grow. In a pipeline whose jobs mostly
become ready one at a time this disables ``--cores`` and ``--resources``:
a run executed 6 x 18-thread ``tckgen`` plus BedpostX on
48 cores and six GPU ProbtrackX jobs on one GPU.

``install_scheduler_resource_fix`` wraps ``JobScheduler.job_selector`` so the
single-job path subtracts what it selected. It only patches a scheduler whose
source shows the defect, and it is idempotent.

History (read from the released sources): up to 9.9.0 the greedy selector
subtracted the resources itself. 9.10.0 moved the selectors behind a plugin
interface (upstream PR 3676); the caller now subtracts, but the single-job
shortcut returns before it does. Upstream issues 3815 and 3913 report the
effect; PR 4026 removed the shortcut and 9.17.0 is the first release with it.

Three independent lines of defence
----------------------------------
1. ``install_scheduler_resource_fix`` - repairs an affected scheduler in process.
2. ``require_enforced_limits`` - refuses a scheduler whose accounting cannot be
   read from its source, unless enforcement was shown by measurement.
3. ``neurosnake.limits_canary`` - runs a small workflow with the installed
   Snakemake and measures that cores, memory and a counted resource hold.

A system clock that steps backwards
-----------------------------------
After a job, Snakemake touches its outputs ("now") and then requires each to be
at least as new as the newest input (``DAG.check_output_mtime``). When the wall
clock stepped back after that input was written, the check fails with "has
older modification time ... clock skew" although the job finished correctly.
WSL2 does this under load: its clock was measured stepping back by up to
0.8 s at a time, 2.3 s in two minutes, and runs failed in different rules.

``install_clock_skew_tolerance`` wraps that check. An output that is behind its
newest input by at most ``NEUROSNAKE_CLOCK_SKEW_TOLERANCE_SECONDS`` (default
30; 0 restores the strict check) gets the input's modification time plus 1 ms,
and a ``NEUROSNAKE_CLOCK_SKEW_TOLERATED`` warning names the rule, the output
and the gap. File contents are not touched. A larger gap still fails as before.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import re
import sys
from pathlib import Path

AFFECTED_FROM = (9, 10, 0)
FIXED_IN = (9, 17, 0)
# Set by ``neurosnake run`` after the limits canary measured enforcement in this environment.
LIMITS_PROVEN_ENV = "NEUROSNAKE_LIMITS_PROVEN"
# Explicit operator override: run although enforcement could not be shown.
ALLOW_UNENFORCED_ENV = "NEUROSNAKE_ALLOW_UNENFORCED_LIMITS"

PATCHED = "patched"
ALREADY_PATCHED = "already_patched"
NOT_NEEDED = "not_needed"
UNSUPPORTED = "unsupported_layout"

_MARK = "_neurosnake_resource_fix"
_SKEW_MARK = "_neurosnake_clock_skew_tolerance"
# Seconds an output may trail its newest input before the mtime check fails.
CLOCK_SKEW_ENV = "NEUROSNAKE_CLOCK_SKEW_TOLERANCE_SECONDS"
DEFAULT_CLOCK_SKEW_TOLERANCE = 30.0
DISABLED = "disabled"
# The single-job branch returns straight from the greedy selector.
_DEFECT = re.compile(
    r"if\s+len\(jobs\)\s*==\s*1\s*:\s*\n\s*return\s+self\.job_selector_greedy\("
)


def _is_placeholder_version(raw: str | None) -> bool:
    if not raw:
        return True
    cleaned = raw.strip()
    return not cleaned or bool(re.fullmatch(r"0\.0\.0(?:[.+a-zA-Z0-9_-]*)?", cleaned))


def snakemake_version_string(prefix: Path | None = None) -> str | None:
    """Installed Snakemake version string, resolving conda-forge ``0.0.0`` placeholders."""
    fallback_zero: str | None = None
    for dist_name in ("snakemake", "snakemake-minimal"):
        try:
            candidate = importlib.metadata.version(dist_name).strip()
        except importlib.metadata.PackageNotFoundError:
            continue
        if not _is_placeholder_version(candidate):
            return candidate
        if candidate and fallback_zero is None:
            fallback_zero = candidate

    try:
        import snakemake

        mod_ver = str(getattr(snakemake, "__version__", "")).strip()
        if not _is_placeholder_version(mod_ver):
            return mod_ver
        if mod_ver and fallback_zero is None:
            fallback_zero = mod_ver
    except Exception:  # noqa: BLE001
        pass

    conda_meta = Path(prefix or sys.prefix) / "conda-meta"
    if conda_meta.is_dir():
        for pattern in ("snakemake-[0-9]*.json", "snakemake-minimal-[0-9]*.json"):
            for meta_path in sorted(conda_meta.glob(pattern), reverse=True):
                try:
                    payload = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                ver = str(payload.get("version") or "").strip()
                if not _is_placeholder_version(ver):
                    return ver

    return fallback_zero


def snakemake_version() -> tuple[int, ...] | None:
    """Installed Snakemake release as integers; None when it cannot be read."""
    raw = snakemake_version_string()
    if not raw:
        return None
    parts = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", raw)
    return tuple(int(item or 0) for item in parts.groups()) if parts else None


def version_in_affected_range(version: tuple[int, ...] | None) -> bool | None:
    if version is None:
        return None
    return AFFECTED_FROM <= tuple(version) < FIXED_IN


def _legacy_scheduler_accounts() -> bool:
    """Snakemake <= 9.9 (``snakemake.scheduler``): the greedy selector subtracts resources itself."""
    try:
        from snakemake.scheduler import JobScheduler

        return "update_available_resources(" in inspect.getsource(JobScheduler.job_selector_greedy)
    except Exception:  # noqa: BLE001
        return False


def scheduler_defect_present(job_scheduler_class) -> bool | None:
    """True/False from the scheduler source; None when it cannot be read."""
    try:
        source = inspect.getsource(job_scheduler_class.job_selector)
    except (OSError, TypeError, AttributeError):
        return None
    return bool(_DEFECT.search(source))


def install_scheduler_resource_fix(job_scheduler_class=None, stream=None) -> str:
    """Make the single-ready-job path account for resources. Returns a status."""
    stream = sys.stderr if stream is None else stream
    if job_scheduler_class is None:
        try:
            from snakemake.scheduling.job_scheduler import JobScheduler
        except Exception:  # noqa: BLE001 - other Snakemake layouts are reported, not fatal
            status = NOT_NEEDED if _legacy_scheduler_accounts() else UNSUPPORTED
            print(f"NEUROSNAKE_SCHEDULER_RESOURCE_FIX={status}", file=stream)
            return status
        job_scheduler_class = JobScheduler
    original = job_scheduler_class.__dict__.get("job_selector")
    if getattr(original, _MARK, False):
        return ALREADY_PATCHED
    defect = scheduler_defect_present(job_scheduler_class)
    if defect is None or not hasattr(job_scheduler_class, "update_available_resources"):
        print(f"NEUROSNAKE_SCHEDULER_RESOURCE_FIX={UNSUPPORTED}", file=stream)
        return UNSUPPORTED
    if not defect:
        # "Not needed" must be read from the source too: the selector has to subtract somewhere.
        try:
            accounts = "update_available_resources(" in inspect.getsource(job_scheduler_class.job_selector)
        except (OSError, TypeError):
            accounts = False
        status = NOT_NEEDED if accounts else UNSUPPORTED
        print(f"NEUROSNAKE_SCHEDULER_RESOURCE_FIX={status}", file=stream)
        return status

    def job_selector(self, jobs):
        selected = original(self, jobs)
        if len(jobs) == 1 and selected:
            with self._lock:
                self.update_available_resources(selected)
        return selected

    setattr(job_selector, _MARK, True)
    job_selector.__wrapped__ = original
    job_scheduler_class.job_selector = job_selector
    print(f"NEUROSNAKE_SCHEDULER_RESOURCE_FIX={PATCHED}", file=stream)
    return PATCHED


class UnenforcedLimitsError(RuntimeError):
    """The installed Snakemake cannot be shown to respect --cores/--resources."""


def require_enforced_limits(status: str, environ=None, stream=None) -> str:
    """Stop a workflow whose scheduler accounting is unknown and unmeasured.

    ``patched``, ``already_patched`` and ``not_needed`` are read from the scheduler source and
    pass. ``unsupported_layout`` passes only when the limits canary measured enforcement
    (``NEUROSNAKE_LIMITS_PROVEN=1``) or the operator accepts the risk
    (``NEUROSNAKE_ALLOW_UNENFORCED_LIMITS=1``). Returns how the decision was reached.
    """
    import os

    environ = os.environ if environ is None else environ
    stream = sys.stderr if stream is None else stream
    if status in (PATCHED, ALREADY_PATCHED, NOT_NEEDED):
        return "source"
    if str(environ.get(LIMITS_PROVEN_ENV, "")).strip() == "1":
        print("NEUROSNAKE_SCHEDULER_LIMITS=measured_by_canary", file=stream)
        return "canary"
    if str(environ.get(ALLOW_UNENFORCED_ENV, "")).strip() == "1":
        print("NEUROSNAKE_SCHEDULER_LIMITS=UNENFORCED_ACCEPTED_BY_OPERATOR", file=stream)
        return "override"
    version = snakemake_version()
    raise UnenforcedLimitsError(
        "[ENV_SCHEDULER_LIMITS_UNKNOWN] The scheduler of the installed Snakemake "
        f"({'.'.join(map(str, version)) if version else 'unknown version'}) has a layout this workflow cannot "
        "check, so --cores/--resources may not be respected (Snakemake 9.10.0-9.16.3 over-commit). "
        "Run through `neurosnake run` (its limits canary measures enforcement), install a Snakemake with "
        f"known accounting, or set {ALLOW_UNENFORCED_ENV}=1 to run without the guarantee."
    )


def clock_skew_tolerance(environ=None) -> float:
    """Seconds an output may trail its newest input; 0 keeps Snakemake's strict check."""
    import math
    import os

    environ = os.environ if environ is None else environ
    raw = str(environ.get(CLOCK_SKEW_ENV, "")).strip()
    if not raw:
        return DEFAULT_CLOCK_SKEW_TOLERANCE
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{CLOCK_SKEW_ENV} must be a number of seconds >= 0, got {raw!r}")
    return value


def install_clock_skew_tolerance(dag_class=None, environ=None, stream=None) -> str:
    """Let a finished job's outputs trail its inputs by a backward clock step. Returns a status."""
    stream = sys.stderr if stream is None else stream
    if dag_class is None:
        try:
            from snakemake.dag import DAG
        except Exception:  # noqa: BLE001 - other Snakemake layouts are reported, not fatal
            print(f"NEUROSNAKE_CLOCK_SKEW_TOLERANCE={UNSUPPORTED}", file=stream)
            return UNSUPPORTED
        dag_class = DAG
    original = dag_class.__dict__.get("check_output_mtime")
    if getattr(original, _SKEW_MARK, False):
        return ALREADY_PATCHED
    if original is None or not inspect.iscoroutinefunction(original):
        print(f"NEUROSNAKE_CLOCK_SKEW_TOLERANCE={UNSUPPORTED}", file=stream)
        return UNSUPPORTED
    tolerance = clock_skew_tolerance(environ)
    if tolerance == 0:
        print(f"NEUROSNAKE_CLOCK_SKEW_TOLERANCE={DISABLED}", file=stream)
        return DISABLED

    async def check_output_mtime(self, job, expanded_output):
        inputs = []
        for path in job.input:
            if await path.exists_local():
                inputs.append(((await path.mtime_uncached(skip_storage=True)).local(), path))
        if inputs:
            newest, newest_path = max(inputs, key=lambda item: item[0])
            for path in expanded_output:
                if not await path.exists_local():
                    continue
                behind = newest - (await path.mtime_uncached(skip_storage=True)).local()
                if 0 < behind <= tolerance:
                    # 1 ms past the input survives float rounding of the stored mtime.
                    path.touch(times=(newest + 0.001, newest + 0.001))
                    print(
                        f"WARNING NEUROSNAKE_CLOCK_SKEW_TOLERATED rule={job.rule.name} "
                        f"output={path} behind_seconds={behind:.3f} input={newest_path}: "
                        "the system clock stepped back after the input was written; "
                        "the output's modification time was set just after the input's",
                        file=stream,
                    )
        return await original(self, job, expanded_output)

    setattr(check_output_mtime, _SKEW_MARK, True)
    check_output_mtime.__wrapped__ = original
    dag_class.check_output_mtime = check_output_mtime
    print(f"NEUROSNAKE_CLOCK_SKEW_TOLERANCE=patched max_seconds={tolerance:g}", file=stream)
    return PATCHED
