"""The run must be able to show that Snakemake keeps --cores/--resources.

Three layers: the scheduler source is classified, an unknown scheduler stops
the workflow, and a canary workflow measures enforcement with the installed
Snakemake. Without enforcement a run used 150 threads on 48 cores.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake import cli as neurosnake_cli  # noqa: E402
from neurosnake import limits_canary, snakemake_compat  # noqa: E402
from neurosnake.errors import PreflightError  # noqa: E402
from neurosnake.planning import snakemake_command  # noqa: E402


def _events(*rows):
    return "\n".join(f"{kind} {edge} {stamp}" for kind, edge, stamp in rows)


def test_peaks_are_measured_from_overlapping_intervals():
    text = _events(
        ("heavy", "start", 1.0), ("heavy", "start", 1.5), ("counted", "start", 1.6),
        ("heavy", "end", 4.0), ("heavy", "start", 4.0), ("heavy", "end", 4.5),
        ("counted", "end", 3.6), ("heavy", "end", 7.0),
    )
    peak = limits_canary.measure_peaks(text, threads=17, mem_mb=50000)
    assert peak["heavy_jobs"] == 2 and peak["threads"] == 35 and peak["mem_mb"] == 100001 and peak["gpu"] == 1


@pytest.mark.parametrize("cores", [1, 2, 4, 20, 48, 64])
def test_two_heavy_requests_fit_and_three_do_not(cores):
    threads = min(cores, limits_canary.heavy_request(cores)) if cores > 1 else 1
    assert 3 * threads > cores or cores == 1
    assert min(2, cores // threads) * threads <= cores


def test_evaluation_names_each_broken_limit_and_an_unexercised_run():
    full = {"heavy": limits_canary.HEAVY_JOBS, "counted": limits_canary.COUNTED_JOBS}
    over = {"heavy_jobs": 6, "counted_jobs": 3, "threads": 105, "mem_mb": 311301, "gpu": 3, "started": full}
    problems = limits_canary.evaluate(over, cores=48, memory_mb=155648, threads=17)
    assert len(problems) == 3 and "105 threads" in problems[0]
    idle = {"heavy_jobs": 1, "counted_jobs": 1, "threads": 17, "mem_mb": 51883, "gpu": 1, "started": full}
    assert "not exercised" in limits_canary.evaluate(idle, cores=48, memory_mb=155648, threads=17)[0]
    held = {"heavy_jobs": 2, "counted_jobs": 1, "threads": 35, "mem_mb": 103767, "gpu": 1, "started": full}
    assert limits_canary.evaluate(held, cores=48, memory_mb=155648, threads=17) == []
    missing = dict(held, started={"heavy": 5, "counted": 3})
    assert "not every canary job ran" in limits_canary.evaluate(missing, cores=48, memory_mb=155648, threads=17)[0]


def _installed_defect() -> bool:
    pytest.importorskip("snakemake")
    return bool(snakemake_compat.version_in_affected_range(snakemake_compat.snakemake_version()))


def test_canary_passes_with_the_workaround_in_this_environment(tmp_path):
    pytest.importorskip("snakemake")
    record = limits_canary.run_limits_canary(cores=4, memory_mb=8000, workdir=tmp_path, time_scale=0.4)
    assert record["passed"], record
    cores = record["limits"]["cores"]
    assert cores == limits_canary.MIN_CANARY_CORES and record["run_cores"] == 4
    assert record["peak"]["threads"] <= cores and record["peak"]["mem_mb"] <= 8000 and record["peak"]["gpu"] == 1
    assert record["peak"]["heavy_jobs"] == 2
    assert not list(tmp_path.iterdir()), "the canary leaves nothing behind"


def test_canary_detects_an_unpatched_affected_snakemake(tmp_path):
    if not _installed_defect():
        pytest.skip("installed Snakemake is outside the affected range 9.10.0-9.16.3")
    # The jobs must outlast the time Snakemake needs to start the next one, so a
    # slow machine gets a second attempt with longer jobs.
    for time_scale in (0.4, 2.0):
        record = limits_canary.run_limits_canary(
            cores=4, memory_mb=8000, workdir=tmp_path, apply_fix=False, time_scale=time_scale
        )
        if not record["passed"] and record["peak"]["gpu"] > 1:
            break
    assert not record["passed"], "a small --cores value must not hide the defect"
    assert record["peak"]["threads"] > record["limits"]["cores"] and record["peak"]["gpu"] > 1


def test_affected_range_is_the_released_range():
    affected = snakemake_compat.version_in_affected_range
    assert [affected(v) for v in [(9, 9, 0), (9, 10, 0), (9, 11, 6), (9, 16, 3), (9, 17, 0), (9, 27, 2)]] == [
        False, True, True, True, False, False,
    ]
    assert affected(None) is None


def test_a_selector_that_never_subtracts_is_not_reported_as_fixed():
    class Unknown:
        def job_selector(self, jobs):
            return list(jobs)

        def update_available_resources(self, selected):
            pass

    out = io.StringIO()
    assert snakemake_compat.install_scheduler_resource_fix(Unknown, stream=out) == snakemake_compat.UNSUPPORTED


def test_unknown_scheduler_stops_the_workflow_unless_measured_or_accepted():
    quiet = io.StringIO()
    for status in (snakemake_compat.PATCHED, snakemake_compat.ALREADY_PATCHED, snakemake_compat.NOT_NEEDED):
        assert snakemake_compat.require_enforced_limits(status, environ={}, stream=quiet) == "source"
    with pytest.raises(snakemake_compat.UnenforcedLimitsError, match="ENV_SCHEDULER_LIMITS_UNKNOWN"):
        snakemake_compat.require_enforced_limits(snakemake_compat.UNSUPPORTED, environ={}, stream=quiet)
    proven = {snakemake_compat.LIMITS_PROVEN_ENV: "1"}
    assert snakemake_compat.require_enforced_limits(snakemake_compat.UNSUPPORTED, environ=proven, stream=quiet) == "canary"
    accepted = {snakemake_compat.ALLOW_UNENFORCED_ENV: "1"}
    assert snakemake_compat.require_enforced_limits(snakemake_compat.UNSUPPORTED, environ=accepted, stream=quiet) == "override"
    assert "UNENFORCED_ACCEPTED_BY_OPERATOR" in quiet.getvalue()


def _args(**overrides):
    values = {"static_validation": False, "skip_limits_canary": False, "cores": 4}
    values.update(overrides)
    return argparse.Namespace(**values)


def test_run_stops_before_snakemake_when_limits_do_not_hold(tmp_path, monkeypatch):
    failing = {
        "passed": False, "problems": ["105 threads ran together on --cores 48"], "snakemake_version": "9.11.6",
        "peak": {"threads": 105},
    }
    monkeypatch.setattr(limits_canary, "run_limits_canary", lambda **kwargs: failing)
    monkeypatch.delenv("NEUROSNAKE_LIMITS_CANARY", raising=False)
    metadata: dict = {}
    with pytest.raises(PreflightError) as caught:
        neurosnake_cli._prove_scheduler_limits(_args(), tmp_path, 8000, metadata)
    assert caught.value.record.code == "ENV_LIMITS_NOT_ENFORCED"
    assert json.loads((tmp_path / "limits-canary.json").read_text())["passed"] is False
    assert json.loads((tmp_path / "attempt.json").read_text())["status"] == "failed"


def test_run_exports_the_measurement_and_records_a_skip(tmp_path, monkeypatch):
    passing = {"passed": True, "problems": [], "snakemake_version": "9.11.6", "peak": {"threads": 4}}
    monkeypatch.setattr(limits_canary, "run_limits_canary", lambda **kwargs: passing)
    monkeypatch.delenv("NEUROSNAKE_LIMITS_CANARY", raising=False)
    metadata: dict = {}
    assert neurosnake_cli._prove_scheduler_limits(_args(), tmp_path, None, metadata) == {"NEUROSNAKE_LIMITS_PROVEN": "1"}
    assert metadata["limits_canary"]["status"] == "passed"
    for skipped in (_args(static_validation=True), _args(skip_limits_canary=True)):
        metadata = {}
        assert neurosnake_cli._prove_scheduler_limits(skipped, tmp_path, None, metadata) == {}
        assert metadata["limits_canary"] == {"status": "skipped"}
    monkeypatch.setenv("NEUROSNAKE_LIMITS_CANARY", "0")
    assert neurosnake_cli._prove_scheduler_limits(_args(), tmp_path, None, {}) == {}


def test_every_computing_command_passes_cores_and_resources(tmp_path):
    argv = snakemake_command(
        project_root=ROOT, config_file=tmp_path / "c.yaml", profile="", cores=48,
        gpu_count=1, gpu_slots=1, memory_mb=155648, dry_run=False, debug=False,
    )
    assert argv[argv.index("--cores") + 1] == "48"
    resources = argv[argv.index("--resources") + 1 : argv.index("--resources") + 4]
    assert resources == ["gpu=1", "gpu_slots=1", "mem_mb=155648"]


def test_profiles_do_not_override_the_limits():
    """A profile key would silently replace what the launcher computed from the job's grant."""
    for profile in sorted((ROOT / "profiles").rglob("config.yaml")):
        keys = {line.split(":")[0].strip() for line in profile.read_text().splitlines() if ":" in line and not line.startswith((" ", "#"))}
        assert not keys & {"cores", "jobs", "resources", "local-cores", "set-threads", "set-resources"}, profile


def test_launch_scripts_run_snakemake_only_through_the_cli():
    """Direct `snakemake` calls bypass --cores/--resources, the memory budget and the canary."""
    direct = re.compile(r"(?:^|[\s;&|(])snakemake\s+(?:-|\\$)")
    offenders = []
    scripts = [
        *(ROOT / "workflow/scripts").glob("*.sh"), *(ROOT / "cluster").rglob("*.sh"),
    ]
    for script in sorted(scripts):
        lines = [line for line in script.read_text().splitlines() if not line.lstrip().startswith("#")]
        if any(direct.search(line) for line in lines):
            offenders.append(script.name)
    assert offenders == [], offenders
