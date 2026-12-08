"""Snakemake 9.11.6 starts a lone ready job without subtracting its resources.

The mini workflow makes six 18-thread jobs become ready one at a time. With
48 cores and 50 GB at most two may run together. Unpatched, the pinned
Snakemake runs more (the defect); with ``install_scheduler_resource_fix`` the
limits hold.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake import snakemake_compat  # noqa: E402

pytest.importorskip("snakemake")

SNAKEFILE = """
{header}
rule all:
    input: expand("o/{{i}}.txt", i=range(6))
rule prep:
    output: "p/{{i}}.txt"
    params: delay=lambda w: int(w.i) + 1
    shell: "sleep {{params.delay}}; touch {{output}}"
rule heavy:
    input: "p/{{i}}.txt"
    output: "o/{{i}}.txt"
    threads: 18
    resources: mem_mb=20000
    shell: "echo start $(date +%s.%N) >> events.txt; sleep 6; echo end $(date +%s.%N) >> events.txt; touch {{output}}"
"""
PATCH_HEADER = textwrap.dedent(
    f"""
    import sys
    sys.path.insert(0, {str(LIB)!r})
    from neurosnake.snakemake_compat import install_scheduler_resource_fix
    install_scheduler_resource_fix()
    """
)


def _max_concurrent(tmp_path: Path, header: str) -> tuple[int, str]:
    (tmp_path / "Snakefile").write_text(SNAKEFILE.format(header=header))
    env = {k: v for k, v in os.environ.items() if not k.startswith("SNAKEMAKE")}
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    done = subprocess.run(
        [sys.executable, "-m", "snakemake", "all", "--cores", "48", "--resources", "mem_mb=50000"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    events = []
    for line in (tmp_path / "events.txt").read_text().splitlines():
        kind, stamp = line.split()
        events.append((float(stamp), 1 if kind == "start" else -1))
    running = peak = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        running += delta
        peak = max(peak, running)
    return peak, done.stderr


def _defect_in_installed_snakemake() -> bool:
    from snakemake.scheduling.job_scheduler import JobScheduler

    original = getattr(JobScheduler.job_selector, "__wrapped__", JobScheduler.job_selector)

    class Probe:
        job_selector = original

    return bool(snakemake_compat.scheduler_defect_present(Probe))


def test_patched_scheduler_keeps_core_and_memory_limits(tmp_path):
    peak, stderr = _max_concurrent(tmp_path, PATCH_HEADER)
    assert peak <= 2, f"{peak} x 18 threads / 20 GB ran together on 48 cores / 50 GB"
    assert "NEUROSNAKE_SCHEDULER_RESOURCE_FIX=" in stderr


def test_unpatched_pinned_snakemake_shows_the_defect(tmp_path):
    if not _defect_in_installed_snakemake():
        pytest.skip("installed Snakemake does not carry the single-job accounting defect")
    peak, _ = _max_concurrent(tmp_path, "")
    assert peak > 2, "defect signature present but limits held; revisit the workaround"


def test_install_is_idempotent_and_skips_a_fixed_scheduler():
    class Fixed:
        def job_selector(self, jobs):
            selected = list(jobs)
            self.update_available_resources(selected)
            return selected

        def update_available_resources(self, selected):
            pass

    import io

    out = io.StringIO()
    assert snakemake_compat.install_scheduler_resource_fix(Fixed, stream=out) == snakemake_compat.NOT_NEEDED
    assert "not_needed" in out.getvalue()


def test_install_patches_the_defective_layout_once():
    import threading

    calls = []

    class Defective:
        def __init__(self):
            self._lock = threading.Lock()

        def job_selector(self, jobs):
            def run_selector(job_selector):
                if len(jobs) == 1:
                    return self.job_selector_greedy(jobs)
                selected = job_selector(jobs)
                self.update_available_resources(selected)
                return selected

            return run_selector(self.job_selector_greedy)

        def job_selector_greedy(self, jobs):
            return list(jobs)

        def update_available_resources(self, selected):
            calls.append(tuple(selected))

    import io

    assert snakemake_compat.install_scheduler_resource_fix(Defective, stream=io.StringIO()) == snakemake_compat.PATCHED
    assert snakemake_compat.install_scheduler_resource_fix(Defective, stream=io.StringIO()) == snakemake_compat.ALREADY_PATCHED
    scheduler = Defective()
    assert scheduler.job_selector(["a"]) == ["a"]
    assert scheduler.job_selector(["a", "b"]) == ["a", "b"]
    assert calls == [("a",), ("a", "b")]
