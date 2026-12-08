"""Snakemake RAM budget in a cluster job: the process's own memory cgroup, MemTotal as a cap."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake.config import resolve_run_spec  # noqa: E402
import neurosnake.cli as neurosnake_cli  # noqa: E402


GIB = 1024**3
V1_UNLIMITED = "9223372036854771712"
MEM_TOTAL_128_GIB_KIB = 128 * 1024 * 1024


def _cluster_spec(tmp_path: Path):
    source = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text())
    source["runtime"]["mode"] = "cluster"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(source, sort_keys=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return resolve_run_spec([path])


def _fake_root(tmp_path: Path, cgroup_lines: str | None, files: dict[str, str]) -> Path:
    root = tmp_path / "fsroot"
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/meminfo").write_text(f"MemTotal:       {MEM_TOTAL_128_GIB_KIB} kB\n")
    if cgroup_lines is not None:
        (root / "proc/self/cgroup").write_text(cgroup_lines)
    for relative, text in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return root


def _budget_mib(mem_gib: int) -> int:
    return mem_gib * 1024 * 95 // 100


@pytest.fixture(autouse=True)
def _no_env_override(monkeypatch):
    monkeypatch.delenv("SNAKEMAKE_MEM_MB", raising=False)


def test_v2_nested_cgroup_uses_the_job_limit_not_the_root(tmp_path):
    root = _fake_root(
        tmp_path,
        "0::/pbs/job.1/step\n",
        {
            "sys/fs/cgroup/memory.max": "max",
            "sys/fs/cgroup/pbs/job.1/memory.max": f"{64 * GIB}",
            "sys/fs/cgroup/pbs/job.1/step/memory.max": "max",
        },
    )
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == _budget_mib(64)


def test_v2_smallest_finite_limit_on_the_path_wins(tmp_path):
    root = _fake_root(
        tmp_path,
        "0::/pbs/job.1/step\n",
        {
            "sys/fs/cgroup/pbs/job.1/memory.max": f"{64 * GIB}",
            "sys/fs/cgroup/pbs/job.1/step/memory.max": f"{32 * GIB}",
        },
    )
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == _budget_mib(32)


def test_v1_nested_memory_controller_uses_the_job_limit(tmp_path):
    root = _fake_root(
        tmp_path,
        "4:memory:/pbs/job.1\n3:cpu,cpuacct:/pbs/job.1\n",
        {
            "sys/fs/cgroup/memory/memory.limit_in_bytes": V1_UNLIMITED,
            "sys/fs/cgroup/memory/pbs/job.1/memory.limit_in_bytes": f"{32 * GIB}",
        },
    )
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == _budget_mib(32)


def test_v1_unlimited_value_is_ignored(tmp_path):
    root = _fake_root(
        tmp_path,
        "4:memory:/pbs/job.1\n",
        {
            "sys/fs/cgroup/memory/memory.limit_in_bytes": V1_UNLIMITED,
            "sys/fs/cgroup/memory/pbs/job.1/memory.limit_in_bytes": V1_UNLIMITED,
        },
    )
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == _budget_mib(128)


def test_no_limit_anywhere_falls_back_to_memtotal(tmp_path):
    root = _fake_root(tmp_path, "0::/pbs/job.1\n", {"sys/fs/cgroup/memory.max": "max"})
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == _budget_mib(128)


def test_missing_proc_cgroup_uses_the_mount_root_limit(tmp_path):
    root = _fake_root(tmp_path, None, {"sys/fs/cgroup/memory.max": f"{16 * GIB}"})
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == _budget_mib(16)


def test_memtotal_caps_a_larger_cgroup_limit(tmp_path):
    root = _fake_root(tmp_path, "0::/pbs/job.1\n", {"sys/fs/cgroup/pbs/job.1/memory.max": f"{256 * GIB}"})
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == _budget_mib(128)


def test_snakemake_mem_mb_overrides_the_cgroup(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAKEMAKE_MEM_MB", "2048")
    root = _fake_root(tmp_path, "0::/pbs/job.1\n", {"sys/fs/cgroup/pbs/job.1/memory.max": f"{64 * GIB}"})
    budget = neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root)
    assert budget == 2048


def test_pbs_grant_caps_the_budget_when_no_cgroup_limit_is_readable(tmp_path, monkeypatch):
    """PBS nodes: PBS_RESC_MEM holds the grant in bytes."""
    monkeypatch.delenv("SNAKEMAKE_MEM_MB", raising=False)
    monkeypatch.setenv("PBS_RESC_MEM", str(32 * GIB))
    root = _fake_root(tmp_path, None, {})
    assert neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root) == _budget_mib(32)


def test_pbs_v1_job_cgroup_layout_as_observed_on_the_cluster(tmp_path, monkeypatch):
    """Layout observed on a PBS cluster: root v1 limit unlimited, job limit under pbs_jobs.service."""
    monkeypatch.delenv("SNAKEMAKE_MEM_MB", raising=False)
    monkeypatch.delenv("PBS_RESC_MEM", raising=False)
    job = "pbs_jobs.service/jobid/1234567.pbs.example"
    root = _fake_root(
        tmp_path,
        f"11:memory:/{job}\n8:cpu,cpuacct:/{job}\n0::/system.slice/pbs.service\n",
        {
            "sys/fs/cgroup/memory/memory.limit_in_bytes": V1_UNLIMITED,
            f"sys/fs/cgroup/memory/{job}/memory.limit_in_bytes": str(64 * GIB),
        },
    )
    assert neurosnake_cli._cluster_memory_budget(_cluster_spec(tmp_path), None, root=root) == _budget_mib(64)
