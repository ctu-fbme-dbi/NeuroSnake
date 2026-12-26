"""A system clock that steps backwards must not fail a finished job.

Snakemake touches a finished job's outputs and then requires them to be at
least as new as the newest input. If the wall clock stepped back after the
input was written (WSL2 under load does this), the freshly touched output is
"older" than its input and the run stops with "has older modification time
... clock skew". The mini workflow reproduces that state without changing the
clock: the consumer moves its own input's mtime a few seconds into the future
before it finishes.
"""

from __future__ import annotations

import io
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
    input: "b.txt", "d"
rule a:
    output: "a.txt"
    shell: "echo a > {{output}}"
rule b:
    input: "a.txt"
    output: "b.txt"
    shell: "python -c 'import os, time; t = time.time() + {skew}; os.utime(\\"a.txt\\", (t, t))'; echo b > {{output}}"
rule d:
    input: "b.txt"
    output: directory("d")
    shell: "mkdir -p {{output}}; python -c 'import os, time; t = time.time() + {skew}; os.utime(\\"b.txt\\", (t, t))'"
"""
PATCH_HEADER = textwrap.dedent(
    f"""
    import sys
    sys.path.insert(0, {str(LIB)!r})
    from neurosnake.snakemake_compat import install_clock_skew_tolerance
    install_clock_skew_tolerance()
    """
)


def _run(tmp_path: Path, header: str, skew: float, environ: dict | None = None):
    (tmp_path / "Snakefile").write_text(SNAKEFILE.format(header=header, skew=skew))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SNAKEMAKE", "NEUROSNAKE"))}
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    env.update(environ or {})
    return subprocess.run(
        [sys.executable, "-m", "snakemake", "all", "--cores", "1"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=300,
    )


def test_unpatched_snakemake_fails_when_the_clock_steps_back(tmp_path):
    done = _run(tmp_path, "", skew=3)
    assert done.returncode != 0
    assert "has older modification time" in done.stderr


def test_patched_snakemake_tolerates_a_small_backward_step(tmp_path):
    done = _run(tmp_path, PATCH_HEADER, skew=3)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "NEUROSNAKE_CLOCK_SKEW_TOLERATED" in done.stderr
    assert "rule=b" in done.stderr and "rule=d" in done.stderr
    # The DAG stays consistent: outputs are not older than their inputs,
    # so a second invocation of the same workflow has nothing to do.
    assert (tmp_path / "b.txt").stat().st_mtime >= (tmp_path / "a.txt").stat().st_mtime
    again = _run(tmp_path, PATCH_HEADER, skew=3)
    assert again.returncode == 0, again.stderr[-3000:]
    assert "Nothing to be done" in again.stderr


def test_patched_snakemake_still_fails_beyond_the_tolerance(tmp_path):
    done = _run(tmp_path, PATCH_HEADER, skew=120)
    assert done.returncode != 0
    assert "has older modification time" in done.stderr


def test_tolerance_zero_restores_the_strict_check(tmp_path):
    done = _run(tmp_path, PATCH_HEADER, skew=3, environ={snakemake_compat.CLOCK_SKEW_ENV: "0"})
    assert done.returncode != 0
    assert "has older modification time" in done.stderr


def test_tolerance_reads_the_environment():
    assert snakemake_compat.clock_skew_tolerance({}) == snakemake_compat.DEFAULT_CLOCK_SKEW_TOLERANCE
    assert snakemake_compat.clock_skew_tolerance({snakemake_compat.CLOCK_SKEW_ENV: "5"}) == 5.0
    for bad in ("-1", "abc", "nan", "inf"):
        with pytest.raises(ValueError, match=snakemake_compat.CLOCK_SKEW_ENV):
            snakemake_compat.clock_skew_tolerance({snakemake_compat.CLOCK_SKEW_ENV: bad})


def test_install_is_idempotent_and_reports_unknown_layouts():
    class Dag:
        async def check_output_mtime(self, job, expanded_output):
            return None

    out = io.StringIO()
    assert snakemake_compat.install_clock_skew_tolerance(Dag, environ={}, stream=out) == snakemake_compat.PATCHED
    assert snakemake_compat.install_clock_skew_tolerance(Dag, environ={}, stream=out) == snakemake_compat.ALREADY_PATCHED

    class Other:
        pass

    assert snakemake_compat.install_clock_skew_tolerance(Other, environ={}, stream=out) == snakemake_compat.UNSUPPORTED
    assert "NEUROSNAKE_CLOCK_SKEW_TOLERANCE=unsupported_layout" in out.getvalue()
