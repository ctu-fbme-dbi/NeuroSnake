"""Incremental copy-back: outputs of finished Snakemake jobs reach persistent storage during a run.

A job stopped by the cluster mid-run kept nothing when results
were copied only at the end.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "workflow/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import incremental_copyback  # noqa: E402

LOG = """\
[Mon Nov 30 15:44:19 2026]
localrule convert:
    input: {src}/in.nii
    output: {out}/s1/mifs/a.mif, {out}/s1/mifs/b.mif
    jobid: 3
    resources: tmpdir=/tmp
Shell command: mrconvert

[Mon Nov 30 15:44:20 2026]
localrule tckgen:
    input: {out}/s1/mifs/a.mif
    output: {out}/s1/tract/all.tck
    jobid: 4

[Mon Nov 30 15:44:21 2026]
localcheckpoint eddy:
    output: {out}/s1/qc/eddy
    jobid: 5

[Mon Nov 30 15:45:00 2026]
Finished jobid: 3 (Rule: convert)
1 of 3 steps (33%) done
[Mon Nov 30 15:46:00 2026]
Finished jobid: 5 (Rule: eddy)
"""


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    out = tmp_path / "Data/output"
    for relative, text in {
        "s1/mifs/a.mif": "a", "s1/mifs/b.mif": "b", "s1/tract/all.tck": "half written",
        "s1/qc/eddy/quad/qc.json": "{}", ".neurosnake/attempts/a1/snakemake.log": "",
    }.items():
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    log = out / ".neurosnake/attempts/a1/snakemake.log"
    log.write_text(LOG.format(out=out, src=tmp_path))
    return out, log


def test_only_outputs_of_finished_jobs_are_parsed(tmp_path):
    out, log = _tree(tmp_path)
    outputs, per_rule = incremental_copyback.finished_outputs(log.read_text().splitlines(True))
    assert [os.path.relpath(path, out) for path in outputs] == ["s1/mifs/a.mif", "s1/mifs/b.mif", "s1/qc/eddy"]
    assert per_rule == {"convert": 1, "eddy": 1}


def test_incremental_pass_copies_finished_outputs_and_never_a_running_job(tmp_path):
    out, log = _tree(tmp_path)
    host = tmp_path / "host"
    argv = ["--log-glob", str(out / ".neurosnake/attempts/*/snakemake.log"), "--source-root", str(out),
            "--destination", str(host / "output"), "--state-dir", str(host / "copyback_state"),
            "--job", "job1", "--always", ".neurosnake", "--once"]
    assert incremental_copyback.main(argv) == 0
    assert (host / "output/s1/mifs/a.mif").read_text() == "a"
    assert (host / "output/s1/qc/eddy/quad/qc.json").exists()
    assert not (host / "output/s1/tract").exists(), "an unfinished job's output was copied"
    assert (host / "output/.neurosnake/attempts/a1/snakemake.log").exists()
    record = json.loads((host / "copyback_state/job1.json").read_text())
    assert record["state"] == "incremental" and record["finished_jobs"] == 2 and record["copied_outputs"] == 3

    with log.open("a") as handle:
        handle.write("[Mon Nov 30 16:00:00 2026]\nFinished jobid: 4 (Rule: tckgen)\n")
    assert incremental_copyback.main(argv) == 0
    assert (host / "output/s1/tract/all.tck").read_text() == "half written"


def test_an_output_being_recomputed_is_not_finished(tmp_path):
    """touch-then-run logs both phases: a touched output that is recomputed must wait."""
    out, log = _tree(tmp_path)
    with log.open("a") as handle:
        handle.write(
            f"[Mon Nov 30 17:00:00 2026]\nlocalrule convert:\n    output: {out}/s1/mifs/a.mif, {out}/s1/mifs/b.mif\n    jobid: 3\n"
        )
    outputs, _ = incremental_copyback.finished_outputs(log.read_text().splitlines(True))
    assert [os.path.relpath(path, out) for path in outputs] == ["s1/qc/eddy"]
    with log.open("a") as handle:
        handle.write("[Mon Nov 30 17:05:00 2026]\nFinished jobid: 3 (Rule: convert)\n")
    outputs, _ = incremental_copyback.finished_outputs(log.read_text().splitlines(True))
    assert sorted(os.path.relpath(path, out) for path in outputs) == ["s1/mifs/a.mif", "s1/mifs/b.mif", "s1/qc/eddy"]
