"""Behaviour of workflow/scripts/eddy_preproc.sh, the dwifslpreproc wrapper of both eddy rules.

The fake ``dwifslpreproc`` reproduces the MRtrix 3.0.8 EddyQC failure seen on HCP data
(odd slice count): without ``-nocleanup`` its unpadding step leaves dangling symlinks, so
``eddy_quad`` fails and only a warning is printed; the QC directory then has no
``quad/qc.json``. With ``-nocleanup`` EddyQC succeeds.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "workflow/scripts/eddy_preproc.sh"

FAKE = r"""#!/usr/bin/env bash
set -eu
printf '%s\n' "$@" > "$FAKE_LOG"
if p="$(command -v eddy_cuda)"; then printf '%s\n%s\n' "$p" "$(readlink -f "$p")" > "$FAKE_LOG.cuda"; fi
in="$1"; out="$2"; shift 2
qc=""; scratch=""; nocleanup=0
while [ $# -gt 0 ]; do
  case "$1" in
    -eddyqc_all) qc="$2"; shift 2 ;;
    -scratch) scratch="$2"; shift 2 ;;
    -nocleanup) nocleanup=1; shift ;;
    *) shift ;;
  esac
done
work="${scratch:-$PWD}/dwifslpreproc-tmp-FAKE"
mkdir -p "$work" "$qc"
echo big > "$work/dwi_post_eddy.nii.gz"
echo outliers > "$qc/eddy_outlier_map"
if [ "$nocleanup" = 1 ] && [ "${FAKE_QUAD_BROKEN:-0}" != 1 ]; then
  mkdir -p "$qc/quad"; echo '{"qc_mot_abs": 0.5}' > "$qc/quad/qc.json"
else
  echo "dwifslpreproc: [WARNING] Error running automated EddyQC tool 'eddy_quad'" >&2
fi
echo dwi > "$out"
if [ "$nocleanup" = 0 ]; then rm -rf "$work"; fi
"""


@pytest.fixture()
def env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "dwifslpreproc"
    fake.write_text(FAKE, encoding="utf-8")
    fake.chmod(0o755)
    out_dir = tmp_path / "out/sub/eddy"
    out_dir.mkdir(parents=True)
    e = dict(os.environ)
    e["PATH"] = f"{bin_dir}:{e['PATH']}"
    e["FAKE_LOG"] = str(tmp_path / "argv.txt")
    return tmp_path, out_dir, e


def _run(tmp_path, out_dir, e):
    return subprocess.run(
        [
            "bash", str(SCRIPT),
            str(tmp_path / "in.mif"), str(out_dir / "dwi_corrected.mif"),
            str(tmp_path / "out/sub/qc/eddy"), "6", "--",
            "-rpe_all", "-pe_dir", "LR", "-readout_time", "0.05",
            "-topup_options", " --nthr=6",
            "-eddy_options", " --slm=linear --data_is_shelled",
        ],
        env=e, capture_output=True, text=True, cwd=tmp_path,
    )


def test_wrapper_runs_eddyqc_with_nocleanup_and_removes_its_scratch(env):
    tmp_path, out_dir, e = env
    result = _run(tmp_path, out_dir, e)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out/sub/qc/eddy/quad/qc.json").is_file()
    argv = (tmp_path / "argv.txt").read_text(encoding="utf-8").splitlines()
    assert "-nocleanup" in argv
    assert argv[argv.index("-eddyqc_all") + 1] == str(tmp_path / "out/sub/qc/eddy")
    assert argv[argv.index("-nthreads") + 1] == "6"
    # The rule's options arrive unchanged and in order; values with spaces stay single arguments.
    assert argv[2:12] == [
        "-rpe_all", "-pe_dir", "LR", "-readout_time", "0.05",
        "-topup_options", " --nthr=6",
        "-eddy_options", " --slm=linear --data_is_shelled", "-eddyqc_all",
    ]
    assert " --slm=linear --data_is_shelled" in argv
    assert " --nthr=6" in argv
    scratch = Path(argv[argv.index("-scratch") + 1])
    assert scratch.parent == out_dir
    assert not scratch.exists()
    assert sorted(p.name for p in out_dir.iterdir()) == ["dwi_corrected.mif"]


def test_wrapper_fails_when_eddyqc_did_not_write_qc_json(env):
    tmp_path, out_dir, e = env
    e["FAKE_QUAD_BROKEN"] = "1"
    result = _run(tmp_path, out_dir, e)
    assert result.returncode != 0
    assert "quad/qc.json" in result.stderr
    assert sorted(p.name for p in out_dir.iterdir()) == ["dwi_corrected.mif"]


def test_wrapper_removes_leftovers_and_a_stale_qc_json_before_running(env):
    tmp_path, out_dir, e = env
    leftover = out_dir / ".dwifslpreproc.OLD123"
    (leftover / "dwifslpreproc-tmp-X").mkdir(parents=True)
    stale = tmp_path / "out/sub/qc/eddy/quad/qc.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")
    e["FAKE_QUAD_BROKEN"] = "1"
    result = _run(tmp_path, out_dir, e)
    assert result.returncode != 0
    assert not leftover.exists()
    assert not stale.exists()


def test_wrapper_prefers_a_versioned_eddy_cuda_from_fsldir(env):
    tmp_path, out_dir, e = env
    fsl_bin = tmp_path / "fsl/bin"
    fsl_bin.mkdir(parents=True)
    versioned = fsl_bin / "eddy_cuda10.2"
    versioned.write_text("#!/bin/sh\n", encoding="utf-8")
    versioned.chmod(0o755)
    e["FSLDIR"] = str(tmp_path / "fsl")
    result = _run(tmp_path, out_dir, e)
    assert result.returncode == 0, result.stderr
    seen, target = Path(e["FAKE_LOG"] + ".cuda").read_text(encoding="utf-8").splitlines()
    assert seen.endswith("/eddy_cuda")
    assert target == str(versioned)
    assert not Path(seen).exists()  # the shim directory is removed on exit


@pytest.mark.parametrize("name", ["preprocess_ss.smk", "preprocess_ms.smk"])
def test_both_eddy_rules_use_the_wrapper(name):
    source = (ROOT / "workflow/rules_singularity/preprocess" / name).read_text(encoding="utf-8")
    assert 'eddy_script=str(PROJECT_ROOT / "workflow/scripts/eddy_preproc.sh")' in source
    assert "bash {params.eddy_script} {input.dwi_combined}" in source
    assert "dwifslpreproc {input" not in source
