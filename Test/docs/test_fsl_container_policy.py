"""Tests for generic inspection and optional frozen FSL producer policy."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = ROOT / "workflow/scripts/validate_fsl_container.py"


def _validator_module():
    specification = importlib.util.spec_from_file_location(
        "validate_fsl_container", VALIDATOR
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _fake_runtime(tmp_path: Path) -> Path:
    runtime = tmp_path / "apptainer"
    runtime.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
image="${3##*/}"
case "$image" in
  *old*)
    fsl=6.0.7.18
    ptx=2111.5
    ;;
  *unsafe*)
    fsl=6.0.7.22
    ptx=2111.5
    ;;
  *different*)
    fsl=6.0.7.21
    ptx=2501.0
    ;;
  *)
    fsl=6.0.7.22
    ptx=2602.0
    ;;
esac
mrtrix=""
case "$image" in
  *wrong-mrtrix*) mrtrix=1111111111111111111111111111111111111111 ;;
  *mrtrix*) mrtrix=4de85a4381f01a15e2f9c52e48f056f55ce1b83b ;;
esac
printf 'fsl_version\\t%s\\n' "$fsl"
printf 'ptx2_version\\t%s\\n' "$ptx"
printf 'probtrackx2_gpu\\t/opt/fsl/bin/probtrackx2_gpu\\n'
printf 'mrtrix_version\\t%s\\n' "$mrtrix"
""",
        encoding="utf-8",
    )
    runtime.chmod(0o755)
    return runtime


def _image(tmp_path: Path, name: str) -> Path:
    image = tmp_path / name
    image.write_bytes(b"SIF fixture\n")
    return image


def test_validator_reports_resolved_versions_without_a_frozen_policy(tmp_path):
    runtime = _fake_runtime(tmp_path)
    images = [_image(tmp_path, "fsl.sif"), _image(tmp_path, "mrtrix.sif")]
    report = tmp_path / "versions.tsv"

    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--runtime",
            str(runtime),
            "--output",
            str(report),
            *(str(image) for image in images),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("\t6.0.7.22\t2602.0\t") == 2
    assert report.read_text(encoding="utf-8") == result.stdout


def test_legacy_mrtrix_probe_handles_apptainer_image_ownership_without_global_state():
    probe = _validator_module().PROBE

    assert "git -c safe.directory=/opt/mrtrix3" in probe
    assert "git config --global" not in probe
    assert "|| true" in probe


def test_validator_accepts_explicit_frozen_policy(tmp_path):
    runtime = _fake_runtime(tmp_path)
    image = _image(tmp_path, "fsl.sif")

    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--runtime",
            str(runtime),
            "--expected-fsl",
            "6.0.7.22",
            "--minimum-ptx2",
            "2111.8",
            str(image),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "\t6.0.7.22\t2602.0\t" in result.stdout


def test_validator_rejects_old_fsl_and_old_ptx2(tmp_path):
    runtime = _fake_runtime(tmp_path)
    old = _image(tmp_path, "old-fsl.sif")
    unsafe = _image(tmp_path, "unsafe-ptx.sif")

    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--runtime",
            str(runtime),
            "--expected-fsl",
            "6.0.7.22",
            "--minimum-ptx2",
            "2111.8",
            str(old),
            str(unsafe),
        ],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONUTF8": "1"},
    )

    assert result.returncode == 1
    assert "expected FSL 6.0.7.22, found 6.0.7.18" in result.stderr
    assert "fsl-ptx2 2111.5 is older than required 2111.8" in result.stderr
    assert result.stdout == ""


def test_validator_can_require_matching_fsl_across_images(tmp_path):
    runtime = _fake_runtime(tmp_path)
    images = [_image(tmp_path, "fsl.sif"), _image(tmp_path, "different.sif")]

    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--runtime",
            str(runtime),
            "--require-same-fsl",
            *(str(image) for image in images),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "images resolve to different FSL releases: 6.0.7.21, 6.0.7.22" in result.stderr
    assert result.stdout == ""


def test_validator_enforces_resolved_mrtrix_commit(tmp_path):
    runtime = _fake_runtime(tmp_path)
    good = _image(tmp_path, "mrtrix.sif")
    wrong = _image(tmp_path, "wrong-mrtrix.sif")
    expected = "4de85a4381f01a15e2f9c52e48f056f55ce1b83b"

    accepted = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--runtime",
            str(runtime),
            "--expected-mrtrix",
            expected,
            str(good),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    rejected = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--runtime",
            str(runtime),
            "--expected-mrtrix",
            expected,
            str(wrong),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert accepted.returncode == 0, accepted.stderr
    assert expected in accepted.stdout
    assert rejected.returncode == 1
    assert "expected MRtrix commit" in rejected.stderr


def test_container_build_entry_point_lists_only_buildable_definitions():
    """Every stem in a build profile must have a definition file on disk.

    synthmorph ships no .def (its image comes from upstream), so listing it
    would make `--profile all` die partway through a long build.
    """
    root = Path(__file__).resolve().parents[2]
    script = (root / "workflow/scripts/build_containers.sh").read_text()
    available = {
        path.stem for path in (root / "profiles/definitions").glob("*.def")
    }

    def _stems(array_name: str) -> list[str]:
        body = script.split(f"{array_name}=(", 1)[1].split(")", 1)[0]
        return [token for token in body.split() if not token.startswith("#")]

    demo = _stems("DEMO_STEMS")
    every = _stems("ALL_STEMS")

    assert demo, "demo profile must not be empty"
    assert set(demo) <= available, f"demo references missing defs: {set(demo) - available}"
    assert set(every) <= available, f"all references missing defs: {set(every) - available}"
    assert "synthmorph" not in every
    # The demo profile is the core image; the split profile covers the same
    # GPU-free FSL route with per-tool images.
    assert demo == ["neurosnake-core"]
    assert {"bash_python", "ants", "fsl"} <= set(_stems("SPLIT_STEMS"))


def test_fsl_builder_builds_the_core_image_with_all_three_versions():
    root = Path(__file__).resolve().parents[2]
    script = (root / "workflow/scripts/build_fsl_containers.sh").read_text()

    assert "fsl|mrtrix_with_fsl|neurosnake-core)" in script
    branch = script.split("        neurosnake-core)", 1)[1].split(";;", 1)[0]
    for argument in ("FSL_VERSION=$fsl_version", "MRTRIX_VERSION=$mrtrix_version", "ANTS_VERSION=$ants_version"):
        assert argument in branch
    assert '"${ANTS_VERSION:-2.6.5}"' in script
