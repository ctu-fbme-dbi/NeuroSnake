"""Cluster data hooks: the shipped HCP hooks, the template, the sourced helpers and check_hook.py."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
HOOKS = REPO / "cluster" / "hooks"
FAKES = Path(__file__).resolve().parent / "fakes"
DRYRUN = REPO / "Test" / "dryruns"
sys.path.insert(0, str(DRYRUN))

import prepare_dryrun_fixtures as fixtures  # noqa: E402

RAW = HOOKS / "hcp_raw.sh"
PREPROCESSED = HOOKS / "hcp_preprocessed.sh"
TEMPLATE = HOOKS / "template.sh"
CHECK = HOOKS / "check_hook.py"
COMMON = HOOKS / "hcp_common.sh"

SUBJECT = "sub-01"
STRIP_PREFIXES = ("HCP_", "HOOK_", "NEUROSNAKE_", "FAKE_")
STRIP_NAMES = ("SRC", "DST", "SUBJECT", "PATH")


class Sandbox:
    def __init__(self, root: Path):
        self.root = root
        self.input_root = root / "input"
        self.scratch = root / "scratch"
        self.fsl = root / "containers" / "fsl.sif"
        self.container_log = root / "container.log"
        self.fake_bin = root / "bin"
        self.config = root / "study.yaml"
        self.input_root.mkdir()
        self.scratch.mkdir()
        self.fsl.parent.mkdir()
        self.fsl.write_text("")
        self.fake_bin.mkdir()
        fslmerge = self.fake_bin / "fslmerge"
        fslmerge.write_text('#!/usr/bin/env bash\nset -euo pipefail\n: > "$2.nii.gz"\n')
        fslmerge.chmod(0o755)
        self.config.write_text(yaml.safe_dump(self.study(), sort_keys=False))

    def study(self, phase_pair=("LR", "RL")):
        return {
            "input_path": str(self.input_root),
            "output_path": str(self.root / "output"),
            "singularity": {"fsl": str(self.fsl)},
            "input_data": {"processing_level": "raw"},
            "dwi_preprocessing": {"phase_pair": list(phase_pair)},
            "input_layout": {"mode": "custom", "custom": {"subject_dir": "{subject}/base"}},
            "pipeline_settings": {"subjects": [SUBJECT]},
        }

    def env(self, src, dst, **extra):
        dst.mkdir(parents=True, exist_ok=True)
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(STRIP_PREFIXES) and key not in STRIP_NAMES
        }
        env.update(
            {
                "PATH": os.pathsep.join([str(self.fake_bin), str(FAKES), os.environ["PATH"]]),
                "SRC": str(src),
                "DST": str(dst),
                "SUBJECT": SUBJECT,
                "NEUROSNAKE_CONFIG": str(self.config),
                "NEUROSNAKE_CHECKOUT": str(REPO),
                "NEUROSNAKE_SCRATCH": str(self.scratch),
                "NEUROSNAKE_CONTAINER_RUNTIME": "apptainer",
                "FAKE_CONTAINER_LOG": str(self.container_log),
            }
        )
        env.update(extra)
        return env

    def container_calls(self):
        if not self.container_log.exists():
            return []
        return [json.loads(line) for line in self.container_log.read_text().splitlines()]


@pytest.fixture
def sandbox(tmp_path):
    return Sandbox(tmp_path)


def run(script, args, env):
    return subprocess.run(
        [str(script), *args], env=env, capture_output=True, text=True, timeout=120
    )


def tree(path):
    return sorted(
        (p.relative_to(path).as_posix(), p.is_dir(), p.stat().st_size, p.stat().st_mtime_ns)
        for p in path.rglob("*")
    )


def write_dwi(directory, stem, phase, bvals=fixtures.MULTI_BVALS):
    directory.mkdir(parents=True, exist_ok=True)
    fixtures._save_nifti(directory / f"{stem}.nii.gz", fixtures._dwi_data())
    fixtures._write_gradients(directory, stem, bvals)
    fixtures._write_json(
        directory / f"{stem}.json",
        {"PhaseEncodingDirection": fixtures.PHASE_ENCODING[phase], "TotalReadoutTime": 0.066},
    )


def write_t1(base, name="T1w_MPR1"):
    fixtures._save_nifti(base / f"{name}.nii.gz", fixtures._t1_data())


def write_merged_raw(base, phases=("LR", "RL")):
    base.mkdir(parents=True, exist_ok=True)
    for phase in phases:
        write_dwi(base, phase, phase)
    fixtures._save_nifti(base / "T1.nii.gz", fixtures._t1_data())
    fixtures._write_json(base / "T1.json", {"Modality": "MR"})


def write_split_raw(base):
    base.mkdir(parents=True, exist_ok=True)
    for phase in ("LR", "RL"):
        for run_index in (1, 2):
            write_dwi(base, f"{phase}_{run_index}", phase)
    write_t1(base, "T1")


def write_official_hcp(src):
    dwi = src / "T1w" / "Diffusion"
    dwi.mkdir(parents=True)
    fixtures._save_nifti(dwi / "data.nii.gz", fixtures._dwi_data())
    (dwi / "bvals").write_text(" ".join(map(str, fixtures.MULTI_BVALS)) + "\n")
    (dwi / "bvecs").write_text(
        "\n".join(" ".join(f"{v:g}" for v in row) for row in fixtures.BVECS) + "\n"
    )
    fixtures._save_nifti(dwi / "nodif_brain_mask.nii.gz", fixtures._mask_data())
    fixtures._save_nifti(src / "T1w" / "T1w_acpc_dc_restore.nii.gz", fixtures._t1_data())


BEDPOSTX_SAMPLES = (
    "merged_th1samples.nii.gz", "merged_ph1samples.nii.gz", "merged_f1samples.nii.gz",
    "merged_th2samples.nii.gz", "merged_ph2samples.nii.gz", "merged_f2samples.nii.gz",
    "merged_th3samples.nii.gz", "merged_ph3samples.nii.gz", "merged_f3samples.nii.gz",
)


def write_bedpostx(directory):
    directory.mkdir(parents=True)
    for name in BEDPOSTX_SAMPLES:
        fixtures._save_nifti(directory / name, fixtures._mask_data())


# Raw HCP staging

def test_raw_merged_runs_skip_the_merge(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    assert (dst / "base" / "LR.nii.gz").is_file()
    assert "WARN" not in proc.stderr
    assert sandbox.container_calls() == []


def test_raw_split_runs_warn_about_phase_pair_then_merge(sandbox):
    src = sandbox.input_root / SUBJECT
    write_split_raw(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    assert "WARN: phase pair LR/RL not found" in proc.stderr
    assert len(sandbox.container_calls()) == 1


def test_raw_deref_symlinks_copies_regular_files(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    (src / "base" / "T1_alias.nii.gz").symlink_to("T1.nii.gz")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst, HCP_DEREF_SYMLINKS="1"))
    assert proc.returncode == 0, proc.stderr
    alias = dst / "base" / "T1_alias.nii.gz"
    assert alias.is_file() and not alias.is_symlink()


def test_raw_merge_disabled_makes_no_runtime_call_and_missing_input_fails(sandbox):
    src = sandbox.input_root / SUBJECT
    write_split_raw(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst, HCP_MERGE_DWI="0"))
    assert proc.returncode != 0
    assert "ERROR: missing merged input" in proc.stderr
    assert sandbox.container_calls() == []


def test_raw_prepare_t1_disabled_leaves_t1_unsynthesised(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    (src / "base" / "T1.nii.gz").unlink()
    (src / "base" / "T1.json").unlink()
    write_t1(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst, HCP_PREPARE_T1="0"))
    assert proc.returncode == 0, proc.stderr
    assert not os.path.lexists(dst / "base" / "T1.nii.gz")
    assert not (dst / "base" / "T1.json").exists()
    assert (dst / "base" / "T1w_MPR1.nii.gz").is_file()


def test_raw_split_runs_are_merged_in_the_fsl_image(sandbox):
    src = sandbox.input_root / SUBJECT
    write_split_raw(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    assert (dst / "base" / "LR.bval").read_text().split() == [str(value) for value in fixtures.MULTI_BVALS] * 2
    calls = sandbox.container_calls()
    assert len(calls) == 1
    assert calls[0][1] == str(sandbox.fsl)
    assert calls[0][3].endswith("concat_hcp_dwi.py")
    assert calls[0][-3:] == ["--phases", "LR", "RL"]


def test_raw_t1_is_synthesised_from_mpr(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    (src / "base" / "T1.nii.gz").unlink()
    (src / "base" / "T1.json").unlink()
    write_t1(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    t1 = dst / "base" / "T1.nii.gz"
    assert t1.is_symlink()
    assert os.readlink(t1) == "T1w_MPR1.nii.gz"
    assert json.loads((dst / "base" / "T1.json").read_text()) == {}


def test_raw_excludes_nested_hcp_preprocessed(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    write_bedpostx(src / "base" / "hcp_preprocessed")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    assert not (dst / "base" / "hcp_preprocessed").exists()


def test_raw_missing_runs_fail_with_one_line(sandbox):
    src = sandbox.input_root / SUBJECT
    (src / "base").mkdir(parents=True)
    fixtures._save_nifti(src / "base" / "T1.nii.gz", fixtures._t1_data())
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst))
    assert proc.returncode != 0
    assert "LR.nii.gz" in proc.stderr
    errors = [line for line in proc.stderr.splitlines() if line.startswith("ERROR:")]
    assert len(errors) == 1


def test_raw_ready_true_for_split_and_false_without_t1(sandbox):
    src = sandbox.input_root / SUBJECT
    write_split_raw(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    before = tree(src)
    ready = run(RAW, ["--ready", str(src)], sandbox.env(src, dst))
    assert ready.returncode == 0, ready.stderr
    assert tree(src) == before
    (src / "base" / "T1.nii.gz").unlink()
    not_ready = run(RAW, ["--ready", str(src)], sandbox.env(src, dst))
    assert not_ready.returncode == 1
    assert list(dst.iterdir()) == []


def test_raw_seed_outputs_reject_unsafe_name(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst, HCP_SEED_OUTPUT_DIRS="../escape"))
    assert proc.returncode != 0
    assert "unsafe HCP_SEED_OUTPUT_DIRS entry" in proc.stderr


def test_raw_seed_outputs_reject_base(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst, HCP_SEED_OUTPUT_DIRS="base"))
    assert proc.returncode != 0
    assert "base belongs in HCP_STAGE_DIRS" in proc.stderr


def test_raw_seed_outputs_copy_into_scratch_output_only(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    (src / "masks").mkdir()
    (src / "masks" / "mask.txt").write_text("prior\n")
    before = tree(sandbox.input_root)
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(RAW, [], sandbox.env(src, dst, HCP_SEED_OUTPUT_DIRS="masks"))
    assert proc.returncode == 0, proc.stderr
    seeded = sandbox.scratch / "Data" / "output" / SUBJECT / "masks" / "mask.txt"
    assert seeded.read_text() == "prior\n"
    assert tree(sandbox.input_root) == before


# HCP preprocessed staging

def test_curated_layout_is_staged(sandbox):
    src = sandbox.root / "curated" / "merged"
    fixtures._write_hcp_preprocessed(sandbox.root / "curated")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    assert (dst / "base" / "hcp_preprocessed" / "data.nii.gz").is_file()
    assert (dst / "base" / "T1.nii.gz").is_file()
    assert not (dst / "bedpostx_gpu").exists()


def test_curated_unsafe_stage_dir_fails(sandbox):
    src = sandbox.root / "curated" / "merged"
    fixtures._write_hcp_preprocessed(sandbox.root / "curated")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst, HCP_STAGE_DIRS="base,../escape"))
    assert proc.returncode != 0
    assert "unsafe HCP_STAGE_DIRS entry" in proc.stderr


def test_curated_stage_dirs_without_base_fail(sandbox):
    src = sandbox.root / "curated" / "merged"
    fixtures._write_hcp_preprocessed(sandbox.root / "curated")
    write_bedpostx(src / "bedpostx_gpu")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst, HCP_STAGE_DIRS="bedpostx_gpu"))
    assert proc.returncode != 0
    assert "HCP_STAGE_DIRS must include base" in proc.stderr


def test_curated_bedpostx_reuse_replaces_copied_directory_with_link(sandbox):
    src = sandbox.root / "curated" / "merged"
    fixtures._write_hcp_preprocessed(sandbox.root / "curated")
    assert (src / "base" / "hcp_preprocessed" / "hcp_bedpostx").is_dir()
    write_bedpostx(src / "bedpostx_gpu")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst, HCP_REUSE_BEDPOSTX="1"))
    assert proc.returncode == 0, proc.stderr
    link = dst / "base" / "hcp_preprocessed" / "hcp_bedpostx"
    assert link.is_symlink()
    assert link.resolve() == (dst / "bedpostx_gpu").resolve()


def test_curated_bedpostx_reuse_links_the_staged_directory(sandbox):
    src = sandbox.root / "curated" / "merged"
    fixtures._write_hcp_preprocessed(sandbox.root / "curated")
    write_bedpostx(src / "bedpostx_gpu")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst, HCP_REUSE_BEDPOSTX="1"))
    assert proc.returncode == 0, proc.stderr
    assert (dst / "bedpostx_gpu" / BEDPOSTX_SAMPLES[0]).is_file()
    link = dst / "base" / "hcp_preprocessed" / "hcp_bedpostx"
    assert link.is_symlink()
    assert link.resolve() == (dst / "bedpostx_gpu").resolve()


def test_curated_bedpostx_reuse_without_directory_fails(sandbox):
    src = sandbox.root / "curated" / "merged"
    fixtures._write_hcp_preprocessed(sandbox.root / "curated")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst, HCP_REUSE_BEDPOSTX="1"))
    assert proc.returncode != 0
    assert "bedpostx_gpu" in proc.stderr


def test_official_layout_is_detected_and_staged(sandbox):
    src = sandbox.input_root / SUBJECT
    write_official_hcp(src)
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    assert (dst / "base" / "hcp_preprocessed" / "data.nii.gz").is_file()
    assert (dst / "base" / "T1.nii.gz").is_file()
    assert json.loads((dst / "base" / "T1.json").read_text()) == {}
    manifest = json.loads((dst / "base" / "hcp_preprocessed" / "import_manifest.json").read_text())
    assert manifest["subject"] == SUBJECT


def test_official_import_manifest_keys_match_launcher(sandbox):
    src = sandbox.input_root / SUBJECT
    write_official_hcp(src)
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((dst / "base" / "hcp_preprocessed" / "import_manifest.json").read_text())
    assert set(manifest) == {
        "schema_version",
        "source",
        "subject",
        "dwi_source",
        "t1_source",
        "bedpostx_source",
        "staged_at",
    }
    assert manifest["schema_version"] == 1
    assert manifest["bedpostx_source"] is None


def test_official_bedpostx_reuse_without_directory_fails(sandbox):
    src = sandbox.input_root / SUBJECT
    write_official_hcp(src)
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(PREPROCESSED, [], sandbox.env(src, dst, HCP_REUSE_BEDPOSTX="1"))
    assert proc.returncode != 0
    assert "BedpostX" in proc.stderr


def test_preprocessed_ready_for_curated_and_official(sandbox):
    curated = sandbox.root / "curated" / "merged"
    fixtures._write_hcp_preprocessed(sandbox.root / "curated")
    official = sandbox.input_root / SUBJECT
    write_official_hcp(official)
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    assert run(PREPROCESSED, ["--ready", str(curated)], sandbox.env(curated, dst)).returncode == 0
    assert run(PREPROCESSED, ["--ready", str(official)], sandbox.env(official, dst)).returncode == 0
    (official / "T1w" / "Diffusion" / "data.nii.gz").unlink()
    assert run(PREPROCESSED, ["--ready", str(official)], sandbox.env(official, dst)).returncode == 1


# Template and sourced helpers

def test_template_copies_dereferenced_and_reports_readiness(sandbox):
    src = sandbox.input_root / SUBJECT
    write_merged_raw(src / "base")
    (src / "base" / "T1_link.nii.gz").symlink_to("T1.nii.gz")
    dst = sandbox.scratch / "Data" / "input" / SUBJECT
    proc = run(TEMPLATE, [], sandbox.env(src, dst))
    assert proc.returncode == 0, proc.stderr
    copied = dst / "base" / "T1_link.nii.gz"
    assert copied.is_file() and not copied.is_symlink()
    assert run(TEMPLATE, ["--ready", str(src)], sandbox.env(src, dst)).returncode == 0
    empty = sandbox.input_root / "sub-empty"
    empty.mkdir()
    assert run(TEMPLATE, ["--ready", str(empty)], sandbox.env(empty, dst)).returncode == 1


def test_hook_config_get_prints_lists_and_missing_keys(sandbox):
    script = f"source {shlex.quote(str(COMMON))}; hook_config_get dwi_preprocessing.phase_pair; hook_config_get no.such.key; echo done"
    proc = subprocess.run(
        ["bash", "-c", script],
        env=sandbox.env(sandbox.input_root, sandbox.scratch),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["LR,RL", "done"]


# check_hook.py

def check(sandbox, hook, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(CHECK),
            "--hook",
            str(hook),
            "--config",
            str(sandbox.config),
            "--subject",
            SUBJECT,
            *extra,
        ],
        env=sandbox.env(sandbox.input_root, sandbox.scratch),
        capture_output=True,
        text=True,
        timeout=300,
    )


def write_raw_subject(sandbox):
    write_merged_raw(sandbox.input_root / SUBJECT / "base")
    return sandbox.input_root / SUBJECT


def test_check_passes_for_template(sandbox):
    write_raw_subject(sandbox)
    proc = check(sandbox, TEMPLATE)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout
    assert "FAIL" not in proc.stdout


def test_check_passes_for_custom_layout_and_keeps_temp(sandbox):
    acq = sandbox.input_root / SUBJECT / "acq"
    write_merged_raw(acq, phases=("LR", "RL"))
    hook = sandbox.root / "custom_hook.sh"
    hook.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'if [[ "${1:-}" == --ready ]]; then exit 0; fi\n'
        'mkdir -p "$DST/base"\ncp -aL "$SRC/acq/." "$DST/base/"\n'
    )
    hook.chmod(0o755)
    proc = check(sandbox, hook, "--keep")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout
    kept = [line.split(":", 1)[1].strip() for line in proc.stdout.splitlines() if line.startswith("KEPT:")]
    assert len(kept) == 1
    assert (Path(kept[0]) / "scratch" / "Data" / "input" / SUBJECT / "base" / "LR.nii.gz").is_file()


def test_check_fails_when_hook_skips_t1(sandbox):
    write_raw_subject(sandbox)
    hook = sandbox.root / "no_t1_hook.sh"
    hook.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p "$DST/base"\n'
        'cp -aL "$SRC/base/." "$DST/base/"\nrm -f "$DST/base/T1.nii.gz"\n'
    )
    hook.chmod(0o755)
    proc = check(sandbox, hook)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "T1" in proc.stdout


def test_check_fails_when_hook_writes_into_src(sandbox):
    write_raw_subject(sandbox)
    hook = sandbox.root / "writes_src_hook.sh"
    hook.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p "$DST/base"\n'
        'cp -aL "$SRC/base/." "$DST/base/"\ntouch "$SRC/marker.txt"\n'
    )
    hook.chmod(0o755)
    proc = check(sandbox, hook)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "SRC" in proc.stdout


def test_check_fails_when_hook_writes_beside_the_subject(sandbox):
    write_raw_subject(sandbox)
    hook = sandbox.root / "leaks_hook.sh"
    hook.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p "$DST/base"\n'
        'cp -aL "$SRC/base/." "$DST/base/"\ntouch "$(dirname "$SRC")/leak.txt"\n'
    )
    hook.chmod(0o755)
    proc = check(sandbox, hook)
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    assert "no new entries beside the subject or the study file" in proc.stdout


def test_check_fails_when_ready_exit_is_neither_0_nor_1(sandbox):
    write_raw_subject(sandbox)
    hook = sandbox.root / "ready_exit_2_hook.sh"
    hook.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'if [[ "${1:-}" == --ready ]]; then echo "no base" >&2; exit 2; fi\n'
        'mkdir -p "$DST/base"\ncp -aL "$SRC/base/." "$DST/base/"\n'
    )
    hook.chmod(0o755)
    proc = check(sandbox, hook)
    assert proc.returncode == 1
    assert "FAIL: --ready exit status: exit 2" in proc.stdout


def test_check_fails_when_ready_writes_into_scratch(sandbox):
    write_raw_subject(sandbox)
    hook = sandbox.root / "ready_writes_hook.sh"
    hook.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'if [[ "${1:-}" == --ready ]]; then touch "$NEUROSNAKE_SCRATCH/ready-marker"; exit 0; fi\n'
        'mkdir -p "$DST/base"\ncp -aL "$SRC/base/." "$DST/base/"\n'
    )
    hook.chmod(0o755)
    proc = check(sandbox, hook)
    assert proc.returncode == 1
    assert "FAIL: --ready writes nothing" in proc.stdout


def test_check_fails_when_ready_is_1_after_successful_staging(sandbox):
    write_raw_subject(sandbox)
    hook = sandbox.root / "ready_disagrees_hook.sh"
    hook.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'if [[ "${1:-}" == --ready ]]; then exit 1; fi\n'
        'mkdir -p "$DST/base"\ncp -aL "$SRC/base/." "$DST/base/"\n'
    )
    hook.chmod(0o755)
    proc = check(sandbox, hook)
    assert proc.returncode == 1
    assert "FAIL: ready disagrees with staging" in proc.stdout
