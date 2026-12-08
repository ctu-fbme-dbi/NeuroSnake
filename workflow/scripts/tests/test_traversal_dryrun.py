"""DAG checks for the opt-in MRtrix traversal route.

Builds the synthetic demo phantom in a temp directory, materialises the demo
config (as demo/run_demo.sh does), and runs ``snakemake -n``. Skipped when
snakemake is not on PATH.

Selector-on runs use a throwaway git copy of the workflow tree. The route
records a clean-checkout provenance, so the live worktree (which may hold
uncommitted edits) is never the subject of these checks.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


REPO = Path(__file__).resolve().parents[3]
DEMO_CONFIG = REPO / "demo" / "config_demo.yaml"
MAKE_PHANTOM = REPO / "demo" / "make_phantom.py"
COPIED_TREE = ("workflow", "demo", "profiles", "VERSION")

# Demo config without the traversal block. The phantom exclusion is wired (adds
# mni2dwi_exclusion_ants) and bedpostx uses the FSL BET mask (no b0_brain_mask_ants).
BASELINE_ROWS = {
    "all": 1,
    "b0_brain_mask_fsl": 1,
    "bedpostx_cpu_fsl": 1,
    "bedpostx_prep_fsl": 1,
    "bias_correction_mri3": 1,
    "bias_correction_to_nifti": 1,
    "build_connectivity_target_parcellation": 2,
    "build_subject_qc_report": 1,
    "collect_weighted_probtrackx_st_raw_compartment": 6,
    "combine_weighted_probtrackx_st_compartments": 2,
    "conversion_mri3": 1,
    "degibbs_mri3": 1,
    "denoise_mri3": 1,
    "eddy_and_topup_singleshell": 1,
    "gate_subject_qc": 1,
    "mask_preparation_mri3": 1,
    "merge_exclusions_ants": 1,
    "mni2dwi_exclusion_ants": 1,
    "mni2dwi_seeds_ants": 2,
    "mni2dwi_targets_ants": 6,
    "mni_to_t1_ants": 1,
    "prepare_B0s_mri3": 1,
    "prepare_single_targets_competitive": 2,
    "remove_ventricular_atrophy_ants": 1,
    "rigid_t1_2dwi_ants": 1,
    # One visual-QC evidence job per applicable report stage (subject_qc.smk).
    "qc_stage": 11,
    "run_weighted_single_target_prob_tractography_fsl_competitive": 2,
    "segment_t1_atropos_ants": 1,
    "t1_bias_correction_ants": 1,
    "t1_brain_correction_with_mask_ants": 1,
    "t1_brain_extraction_ants": 1,
    "t1_mif_to_nifti_mri3": 1,
    "validate_probtrackx_st_competitive": 2,
    "vent_atrophy_T12DWI_ants": 1,
    "vent_atrophy_T12DWI_ants_threshold": 1,
}

# The demo config enables the selector. The baseline strips this block.
TRAVERSAL_BLOCK = re.compile(r"^  mrtrix_traversal:\n(?:^    .*\n)+", re.MULTILINE)

FORBIDDEN_FRAGMENTS = ("tt5", "5tt", "gmwm", "tckgen", "create_midline")


@pytest.fixture(scope="module")
def phantom_root(tmp_path_factory):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake not on PATH")
    root = tmp_path_factory.mktemp("traversal-dryrun")
    subprocess.run(
        [sys.executable, str(MAKE_PHANTOM), "--output", str(root / "phantom")],
        check=True,
        capture_output=True,
    )
    return root


def _copy_checkout(destination, *, branch="main", commit=True):
    """Copy the workflow tree to ``destination``; optionally make it a git checkout."""
    destination.mkdir(parents=True)
    for name in COPIED_TREE:
        source = REPO / name
        target = destination / name
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(source, target)
    if commit:
        _git(destination, "init", "-q", "-b", branch)
        _git(destination, "config", "user.email", "test@example.invalid")
        _git(destination, "config", "user.name", "test")
        _git(destination, "add", "-A")
        _git(destination, "commit", "-q", "-m", "snapshot")
    return destination


def _git(repo, *arguments):
    subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True
    )


@pytest.fixture(scope="module")
def checkout(phantom_root):
    """A clean git copy of the workflow on ``main``: the route's home checkout."""
    return _copy_checkout(phantom_root / "checkout-main")


def _resolve(text, root, repo):
    """Fill the demo config placeholders the way run_demo.sh does, under ``root``."""
    phantom = root / "phantom"
    return (
        text.replace("DEMO_DIR", str(phantom))
        .replace("DEMO_OUTPUT", f"{phantom}_out")
        .replace("CONTAINER_DIR", str(root / "containers"))
        .replace("CONTAINER_RUNTIME", "singularity")
        .replace("NEUROSNAKE_ROOT", str(repo))
    )


def _write_config(root, name, *, traversal, repo=REPO):
    text = _resolve(DEMO_CONFIG.read_text(encoding="utf-8"), root, repo)
    if not traversal:
        text, count = TRAVERSAL_BLOCK.subn("", text)
        assert count == 1
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


def _write_yaml_config(root, name, *, repo, mutate):
    """Write the demo config after ``mutate`` edits its parsed mapping."""
    text = _resolve(DEMO_CONFIG.read_text(encoding="utf-8"), root, repo)
    data = yaml.safe_load(text)
    mutate(data)
    path = root / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _snakemake(config_path, repo, *extra):
    return subprocess.run(
        [
            "snakemake",
            "-n",
            "--snakefile",
            str(repo / "workflow" / "NeuroSnake.smk"),
            "--configfile",
            str(config_path),
            "--directory",
            str(repo),
            "--cores",
            "1",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _dry_run(config_path, repo):
    completed = _snakemake(config_path, repo)
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-4000:]
    return _job_table(completed.stdout + completed.stderr)


def _job_table(text):
    lines = text.splitlines()
    start = lines.index("Job stats:")
    rows = {}
    for line in lines[start + 3 :]:
        if not line.strip() or line.startswith("Reasons:"):
            break
        match = re.fullmatch(r"(\S+)\s+(\d+)", line.strip())
        if match:
            rows[match.group(1)] = int(match.group(2))
    return rows


def test_selector_absent_reproduces_the_baseline_dag(phantom_root):
    rows = _dry_run(_write_config(phantom_root, "cfg_absent.yaml", traversal=False), REPO)

    assert rows.pop("total") == 61
    assert rows == BASELINE_ROWS
    assert not [name for name in rows if name.startswith("traversal_")]


def test_partial_execution_boundary_is_rejected_explicitly(phantom_root, checkout):
    config_path = _write_config(
        phantom_root, "cfg_boundary.yaml", traversal=True, repo=checkout
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "\nexecution_scope:\n  mode: boundary\n  boundary: tractography_outputs\n",
        encoding="utf-8",
    )

    completed = _snakemake(config_path, checkout)

    assert completed.returncode != 0
    assert "requires execution_scope.boundary 'configured_outputs'" in (
        completed.stdout + completed.stderr
    )


def test_selector_enabled_adds_only_the_traversal_route(phantom_root, checkout):
    rows = _dry_run(
        _write_config(phantom_root, "cfg_traversal.yaml", traversal=True, repo=checkout),
        checkout,
    )

    assert rows.pop("total") == 66
    assert rows["fod_mrtrix_ss"] == 1
    assert rows["traversal_cell_mrtrix_st"] == 2
    assert rows["traversal_postanalysis_mrtrix_st"] == 2
    expected = dict(BASELINE_ROWS)
    expected.update(
        fod_mrtrix_ss=1,
        traversal_cell_mrtrix_st=2,
        traversal_postanalysis_mrtrix_st=2,
    )
    assert rows == expected
    for name in rows:
        for fragment in FORBIDDEN_FRAGMENTS:
            assert fragment not in name, name


# --- parse-time checkout preflight -------------------------------------------


def test_selector_outside_a_git_checkout_builds_from_the_release_version(phantom_root, tmp_path):
    archive = _copy_checkout(tmp_path / "archive", commit=False)
    config_path = _write_config(phantom_root, "cfg_archive.yaml", traversal=True, repo=archive)

    rows = _dry_run(config_path, archive)

    assert rows["traversal_cell_mrtrix_st"] == 2
    assert rows["traversal_postanalysis_mrtrix_st"] == 2


def test_selector_with_tracked_changes_fails_at_dag_build(phantom_root, tmp_path):
    dirty = _copy_checkout(tmp_path / "dirty")
    (dirty / "VERSION").write_text("edited\n", encoding="utf-8")
    config_path = _write_config(phantom_root, "cfg_dirty.yaml", traversal=True, repo=dirty)

    completed = _snakemake(config_path, dirty)

    assert completed.returncode != 0
    assert "tracked changes" in completed.stdout + completed.stderr


def test_campaign_on_a_feature_branch_builds_without_a_branch_pin(
    phantom_root, tmp_path
):
    feature = _copy_checkout(tmp_path / "feature-dynamic", branch="feature-branch")
    config_path = _write_config(phantom_root, "cfg_feature.yaml", traversal=True, repo=feature)

    rows = _dry_run(config_path, feature)

    assert rows["traversal_cell_mrtrix_st"] == 2
    assert rows["traversal_postanalysis_mrtrix_st"] == 2


# --- configuration surfaces ----------------------------------------------------


def test_python_defaults_to_snakemake_interpreter_and_is_overridable(phantom_root, checkout):
    default = _snakemake(
        _write_config(phantom_root, "cfg_py_default.yaml", traversal=True, repo=checkout),
        checkout,
        "--printshellcmds",
    )
    assert default.returncode == 0, default.stderr[-4000:]
    assert f"{sys.executable} " in default.stdout

    def override(data):
        data["WTA_tractography"]["mrtrix_traversal"] = {
            "mask_algs": ["ants"],
            "python": "/opt/neurosnake/bin/python",
        }

    custom = _write_yaml_config(phantom_root, "cfg_py_custom.yaml", repo=checkout, mutate=override)
    completed = _snakemake(custom, checkout, "--printshellcmds")

    assert completed.returncode == 0, completed.stderr[-4000:]
    assert "/opt/neurosnake/bin/python " in completed.stdout
    assert "run_traversal_cell.py" in completed.stdout
    assert "run_traversal_mrtrix_postanalysis.py" in completed.stdout


def test_traversal_rules_write_logs_under_the_traversal_root(phantom_root, checkout):
    completed = _snakemake(
        _write_config(phantom_root, "cfg_logs.yaml", traversal=True, repo=checkout),
        checkout,
        "--printshellcmds",
    )

    assert completed.returncode == 0, completed.stderr[-4000:]
    assert re.search(r"mrtrix_traversal_st/logs/left_ants_cell\.log", completed.stdout)
    assert re.search(r"mrtrix_traversal_st/logs/left_ants_postanalysis\.log", completed.stdout)


# --- FOD ordering with the MRtrix ACT engine ------------------------------------


def test_selector_with_mrtrix_act_engine_keeps_gmwmseed_before_its_consumers(
    phantom_root, checkout
):
    def act_and_traversal(data):
        # The legacy MRtrix ACT engine rejects explicit connectivity_weighting,
        # so this combination is only valid on a legacy (unweighted) config.
        del data["connectivity_weighting"]
        # The ACT chain needs a generated midline exclusion, not the phantom's.
        data["midline_exclusion"]["source"] = "generated"
        data["WTA_tractography"]["mrtrix_traversal"] = {"mask_algs": ["ants"]}
        data["WTA_tractography"]["engines"]["mrtrix"] = {
            "enabled": True,
            "mask_algs": ["ants"],
            "target_types": ["single"],
            "modes": ["competitive"],
        }

    config_path = _write_yaml_config(
        phantom_root, "cfg_act.yaml", repo=checkout, mutate=act_and_traversal
    )

    completed = _snakemake(config_path, checkout)

    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output[-4000:]
    assert "gmwmi_mrtrix_ants" in _job_table(output)
    assert output.index("rule gmwmi_mrtrix_ants:") < output.index("rule fod_mrtrix_ss:")
    assert "gmwmSeed.mif" in _rule_block(output, "fod_mrtrix_ss")


# --- traversal targets are the FSL route's masks --------------------------------


def _rule_block(output, rule):
    """Return the dry-run text of every job of one rule, one block after another."""
    blocks = []
    for match in re.finditer(rf"^rule {rule}:", output, flags=re.MULTILINE):
        following = re.search(r"^rule \w+:", output[match.end() :], flags=re.MULTILINE)
        end = match.end() + following.start() if following else len(output)
        blocks.append(output[match.start() : end])
    assert blocks, f"no {rule} job in the dry run"
    return "\n".join(blocks)


def test_traversal_targets_are_the_fsl_route_masks_for_the_demo(phantom_root, checkout):
    completed = _snakemake(
        _write_config(phantom_root, "cfg_targets.yaml", traversal=True, repo=checkout),
        checkout,
        "--printshellcmds",
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output[-4000:]

    thr = r"target_{hemi}/[^\s'\"]*_from_mni_in_DWI_ants_thr\.nii\.gz"
    for hemisphere in ("left", "right"):
        pattern = re.compile(thr.format(hemi=hemisphere))
        traversal = set(pattern.findall(_rule_block(output, "traversal_postanalysis_mrtrix_st")))
        fsl = set(pattern.findall(_rule_block(output, "prepare_single_targets_competitive")))

        assert len(traversal) == 3, traversal
        assert traversal == fsl, (traversal, fsl)
