import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.config import MrtrixTraversal, WtaTractography  # noqa: E402
from neurosnake.traversal_route import (  # noqa: E402
    TraversalRouteError,
    assert_tractogram_unchanged,
    build_cell_arguments,
    build_driver_arguments,
    build_postanalysis_arguments,
    cell_paths,
    cell_tck_sha256,
    checkout_policy_error,
    immutability_record,
    inspect_git_checkout,
    ordered_target_arguments,
    postanalysis_paths,
    project_source,
    read_validated_mrtrix_commit,
    require_host_imports,
    required_branch,
    resolve_mrtrix_commit,
    sha256_file,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba9876543210fedcba98"


def _validation_tsv(tmp_path, mrtrix_version):
    path = tmp_path / "container-validation.tsv"
    path.write_text(
        "container\tfsl_version\tptx2_version\tprobtrackx2_gpu\tmrtrix_version\tstatus\n"
        f"/img.sif\t6.0.7.22\t2602.0\tno\t{mrtrix_version}\taccepted\n",
        encoding="utf-8",
    )
    return path


# --- paths -----------------------------------------------------------------


def test_cell_paths_live_in_traversal_namespace_only():
    paths = cell_paths("/out", "demo", "left", "ants")

    assert paths["tck"] == (
        "/out/demo/mrtrix_traversal_st/left_ants/cell/demo_left_ants/demo_left_ants.tck"
    )
    assert paths["seeds"].endswith("/cell/demo_left_ants/demo_left_ants_seeds.csv")
    assert paths["tckinfo"].endswith("/cell/demo_left_ants/demo_left_ants_stats.txt")
    assert paths["provenance"].endswith("/cell/demo_left_ants/cell_provenance.json")
    for value in paths.values():
        assert "mrtrix_tract_st" not in value
        assert "/p3" not in value


def test_postanalysis_bundle_is_separate_from_evidence():
    paths = postanalysis_paths("/out", "demo", "right", "ants")

    assert paths["bundle"].endswith("/right_ants/postanalysis")
    assert paths["bundle_complete"] == paths["bundle"] + "/complete.json"
    # write_traversal_outputs refuses an existing directory, so evidence sits beside it.
    assert paths["evidence"].endswith("/right_ants/postanalysis_evidence")
    assert paths["container_validation"].startswith(paths["evidence"])
    assert paths["immutability"] == paths["evidence"] + "/tractogram_immutability.json"
    assert not paths["native_gate"].startswith(paths["bundle"] + "/")


# --- argument building -------------------------------------------------------


def test_cell_arguments_carry_campaign_spv_threads_and_container():
    argv = build_cell_arguments(
        subject_dir="/out/demo",
        subject="demo",
        hemisphere="left",
        alg="ants",
        results="/out/demo/mrtrix_traversal_st/left_ants/cell",
        scratch="/out/demo/mrtrix_traversal_st/left_ants/scratch",
        container="/c/mrtrix.sif",
        runtime="singularity",
        threads=4,
        starts_per_voxel=5000,
        campaign="neurosnake-mrtrix-traversal-v1",
        expected_source_commit=COMMIT,
    )

    assert argv[0] == "workflow/scripts/run_traversal_cell.py"
    assert argv[argv.index("--starts-per-voxel") + 1] == "5000"
    assert argv[argv.index("--threads") + 1] == "4"
    assert argv[argv.index("--campaign") + 1] == "neurosnake-mrtrix-traversal-v1"
    assert argv[argv.index("--container") + 1] == "/c/mrtrix.sif"
    assert argv[argv.index("--runtime") + 1] == "singularity"
    assert argv[argv.index("--expected-source-commit") + 1] == COMMIT
    # The cell script owns tckgen; the wrapper must not pass traversal flags.
    assert "-stop" not in argv


def test_cell_arguments_reject_bad_values():
    common = dict(
        subject_dir="/o/d", subject="d", hemisphere="left", alg="ants", results="/r",
        scratch="/s", container="/c", runtime="singularity", threads=4,
        starts_per_voxel=5000, campaign="c", expected_source_commit=COMMIT,
    )
    with pytest.raises(TraversalRouteError):
        build_cell_arguments(**{**common, "threads": 0})
    with pytest.raises(TraversalRouteError):
        build_cell_arguments(**{**common, "starts_per_voxel": 0})
    with pytest.raises(TraversalRouteError):
        build_cell_arguments(**{**common, "expected_source_commit": "main"})


def test_target_arguments_follow_sorted_compartment_order():
    specs = ordered_target_arguments(
        {"target_c": "/m/c.nii.gz", "target_a": "/m/a.nii.gz", "target_b": "/m/b.nii.gz"}
    )

    assert specs == [
        "target_a=/m/a.nii.gz",
        "target_b=/m/b.nii.gz",
        "target_c=/m/c.nii.gz",
    ]
    with pytest.raises(TraversalRouteError):
        ordered_target_arguments({})


def test_postanalysis_arguments_use_dynamic_contract_and_targets():
    specs = ordered_target_arguments({"target_a": "/a.nii.gz", "target_b": "/b.nii.gz"})
    argv = build_postanalysis_arguments(
        subject_dir="/o/d", cell_dir="/o/cell", subject="d", hemisphere="left", alg="ants",
        output_dir="/o/postanalysis", native_gate_dir="/o/gate", container="/c.sif",
        container_validation="/o/validation.tsv", runtime="singularity", threads=4,
        starts_per_voxel=5000, campaign="camp", expected_source_commit=COMMIT,
        expected_mrtrix_commit=OTHER, target_specs=specs,
    )

    assert argv[argv.index("--target-contract") + 1] == "dynamic"
    assert argv[argv.index("--expected-mrtrix-commit") + 1] == OTHER
    assert argv[argv.index("--expected-cell-campaign") + 1] == "camp"
    assert argv[argv.index("--starts-per-voxel") + 1] == "5000"
    assert [argv[i + 1] for i, token in enumerate(argv) if token == "--target"] == specs
    assert "--target-subject-dir" not in argv


def test_driver_arguments_omit_commit_when_discovered():
    argv = build_driver_arguments(
        subject_dir="/o/d", cell_dir="/o/cell", subject="d", hemisphere="right", alg="ants",
        output_dir="/o/pa", evidence_dir="/o/ev", container="/c.sif", runtime="singularity",
        threads=4, starts_per_voxel=5000, campaign="camp", expected_source_commit=COMMIT,
        expected_mrtrix_commit=None, target_specs=["target_a=/a.nii.gz"],
    )

    assert "--expected-mrtrix-commit" not in argv
    assert argv[argv.index("--evidence-dir") + 1] == "/o/ev"
    assert argv[-2:] == ["--target", "target_a=/a.nii.gz"]


# --- MRtrix commit: pinned vs discovered -------------------------------------


def test_null_configuration_discovers_and_records_the_reported_commit(tmp_path):
    result = resolve_mrtrix_commit(None, _validation_tsv(tmp_path, COMMIT))

    assert result == {"commit": COMMIT, "source": "discovered"}


def test_configured_commit_is_pinned_when_it_matches(tmp_path):
    result = resolve_mrtrix_commit(COMMIT, _validation_tsv(tmp_path, COMMIT))

    assert result == {"commit": COMMIT, "source": "pinned"}


def test_configured_commit_mismatch_is_rejected(tmp_path):
    with pytest.raises(TraversalRouteError, match="expected pinned"):
        resolve_mrtrix_commit(COMMIT, _validation_tsv(tmp_path, OTHER))


def test_missing_reported_commit_is_rejected_when_discovering(tmp_path):
    with pytest.raises(TraversalRouteError, match="no MRtrix commit"):
        resolve_mrtrix_commit(None, _validation_tsv(tmp_path, ""))


def test_validation_without_mrtrix_column_is_rejected(tmp_path):
    path = tmp_path / "v.tsv"
    path.write_text("container\tfsl_version\nimg\t6\n", encoding="utf-8")

    with pytest.raises(TraversalRouteError, match="mrtrix_version"):
        read_validated_mrtrix_commit(path)


# --- tractogram immutability -------------------------------------------------


def test_identical_digests_pass_and_record_all_three_hashes():
    record = immutability_record("a" * 64, "a" * 64, "a" * 64, tck_path="/o/x.tck")

    assert record["unchanged"] is True
    assert record["sha256_cell"] == record["sha256_before"] == record["sha256_after"] == "a" * 64
    assert_tractogram_unchanged(record)


def test_changed_digest_fails_after_the_record_is_available():
    record = immutability_record("a" * 64, "a" * 64, "b" * 64, tck_path="/o/x.tck")

    assert record["unchanged"] is False
    assert record["sha256_after"] == "b" * 64
    with pytest.raises(TraversalRouteError, match="changed during post-analysis"):
        assert_tractogram_unchanged(record)


def test_tractogram_differing_from_the_cell_record_is_never_unchanged():
    # Before equals after, but neither equals what the cell recorded.
    record = immutability_record("a" * 64, "b" * 64, "b" * 64, tck_path="/o/x.tck")

    assert record["unchanged"] is False
    with pytest.raises(TraversalRouteError, match="differs from its cell record"):
        assert_tractogram_unchanged(record)


def test_missing_cell_digest_is_never_unchanged():
    record = immutability_record(None, "a" * 64, "a" * 64, tck_path="/o/x.tck")

    assert record["unchanged"] is False


def _cell_provenance(tmp_path, **overrides):
    receipt = {
        "complete": True,
        "outputs": {"tck": {"path": "/x.tck", "size_bytes": 1, "sha256": "c" * 64}},
    }
    receipt.update(overrides)
    path = tmp_path / "cell_provenance.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return path


def test_cell_tck_sha256_reads_the_digest_the_cell_recorded(tmp_path):
    assert cell_tck_sha256(_cell_provenance(tmp_path)) == "c" * 64


@pytest.mark.parametrize(
    "overrides",
    [
        {"complete": False},
        {"outputs": {"tck": {"sha256": "XYZ"}}},
        {"outputs": {}},
    ],
)
def test_cell_tck_sha256_rejects_incomplete_or_unhashed_cells(tmp_path, overrides):
    with pytest.raises(TraversalRouteError):
        cell_tck_sha256(_cell_provenance(tmp_path, **overrides))


def test_cell_tck_sha256_rejects_missing_provenance(tmp_path):
    with pytest.raises(TraversalRouteError, match="cannot read cell provenance"):
        cell_tck_sha256(tmp_path / "absent.json")


def test_sha256_file_matches_known_digest(tmp_path):
    path = tmp_path / "t.tck"
    path.write_bytes(b"abc")

    assert sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


# --- config validation -------------------------------------------------------


def test_block_validates_with_documented_defaults():
    block = MrtrixTraversal(mask_algs=["ants"])

    assert block.enabled is True
    assert block.starts_per_voxel == 5000
    assert block.threads == 4
    assert block.campaign == "neurosnake-mrtrix-traversal-v1"
    assert block.expected_mrtrix_commit is None


@pytest.mark.parametrize(
    "override",
    [
        {"starts_per_voxel": 0},
        {"threads": -1},
        {"campaign": "Bad Campaign"},
        {"expected_mrtrix_commit": "XYZ"},
        {"expected_mrtrix_commit": COMMIT.upper()},
        {"mask_algs": []},
        {"mask_algs": ["ants", "ants"]},
        {"mask_algs": ["mrtrix"]},
        {"unknown_key": 1},
    ],
)
def test_invalid_values_are_rejected(override):
    payload = {"mask_algs": ["ants"], **override}

    with pytest.raises(ValidationError):
        MrtrixTraversal(**payload)


def test_absent_block_yields_none_and_engines_stay_required():
    wta = WtaTractography(engines={"fsl": {"mask_algs": ["ants"], "target_types": ["single"]}})

    assert wta.mrtrix_traversal is None
    with pytest.raises(ValidationError):
        WtaTractography(mrtrix_traversal={"mask_algs": ["ants"]})


def test_expected_commit_accepts_a_pinned_sha():
    block = MrtrixTraversal(mask_algs=["fsl"], expected_mrtrix_commit=COMMIT)

    assert block.expected_mrtrix_commit == COMMIT


def test_block_python_override_is_optional_and_non_empty():
    assert MrtrixTraversal(mask_algs=["ants"]).python is None
    block = MrtrixTraversal(mask_algs=["ants"], python="/env/neurosnake/bin/python")

    assert block.python == "/env/neurosnake/bin/python"
    with pytest.raises(ValidationError):
        MrtrixTraversal(mask_algs=["ants"], python="")


# --- validation rows agree on the MRtrix commit -----------------------------


def _multi_row_validation_tsv(tmp_path, *commits):
    path = tmp_path / "multi.tsv"
    rows = "".join(
        f"/img{index}.sif\t6.0.7.22\t2602.0\tno\t{commit}\taccepted\n"
        for index, commit in enumerate(commits)
    )
    path.write_text(
        "container\tfsl_version\tptx2_version\tprobtrackx2_gpu\tmrtrix_version\tstatus\n"
        + rows,
        encoding="utf-8",
    )
    return path


def test_rows_reporting_the_same_commit_agree(tmp_path):
    path = _multi_row_validation_tsv(tmp_path, COMMIT, COMMIT)

    assert read_validated_mrtrix_commit(path) == COMMIT


def test_rows_reporting_different_commits_are_rejected(tmp_path):
    path = _multi_row_validation_tsv(tmp_path, COMMIT, OTHER)

    with pytest.raises(TraversalRouteError, match="different MRtrix commits"):
        read_validated_mrtrix_commit(path)


def test_a_later_row_without_a_commit_is_rejected(tmp_path):
    path = _multi_row_validation_tsv(tmp_path, COMMIT, "")

    with pytest.raises(TraversalRouteError, match="no MRtrix commit"):
        read_validated_mrtrix_commit(path)


# --- branch policy and checkout preflight ------------------------------------

def _state(branch="main", clean=True, commit=COMMIT):
    return {"commit": commit, "branch": branch, "clean": clean}


def test_frozen_target_pins_to_main_and_other_runs_may_use_any_branch():
    assert required_branch(frozen_target=True) == "main"
    assert required_branch(frozen_target=False) is None


def test_feature_branch_is_accepted():
    assert checkout_policy_error(_state(branch="feature-branch")) is None


def test_dirty_tree_is_rejected():
    assert "tracked changes" in checkout_policy_error(_state(clean=False))


def test_detached_head_is_rejected_because_no_branch_is_recorded():
    assert "detached" in checkout_policy_error(_state(branch=""))


def _git(repo, *arguments):
    subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_checkout(path, branch="main"):
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", branch)
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "test")
    (path / "tracked.txt").write_text("x\n", encoding="utf-8")
    _git(path, "add", "tracked.txt")
    _git(path, "commit", "-q", "-m", "init")
    return path


def test_inspect_reports_branch_head_and_tracked_cleanliness(tmp_path):
    repo = _init_checkout(tmp_path / "repo", branch="feature-branch")

    state = inspect_git_checkout(repo)
    assert state["branch"] == "feature-branch"
    assert len(state["commit"]) == 40
    assert state["clean"] is True

    (repo / "scratch.txt").write_text("untracked\n", encoding="utf-8")
    assert inspect_git_checkout(repo)["clean"] is True

    (repo / "tracked.txt").write_text("changed\n", encoding="utf-8")
    assert inspect_git_checkout(repo)["clean"] is False


def test_inspect_reports_an_empty_branch_when_detached(tmp_path):
    repo = _init_checkout(tmp_path / "repo")
    _git(repo, "checkout", "-q", "--detach")

    assert inspect_git_checkout(repo)["branch"] == ""


def test_inspect_rejects_a_directory_that_is_not_a_checkout(tmp_path):
    plain = tmp_path / "archive"
    plain.mkdir()

    with pytest.raises(TraversalRouteError, match="not a git checkout"):
        inspect_git_checkout(plain)


def test_inspect_rejects_a_subdirectory_of_another_checkout(tmp_path):
    outer = _init_checkout(tmp_path / "outer")
    (outer / "inner").mkdir()

    with pytest.raises(TraversalRouteError, match="not the root"):
        inspect_git_checkout(outer / "inner")


def test_host_import_check_names_the_interpreter_and_missing_modules():
    require_host_imports(("json",))

    with pytest.raises(SystemExit, match="cannot import neurosnake_no_such_module"):
        require_host_imports(("neurosnake_no_such_module",))


# --- source identity without git ---------------------------------------------


def _unpacked_project(path, version="1.0.0"):
    path.mkdir(parents=True)
    (path / "VERSION").write_text(f"{version}\n", encoding="utf-8")
    return path


def test_project_without_git_records_release_version_and_no_commit(tmp_path):
    project = _unpacked_project(tmp_path / "archive", "2.3.4")

    state = project_source(project)

    assert state == {"commit": "", "branch": "", "clean": True, "release_version": "2.3.4"}
    assert checkout_policy_error(state) is None


def test_project_inside_another_checkout_records_no_commit(tmp_path):
    outer = _init_checkout(tmp_path / "outer")
    project = _unpacked_project(outer / "unpacked")

    state = project_source(project)

    assert state["commit"] == ""
    assert state["release_version"] == "1.0.0"
    assert checkout_policy_error(state) is None


def test_checkout_root_keeps_the_git_state_without_release_version(tmp_path):
    repo = _init_checkout(tmp_path / "repo", branch="feature-branch")

    state = project_source(repo)

    assert set(state) == {"commit", "branch", "clean"}
    assert state == inspect_git_checkout(repo)


def test_dirty_checkout_root_is_still_refused(tmp_path):
    repo = _init_checkout(tmp_path / "repo")
    (repo / "tracked.txt").write_text("changed\n", encoding="utf-8")

    assert "tracked changes" in checkout_policy_error(project_source(repo))


def test_project_without_a_version_file_is_refused(tmp_path):
    plain = tmp_path / "archive"
    plain.mkdir()

    with pytest.raises(TraversalRouteError, match="VERSION"):
        project_source(plain)


def test_cell_arguments_accept_an_empty_source_commit_only_as_no_checkout():
    common = dict(
        subject_dir="/out/sub-01", subject="sub-01", hemisphere="left", alg="ants",
        results="/out/results", scratch="/scratch", container="/c.sif", runtime="singularity",
        threads=4, starts_per_voxel=5000, campaign="camp",
    )
    argv = build_cell_arguments(**common, expected_source_commit="")
    assert argv[argv.index("--expected-source-commit") + 1] == ""

    with pytest.raises(TraversalRouteError, match="40-character SHA"):
        build_cell_arguments(**common, expected_source_commit="main")


def test_project_whose_git_fails_is_refused_not_recorded_as_an_archive(tmp_path, monkeypatch):
    project = _unpacked_project(tmp_path / "clone")
    (project / ".git").mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "git").write_text(
        "#!/bin/sh\necho 'fatal: detected dubious ownership in repository' >&2\nexit 128\n",
        encoding="utf-8",
    )
    (fake_bin / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(TraversalRouteError, match="detected dubious ownership"):
        project_source(project)


def test_project_inside_a_worktree_records_no_commit(tmp_path):
    outer = _init_checkout(tmp_path / "outer")
    worktree = tmp_path / "worktree"
    _git(outer, "worktree", "add", "-q", "--detach", str(worktree))
    project = _unpacked_project(worktree / "unpacked", "3.1.0")

    state = project_source(project)

    assert state == {"commit": "", "branch": "", "clean": True, "release_version": "3.1.0"}
