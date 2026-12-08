"""Path and argument contracts for the opt-in MRtrix traversal route.

The Snakemake rules in ``rules_singularity/p_tractography/mrtrix/traversal_st.smk``
and the driver ``workflow/scripts/run_traversal_mrtrix_postanalysis.py`` both use
this module, so the output layout and command lines have one definition.

The route is separate from the frozen P3 namespace. Nothing here relaxes the
``p3_native_union_stop`` checks.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from .source_identity import SourceIdentityError, is_checkout_root, read_release_version

NAMESPACE = "mrtrix_traversal_st"
CELL_SCRIPT = "workflow/scripts/run_traversal_cell.py"
POSTANALYSIS_SCRIPT = "workflow/analyzes/run_traversal_postanalysis.py"
DRIVER_SCRIPT = "workflow/scripts/run_traversal_mrtrix_postanalysis.py"
VALIDATION_TSV_NAME = "container-validation.tsv"
IMMUTABILITY_NAME = "tractogram_immutability.json"
COMMIT_RECORD_NAME = "mrtrix_commit.json"
FAILED_EVIDENCE_DIR = "failed"
FROZEN_BRANCH = "main"
HOST_IMPORTS = ("numpy", "nibabel", "neurosnake.traversal_route")

_SHA40 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class TraversalRouteError(ValueError):
    """A traversal-route contract was violated."""


def required_branch(*, frozen_target: bool) -> str | None:
    """Return the only branch allowed for a frozen-target run, or None when any branch may."""
    return FROZEN_BRANCH if frozen_target else None


def inspect_git_checkout(repo: Path) -> dict[str, object]:
    """Return the HEAD commit, branch (empty when detached) and tracked-tree state.

    Raises ``TraversalRouteError`` unless ``repo`` is the root of a git checkout.
    Untracked files do not count as dirty, matching what the run records.
    """
    repo = Path(repo)

    def git(*arguments: str) -> str:
        try:
            completed = subprocess.run(
                ["git", "-C", str(repo), *arguments],
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError as error:
            raise TraversalRouteError(f"cannot run git to inspect {repo}: {error}") from error
        if completed.returncode:
            raise TraversalRouteError(
                f"{repo} is not a git checkout with a commit; the MRtrix traversal route "
                "records its source commit, so run it from a clone, not an unpacked archive"
            )
        return completed.stdout.strip()

    toplevel = git("rev-parse", "--show-toplevel")
    if Path(toplevel).resolve() != repo.resolve():
        raise TraversalRouteError(
            f"{repo} is not the root of its git checkout (the root is {toplevel})"
        )
    commit = git("rev-parse", "HEAD")
    if _SHA40.fullmatch(commit) is None:
        raise TraversalRouteError(f"cannot resolve HEAD of {repo}")
    return {
        "commit": commit,
        "branch": git("branch", "--show-current"),
        "clean": git("status", "--porcelain", "--untracked-files=no") == "",
    }


def project_source(repo: Path) -> dict[str, object]:
    """Return the source state of ``repo``: its git checkout, or the release version without git.

    A tree that is not a checkout of its own (an archive, or a copy inside another
    work tree) records no commit, because the enclosing repository's HEAD does not
    describe it. Such a tree has no branch and is never dirty.
    """
    repo = Path(repo)
    try:
        at_root = is_checkout_root(repo)
        if at_root:
            return inspect_git_checkout(repo)
        return {
            "commit": "",
            "branch": "",
            "clean": True,
            "release_version": read_release_version(repo),
        }
    except SourceIdentityError as error:
        raise TraversalRouteError(str(error)) from error


def checkout_policy_error(state: Mapping[str, object]) -> str | None:
    """Return why this checkout may not run a traversal cell, or None when it may."""
    if not state["commit"]:
        return None
    if not state["clean"]:
        return (
            "source checkout has tracked changes; commit or stash them so the run "
            "records one source commit"
        )
    if not str(state["branch"]):
        return "source checkout is detached; check out a branch so the run records it"
    return None


def require_host_imports(names: tuple[str, ...] = HOST_IMPORTS) -> None:
    """Exit with a readable message when this interpreter cannot run the route.

    The scripts run under ``WTA_tractography.mrtrix_traversal.python`` (default:
    the Snakemake interpreter). Call this before heavier imports.
    """
    missing = []
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise SystemExit(
            f"ERROR: {sys.executable} cannot import {', '.join(missing)}. The MRtrix "
            "traversal host needs the neurosnake environment; set "
            "WTA_tractography.mrtrix_traversal.python to that environment's python."
        )


def cell_stem(subject: str, hemisphere: str, alg: str) -> str:
    return f"{subject}_{hemisphere}_{alg}"


def cell_paths(output_path: str, subject: str, hemisphere: str, alg: str) -> dict[str, str]:
    """Return every tractogram-cell output for one subject x hemisphere x alg.

    ``cell/`` is written by ``run_traversal_cell.py`` into
    ``cell/<stem>/`` (its ``--results`` is ``<hemi>_<alg>/cell``).
    """
    root = f"{output_path}/{subject}/{NAMESPACE}/{hemisphere}_{alg}"
    stem = cell_stem(subject, hemisphere, alg)
    directory = f"{root}/cell/{stem}"
    return {
        "root": root,
        "scratch": f"{root}/scratch",
        "tck": f"{directory}/{stem}.tck",
        "seeds": f"{directory}/{stem}_seeds.csv",
        "tckinfo": f"{directory}/{stem}_stats.txt",
        "artifact_validation": f"{directory}/artifact_validation.json",
        "provenance": f"{directory}/cell_provenance.json",
    }


def postanalysis_paths(output_path: str, subject: str, hemisphere: str, alg: str) -> dict[str, str]:
    """Return the post-analysis bundle and its sibling evidence directory.

    ``write_traversal_outputs`` refuses an existing output directory, so the
    bundle is ``postanalysis/`` on its own. Container validation, the native
    exclusion gate and the immutability record sit beside it in
    ``postanalysis_evidence/``.
    """
    root = f"{output_path}/{subject}/{NAMESPACE}/{hemisphere}_{alg}"
    evidence = f"{root}/postanalysis_evidence"
    return {
        "bundle": f"{root}/postanalysis",
        "bundle_complete": f"{root}/postanalysis/complete.json",
        "bundle_summary": f"{root}/postanalysis/summary.json",
        "evidence": evidence,
        "container_validation": f"{evidence}/{VALIDATION_TSV_NAME}",
        "native_gate": f"{evidence}/native_gate",
        "immutability": f"{evidence}/{IMMUTABILITY_NAME}",
        "commit_record": f"{evidence}/{COMMIT_RECORD_NAME}",
    }


def ordered_target_arguments(mask_by_compartment: dict[str, str]) -> list[str]:
    """Return ``ID=PATH`` strings in sorted compartment order.

    The compartment name is the target ID. Sorting matches the order used by the
    FSL target parcellation, so both routes label targets identically.
    """
    if not mask_by_compartment:
        raise TraversalRouteError("at least one target compartment is required")
    return [f"{name}={mask_by_compartment[name]}" for name in sorted(mask_by_compartment)]


def build_cell_arguments(
    *,
    subject_dir: str,
    subject: str,
    hemisphere: str,
    alg: str,
    results: str,
    scratch: str,
    container: str,
    runtime: str,
    threads: int,
    starts_per_voxel: int,
    campaign: str,
    expected_source_commit: str,
) -> list[str]:
    """Return argv (after the interpreter) for ``run_traversal_cell.py``."""
    if threads < 1:
        raise TraversalRouteError("threads must be positive")
    if starts_per_voxel < 1:
        raise TraversalRouteError("starts_per_voxel must be positive")
    if expected_source_commit and _SHA40.fullmatch(expected_source_commit) is None:
        raise TraversalRouteError(
            "expected source commit must be a 40-character SHA, or empty without a git checkout"
        )
    return [
        CELL_SCRIPT,
        "--subject-dir", subject_dir,
        "--subject", subject,
        "--hemisphere", hemisphere,
        "--alg", alg,
        "--results", results,
        "--scratch", scratch,
        "--container", container,
        "--runtime", runtime,
        "--threads", str(threads),
        "--expected-source-commit", expected_source_commit,
        "--starts-per-voxel", str(starts_per_voxel),
        "--campaign", campaign,
    ]


def build_driver_arguments(
    *,
    subject_dir: str,
    cell_dir: str,
    subject: str,
    hemisphere: str,
    alg: str,
    output_dir: str,
    evidence_dir: str,
    container: str,
    runtime: str,
    threads: int,
    starts_per_voxel: int,
    campaign: str,
    expected_source_commit: str,
    expected_mrtrix_commit: str | None,
    target_specs: list[str],
) -> list[str]:
    """Return argv (after the interpreter) for the post-analysis driver."""
    if not target_specs:
        raise TraversalRouteError("at least one --target is required")
    argv = [
        DRIVER_SCRIPT,
        "--subject-dir", subject_dir,
        "--cell-dir", cell_dir,
        "--subject", subject,
        "--hemisphere", hemisphere,
        "--alg", alg,
        "--output-dir", output_dir,
        "--evidence-dir", evidence_dir,
        "--container", container,
        "--runtime", runtime,
        "--threads", str(threads),
        "--starts-per-voxel", str(starts_per_voxel),
        "--campaign", campaign,
        "--expected-source-commit", expected_source_commit,
    ]
    if expected_mrtrix_commit is not None:
        argv += ["--expected-mrtrix-commit", expected_mrtrix_commit]
    for spec in target_specs:
        argv += ["--target", spec]
    return argv


def build_postanalysis_arguments(
    *,
    subject_dir: str,
    cell_dir: str,
    subject: str,
    hemisphere: str,
    alg: str,
    output_dir: str,
    native_gate_dir: str,
    container: str,
    container_validation: str,
    runtime: str,
    threads: int,
    starts_per_voxel: int,
    campaign: str,
    expected_source_commit: str,
    expected_mrtrix_commit: str,
    target_specs: list[str],
) -> list[str]:
    """Return argv for ``run_traversal_postanalysis.py`` (dynamic contract)."""
    if not target_specs:
        raise TraversalRouteError("at least one --target is required")
    argv = [
        POSTANALYSIS_SCRIPT,
        "--subject-dir", subject_dir,
        "--cell-dir", cell_dir,
        "--subject", subject,
        "--hemisphere", hemisphere,
        "--alg", alg,
        "--expected-source-commit", expected_source_commit,
        "--expected-traversal-source-commit", expected_source_commit,
        "--expected-mrtrix-commit", expected_mrtrix_commit,
        "--analysis-campaign", campaign,
        "--expected-cell-campaign", campaign,
        "--container", container,
        "--container-validation", container_validation,
        "--runtime", runtime,
        "--native-gate-dir", native_gate_dir,
        "--native-gate-threads", str(threads),
        "--output-dir", output_dir,
        "--target-contract", "dynamic",
        "--starts-per-voxel", str(starts_per_voxel),
    ]
    for spec in target_specs:
        argv += ["--target", spec]
    return argv


def shell_join(argv: list[str]) -> str:
    """Quote an argv list for a Snakemake ``params`` string."""
    return shlex.join(argv)


def read_validated_mrtrix_commit(validation_tsv: Path) -> str:
    """Return the MRtrix commit reported by ``validate_fsl_container.py``.

    The validator writes one header row and one row per image. Every row's
    ``mrtrix_version`` must hold the same lowercase 40-hex commit.
    """
    lines = [line for line in validation_tsv.read_text(encoding="utf-8").splitlines() if line]
    if len(lines) < 2:
        raise TraversalRouteError(f"container validation has no record: {validation_tsv}")
    header = lines[0].split("\t")
    if "mrtrix_version" not in header:
        raise TraversalRouteError("container validation lacks an mrtrix_version column")
    column = header.index("mrtrix_version")
    commits = set()
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) <= column:
            raise TraversalRouteError("container validation row is truncated")
        commit = fields[column].strip()
        if _SHA40.fullmatch(commit) is None:
            raise TraversalRouteError(
                "container reports no MRtrix commit; set "
                "WTA_tractography.mrtrix_traversal.expected_mrtrix_commit"
            )
        commits.add(commit)
    if len(commits) != 1:
        raise TraversalRouteError(
            f"container validation rows report different MRtrix commits: {sorted(commits)}"
        )
    return commits.pop()


def resolve_mrtrix_commit(configured: str | None, validation_tsv: Path) -> dict[str, str]:
    """Return the MRtrix commit to pin the run to, and how it was obtained.

    A configured commit is pinned: the validator already rejected any image that
    differs from it, so the reported value must match. A null configuration uses
    the commit the validator reports, recorded as ``discovered``.
    """
    reported = read_validated_mrtrix_commit(validation_tsv)
    if configured is None:
        return {"commit": reported, "source": "discovered"}
    if _SHA40.fullmatch(configured) is None:
        raise TraversalRouteError("configured MRtrix commit must be a 40-character SHA")
    if reported != configured:
        raise TraversalRouteError(
            f"container reports MRtrix {reported}, expected pinned {configured}"
        )
    return {"commit": configured, "source": "pinned"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cell_tck_sha256(provenance_path: Path) -> str:
    """Return the tractogram SHA-256 that a completed cell recorded for itself."""
    try:
        receipt = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TraversalRouteError(
            f"cannot read cell provenance {provenance_path}: {error}"
        ) from error
    if not isinstance(receipt, dict) or receipt.get("complete") is not True:
        raise TraversalRouteError(f"cell provenance is not a completed cell: {provenance_path}")
    outputs = receipt.get("outputs")
    record = outputs.get("tck") if isinstance(outputs, dict) else None
    digest = record.get("sha256") if isinstance(record, dict) else None
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise TraversalRouteError(f"cell provenance records no tractogram sha256: {provenance_path}")
    return digest


def immutability_record(
    sha256_cell: str | None,
    before: str | None,
    after: str | None,
    *,
    tck_path: str,
) -> dict[str, object]:
    """Return the tractogram digest record: as recorded by the cell, before and after.

    ``unchanged`` is true only when all three digests agree.
    """
    return {
        "tck": tck_path,
        "sha256_cell": sha256_cell,
        "sha256_before": before,
        "sha256_after": after,
        "unchanged": sha256_cell is not None and before == sha256_cell == after,
    }


def assert_tractogram_unchanged(record: dict[str, object]) -> None:
    if not record["unchanged"]:
        raise TraversalRouteError(
            "tractogram changed during post-analysis or differs from its cell record "
            f"(cell, before and after digests must agree): {record['tck']}"
        )


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
