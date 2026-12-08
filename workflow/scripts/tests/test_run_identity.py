"""Run identity: SHA-256 of images and inputs, cached by size and mtime."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake import run_identity  # noqa: E402
from neurosnake.config import (  # noqa: E402
    HemisphereMasks,
    Masks,
    MidlineExclusion,
    PathSpec,
    SeedMask,
    SingularitySettings,
)
from neurosnake.errors import ExecutionError  # noqa: E402
from neurosnake.inputs import CohortInputManifest, InputArtifact, SubjectInputManifest  # noqa: E402
from neurosnake.run_identity import (  # noqa: E402
    HOST_PACKAGES,
    SCHEMA_VERSION,
    Sha256Cache,
    build_run_identity,
    default_cache_path,
    sha256_file,
)


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _resolved(
    tmp_path: Path, *, enabled_stages: tuple = (), tractography: object = None, **singularity: object
) -> SimpleNamespace:
    settings = SingularitySettings(**singularity)
    layer = _write(tmp_path / "layers/config.yaml", b"enabled_stages: []\n")
    return SimpleNamespace(
        config=SimpleNamespace(
            singularity=settings,
            masks=None,
            midline_exclusion=None,
            enabled_stages=list(enabled_stages),
            WTA_tractography=tractography,
        ),
        layers=[str(layer)],
    )


def _resolved_with_masks(
    tmp_path: Path,
    *,
    include_other: bool = True,
    midline_path: str | None = None,
    midline_source: str = "auto",
    enabled_stages: tuple = ("seed_mni2dwi_fsl",),
    tractography: object = None,
):
    resolved = _resolved(tmp_path, enabled_stages=enabled_stages, tractography=tractography)
    masks_root = tmp_path / "masks"
    _write(masks_root / "seed_left.nii.gz", b"seed-left")
    _write(masks_root / "seed_right.nii.gz", b"seed-right")
    _write(masks_root / "targets_left/thalamus_a.nii.gz", b"left-a")
    _write(masks_root / "targets_left/thalamus_b.nii.gz", b"left-bb")
    _write(masks_root / "targets_right/thalamus_a.nii.gz", b"right-a")
    _write(masks_root / "targets_right/notes.txt", b"not a mask")
    _write(masks_root / "exclusions/ventricle.nii.gz", b"ventricle")
    _write(masks_root / "exclusions/readme.txt", b"not a mask")

    def hemisphere(side: str) -> HemisphereMasks:
        return HemisphereMasks(
            seed_mask=SeedMask(path=f"seed_{side}.nii.gz", name=f"seed_{side}"),
            target_mask_dir={"thalamus": PathSpec(path=f"targets_{side}")},
        )

    resolved.config.masks = Masks(
        path=str(masks_root),
        exclusion_mask_dir=PathSpec(path="exclusions"),
        left=hemisphere("left"),
        right=hemisphere("right"),
    )
    resolved.config.midline_exclusion = MidlineExclusion(
        source=midline_source, path=midline_path, include_other_exclusions=include_other
    )
    return resolved


def _manifest(path: Path) -> CohortInputManifest:
    subject = SubjectInputManifest(
        subject="sub-01",
        provider="custom",
        artifacts={"dwi": InputArtifact(role="dwi", path=str(path))},
        metadata={},
        shell_classification="single_shell",
    )
    return CohortInputManifest(
        provider="custom",
        subjects=("sub-01",),
        subject_manifests={"sub-01": subject},
        multishell=False,
    )


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache_home = tmp_path / "xdg-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    return cache_home


@pytest.fixture(autouse=True)
def _release_version_file(tmp_path: Path) -> None:
    _write(tmp_path / "VERSION", b"1.0.0\n")


def test_digest_equals_hashlib_of_the_bytes(tmp_path: Path):
    data = b"diffusion" * 1000
    path = _write(tmp_path / "dwi.nii.gz", data)
    assert sha256_file(path, Sha256Cache(tmp_path / "cache.json")) == hashlib.sha256(data).hexdigest()


def test_cache_hit_returns_cached_digest_while_size_and_mtime_match(tmp_path: Path):
    path = _write(tmp_path / "image.sif", b"A" * 64)
    cache_path = tmp_path / "cache.json"
    first = Sha256Cache(cache_path)
    original = sha256_file(path, first)
    first.save()

    stat = path.stat()
    path.write_bytes(b"B" * 64)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert sha256_file(path, Sha256Cache(cache_path)) == original


def test_changed_mtime_forces_rehash(tmp_path: Path):
    path = _write(tmp_path / "image.sif", b"A" * 64)
    cache_path = tmp_path / "cache.json"
    first = Sha256Cache(cache_path)
    sha256_file(path, first)
    first.save()

    path.write_bytes(b"B" * 64)
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))

    assert sha256_file(path, Sha256Cache(cache_path)) == hashlib.sha256(b"B" * 64).hexdigest()


def test_corrupt_cache_is_ignored_and_rewritten(tmp_path: Path):
    path = _write(tmp_path / "image.sif", b"fsl")
    cache_path = tmp_path / "cache.json"
    cache_path.write_text("{not json", encoding="utf-8")

    cache = Sha256Cache(cache_path)
    assert sha256_file(path, cache) == hashlib.sha256(b"fsl").hexdigest()
    cache.save()

    assert json.loads(cache_path.read_text(encoding="utf-8"))["files"]


def test_missing_input_is_recorded_without_raising(tmp_path: Path):
    missing = tmp_path / "absent/dwi.nii.gz"
    identity = build_run_identity(_resolved(tmp_path), _manifest(missing), tmp_path)

    (entry,) = identity["inputs"]
    assert entry["subject"] == "sub-01"
    assert entry["role"] == "dwi"
    assert entry["sha256"] is None
    assert entry["error"] == "missing"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_unreadable_input_is_an_execution_error(tmp_path: Path):
    unreadable = _write(tmp_path / "locked/dwi.nii.gz", b"dwi")
    unreadable.chmod(0)
    try:
        with pytest.raises(ExecutionError, match="RUN_IDENTITY_HASH_FAILED"):
            build_run_identity(_resolved(tmp_path), _manifest(unreadable), tmp_path)
    finally:
        unreadable.chmod(0o600)


def _tree_digest(entries: list[tuple[str, bytes]]) -> str:
    lines = "".join(f"{rel}\0{hashlib.sha256(data).hexdigest()}\n" for rel, data in entries)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def test_directory_input_is_recorded_by_tree_digest(tmp_path: Path):
    tree = tmp_path / "bedpostx"
    _write(tree / "a.txt", b"alpha")
    _write(tree / "sub/b.txt", b"beta")
    manifest = _manifest(tree)

    identity = build_run_identity(_resolved(tmp_path), manifest, tmp_path)

    (entry,) = identity["inputs"]
    assert entry["kind"] == "directory"
    assert entry["sha256"] is None
    assert entry["tree_sha256"] == _tree_digest([("a.txt", b"alpha"), ("sub/b.txt", b"beta")])
    assert entry["file_count"] == 2
    assert entry["size_bytes"] == 9
    assert entry["skipped_links"] == 0


def test_directory_tree_follows_links_inside_root_and_skips_the_rest(tmp_path: Path):
    tree = tmp_path / "tree"
    _write(tree / "a.txt", b"alpha")
    _write(tree / "sub/b.txt", b"beta")
    outside = _write(tmp_path / "secret.txt", b"outside")
    (tree / "link.txt").symlink_to(tree / "a.txt")
    (tree / "escape.txt").symlink_to(outside)
    (tree / "dangling.txt").symlink_to(tmp_path / "absent.txt")

    identity = build_run_identity(_resolved(tmp_path), _manifest(tree), tmp_path)

    (entry,) = identity["inputs"]
    assert entry["file_count"] == 3
    assert entry["skipped_links"] == 2
    assert entry["size_bytes"] == 14
    assert entry["tree_sha256"] == _tree_digest(
        [("a.txt", b"alpha"), ("link.txt", b"alpha"), ("sub/b.txt", b"beta")]
    )


def test_directory_image_is_recorded_by_tree_digest(tmp_path: Path):
    sandbox = tmp_path / "images/fsl_sandbox"
    _write(sandbox / "bin/fsl", b"binary")
    resolved = _resolved(tmp_path, fsl=str(sandbox))

    identity = build_run_identity(resolved, None, tmp_path)

    (image,) = identity["containers"]
    assert image["kind"] == "directory"
    assert image["names"] == ["fsl"]
    assert image["tree_sha256"] == _tree_digest([("bin/fsl", b"binary")])
    assert image["file_count"] == 1


def test_digest_is_not_cached_when_file_changes_while_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _write(tmp_path / "image.sif", b"A" * 64)
    real_sha256 = hashlib.sha256

    class ChangesOnce:
        def __init__(self) -> None:
            self._inner = real_sha256()
            self._changed = False

        def update(self, chunk: bytes) -> None:
            self._inner.update(chunk)
            if not self._changed:
                os.utime(path, ns=(1_000, 2_000))
                self._changed = True

        def hexdigest(self) -> str:
            return self._inner.hexdigest()

    monkeypatch.setattr(run_identity.hashlib, "sha256", ChangesOnce)
    cache_path = tmp_path / "cache.json"
    cache = Sha256Cache(cache_path)
    sha256_file(path, cache)
    cache.save()

    assert Sha256Cache(cache_path).lookup(str(path.resolve()), 64, 2_000) is None


def test_progress_line_counts_only_files_that_are_not_cache_hits(tmp_path: Path, capsys: pytest.CaptureFixture):
    image = _write(tmp_path / "images/fsl.sif", b"fsl")
    resolved = _resolved(tmp_path, fsl=str(image))

    build_run_identity(resolved, None, tmp_path)
    first = capsys.readouterr().err
    build_run_identity(resolved, None, tmp_path)
    second = capsys.readouterr().err

    assert "run identity: hashing 2 files (0.0 GB); cached files are not reread" in first
    assert "run identity: hashing 0 files (0.0 GB); cached files are not reread" in second


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_effective_config_is_git_ignored():
    result = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-q", "workflow/configs/_effective.yaml"],
        check=False,
    )
    assert result.returncode == 0


def test_containers_dedupe_by_path_and_list_every_config_name(tmp_path: Path):
    shared = _write(tmp_path / "images/mrtrix.sif", b"mrtrix")
    other = _write(tmp_path / "images/ants.sif", b"ants")
    resolved = _resolved(
        tmp_path,
        fsl=str(shared),
        mrtrix=str(shared),
        ants=str(other),
    )

    identity = build_run_identity(resolved, None, tmp_path)

    containers = {Path(item["path"]).name: item for item in identity["containers"]}
    assert len(identity["containers"]) == 2
    assert containers["mrtrix.sif"]["names"] == ["fsl", "mrtrix"]
    assert containers["mrtrix.sif"]["sha256"] == hashlib.sha256(b"mrtrix").hexdigest()
    assert containers["ants.sif"]["names"] == ["ants"]


def test_disabled_singularity_records_no_containers(tmp_path: Path):
    image = _write(tmp_path / "images/fsl.sif", b"fsl")
    resolved = _resolved(tmp_path, enabled=False, fsl=str(image))

    identity = build_run_identity(resolved, None, tmp_path)

    assert identity["containers"] == []


def test_identity_has_schema_layers_and_no_git_outside_a_checkout(tmp_path: Path):
    identity = build_run_identity(_resolved(tmp_path), None, tmp_path)

    assert identity["schema_version"] == SCHEMA_VERSION
    assert identity["git_commit"] is None
    assert identity["git_dirty"] is None
    (layer,) = identity["config_layers"]
    assert layer["sha256"] == hashlib.sha256(b"enabled_stages: []\n").hexdigest()
    assert identity["inputs"] == []


def test_default_cache_path_honours_xdg_cache_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert default_cache_path() == tmp_path / "cache/neurosnake/sha256-cache.json"


def _git(repo: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True, capture_output=True, text=True,
    )
    return completed.stdout.strip()


def _init_checkout(repo: Path) -> Path:
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    _write(repo / "VERSION", b"1.0.0\n")
    _git(repo, "add", "VERSION")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_identity_records_the_release_version_from_version_file(tmp_path: Path):
    _write(tmp_path / "VERSION", b"9.8.7\n")

    identity = build_run_identity(_resolved(tmp_path), None, tmp_path)

    assert identity["release_version"] == "9.8.7"


def test_identity_refuses_a_tree_without_a_release_version(tmp_path: Path):
    (tmp_path / "VERSION").unlink()

    with pytest.raises(ExecutionError, match="RUN_IDENTITY_VERSION_MISSING"):
        build_run_identity(_resolved(tmp_path), None, tmp_path)


def test_checkout_root_records_its_commit(tmp_path: Path):
    repo = _init_checkout(tmp_path / "clone")

    identity = build_run_identity(_resolved(repo), None, repo)

    assert identity["git_commit"] == _git(repo, "rev-parse", "HEAD")
    assert isinstance(identity["git_dirty"], bool)


def test_archive_inside_another_work_tree_records_no_commit(tmp_path: Path):
    outer = _init_checkout(tmp_path / "outer")
    project = outer / "unpacked"
    _write(project / "VERSION", b"1.0.0\n")

    identity = build_run_identity(_resolved(project), None, project)

    assert identity["git_commit"] is None
    assert identity["git_dirty"] is None
    assert identity["release_version"] == "1.0.0"
    assert identity["git_commit"] != _git(outer, "rev-parse", "HEAD")


def test_git_entry_that_git_cannot_read_stops_the_run_identity(tmp_path: Path):
    project = tmp_path / "clone"
    _write(project / "VERSION", b"1.0.0\n")
    (project / ".git").mkdir()

    with pytest.raises(ExecutionError, match="RUN_IDENTITY_SOURCE_UNREADABLE"):
        build_run_identity(_resolved(project), None, project)


def _mask_roles(identity: dict) -> list[tuple[str, str | None, str | None, str]]:
    return sorted(
        (m["role"], m["hemisphere"], m["compartment"], Path(m["path"]).name) for m in identity["masks"]
    )


def test_configured_masks_are_listed_with_checksums(tmp_path: Path):
    identity = build_run_identity(_resolved_with_masks(tmp_path), None, tmp_path)

    assert _mask_roles(identity) == [
        ("exclusion", None, None, "ventricle.nii.gz"),
        ("seed", "left", None, "seed_left.nii.gz"),
        ("seed", "right", None, "seed_right.nii.gz"),
        ("target", "left", "thalamus", "thalamus_a.nii.gz"),
        ("target", "left", "thalamus", "thalamus_b.nii.gz"),
        ("target", "right", "thalamus", "thalamus_a.nii.gz"),
    ]
    ventricle = next(m for m in identity["masks"] if m["role"] == "exclusion")
    assert ventricle["sha256"] == hashlib.sha256(b"ventricle").hexdigest()
    assert ventricle["size_bytes"] == len(b"ventricle")


def test_missing_seed_mask_is_recorded_for_a_run_that_reads_masks(tmp_path: Path):
    resolved = _resolved_with_masks(tmp_path)
    (tmp_path / "masks/seed_left.nii.gz").unlink()

    identity = build_run_identity(resolved, None, tmp_path)

    (missing,) = [m for m in identity["masks"] if m["role"] == "seed" and m["hemisphere"] == "left"]
    assert missing["missing"] is True
    assert missing["sha256"] is None
    assert missing["size_bytes"] is None
    assert identity["masks_reason"] is None


def test_missing_target_directory_is_recorded_for_tractography(tmp_path: Path):
    resolved = _resolved_with_masks(tmp_path, tractography=SimpleNamespace())
    (tmp_path / "masks/targets_right/thalamus_a.nii.gz").unlink()
    (tmp_path / "masks/targets_right/notes.txt").unlink()
    (tmp_path / "masks/targets_right").rmdir()

    identity = build_run_identity(resolved, None, tmp_path)

    (missing,) = [m for m in identity["masks"] if m["role"] == "target" and m["hemisphere"] == "right"]
    assert missing["missing"] is True
    assert missing["compartment"] == "thalamus"


def test_preprocessing_only_run_does_not_read_or_fail_on_masks(tmp_path: Path):
    resolved = _resolved_with_masks(tmp_path, enabled_stages=("preprocess",))
    (tmp_path / "masks/seed_left.nii.gz").unlink()

    identity = build_run_identity(resolved, None, tmp_path)

    assert identity["masks"] == []
    assert identity["masks_sha256"] is None
    assert identity["masks_reason"] == "no configured stage reads the masks"


@pytest.mark.parametrize(
    "stages",
    [
        ("bedpostx_gpu", "5tt_mrtrix"),
        ("preprocess", "dwi_shell_summary"),
    ],
)
def test_stages_without_mask_readers_record_no_masks(tmp_path: Path, stages: tuple):
    identity = build_run_identity(
        _resolved_with_masks(tmp_path, enabled_stages=stages), None, tmp_path
    )

    assert identity["masks"] == []
    assert identity["masks_reason"] == "no configured stage reads the masks"


@pytest.mark.parametrize(
    "stages",
    [
        ({"seed_mni2dwi": ["ants"]},),
        ("target_left_to_DWI_fsl",),
        ("exclusion_masks_ants",),
        ("tractography_composite_target_fsl",),
    ],
)
def test_registration_and_tractography_stages_read_masks(tmp_path: Path, stages: tuple):
    identity = build_run_identity(
        _resolved_with_masks(tmp_path, enabled_stages=stages), None, tmp_path
    )

    assert identity["masks"]
    assert identity["masks_reason"] is None


def test_missing_exclusion_directory_is_recorded_for_a_run_that_reads_masks(tmp_path: Path):
    resolved = _resolved_with_masks(tmp_path)
    (tmp_path / "masks/exclusions/ventricle.nii.gz").unlink()
    (tmp_path / "masks/exclusions/readme.txt").unlink()
    (tmp_path / "masks/exclusions").rmdir()

    identity = build_run_identity(resolved, None, tmp_path)

    exclusion = [m for m in identity["masks"] if m["role"] == "exclusion"]
    assert len(exclusion) == 1
    assert exclusion[0]["missing"] is True


def test_exclusion_directory_is_not_listed_when_not_included(tmp_path: Path):
    identity = build_run_identity(_resolved_with_masks(tmp_path, include_other=False), None, tmp_path)

    assert not [m for m in identity["masks"] if m["role"] == "exclusion"]


def test_midline_exclusion_path_is_listed_when_its_source_is_existing(tmp_path: Path):
    _write(tmp_path / "masks/midline.nii.gz", b"midline")

    identity = build_run_identity(_resolved_with_masks(tmp_path, midline_path="midline.nii.gz"), None, tmp_path)

    (midline,) = [m for m in identity["masks"] if m["role"] == "midline"]
    assert midline["sha256"] == hashlib.sha256(b"midline").hexdigest()


def test_midline_path_is_not_listed_when_the_source_is_generated(tmp_path: Path):
    _write(tmp_path / "masks/midline.nii.gz", b"midline")
    resolved = _resolved_with_masks(
        tmp_path,
        midline_path="midline.nii.gz",
        enabled_stages=("seed_mni2dwi_fsl", "create_midline_mask_fsl"),
    )

    identity = build_run_identity(resolved, None, tmp_path)

    assert not [m for m in identity["masks"] if m["role"] == "midline"]


@pytest.mark.parametrize("source", ["generated", "supplied_dwi"])
def test_midline_path_is_not_listed_unless_the_source_is_existing(tmp_path: Path, source: str):
    _write(tmp_path / "masks/midline.nii.gz", b"midline")
    resolved = _resolved_with_masks(tmp_path, midline_path="midline.nii.gz", midline_source=source)

    identity = build_run_identity(resolved, None, tmp_path)

    assert not [m for m in identity["masks"] if m["role"] == "midline"]


def test_mask_hashing_reuses_the_size_and_mtime_cache(tmp_path: Path):
    resolved = _resolved_with_masks(tmp_path)
    seed = tmp_path / "masks/seed_left.nii.gz"
    first = build_run_identity(resolved, None, tmp_path)
    original = next(m for m in first["masks"] if m["role"] == "seed" and m["hemisphere"] == "left")

    stat = seed.stat()
    seed.write_bytes(b"seed-LEFX")
    os.utime(seed, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    second = build_run_identity(resolved, None, tmp_path)
    cached = next(m for m in second["masks"] if m["role"] == "seed" and m["hemisphere"] == "left")
    assert cached["sha256"] == original["sha256"] == hashlib.sha256(b"seed-left").hexdigest()


def test_mask_digest_changes_when_a_mask_changes(tmp_path: Path):
    resolved = _resolved_with_masks(tmp_path)
    first = build_run_identity(resolved, None, tmp_path)["masks_sha256"]
    assert build_run_identity(resolved, None, tmp_path)["masks_sha256"] == first

    _write(tmp_path / "masks/seed_left.nii.gz", b"seed-LEFT")
    assert build_run_identity(resolved, None, tmp_path)["masks_sha256"] != first


def test_host_environment_records_python_snakemake_and_packages(tmp_path: Path):
    identity = build_run_identity(_resolved(tmp_path), None, tmp_path)

    environment = identity["host_environment"]
    assert environment["python"] == platform.python_version()
    assert environment["snakemake"] == importlib.metadata.version("snakemake")
    assert list(environment["packages"]) == list(HOST_PACKAGES)
    assert environment["packages"]["numpy"] == importlib.metadata.version("numpy")


def test_missing_host_package_is_recorded_as_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real_version = importlib.metadata.version

    def without_nilearn(name: str) -> str:
        if name == "nilearn":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", without_nilearn)

    identity = build_run_identity(_resolved(tmp_path), None, tmp_path)

    assert identity["host_environment"]["packages"]["nilearn"] is None
    assert identity["host_environment"]["packages"]["numpy"] == real_version("numpy")


def test_study_file_digest_comes_from_the_job_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    digest = "ab" * 32
    monkeypatch.setenv("NEUROSNAKE_STUDY_SHA256", digest)
    assert build_run_identity(_resolved(tmp_path), None, tmp_path)["study_file_sha256"] == digest

    monkeypatch.setenv("NEUROSNAKE_STUDY_SHA256", "")
    assert build_run_identity(_resolved(tmp_path), None, tmp_path)["study_file_sha256"] is None


def test_snakemake_zero_placeholder_falls_back_to_conda_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from neurosnake import snakemake_compat

    conda_meta = tmp_path / "env" / "conda-meta"
    conda_meta.mkdir(parents=True)
    (conda_meta / "snakemake-minimal-9.11.6-pyhdfd78af_0.json").write_text(
        json.dumps({"name": "snakemake-minimal", "version": "9.11.6"}),
        encoding="utf-8",
    )
    real_version = importlib.metadata.version

    def fake_version(name: str) -> str:
        if name in {"snakemake", "snakemake-minimal"}:
            return "0.0.0"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    import snakemake

    monkeypatch.setattr(snakemake, "__version__", "0.0.0")
    monkeypatch.setattr(snakemake_compat.sys, "prefix", str(tmp_path / "env"))

    assert snakemake_compat.snakemake_version_string() == "9.11.6"
    assert snakemake_compat.snakemake_version() == (9, 11, 6)
    identity = build_run_identity(_resolved(tmp_path), None, tmp_path)
    assert identity["host_environment"]["snakemake"] == "9.11.6"


def test_malformed_study_file_digest_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NEUROSNAKE_STUDY_SHA256", "not-a-digest")

    with pytest.raises(ExecutionError, match="RUN_IDENTITY_STUDY_DIGEST_INVALID"):
        build_run_identity(_resolved(tmp_path), None, tmp_path)
