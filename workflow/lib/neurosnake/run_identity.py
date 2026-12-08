"""Identity of one run: code version, container images, configuration and inputs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import snakemake_compat
from .attempts import atomic_json
from .errors import ExecutionError
from .inputs import CohortInputManifest
from .source_identity import SourceIdentityError, is_checkout_root, read_release_version

SCHEMA_VERSION = "neurosnake.run-identity.v1"
IMAGE_FIELDS = (
    "fsl",
    "mrtrix",
    "ants",
    "synthstrip",
    "freesurfer",
    "synthmorph",
    "freesurfer_fsl_ants",
    "bash_python",
    "mrtrix_ants",
)
HOST_PACKAGES = (
    "nibabel",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "nilearn",
    "pydantic",
    "PyYAML",
)
STUDY_DIGEST_ENV = "NEUROSNAKE_STUDY_SHA256"
_CHUNK_BYTES = 1024 * 1024


def default_cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME", "").strip() or str(Path.home() / ".cache")
    return Path(base).expanduser() / "neurosnake" / "sha256-cache.json"


class Sha256Cache:
    """Digests keyed by resolved path, valid while size and mtime are unchanged."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_cache_path()
        self._entries: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            self._dirty = True
            return
        files = raw.get("files") if isinstance(raw, dict) else None
        if isinstance(files, dict):
            self._entries = files
        else:
            self._dirty = True

    def lookup(self, key: str, size: int, mtime_ns: int) -> str | None:
        entry = self._entries.get(key)
        if (
            isinstance(entry, dict)
            and entry.get("size_bytes") == size
            and entry.get("mtime_ns") == mtime_ns
            and isinstance(entry.get("sha256"), str)
        ):
            return entry["sha256"]
        return None

    def store(self, key: str, size: int, mtime_ns: int, digest: str) -> None:
        self._entries[key] = {"size_bytes": size, "mtime_ns": mtime_ns, "sha256": digest}
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        try:
            atomic_json(self.path, {"files": self._entries})
        except OSError:
            return
        self._dirty = False


def _hash_failed(path: Path, exc: OSError) -> ExecutionError:
    return ExecutionError(
        "RUN_IDENTITY_HASH_FAILED",
        f"Cannot read {path.name} to record its SHA-256 digest.",
        path=str(path),
        hint=str(exc),
    )


def sha256_file(path: Path, cache: Sha256Cache) -> str:
    """SHA-256 of ``path``; raises ``FileNotFoundError`` when it does not exist.

    The digest is stored only when size and mtime are the same before and after
    the read, so a file changed while it was hashed is rehashed next time.
    """

    resolved = path.resolve()
    key = str(resolved)
    try:
        before = resolved.stat()
        cached = cache.lookup(key, before.st_size, before.st_mtime_ns)
        if cached is not None:
            return cached
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
                digest.update(chunk)
        after = resolved.stat()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise _hash_failed(resolved, exc) from exc
    value = digest.hexdigest()
    if (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns):
        cache.store(key, after.st_size, after.st_mtime_ns, value)
    return value


def _tree_files(root: Path) -> tuple[list[tuple[str, Path]], int]:
    """Regular files below ``root`` as (posix relative path, file), and the skipped link count.

    A link is followed only when it resolves to a regular file inside ``root``;
    directory links and links leaving the tree are skipped.
    """

    def fail(exc: OSError) -> None:
        raise _hash_failed(Path(exc.filename or root), exc)

    files: list[tuple[str, Path]] = []
    skipped = 0
    for directory, dirnames, filenames in os.walk(root, onerror=fail):
        base = Path(directory)
        skipped += sum(1 for name in dirnames if (base / name).is_symlink())
        for name in filenames:
            link = base / name
            if link.is_symlink():
                target = link.resolve()
                if not (target.is_relative_to(root) and target.is_file()):
                    skipped += 1
                    continue
            elif not link.is_file():
                continue
            files.append((link.relative_to(root).as_posix(), link))
    files.sort(key=lambda item: item[0])
    return files, skipped


def _hashable_files(path: Path) -> list[Path]:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        return [link for _, link in _tree_files(resolved)[0]]
    return [resolved] if resolved.exists() else []


def _announce(paths: list[Path], cache: Sha256Cache) -> None:
    count = 0
    total = 0
    for path in paths:
        for file in _hashable_files(path):
            resolved = file.resolve()
            try:
                stat = resolved.stat()
            except OSError:
                continue
            if cache.lookup(str(resolved), stat.st_size, stat.st_mtime_ns) is None:
                count += 1
                total += stat.st_size
    print(
        f"run identity: hashing {count} files ({total / 1e9:.1f} GB); "
        "cached files are not reread",
        file=sys.stderr,
    )


def _describe_tree(root: Path, cache: Sha256Cache) -> dict[str, Any]:
    files, skipped = _tree_files(root)
    lines = []
    total = 0
    for rel, link in files:
        total += link.stat().st_size
        lines.append(f"{rel}\0{sha256_file(link, cache)}\n")
    return {
        "kind": "directory",
        "path": str(root),
        "size_bytes": total,
        "sha256": None,
        "tree_sha256": hashlib.sha256("".join(lines).encode("utf-8")).hexdigest(),
        "file_count": len(files),
        "skipped_links": skipped,
    }


def _describe(path: str, cache: Sha256Cache) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    try:
        stat = resolved.stat()
    except FileNotFoundError:
        return {"path": str(resolved), "size_bytes": None, "sha256": None, "error": "missing"}
    except OSError as exc:
        raise _hash_failed(resolved, exc) from exc
    if resolved.is_dir():
        return _describe_tree(resolved, cache)
    return {
        "kind": "file",
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "sha256": sha256_file(resolved, cache),
    }


def _image_names(singularity: Any) -> dict[str, list[str]]:
    if not singularity.enabled:
        return {}
    names_by_path: dict[str, list[str]] = {}
    for field in IMAGE_FIELDS:
        image = getattr(singularity, field)
        if image:
            resolved = str(Path(image).expanduser().resolve())
            names_by_path.setdefault(resolved, []).append(field)
    return names_by_path


MASK_READING_STAGES = (
    "seed_mni2dwi",
    "seed_t12dwi",
    "target_left_to_DWI",
    "target_right_to_DWI",
    "exclusion_masks",
)
# role, hemisphere, compartment, path (a file, a directory or a missing path)
MaskSource = tuple[str, str | None, str | None, Path]
# role, hemisphere, compartment, one mask file
MaskFile = tuple[str, str | None, str | None, Path]


def _stage_names(stages: Any) -> list[str]:
    names: list[str] = []
    for entry in stages:
        if isinstance(entry, str):
            names.append(entry)
        elif isinstance(entry, dict):
            names.extend(str(key) for key, value in entry.items() if value is not False)
    return names


def _stages_read_masks(config: Any) -> bool:
    if config.WTA_tractography is not None:
        return True
    return any(
        name.startswith(MASK_READING_STAGES) or "tract" in name or name.startswith("define_fsl")
        for name in _stage_names(config.enabled_stages)
    )


def _midline_source(config: Any) -> str:
    source = config.midline_exclusion.source
    if source != "auto":
        return source
    if any(name.startswith("create_midline_mask_") for name in _stage_names(config.enabled_stages)):
        return "generated"
    return "existing"


def _mask_sources(config: Any) -> list[MaskSource]:
    """Mask paths the configuration names, relative to ``masks.path`` as the rules resolve them."""

    masks = config.masks
    root = Path(masks.path).expanduser()
    sources: list[MaskSource] = []
    for hemisphere in ("left", "right"):
        spec = getattr(masks, hemisphere)
        sources.append(("seed", hemisphere, None, root / spec.seed_mask.path))
        for compartment, target in spec.target_mask_dir.items():
            sources.append(("target", hemisphere, compartment, root / target.path))
    midline = config.midline_exclusion
    if midline.include_other_exclusions:
        sources.append(("exclusion", None, None, root / masks.exclusion_mask_dir.path))
    if midline.path and _midline_source(config) == "existing":
        sources.append(("midline", None, None, root / midline.path))
    return sources


def _mask_files(path: Path) -> list[Path]:
    if not path.is_dir():
        return [path]
    try:
        return sorted(item for item in path.iterdir() if item.name.endswith(".nii.gz") and item.is_file())
    except OSError as exc:
        raise _hash_failed(path, exc) from exc


def _expanded_masks(config: Any) -> list[MaskFile]:
    return [
        (role, hemisphere, compartment, file)
        for role, hemisphere, compartment, path in _mask_sources(config)
        for file in _mask_files(path)
    ]


def _mask_scope(config: Any) -> tuple[list[MaskFile], str | None]:
    """Mask files the run reads, or the reason it reads none."""
    if config.masks is None:
        return [], "no masks block is configured"
    if not _stages_read_masks(config):
        return [], "no configured stage reads the masks"
    return _expanded_masks(config), None


def _mask_entries(expanded: list[MaskFile], cache: Sha256Cache) -> list[dict[str, Any]]:
    entries = []
    for role, hemisphere, compartment, file in expanded:
        described = _describe(str(file), cache)
        if described.get("error") == "missing":
            described = {"path": described["path"], "size_bytes": None, "sha256": None, "missing": True}
        entries.append({"role": role, "hemisphere": hemisphere, "compartment": compartment, **described})
    return sorted(
        entries,
        key=lambda item: (item["role"], item["hemisphere"] or "", item["compartment"] or "", item["path"]),
    )


def _masks_digest(entries: list[dict[str, Any]]) -> str:
    lines = []
    for entry in entries:
        fields = [
            entry["role"],
            entry["hemisphere"] or "",
            entry["compartment"] or "",
            entry["path"],
            entry.get("sha256") or ("missing" if entry.get("missing") else ""),
        ]
        lines.append("\0".join(fields) + "\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _host_environment() -> dict[str, Any]:
    def version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "snakemake": snakemake_compat.snakemake_version_string(),
        "packages": {name: version(name) for name in HOST_PACKAGES},
    }


def _study_file_digest() -> str | None:
    value = os.environ.get(STUDY_DIGEST_ENV, "").strip()
    if not value:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ExecutionError(
            "RUN_IDENTITY_STUDY_DIGEST_INVALID",
            f"{STUDY_DIGEST_ENV} must be a SHA-256 hex digest.",
        )
    return value


def _input_paths(manifest: CohortInputManifest | None) -> list[tuple[str, str, str]]:
    if manifest is None:
        return []
    return [
        (subject, role, artifact.path)
        for subject, subject_manifest in manifest.subject_manifests.items()
        for role, artifact in subject_manifest.artifacts.items()
    ]


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _release_version(root: Path) -> str:
    try:
        return read_release_version(root)
    except SourceIdentityError as error:
        raise ExecutionError(
            "RUN_IDENTITY_VERSION_MISSING",
            "Cannot read the release version of the project.",
            path=str(root / "VERSION"),
            hint=str(error),
        ) from error


def build_run_identity(resolved: Any, manifest: CohortInputManifest | None, root: Path) -> dict[str, Any]:
    release_version = _release_version(root)
    cache = Sha256Cache()
    images = _image_names(resolved.config.singularity)
    inputs = _input_paths(manifest)
    expanded, masks_reason = _mask_scope(resolved.config)
    _announce(
        [
            *(Path(layer) for layer in resolved.layers),
            *(Path(image) for image in images),
            *(Path(path) for _, _, path in inputs),
            *(file for *_, file in expanded),
        ],
        cache,
    )
    masks = _mask_entries(expanded, cache)
    # Inside another work tree, git would answer with that tree's HEAD, so it is asked only at a checkout root.
    commit = None
    try:
        at_root = is_checkout_root(root)
    except SourceIdentityError as error:
        raise ExecutionError(
            "RUN_IDENTITY_SOURCE_UNREADABLE",
            "Cannot read the git state of the project.",
            path=str(root),
            hint=str(error),
        ) from error
    if at_root:
        commit = (_git(root, "rev-parse", "HEAD") or "").strip() or None
    status = _git(root, "status", "--porcelain") if commit else None
    identity = {
        "schema_version": SCHEMA_VERSION,
        "release_version": release_version,
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status.strip()),
        "config_layers": [_describe(layer, cache) for layer in resolved.layers],
        "containers": [
            {"names": names, **_describe(path, cache)} for path, names in images.items()
        ],
        "inputs": [
            {"subject": subject, "role": role, **_describe(path, cache)}
            for subject, role, path in inputs
        ],
        "masks": masks,
        "masks_sha256": None if masks_reason else _masks_digest(masks),
        "masks_reason": masks_reason,
        "study_file_sha256": _study_file_digest(),
        "host_environment": _host_environment(),
    }
    cache.save()
    return identity
