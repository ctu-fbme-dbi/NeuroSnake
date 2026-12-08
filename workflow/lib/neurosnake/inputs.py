"""Layout-neutral, fail-closed input resolution for NeuroSnake.

Every provider resolves into the same manifest.  BIDS is one optional provider,
not the workflow's canonical on-disk layout; custom clinical and staged HCP
datasets use the same contract without being indexed as BIDS.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import PreflightError


INPUT_MANIFEST_SCHEMA = "neurosnake.subject-input-manifest.v1"
COHORT_MANIFEST_SCHEMA = "neurosnake.input-cohort-manifest.v1"
_PHASES = {"ap", "pa", "lr", "rl"}
_HCP_READOUT_TIME = "0.05148"


@dataclass(frozen=True)
class InputArtifact:
    role: str
    path: str
    query: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubjectInputManifest:
    subject: str
    provider: str
    artifacts: dict[str, InputArtifact]
    metadata: dict[str, Any]
    shell_classification: str
    warnings: tuple[str, ...] = ()
    schema_version: str = INPUT_MANIFEST_SCHEMA

    def path(self, role: str) -> str:
        try:
            return self.artifacts[role].path
        except KeyError as exc:
            raise FileNotFoundError(
                f"Optional input role {role!r} is unavailable for subject {self.subject}"
            ) from exc

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["artifacts"] = {
            role: artifact.as_dict() for role, artifact in self.artifacts.items()
        }
        return value


@dataclass(frozen=True)
class CohortInputManifest:
    provider: str
    subjects: tuple[str, ...]
    subject_manifests: dict[str, SubjectInputManifest]
    multishell: bool
    warnings: tuple[str, ...] = ()
    schema_version: str = COHORT_MANIFEST_SCHEMA

    def subject(self, subject: str) -> SubjectInputManifest:
        key = str(subject)
        try:
            return self.subject_manifests[key]
        except KeyError as exc:
            raise KeyError(f"Subject {key!r} is absent from the input manifest") from exc

    def path(self, subject: str, role: str) -> str:
        return self.subject(subject).path(role)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provider": self.provider,
            "subjects": list(self.subjects),
            "multishell": self.multishell,
            "warnings": list(self.warnings),
            "subject_manifests": {
                subject: manifest.as_dict()
                for subject, manifest in self.subject_manifests.items()
            },
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CohortInputManifest":
        if value.get("schema_version") != COHORT_MANIFEST_SCHEMA:
            raise ValueError("Unsupported NeuroSnake input-cohort manifest schema")
        manifests: dict[str, SubjectInputManifest] = {}
        raw_manifests = value.get("subject_manifests")
        if not isinstance(raw_manifests, Mapping):
            raise ValueError("Input-cohort manifest lacks subject_manifests")
        for subject, raw in raw_manifests.items():
            if not isinstance(raw, Mapping):
                raise ValueError(f"Malformed manifest for subject {subject}")
            artifacts = {
                str(role): InputArtifact(
                    role=str(item["role"]),
                    path=str(item["path"]),
                    query=dict(item.get("query") or {}),
                )
                for role, item in dict(raw.get("artifacts") or {}).items()
            }
            manifests[str(subject)] = SubjectInputManifest(
                subject=str(raw["subject"]),
                provider=str(raw["provider"]),
                artifacts=artifacts,
                metadata=dict(raw.get("metadata") or {}),
                shell_classification=str(raw["shell_classification"]),
                warnings=tuple(str(item) for item in raw.get("warnings") or ()),
                schema_version=str(raw.get("schema_version", INPUT_MANIFEST_SCHEMA)),
            )
        subjects = tuple(str(item) for item in value.get("subjects") or ())
        if not subjects or set(subjects) != set(manifests):
            raise ValueError("Input-cohort subject inventory is empty or inconsistent")
        return cls(
            provider=str(value["provider"]),
            subjects=subjects,
            subject_manifests=manifests,
            multishell=bool(value["multishell"]),
            warnings=tuple(str(item) for item in value.get("warnings") or ()),
        )


def load_cohort_manifest(path: str | Path) -> CohortInputManifest:
    candidate = Path(path)
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read NeuroSnake input manifest: {candidate}") from exc
    if not isinstance(value, dict):
        raise ValueError("NeuroSnake input manifest must be a JSON object")
    return CohortInputManifest.from_dict(value)


def resolve_exactly_one(
    directory: str | Path,
    pattern: str,
    *,
    role: str,
    subject: str = "",
) -> Path:
    """Resolve a pattern only when its cardinality is exactly one.

    Sorting is retained solely to make diagnostics reproducible; it never
    chooses a winner from an ambiguous set.
    """

    root = Path(directory)
    matches = sorted(root.glob(pattern))
    context = f" for subject {subject}" if subject else ""
    if not matches:
        raise PreflightError(
            "INPUT_MATCH_MISSING",
            f"No {role}{context} matches {pattern!r}.",
            path=str(root),
            details={"role": role, "subject": subject, "query": pattern, "matches": []},
        )
    if len(matches) != 1:
        raise PreflightError(
            "INPUT_MATCH_AMBIGUOUS",
            f"{len(matches)} files match {role}{context}; refine the input query.",
            path=str(root),
            details={
                "role": role,
                "subject": subject,
                "query": pattern,
                "matches": [str(path) for path in matches],
            },
        )
    return matches[0].resolve()


def _mapping(config: Any) -> dict[str, Any]:
    if hasattr(config, "runtime_dict"):
        return dict(config.runtime_dict())
    if hasattr(config, "model_dump"):
        return dict(config.model_dump(exclude_none=True))
    return dict(config)


def _provider_name(config: Mapping[str, Any]) -> str:
    level = str((config.get("input_data") or {}).get("processing_level", "raw"))
    mode = str((config.get("input_layout") or {}).get("mode", "custom"))
    if level == "hcp_preprocessed":
        if mode != "custom":
            raise PreflightError(
                "INPUT_PROVIDER_CONFLICT",
                "hcp_preprocessed input must use the custom layout provider.",
            )
        return "hcp_preprocessed"
    if mode not in {"custom", "bids"}:
        raise PreflightError("INPUT_PROVIDER_UNKNOWN", f"Unknown input provider {mode!r}.")
    return mode


def _subject_base(config: Mapping[str, Any], subject: str) -> Path:
    root = Path(str(config["input_path"])).expanduser()
    custom = (config.get("input_layout") or {}).get("custom") or {}
    rendered = str(custom.get("subject_dir", "{subject}/base")).format(subject=subject)
    path = Path(rendered)
    return path if path.is_absolute() else root / path


def _configured_subjects(config: Mapping[str, Any], provider: str) -> list[str]:
    configured = (config.get("pipeline_settings") or {}).get("subjects")
    if configured:
        subjects = [str(item) for item in configured]
    else:
        root = Path(str(config["input_path"])).expanduser()
        if not root.is_dir():
            raise PreflightError(
                "INPUT_MATCH_MISSING", "Input root is not a directory.", path=str(root)
            )
        if provider == "bids":
            layout = _bids_layout(config)
            subjects = [f"sub-{item}" for item in sorted(layout.get_subjects())]
        else:
            subjects = [
                path.name
                for path in sorted(root.iterdir())
                if path.is_dir() and not path.name.startswith(".")
            ]
    subjects = list(dict.fromkeys(subjects))
    if not subjects:
        raise PreflightError(
            "INPUT_MATCH_MISSING", "The active input provider discovered no subjects."
        )
    return subjects


def _artifact(role: str, path: Path, **query: Any) -> InputArtifact:
    return InputArtifact(role=role, path=str(path.resolve()), query=query)


def _custom_subject(config: Mapping[str, Any], subject: str) -> tuple[dict[str, InputArtifact], dict[str, Any]]:
    base = _subject_base(config, subject)
    custom = (config.get("input_layout") or {}).get("custom") or {}
    pair = [str(item).lower() for item in (config.get("dwi_preprocessing") or {}).get("phase_pair", ("AP", "PA"))]
    artifacts: dict[str, InputArtifact] = {}
    for phase in pair:
        if phase not in _PHASES:
            raise PreflightError("INPUT_PROVIDER_CONFLICT", f"Invalid DWI phase {phase!r}.")
        stem = str(custom.get(f"{phase}_stem", phase.upper()))
        for kind, suffix in (("nifti", ".nii.gz"), ("bval", ".bval"), ("bvec", ".bvec")):
            path = base / f"{stem}{suffix}"
            if not path.is_file():
                raise PreflightError(
                    "INPUT_MATCH_MISSING",
                    f"Required {phase} {kind} is missing for subject {subject}.",
                    path=str(path),
                    details={"subject": subject, "role": f"{phase}.{kind}"},
                )
            artifacts[f"{phase}.{kind}"] = _artifact(
                f"{phase}.{kind}", path, provider="custom", stem=stem
            )
        sidecar = base / f"{stem}.json"
        if sidecar.is_file():
            artifacts[f"{phase}.json"] = _artifact(
                f"{phase}.json", sidecar, provider="custom", stem=stem
            )
    t1_stem = str(custom.get("t1_stem", "T1"))
    t1 = base / f"{t1_stem}.nii.gz"
    if not t1.is_file():
        raise PreflightError(
            "INPUT_MATCH_MISSING",
            f"Required T1 image is missing for subject {subject}.",
            path=str(t1),
            details={"subject": subject, "role": "t1.nifti"},
        )
    artifacts["t1.nifti"] = _artifact("t1.nifti", t1, provider="custom", stem=t1_stem)
    t1_json = base / f"{t1_stem}.json"
    if t1_json.is_file():
        artifacts["t1.json"] = _artifact("t1.json", t1_json, provider="custom", stem=t1_stem)
    return artifacts, _readout_metadata(config, artifacts, pair)


def _hcp_subject(config: Mapping[str, Any], subject: str) -> tuple[dict[str, InputArtifact], dict[str, Any]]:
    base = _subject_base(config, subject)
    hcp = (config.get("input_data") or {}).get("hcp_preprocessed") or {}
    source = base / str(hcp.get("staged_dir", "hcp_preprocessed"))
    names = {
        "hcp.data": str(hcp.get("data", "data.nii.gz")),
        "hcp.bvals": str(hcp.get("bvals", "bvals")),
        "hcp.bvecs": str(hcp.get("bvecs", "bvecs")),
        "hcp.brain_mask": str(hcp.get("brain_mask", "nodif_brain_mask.nii.gz")),
        "hcp.manifest": str(hcp.get("manifest", "import_manifest.json")),
    }
    artifacts: dict[str, InputArtifact] = {}
    for role, name in names.items():
        path = source / name
        if not path.is_file():
            raise PreflightError(
                "INPUT_MATCH_MISSING",
                f"Required HCP input {role} is missing for subject {subject}.",
                path=str(path),
                details={"subject": subject, "role": role},
            )
        artifacts[role] = _artifact(role, path, provider="hcp_preprocessed")
    if bool(hcp.get("reuse_bedpostx", False)):
        bedpostx = source / str(hcp.get("bedpostx", "hcp_bedpostx"))
        if not bedpostx.is_dir():
            raise PreflightError(
                "INPUT_MATCH_MISSING",
                f"Required HCP BedpostX directory is missing for subject {subject}.",
                path=str(bedpostx),
                details={"subject": subject, "role": "hcp.bedpostx"},
            )
        artifacts["hcp.bedpostx"] = _artifact(
            "hcp.bedpostx", bedpostx, provider="hcp_preprocessed"
        )
    custom = (config.get("input_layout") or {}).get("custom") or {}
    t1 = base / f"{custom.get('t1_stem', 'T1')}.nii.gz"
    if not t1.is_file():
        raise PreflightError(
            "INPUT_MATCH_MISSING",
            f"Required staged HCP T1 is missing for subject {subject}.",
            path=str(t1),
            details={"subject": subject, "role": "t1.nifti"},
        )
    artifacts["t1.nifti"] = _artifact("t1.nifti", t1, provider="hcp_preprocessed")
    return artifacts, {"total_readout_time": _configured_readout(config) or _HCP_READOUT_TIME}


def _bids_layout(config: Mapping[str, Any]):
    try:
        from bids import BIDSLayout
    except ImportError as exc:
        raise PreflightError(
            "INPUT_PROVIDER_UNAVAILABLE",
            "BIDS input was selected but PyBIDS is not installed.",
            hint="Install NeuroSnake with the 'bids' extra or use input_layout.mode: custom.",
        ) from exc
    root = Path(str(config["input_path"])).expanduser()
    bids = (config.get("input_layout") or {}).get("bids") or {}
    database_path = str(bids.get("database_path", "")).strip() or None
    try:
        return BIDSLayout(
            root,
            validate=bool(bids.get("validate", True)),
            database_path=database_path,
            derivatives=False,
        )
    except Exception as exc:
        raise PreflightError(
            "INPUT_PROVIDER_INVALID",
            f"PyBIDS could not index the configured dataset: {exc}",
            path=str(root),
        ) from exc


def _bids_subject_label(subject: str) -> str:
    return subject[4:] if subject.startswith("sub-") else subject


def _clean_query(value: Mapping[str, Any]) -> dict[str, Any]:
    aliases = {"reconstruction": "reconstruction"}
    return {
        aliases.get(key, key): item
        for key, item in value.items()
        if item is not None and str(item).strip() != ""
    }


def _bids_exact_image(layout: Any, config: Mapping[str, Any], subject: str, role: str) -> tuple[Path, dict[str, Any]]:
    bids = (config.get("input_layout") or {}).get("bids") or {}
    role_cfg = dict(bids.get(role) or {})
    if not role_cfg.get("session") and bids.get("session"):
        role_cfg["session"] = bids["session"]
    query = _clean_query(role_cfg)
    query.update(
        {
            "subject": _bids_subject_label(subject),
            "datatype": "anat" if role == "t1" else "dwi",
            "suffix": "T1w" if role == "t1" else "dwi",
            "extension": ["nii", "nii.gz"],
            "return_type": "filename",
        }
    )
    if role == "t1":
        query.pop("direction", None)
    try:
        matches = sorted(str(item) for item in layout.get(**query))
    except Exception as exc:
        raise PreflightError(
            "INPUT_PROVIDER_INVALID",
            f"PyBIDS query failed for {subject} {role}: {exc}",
            details={"subject": subject, "role": role, "query": query},
        ) from exc
    if not matches:
        raise PreflightError(
            "INPUT_MATCH_MISSING",
            f"No BIDS {role} image matches the configured entities for subject {subject}.",
            details={"subject": subject, "role": role, "query": query, "matches": []},
        )
    if len(matches) != 1:
        raise PreflightError(
            "INPUT_MATCH_AMBIGUOUS",
            f"{len(matches)} BIDS {role} images match subject {subject}; add entity filters.",
            details={"subject": subject, "role": role, "query": query, "matches": matches},
        )
    return Path(matches[0]).resolve(), query


def _bids_nearest_exact(layout: Any, image: Path, extension: str, *, subject: str, role: str) -> Path:
    try:
        raw = layout.get_nearest(str(image), extension=extension, all_=True)
    except Exception as exc:
        raise PreflightError(
            "INPUT_PROVIDER_INVALID",
            f"PyBIDS sidecar query failed for {subject} {role}: {exc}",
            path=str(image),
        ) from exc
    candidates = [] if raw is None else ([raw] if isinstance(raw, (str, Path)) else list(raw))
    matches = sorted({str(Path(str(item)).resolve()) for item in candidates})
    if not matches:
        raise PreflightError(
            "INPUT_MATCH_MISSING",
            f"No applicable {extension} sidecar exists for BIDS {role} of subject {subject}.",
            path=str(image),
        )
    if len(matches) != 1:
        raise PreflightError(
            "INPUT_MATCH_AMBIGUOUS",
            f"Multiple applicable {extension} sidecars exist for BIDS {role} of subject {subject}.",
            path=str(image),
            details={"subject": subject, "role": role, "matches": matches},
        )
    return Path(matches[0])


def _bids_subject(config: Mapping[str, Any], subject: str, layout: Any) -> tuple[dict[str, InputArtifact], dict[str, Any]]:
    pair = [str(item).lower() for item in (config.get("dwi_preprocessing") or {}).get("phase_pair", ("AP", "PA"))]
    artifacts: dict[str, InputArtifact] = {}
    metadata_by_phase: dict[str, dict[str, Any]] = {}
    for phase in pair:
        image, query = _bids_exact_image(layout, config, subject, phase)
        artifacts[f"{phase}.nifti"] = _artifact(f"{phase}.nifti", image, provider="bids", **query)
        for kind, extension in (("bval", ".bval"), ("bvec", ".bvec")):
            sidecar = _bids_nearest_exact(
                layout, image, extension, subject=subject, role=phase
            )
            artifacts[f"{phase}.{kind}"] = _artifact(
                f"{phase}.{kind}", sidecar, provider="bids", image=str(image)
            )
        try:
            metadata = dict(layout.get_metadata(str(image)) or {})
        except Exception as exc:
            raise PreflightError(
                "INPUT_PROVIDER_INVALID",
                f"PyBIDS metadata inheritance failed for {subject} {phase}: {exc}",
                path=str(image),
            ) from exc
        metadata_by_phase[phase] = metadata
    t1, query = _bids_exact_image(layout, config, subject, "t1")
    artifacts["t1.nifti"] = _artifact("t1.nifti", t1, provider="bids", **query)
    readout = _readout_metadata(config, artifacts, pair, metadata_by_phase=metadata_by_phase)
    readout["bids_metadata"] = metadata_by_phase
    return artifacts, readout


def _configured_readout(config: Mapping[str, Any]) -> str | None:
    dwi = config.get("dwi_preprocessing") or {}
    explicit = dwi.get("total_readout_time")
    if explicit is not None and str(explicit).strip():
        return str(explicit)
    if str(dwi.get("hcp_pipeline", "")).strip() == "HCP_1200":
        return _HCP_READOUT_TIME
    return None


def _read_json(path: str) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(
            "INPUT_PROVIDER_INVALID", "Input JSON sidecar is unreadable.", path=path
        ) from exc
    if not isinstance(value, dict):
        raise PreflightError(
            "INPUT_PROVIDER_INVALID", "Input JSON sidecar must contain an object.", path=path
        )
    return value


def _readout_metadata(
    config: Mapping[str, Any],
    artifacts: Mapping[str, InputArtifact],
    pair: Sequence[str],
    *,
    metadata_by_phase: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    fallback = _configured_readout(config)
    values: dict[str, str] = {}
    sources: dict[str, str] = {}
    for phase in pair:
        metadata = dict((metadata_by_phase or {}).get(phase) or {})
        json_role = f"{phase}.json"
        if not metadata and json_role in artifacts:
            metadata = _read_json(artifacts[json_role].path)
        value = metadata.get("TotalReadoutTime", metadata.get("Total Readout Time"))
        if value is None or str(value).strip() == "":
            value = fallback
            source = "configuration"
        else:
            source = "BIDS metadata inheritance" if metadata_by_phase is not None else artifacts[json_role].path
        if value is None:
            raise PreflightError(
                "INPUT_MATCH_MISSING",
                f"TotalReadoutTime is unavailable for {phase.upper()} DWI.",
                hint="Provide valid metadata or configure dwi_preprocessing.total_readout_time.",
            )
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise PreflightError(
                "INPUT_PROVIDER_INVALID", f"TotalReadoutTime for {phase.upper()} is not numeric."
            ) from exc
        if not math.isfinite(parsed) or parsed <= 0:
            raise PreflightError(
                "INPUT_PROVIDER_INVALID", f"TotalReadoutTime for {phase.upper()} must be positive and finite."
            )
        values[phase] = f"{parsed:.12g}"
        sources[phase] = source
    parsed_values = [float(values[phase]) for phase in pair]
    if max(parsed_values) - min(parsed_values) > 1e-9:
        raise PreflightError(
            "INPUT_PROVIDER_INVALID",
            "DWI phase-pair TotalReadoutTime values do not agree.",
            details={"values": values, "sources": sources},
        )
    return {"total_readout_time": values[pair[0]], "readout_sources": sources}


def _load_gradients(bval_path: str, bvec_path: str) -> tuple[Any, Any, int]:
    try:
        import numpy as np
    except ImportError as exc:
        raise PreflightError(
            "INPUT_VALIDATION_DEPENDENCY",
            "Input integrity validation requires NumPy.",
        ) from exc
    try:
        bvals = np.asarray(np.loadtxt(bval_path), dtype=float).reshape(-1)
        bvecs = np.asarray(np.loadtxt(bvec_path), dtype=float)
    except (OSError, ValueError) as exc:
        raise PreflightError(
            "INPUT_PROVIDER_INVALID", "Gradient table is unreadable.", path=bval_path
        ) from exc
    if bvecs.ndim == 1:
        bvecs = bvecs.reshape(3, 1) if bvecs.size == 3 else bvecs.reshape(1, -1)
    if bvecs.ndim != 2 or 3 not in bvecs.shape:
        raise PreflightError(
            "INPUT_COUNT_MISMATCH", "bvec table must have shape 3xN or Nx3.", path=bvec_path
        )
    count = bvecs.shape[1] if bvecs.shape[0] == 3 else bvecs.shape[0]
    if bvals.size != count:
        raise PreflightError(
            "INPUT_COUNT_MISMATCH",
            f"bval count {bvals.size} differs from bvec count {count}.",
            path=bval_path,
        )
    if not np.isfinite(bvals).all() or not np.isfinite(bvecs).all():
        raise PreflightError(
            "INPUT_PROVIDER_INVALID", "Gradient table contains non-finite values.", path=bval_path
        )
    return bvals, bvecs, int(count)


def _nonzero_shells(bvals: Any) -> list[int]:
    return sorted(
        {
            int(round(float(value) / 100.0) * 100)
            for value in bvals
            if value >= 50
        }
    )


def _classify_shells(shells: set[int], *, subject: str) -> str:
    if not shells:
        raise PreflightError(
            "INPUT_SEMANTIC_EMPTY",
            "DWI gradient tables contain no nonzero diffusion shell.",
            details={"subject": subject, "nonzero_shells": []},
        )
    return "multishell" if len(shells) > 1 else "single_shell"


def _image_shape(path: str) -> tuple[int, ...]:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise PreflightError(
            "INPUT_VALIDATION_DEPENDENCY",
            "Input integrity validation requires nibabel.",
        ) from exc
    try:
        return tuple(int(item) for item in nib.load(path).shape)
    except Exception as exc:
        raise PreflightError(
            "INPUT_PROVIDER_INVALID", "Image header is unreadable.", path=path
        ) from exc


def _audit_phase_pair_content(
    manifest: SubjectInputManifest,
    config: Mapping[str, Any],
    pairs: Sequence[tuple[str, str, str]],
) -> None:
    """Fail before any compute on what would otherwise stop the run hours in.

    Paired phase-encoding modes need both series to be the same length and the
    same gradient scheme volume by volume. A qform/sform disagreement in the
    raw DWI header is inherited by every DWI-space product and is rejected by
    the grid policy when the target parcellation is built.
    """

    from . import input_audit

    settings = config.get("dwi_preprocessing") or {}
    rpe_mode = str(settings.get("rpe_mode", "all")).strip().lower()
    precision_policy = str(
        (config.get("quality_control") or {}).get("qform_quaternion_precision", "error")
    )
    series: list[dict[str, Any]] = []
    for dwi_role, bval_role, bvec_role in pairs:
        path = manifest.path(dwi_role)
        bvals, bvecs, count = _load_gradients(manifest.path(bval_role), manifest.path(bvec_role))
        bvecs = bvecs if bvecs.shape[0] == 3 else bvecs.T
        series.append({"role": dwi_role, "path": path, "bvals": bvals, "bvecs": bvecs, "count": count})
        try:
            geometry = input_audit.read_nifti_geometry(path)
        except input_audit.AuditError:
            continue
        relation = input_audit.classify_header(
            geometry, qform_matrix=input_audit.reader_qform(path)
        )
        if relation["relation"] == input_audit.QFORM_CONFLICT or (
            relation["relation"] == input_audit.QFORM_QUATERNION_PRECISION
            and precision_policy != "accept"
        ):
            precision = relation["relation"] == input_audit.QFORM_QUATERNION_PRECISION
            raise PreflightError(
                "INPUT_QFORM_SFORM_CONFLICT",
                "Raw DWI header: coded qform and sform differ by up to "
                f"{relation['max_abs_difference']:.3g}; "
                + (
                    "the qform is the float32-quaternion encoding of the same sform. "
                    "The grid policy rejects every DWI-space product of this subject; set "
                    "quality_control.qform_quaternion_precision: accept to admit exactly this case."
                    if precision
                    else "the two transforms are different."
                ),
                path=path,
                details={
                    "subject": manifest.subject, "role": dwi_role, "relation": relation["relation"],
                    "max_abs_difference": relation["max_abs_difference"],
                },
            )
    if len(series) != 2 or rpe_mode != "all":
        return
    first, reverse = series
    if first["count"] != reverse["count"]:
        total = first["count"] + reverse["count"]
        raise PreflightError(
            "INPUT_PHASE_VOLUME_MISMATCH",
            f"{first['role']} has {first['count']} volumes and {reverse['role']} has {reverse['count']}. "
            + (
                "dwifslpreproc -rpe_all stops on the odd total."
                if total % 2
                else "dwifslpreproc -rpe_all accepts the even total and assigns the wrong phase "
                "encoding to the surplus volumes."
            )
            + " Both phase-encoding series must hold the same runs; nothing is dropped automatically.",
            path=first["path"],
            details={
                "subject": manifest.subject,
                "volume_counts": {first["role"]: first["count"], reverse["role"]: reverse["count"]},
            },
        )
    import numpy as np

    unweighted_first = first["bvals"] < input_audit.B0_THRESHOLD
    unweighted_reverse = reverse["bvals"] < input_audit.B0_THRESHOLD
    shell_mismatch = int(
        np.sum(
            (unweighted_first != unweighted_reverse)
            | (np.abs(first["bvals"] - reverse["bvals"]) > input_audit.PAIR_MAX_BVALUE_DIFFERENCE)
        )
    )
    weighted = first["bvals"] >= input_audit.B0_THRESHOLD
    u, v = first["bvecs"][:, weighted], reverse["bvecs"][:, weighted]
    norms = np.linalg.norm(u, axis=0) * np.linalg.norm(v, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.where(norms > 0, np.abs(np.sum(u * v, axis=0)) / norms, 1.0)
    # A zero vector carries no direction to compare; it is not counted here.
    direction_mismatch = int(np.sum(cosine < input_audit.PAIR_MIN_ABS_COSINE))
    if shell_mismatch or direction_mismatch:
        raise PreflightError(
            "INPUT_PHASE_GRADIENT_MISMATCH",
            f"{first['role']} and {reverse['role']} have {first['count']} volumes each but are not "
            f"volume-wise pairs ({shell_mismatch} differ in shell, {direction_mismatch} in direction); "
            "dwifslpreproc -rpe_all pairs volume i with volume i.",
            path=first["path"],
            details={
                "subject": manifest.subject,
                "shell_mismatches": shell_mismatch,
                "direction_mismatches": direction_mismatch,
            },
        )


# Acquisition findings of ``input_audit`` that stop a run. The phase-pair and header
# codes are raised by ``_audit_phase_pair_content``; warnings stay in the audit report.
_ACQUISITION_STOP_CODES = (
    "INPUT_GRADIENT_TABLE_INVALID",
    "INPUT_NO_B0",
    "INPUT_REVERSE_B0_ONLY",
    "INPUT_FEW_DIRECTIONS",
    "INPUT_GRID_MISMATCH",
    "INPUT_PHASE_ENCODING_NOT_OPPOSED",
    "INPUT_T1_NOT_3D",
)


def _audit_acquisition(
    manifest: SubjectInputManifest, config: Mapping[str, Any], phase_pair: Sequence[str]
) -> None:
    """Run the generic acquisition audit on the manifest's files and stop on a failing finding."""

    from . import input_audit

    def optional(role: str) -> str | None:
        try:
            return manifest.path(role)
        except FileNotFoundError:
            return None

    labels = [phase.upper() for phase in phase_pair]
    files = {
        label: {
            "image": optional(f"{phase}.nifti"), "bval": optional(f"{phase}.bval"),
            "bvec": optional(f"{phase}.bvec"), "json": optional(f"{phase}.json"),
        }
        for label, phase in zip(labels, phase_pair)
    }
    settings = config.get("dwi_preprocessing") or {}
    result = input_audit.audit_phase_pair(
        subject=manifest.subject, base_dir="", phases=labels, files=files,
        t1_path=optional("t1.nifti"),
        rpe_mode=str(settings.get("rpe_mode", "all")).strip().lower(),
        qform_quaternion_precision="accept",  # decided by _audit_phase_pair_content
    )
    for item in result["findings"]:
        if item["severity"] == input_audit.FAIL and item["code"] in _ACQUISITION_STOP_CODES:
            raise PreflightError(
                item["code"], item["message"],
                path=files.get(str(item["details"].get("phase")), {}).get("image") or "",
                details={"subject": manifest.subject, **{k: v for k, v in item["details"].items() if k != "phase"}},
            )


def _validate_subject_content(
    manifest: SubjectInputManifest,
    config: Mapping[str, Any],
) -> SubjectInputManifest:
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise PreflightError(
            "INPUT_VALIDATION_DEPENDENCY",
            "Input integrity validation requires nibabel and NumPy.",
        ) from exc
    metadata = dict(manifest.metadata)
    if manifest.provider == "hcp_preprocessed":
        dwi_role, bval_role, bvec_role = "hcp.data", "hcp.bvals", "hcp.bvecs"
        pairs = [(dwi_role, bval_role, bvec_role)]
    else:
        phase_pair = [str(item).lower() for item in (config.get("dwi_preprocessing") or {}).get("phase_pair", ("AP", "PA"))]
        pairs = [(f"{phase}.nifti", f"{phase}.bval", f"{phase}.bvec") for phase in phase_pair]
    observed_shells: set[int] = set()
    acquisition_records: dict[str, dict[str, Any]] = {}
    spatial_shapes: dict[str, tuple[int, int, int]] = {}
    for dwi_role, bval_role, bvec_role in pairs:
        bvals, _, gradient_count = _load_gradients(
            manifest.path(bval_role), manifest.path(bvec_role)
        )
        shape = _image_shape(manifest.path(dwi_role))
        if len(shape) < 3 or any(item < 1 for item in shape[:3]):
            raise PreflightError(
                "INPUT_PROVIDER_INVALID",
                "DWI image has invalid dimensions.",
                path=manifest.path(dwi_role),
                details={"subject": manifest.subject, "role": dwi_role},
            )
        spatial_shapes[dwi_role] = shape[:3]
        volume_count = shape[3] if len(shape) >= 4 else 1
        if volume_count != gradient_count:
            raise PreflightError(
                "INPUT_COUNT_MISMATCH",
                f"DWI volume count {volume_count} differs from gradient count {gradient_count}.",
                path=manifest.path(dwi_role),
                details={"subject": manifest.subject, "role": dwi_role},
            )
        shells = _nonzero_shells(bvals)
        observed_shells.update(shells)
        acquisition_records[dwi_role] = {
            "volume_count": volume_count,
            "gradient_count": gradient_count,
            "nonzero_shells": shells,
        }
    if manifest.provider != "hcp_preprocessed":
        _audit_phase_pair_content(manifest, config, pairs)
        _audit_acquisition(manifest, config, phase_pair)
    if len(set(spatial_shapes.values())) != 1:
        raise PreflightError(
            "INPUT_GRID_MISMATCH",
            "DWI phase-pair images do not share one spatial shape.",
            details={
                "subject": manifest.subject,
                "spatial_shapes": {
                    role: list(shape) for role, shape in spatial_shapes.items()
                },
            },
        )
    shell_classification = _classify_shells(
        observed_shells, subject=manifest.subject
    )
    metadata["nonzero_shells"] = sorted(observed_shells)
    metadata["dwi_acquisitions"] = acquisition_records
    t1_shape = _image_shape(manifest.path("t1.nifti"))
    if len(t1_shape) < 3 or any(item < 1 for item in t1_shape[:3]):
        raise PreflightError(
            "INPUT_PROVIDER_INVALID", "T1 image has invalid dimensions.", path=manifest.path("t1.nifti")
        )
    if manifest.provider == "hcp_preprocessed":
        try:
            mask = np.asanyarray(nib.load(manifest.path("hcp.brain_mask")).dataobj)
        except Exception as exc:
            raise PreflightError(
                "INPUT_PROVIDER_INVALID", "HCP brain mask is unreadable.", path=manifest.path("hcp.brain_mask")
            ) from exc
        if not np.isfinite(mask).all() or not np.any(mask > 0):
            raise PreflightError(
                "INPUT_SEMANTIC_EMPTY", "HCP brain mask contains no positive voxels.", path=manifest.path("hcp.brain_mask")
            )
        dwi_shape = next(iter(spatial_shapes.values()))
        if mask.ndim < 3 or tuple(mask.shape[:3]) != dwi_shape:
            raise PreflightError(
                "INPUT_GRID_MISMATCH",
                "HCP brain mask and diffusion data do not share one spatial shape.",
                path=manifest.path("hcp.brain_mask"),
                details={
                    "subject": manifest.subject,
                    "dwi_shape": list(dwi_shape),
                    "mask_shape": list(mask.shape),
                },
            )
        _read_json(manifest.path("hcp.manifest"))
    return SubjectInputManifest(
        subject=manifest.subject,
        provider=manifest.provider,
        artifacts=manifest.artifacts,
        metadata=metadata,
        shell_classification=shell_classification,
        warnings=manifest.warnings,
    )


def resolve_input_cohort(config: Any, *, validate_content: bool = True) -> CohortInputManifest:
    """Resolve and validate every selected subject for the active provider.

    Strict: one subject that does not satisfy the contract fails the cohort.
    """

    manifest, _ = _resolve_cohort(config, validate_content=validate_content, allow_skip=False)
    assert manifest is not None
    return manifest


def resolve_input_cohort_with_skips(
    config: Any, *, validate_content: bool = True
) -> tuple[CohortInputManifest | None, list[dict[str, Any]]]:
    """Resolve the cohort and leave out subjects whose own input data are unfit.

    Returns the manifest of the remaining subjects and one issue per skipped
    subject. Only the per-subject findings of
    ``failure_taxonomy.SUBJECT_SKIPPABLE`` are skipped; any other issue fails
    the cohort as in :func:`resolve_input_cohort`, with every issue listed.
    The manifest is ``None`` when no subject remains. Cohort checks apply to
    the remaining subjects. The caller logs and records the skips
    (``neurosnake.subject_skip``); nothing is skipped silently.
    """

    return _resolve_cohort(config, validate_content=validate_content, allow_skip=True)


def _resolve_cohort(
    config: Any, *, validate_content: bool, allow_skip: bool
) -> tuple[CohortInputManifest | None, list[dict[str, Any]]]:
    from .failure_taxonomy import is_subject_skippable

    raw = _mapping(config)
    provider = _provider_name(raw)
    subjects = _configured_subjects(raw, provider)
    layout = _bids_layout(raw) if provider == "bids" else None
    manifests: dict[str, SubjectInputManifest] = {}
    issues: list[dict[str, Any]] = []
    issue_codes: list[str] = []
    for subject in subjects:
        try:
            if provider == "custom":
                artifacts, metadata = _custom_subject(raw, subject)
            elif provider == "hcp_preprocessed":
                artifacts, metadata = _hcp_subject(raw, subject)
            else:
                artifacts, metadata = _bids_subject(raw, subject, layout)
            manifest = SubjectInputManifest(
                subject=subject,
                provider=provider,
                artifacts=artifacts,
                metadata=metadata,
                shell_classification="unknown",
            )
            if validate_content:
                manifest = _validate_subject_content(manifest, raw)
            else:
                # Shell routing still needs bvals, but dry-run fixtures need not
                # contain real NIfTI headers.
                if provider == "hcp_preprocessed":
                    gradient_roles = [("hcp.bvals", "hcp.bvecs")]
                else:
                    gradient_roles = [
                        (f"{phase}.bval", f"{phase}.bvec")
                        for phase in (
                            str(item).lower()
                            for item in (raw.get("dwi_preprocessing") or {}).get(
                                "phase_pair", ("AP", "PA")
                            )
                        )
                    ]
                observed_shells: set[int] = set()
                for bval_role, bvec_role in gradient_roles:
                    bvals, _, _ = _load_gradients(
                        manifest.path(bval_role), manifest.path(bvec_role)
                    )
                    observed_shells.update(_nonzero_shells(bvals))
                shells = sorted(observed_shells)
                shell_classification = _classify_shells(
                    observed_shells, subject=manifest.subject
                )
                manifest = SubjectInputManifest(
                    subject=manifest.subject,
                    provider=manifest.provider,
                    artifacts=manifest.artifacts,
                    metadata={**manifest.metadata, "nonzero_shells": shells},
                    shell_classification=shell_classification,
                )
            manifests[subject] = manifest
        except PreflightError as exc:
            issue_codes.append(exc.record.code)
            issues.append(
                {
                    "subject": subject,
                    "code": exc.record.code,
                    "message": exc.record.message,
                    "path": exc.record.path,
                    "details": exc.details,
                }
            )
    skipped: list[dict[str, Any]] = []
    if issues and allow_skip and all(is_subject_skippable(code) for code in issue_codes):
        skipped, issues = issues, []
        subjects = [subject for subject in subjects if subject in manifests]
        if not subjects:
            return None, skipped
    if issues:
        code = "INPUT_MATCH_AMBIGUOUS" if "INPUT_MATCH_AMBIGUOUS" in issue_codes else "INPUT_SUBJECT_INCOMPLETE"
        raise PreflightError(
            code,
            f"{len(issues)} selected subject(s) do not satisfy the {provider} input contract.",
            path=str(Path(str(raw["input_path"])).expanduser()),
            hint="Refine the provider query or repair every listed subject before continuing.",
            details=issues,
        )
    observed = {manifest.shell_classification for manifest in manifests.values()}
    explicit = raw.get("multishell")
    warnings: list[str] = []
    if explicit is None and len(observed) != 1:
        raise PreflightError(
            "INPUT_COHORT_HETEROGENEOUS",
            "Automatic shell classification found a heterogeneous cohort.",
            details={
                subject: manifest.shell_classification
                for subject, manifest in manifests.items()
            },
            hint="Split the cohort or explicitly select a supported common route.",
        )
    multishell = bool(explicit) if explicit is not None else observed == {"multishell"}
    if explicit is not None:
        mismatches = [
            subject
            for subject, manifest in manifests.items()
            if (manifest.shell_classification == "multishell") != bool(explicit)
        ]
        if mismatches:
            warnings.append(
                "Explicit multishell setting overrides observed shell classification for: "
                + ", ".join(mismatches)
            )
    return CohortInputManifest(
        provider=provider,
        subjects=tuple(subjects),
        subject_manifests=manifests,
        multishell=multishell,
        warnings=tuple(warnings),
    ), skipped
