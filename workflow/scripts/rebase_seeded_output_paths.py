#!/usr/bin/env python3
"""Rebase operational paths after a subject output tree moves to new scratch."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from pathlib import Path


_SEALED_WEIGHTED_SCHEMAS = {
    "neurosnake.fsl-probtrackx-receipt.v1": "FSL ProbtrackX producer receipt",
    "neurosnake.fsl-raw-compartment-receipt.v1": (
        "FSL raw-compartment derivation receipt"
    ),
    "neurosnake.fsl-compartment-bundle.v2": "FSL compartment bundle receipt",
    "neurosnake.p3-tckgen-pre-attestation.v1": "P3 producer pre-attestation",
    "neurosnake.p3-tckgen-attestation.v1": "P3 producer attestation",
    "neurosnake.p3-postanalysis-pre-attestation.v1": (
        "P3 postanalysis pre-attestation"
    ),
    "neurosnake.p3-postanalysis-attestation.v1": "P3 postanalysis attestation",
    "neurosnake.p3-bundle-seal.v1": "P3 bundle seal",
}
_TARGET_RECEIPT_SCHEMA = "neurosnake-target-parcellation-receipt.v1"
_WEIGHTED_TARGET_MODES = {"unit", "path_length"}
_FSL_RECEIPT_FILENAME_RE = re.compile(
    r"fsl_probtrackx_receipt(?:_[A-Za-z0-9][A-Za-z0-9._-]*)?\.json"
)
_FSL_RAW_RECEIPT_FILENAME_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*_raw_derivation\.json"
)
_P3_EVIDENCE_FILENAMES = {
    "p3_tckgen_pre_attestation.json",
    "p3_tckgen_attestation.json",
    "p3_postanalysis_pre_attestation.json",
    "p3_postanalysis_attestation.json",
    "p3_bundle_seal.json",
}
_WEIGHTED_NAMESPACE_MARKERS = ("_weight-unit", "_weight-path_length")
_REFUSAL_MESSAGE = (
    "SEED_OUTPUT_DIR rebasing refused: current sealed weighted evidence is "
    "path/history bound and must not be rebased. Seed only preprocessing or "
    "legacy/unweighted outputs, or recompute weighted tractography and target "
    "parcellation in the new output tree."
)


class SealedWeightedEvidenceError(ValueError):
    """Raised before mutation when a copied tree contains sealed evidence."""


def _json_evidence_candidates(subject_root: Path) -> list[Path]:
    return sorted(
        {
            path
            for pattern in ("**/*.json", "**/.complete")
            for path in subject_root.glob(pattern)
            if path.is_file() or path.is_symlink()
        }
    )


def _evidence_filename_kind(path: Path) -> str | None:
    if _FSL_RECEIPT_FILENAME_RE.fullmatch(path.name):
        return "FSL ProbtrackX producer receipt"
    if _FSL_RAW_RECEIPT_FILENAME_RE.fullmatch(path.name):
        return "FSL raw-compartment derivation receipt"
    if path.name == "fsl_compartment_bundle.json":
        return "FSL compartment bundle receipt"
    if path.name in _P3_EVIDENCE_FILENAMES:
        return "P3 producer/postanalysis attestation or bundle seal"
    if path.name == ".complete" and any(
        marker in part
        for marker in _WEIGHTED_NAMESPACE_MARKERS
        for part in path.parts
    ):
        return "weighted target-parcellation receipt"
    return None


def _sealed_weighted_evidence(subject_root: Path) -> list[tuple[Path, str]]:
    evidence = []
    for path in _json_evidence_candidates(subject_root):
        filename_kind = _evidence_filename_kind(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            if filename_kind is not None:
                evidence.append(
                    (path, f"unreadable or malformed {filename_kind}")
                )
            continue
        if not isinstance(payload, dict):
            if filename_kind is not None:
                evidence.append((path, f"malformed {filename_kind}"))
            continue

        schema = payload.get("schema_version")
        evidence_kind = _SEALED_WEIGHTED_SCHEMAS.get(schema)
        if evidence_kind is not None:
            evidence.append((path, evidence_kind))
            continue

        identity = payload.get("artifact_identity")
        weighting = (
            identity.get("connectivity_weighting")
            if isinstance(identity, dict)
            else None
        )
        if (
            schema == _TARGET_RECEIPT_SCHEMA
            and payload.get("status") == "complete"
            and weighting in _WEIGHTED_TARGET_MODES
        ):
            evidence.append((path, "completed v3 weighted target-parcellation receipt"))
            continue
        if filename_kind is not None:
            evidence.append((path, f"malformed {filename_kind}"))
    return evidence


def _preflight_rebase(subject_root: Path) -> None:
    evidence = _sealed_weighted_evidence(subject_root)
    if not evidence:
        return
    first_path, first_kind = evidence[0]
    relative = first_path.relative_to(subject_root).as_posix()
    raise SealedWeightedEvidenceError(
        f"{_REFUSAL_MESSAGE} Detected {first_kind} at {relative}; "
        f"sealed_artifacts={len(evidence)}."
    )


def _operational_manifests(subject_root: Path) -> list[Path]:
    patterns = (
        "fsl_tract/targets/*",
        "fsl_tract/**/output_seeds.txt",
        "fsl_tract/**/*manifest.tsv",
        "fsl_tract/**/*manifest.json",
        "mrtrix_tract_st/**/*map.tsv",
        "mrtrix_tract_st/**/*manifest.tsv",
        "mrtrix_tract_st/**/*provenance.json",
        "mrtrix_tract_ct/**/*map.tsv",
        "mrtrix_tract_ct/**/*manifest.tsv",
        "mrtrix_tract_ct/**/*provenance.json",
        "target_parcellation/**/target_manifest.tsv",
        "target_parcellation/**/target_parcellation_provenance.json",
    )
    return sorted(
        {
            path
            for pattern in patterns
            for path in subject_root.glob(pattern)
            if path.is_file()
        }
    )


def _old_subject_roots(text: str, subject: str) -> set[str]:
    escaped_subject = re.escape(subject)
    pattern = re.compile(
        rf"/[^\s\"']*?/output/{escaped_subject}(?=/|\s|$)"
    )
    return {match.group(0) for match in pattern.finditer(text)}


def _atomic_write(path: Path, text: str) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    temporary = path.with_name(f".{path.name}.neurosnake-rebase-{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def rebase_subject_manifests(subject_root: Path) -> tuple[int, int, set[str]]:
    subject_root = subject_root.absolute()
    if not subject_root.is_dir():
        raise FileNotFoundError(f"subject root not found: {subject_root}")

    # The scan is deliberately complete and read-only. No operational manifest
    # is rewritten until every current sealed evidence schema has been ruled out.
    _preflight_rebase(subject_root)

    subject = subject_root.name
    current_root = str(subject_root)
    changed_files = 0
    replacements = 0
    replaced_roots: set[str] = set()

    for path in _operational_manifests(subject_root):
        try:
            original = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"operational manifest is not UTF-8 text: {path}") from exc

        rendered = original
        for old_root in sorted(_old_subject_roots(original, subject), key=len, reverse=True):
            if old_root == current_root:
                continue
            count = rendered.count(old_root)
            if count:
                rendered = rendered.replace(old_root, current_root)
                replacements += count
                replaced_roots.add(old_root)

        if rendered != original:
            _atomic_write(path, rendered)
            changed_files += 1

    return changed_files, replacements, replaced_roots


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subject-root",
        required=True,
        type=Path,
        help="Current scratch output/<subject> directory",
    )
    args = parser.parse_args()

    try:
        files, replacements, old_roots = rebase_subject_manifests(args.subject_root)
    except SealedWeightedEvidenceError as exc:
        print(f"NEUROSNAKE_SEEDED_PATH_REBASE_REFUSED: {exc}", file=sys.stderr)
        return 2
    roots = ",".join(sorted(old_roots)) if old_roots else "none"
    print(
        "NEUROSNAKE_SEEDED_PATH_REBASE "
        f"subject={args.subject_root.name} files={files} "
        f"replacements={replacements} old_roots={roots}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
