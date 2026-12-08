"""Validated selection and sealed provenance for atomic P3 bundles."""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shlex
import tempfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .stochastic import mrtrix_rng_record


MAP_DESCRIPTORS = {
    "unit": "unit_hit_over_attempts",
    "path_length": "first_hit_arc_sum_over_attempts_mm",
}
SUPPORTED_SCHEMAS = {
    "p3-production-analysis.result.v2",
    "p3-production-analysis.result.v3",
}
P3_BUNDLE_SEAL_SCHEMA = "neurosnake.p3-bundle-seal.v1"
P3_BUNDLE_SEAL_FILENAME = "p3_bundle_seal.json"
P3_POLICY = "P3-native-union-stop-unidirectional"
P3_PROFILE = "p3_native_union_stop"
P3_BOUNDARY_MISMATCH_FRACTION_MAX = 0.001
P3_FROZEN_TARGET_IDS = [
    "motor",
    "occipital",
    "parietal",
    "prefrontal",
    "premotor",
    "somatosensory",
    "temporal",
]
P3_IMPLEMENTATION_PATHS = [
    "p3prod/__init__.py",
    "p3prod/analysis.py",
    "p3prod/cli.py",
    "p3prod/constants.py",
    "p3prod/ledger.py",
    "p3prod/masks.py",
    "p3prod/output.py",
    "p3prod/streaming.py",
]
P3_ANALYSIS_PARAMETERS = {
    "max_voxel_step": 0.25,
    "tracking_step_mm": 0.5,
    "seed_vertex_tolerance_mm": 0.001,
    "seed_mask_boundary_tolerance_mm": 0.0001,
    "seed_mask_membership_rule": "nearest-active-or-closed-voxel-support",
    "seed_mask_boundary_tie_rule": (
        "minimum-support-distance-then-centre-distance-then-lexicographic"
    ),
    "core_tie_tolerance_mm": 1.0e-9,
    "first_hit_overlap_allocation": "fractional_1_over_k",
    "nearest_core_rule": "nearest_nonoverlap_target_voxel_centre_world_mm",
    "nearest_core_tie_rule": "declared_target_order",
    "wta_tie_rule": "explicit_tie_state",
    "wta_tie_tolerance": 0.0,
    "mask_binarization": "nonzero",
    "no_smoothing": True,
    "no_endpoint_seed_attribution": True,
    "no_posthoc_minimum_length_derivation": True,
}
P3_TCKGEN_PARAMETERS = {
    "algorithm": "iFOD2",
    "spv": 5000,
    "threads": 18,
    "step": 0.5,
    "angle": 45,
    "minlength": 10,
    "maxlength": 200,
    "cutoff": 0.05,
}


def p3_tckgen_argv_token(name, observed=None):
    """Canonical tckgen argv token for a frozen P3 parameter.

    Typed config resolution may turn ``45`` into ``45.0``; the sealed command
    history must stay byte-identical to the contract, so emit the contract's
    own spelling. A numerically different ``observed`` still fails closed.
    """
    expected = P3_TCKGEN_PARAMETERS[name]
    if observed is not None and observed != expected:
        raise ValueError(
            f"P3 tckgen {name}={observed!r} differs from the frozen contract {expected!r}"
        )
    return str(expected)


# cluster/job.sh gives Snakemake ``cpus - 2`` cores when ``cpus > 4``.
P3_CLUSTER_CPU_RESERVE = 2


def p3_tckgen_thread_guard():
    """Shell statement for a P3 tckgen rule; expects ``p3_granted_threads`` set to ``{threads}``."""
    expected = P3_TCKGEN_PARAMETERS["threads"]
    return (
        f'if [ "$p3_granted_threads" -ne {expected} ]; then '
        f'echo "P3 tckgen needs exactly {expected} threads but Snakemake granted '
        f'$p3_granted_threads; run with --cores >= {expected} '
        f'(cluster: --cpus >= {expected + P3_CLUSTER_CPU_RESERVE})" >&2; exit 1; fi'
    )


def p3_tckgen_cores_error(granted):
    """Refusal line when ``granted`` cores cannot run the frozen tckgen thread count."""
    expected = P3_TCKGEN_PARAMETERS["threads"]
    if granted >= expected:
        return None
    return (
        f"P3 tckgen needs exactly {expected} threads but Snakemake granted {granted}; "
        f"run with --cores >= {expected} (cluster: --cpus >= {expected + P3_CLUSTER_CPU_RESERVE})"
    )


def p3_tckgen_threads_required(config):
    """Frozen tckgen thread count when the mapping runs the native P3 profile with MRtrix, else None."""
    tckgen = config.get("tckgen") or {}
    if str(tckgen.get("profile", "legacy_act")).strip().lower() != "p3_native_union_stop":
        return None
    engines = (config.get("WTA_tractography") or {}).get("engines") or {}
    mrtrix = engines.get("mrtrix")
    enabled = mrtrix is True or (isinstance(mrtrix, dict) and mrtrix.get("enabled", True))
    return P3_TCKGEN_PARAMETERS["threads"] if enabled else None


P3_TCKGEN_MECHANICS = {
    "tckgen_early_exit": False,
    "seed_unidirectional": True,
    "include_union": True,
    "stop_at_include": True,
    "exclude_midline": True,
    "act": False,
    "backtrack": False,
    "sift2": False,
}

# The traversal producer is a SEPARATE contract, deliberately not a relaxation
# of the P3 one. P3's frozen mechanics are what make every retained P3 seal
# trustworthy, so admitting untruncated tracking by loosening that validation
# would silently weaken existing evidence. Each route validates against its own.
#
# Traversal answers the ProbtrackX question -- which targets did this path
# cross -- so it must not stop at the first target and must keep both arms.
# `-include` is also dropped: with no stop it would not change the numerators
# but would discard paths reaching no current target, making later re-targeting
# impossible.
TRAVERSAL_POLICY = "traversal-bidirectional-no-stop"
TRAVERSAL_TCKGEN_MECHANICS = {
    "tckgen_early_exit": False,
    "seed_unidirectional": False,
    "include_union": False,
    "stop_at_include": False,
    "exclude_midline": True,
    "act": False,
    "backtrack": False,
    "sift2": False,
}
TRAVERSAL_STOCHASTIC_CONTROL = {
    "mode": "scientific_ensemble",
    "master_seed": 20260807,
    "replicate_id": "r01",
    "scientific_run_id": "neurosnake-traversal-v1",
}
TRAVERSAL_RNG_STAGE = "traversal_tckgen"


def traversal_rng_record(
    *, subject: str, hemisphere: str, registration_backend: str, threads: int
) -> dict[str, object]:
    """Derive the frozen per-cell MRtrix seed and provenance record."""

    return traversal_rng_record_for_replicate(
        subject=subject,
        hemisphere=hemisphere,
        registration_backend=registration_backend,
        replicate_id=TRAVERSAL_STOCHASTIC_CONTROL["replicate_id"],
        threads=threads,
    )


def traversal_rng_record_for_replicate(
    *,
    subject: str,
    hemisphere: str,
    registration_backend: str,
    replicate_id: str,
    threads: int,
    control: Mapping[str, object] | None = None,
    stage: str = TRAVERSAL_RNG_STAGE,
) -> dict[str, object]:
    """Derive one controlled traversal replicate without changing its seed family.

    The r01 replicate is the default through :func:`traversal_rng_record`.
    New replicate labels vary only ``replicate_id``; the master seed,
    scientific run identifier, stage, and cell context remain the r01 values.
    This keeps r01/r02/r03 a single controlled stochastic ensemble.
    """

    if not all(
        re.fullmatch(r"[A-Za-z0-9._-]+", value or "")
        for value in (subject, hemisphere, registration_backend, replicate_id)
    ):
        raise ValueError("traversal RNG identity fields must be safe non-empty tokens")
    control = {
        **(TRAVERSAL_STOCHASTIC_CONTROL if control is None else control),
        "replicate_id": replicate_id,
    }
    return mrtrix_rng_record(
        {"stochastic_control": control},
        stage,
        {
            "subject": subject,
            "hemisphere": hemisphere,
            "registration_backend": registration_backend,
        },
        threads=threads,
    )


# Identical to the P3 parameters except for minlength. Geometry QC measured the
# nearest seed-to-target distance at 1.25-1.77 mm, so P3's 10 mm minimum is not
# an inert storage optimisation -- it discards genuinely admissible short paths
# and must not carry over to a route that is meant to be ProbtrackX-comparable.
def build_traversal_tckgen_argv(
    *,
    fod: str,
    output_tck: str,
    output_seeds: str,
    seed_mask: str,
    exclude_mask: str,
    threads: int,
    parameters: dict | None = None,
) -> tuple[str, ...]:
    """Build the one canonical traversal tckgen command.

    Traversal is defined as much by what it omits as by what it sets. There is
    no ``-stop``, so a path is not truncated at its first target; no
    ``-include``, so paths reaching no current target are still retained and
    later re-targeting stays possible; and no ``-seed_unidirectional``, so both
    arms exist. Those three absences are what make the output comparable with
    ProbtrackX classification.

    Kept as a single builder deliberately: the CPU-backend defect earlier in
    this project arose because a command was constructed in one place and
    re-derived in another, and the two silently disagreed.
    """

    values = dict(parameters or TRAVERSAL_TCKGEN_PARAMETERS)
    if not isinstance(threads, int) or threads < 0:
        raise ValueError(f"thread count must be a non-negative integer, got {threads!r}")
    for name in ("algorithm", "spv", "step", "angle", "minlength", "maxlength", "cutoff"):
        if name not in values:
            raise ValueError(f"traversal parameters are missing {name!r}")

    return (
        "tckgen",
        str(fod),
        str(output_tck),
        "-algorithm",
        str(values["algorithm"]),
        "-seed_random_per_voxel",
        str(seed_mask),
        str(values["spv"]),
        "-output_seeds",
        str(output_seeds),
        "-exclude",
        str(exclude_mask),
        "-step",
        str(values["step"]),
        "-angle",
        str(values["angle"]),
        "-minlength",
        str(values["minlength"]),
        "-maxlength",
        str(values["maxlength"]),
        "-cutoff",
        str(values["cutoff"]),
        # No global cap: per-voxel seeding is what bounds the run, and a cap
        # would silently truncate the sample in a way that is not recoverable.
        "-select",
        "0",
        "-config",
        "TckgenEarlyExit",
        "0",
        "-nthreads",
        str(threads),
    )


TRAVERSAL_TCKGEN_PARAMETERS = {
    "algorithm": "iFOD2",
    "spv": 5000,
    "threads": 18,
    "step": 0.5,
    "angle": 45,
    "minlength": 0,
    "maxlength": 200,
    "cutoff": 0.05,
}


def traversal_tckgen_parameters(
    *, starts_per_voxel: int | None = None, threads: int | None = None
) -> dict:
    """Return a copy of the traversal parameters with only these overrides."""

    values = dict(TRAVERSAL_TCKGEN_PARAMETERS)
    for name, value, field in (
        ("spv", starts_per_voxel, "starts per voxel"),
        ("threads", threads, "thread count"),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{field} must be a positive integer, got {value!r}")
        values[name] = value
    return values


_SUMMARY_INTEGRITY_FLAGS = {
    "accepted_counts_within_attempt_contract": True,
    "accepted_seed_voxel_counts_conserve_track_count": True,
    "per_seed_primary_mass_within_accepted_counts": True,
    "fractional_primary_mass_conserved": True,
    "all_recorded_seeds_resolved_to_active_closed_mask_support": True,
}
_TCK_HISTORY_RE = re.compile(r"\s+\(version=[^)]+\)\s*$")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SAFE_TARGET_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_TCKINFO_PROPERTY_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_ ]*:\s*")


def _target_map_manifest(target_id: str) -> dict[str, str]:
    return {
        "unit_hit_over_attempts": f"{target_id}.unit_hit_over_attempts.nii.gz",
        "first_hit_arc_sum_over_attempts_mm": (
            f"{target_id}.first_hit_arc_sum_over_attempts_mm.nii.gz"
        ),
        "conditional_proportion": f"{target_id}.conditional_proportion.nii.gz",
        "nearest_core_unit_hit_over_attempts": (
            f"{target_id}.nearest_core_unit_hit_over_attempts.nii.gz"
        ),
        "nearest_core_arc_sum_over_attempts_mm": (
            f"{target_id}.nearest_core_arc_sum_over_attempts_mm.nii.gz"
        ),
    }


def _expected_source_roles(contract: Mapping[str, object]) -> list[str]:
    target_ids = contract.get("target_ids")
    if not isinstance(target_ids, list):
        raise ValueError("P3 producer contract target IDs are invalid.")
    return [
        "fod",
        "seed_mif",
        "seed_mask_nifti",
        "union_target_mif",
        "midline_mif",
        "midline_nifti",
        "tck",
        "tck_stats",
        "output_seeds",
        "producer_attestation",
        "postanalysis_attestation",
        *(f"target:{target_id}" for target_id in target_ids),
    ]


def _expected_postanalysis_paths(target_ids: Sequence[str]) -> list[str]:
    paths = {
        "summary.json",
        "seed_maps.npz",
        "accepted_counts.nii.gz",
        "accepted_over_attempts.nii.gz",
        "nohit_state.nii.gz",
        "wta_tie_state.nii.gz",
        "wta_labels.nii.gz",
    }
    for target_id in target_ids:
        paths.update(_target_map_manifest(target_id).values())
    return sorted(paths)


def sha256_file(path: str | Path) -> str:
    """Return a lowercase SHA-256 for one regular, non-symlink file."""

    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"P3 provenance requires a regular non-symlink file: {candidate}")
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_record(path: str | Path, *, role: str | None = None) -> dict[str, object]:
    candidate = Path(path)
    resolved = candidate.resolve(strict=True)
    if candidate.is_symlink() or resolved.is_symlink() or not resolved.is_file():
        raise ValueError(f"P3 provenance input is not a regular file: {candidate}")
    record: dict[str, object] = {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }
    if role is not None:
        record["role"] = str(role)
    return record


def _directory_file_ledger(root: str | Path) -> list[dict[str, object]]:
    base = Path(root).resolve(strict=True)
    if not base.is_dir() or Path(root).is_symlink():
        raise ValueError(f"P3 bundle must be a real directory: {root}")
    ledger = []
    for candidate in sorted(base.rglob("*")):
        if candidate.name == ".snakemake_timestamp":
            continue
        if candidate.is_symlink():
            raise ValueError(f"P3 bundle must not contain symlinks: {candidate}")
        if not candidate.is_file():
            continue
        ledger.append(
            {
                "path": candidate.relative_to(base).as_posix(),
                "size_bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )
    if not ledger:
        raise ValueError(f"P3 bundle contains no regular files: {base}")
    return ledger


def _implementation_ledger(root: str | Path) -> list[dict[str, object]]:
    base = Path(root).resolve(strict=True)
    package = base / "p3prod"
    if not package.is_dir() or package.is_symlink():
        raise ValueError(f"P3 implementation package is absent: {package}")
    ledger = []
    for candidate in sorted(package.rglob("*.py")):
        if candidate.is_symlink() or not candidate.is_file():
            raise ValueError(
                f"P3 implementation must contain regular Python files: {candidate}"
            )
        ledger.append(
            {
                "path": candidate.relative_to(base).as_posix(),
                "size_bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )
    if not ledger:
        raise ValueError(f"P3 implementation ledger is empty: {package}")
    if [str(record["path"]) for record in ledger] != P3_IMPLEMENTATION_PATHS:
        raise ValueError("P3 implementation module inventory differs from schema v1.")
    return ledger


def _load_json_object(path: str | Path, *, context: str) -> dict[str, object]:
    candidate = Path(path)
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {context}: {candidate}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object: {candidate}")
    return value


def _atomic_json_dump(path: str | Path, value: Mapping[str, object]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _parse_tckinfo_count(path: str | Path) -> int:
    values = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\s*count:\s*(\d+)\s*", line)
        if match is not None:
            values.append(int(match.group(1)))
    if len(values) != 1:
        raise ValueError(f"Native P3 audit has no unique tckinfo count: {path}")
    return values[0]


def _command_histories_from_text(
    text: str,
    *,
    context: str,
) -> list[list[str]]:
    """Parse raw TCK and pretty-printed ``tckinfo`` history formats.

    Raw MRtrix headers repeat the ``command_history:`` key. ``tckinfo``
    renders the first command beside an indented property name and subsequent
    commands as equally indented continuation lines. Both representations are
    evidence, so ambiguity is rejected by callers rather than silently taking
    the first or last command.
    """

    raw_histories: list[str] = []
    reading_pretty_history = False
    for line in text.splitlines():
        match = re.match(r"^\s*command_history:\s*(.+?)\s*$", line)
        if match is not None:
            raw_histories.append(match.group(1))
            reading_pretty_history = True
            continue
        if not reading_pretty_history:
            continue
        stripped = line.strip()
        if (
            not stripped
            or _TCKINFO_PROPERTY_RE.match(line) is not None
            or stripped.startswith("*")
            or stripped.startswith("Tracks file:")
        ):
            reading_pretty_history = False
            continue
        if line[:1].isspace():
            raw_histories.append(stripped)
            continue
        reading_pretty_history = False

    histories: list[list[str]] = []
    for raw_history in raw_histories:
        command = _TCK_HISTORY_RE.sub("", raw_history)
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            raise ValueError(f"Invalid command_history in {context}.") from exc
        if not argv:
            raise ValueError(f"Empty command_history in {context}.")
        histories.append(argv)
    if not histories:
        raise ValueError(f"{context} contains no command_history evidence.")
    return histories


def _read_tck_header(path: str | Path) -> str:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"P3 tractogram is not a regular file: {candidate}")
    header = bytearray()
    found_end = False
    with candidate.open("rb") as handle:
        while len(header) <= 16 * 1024 * 1024:
            line = handle.readline()
            if not line:
                break
            header.extend(line)
            if line.rstrip(b"\r\n") == b"END":
                found_end = True
                break
    if not found_end:
        raise ValueError(f"P3 tractogram lacks a bounded MRtrix header: {candidate}")
    return header.decode("utf-8", errors="strict")


def _command_histories_from_tck(path: str | Path) -> list[list[str]]:
    candidate = Path(path)
    return _command_histories_from_text(
        _read_tck_header(candidate),
        context=f"TCK header {candidate}",
    )


def _command_histories_from_stats(path: str | Path) -> list[list[str]]:
    candidate = Path(path)
    return _command_histories_from_text(
        Path(path).read_text(encoding="utf-8"),
        context=f"tckinfo record {candidate}",
    )


def _parse_tck_header_count(path: str | Path) -> int:
    values = []
    for line in _read_tck_header(path).splitlines():
        match = re.fullmatch(r"\s*count:\s*(\d+)\s*", line)
        if match is not None:
            values.append(int(match.group(1)))
    if len(values) != 1:
        raise ValueError(f"P3 audit TCK has no unique header count: {path}")
    return values[0]


def _validated_argv(value: object, *, context: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(token, str) and token for token in value)
    ):
        raise ValueError(f"{context} must be a non-empty string argv list.")
    return value


def _validate_producer_contract(contract: Mapping[str, object]) -> None:
    expected_keys = {
        "profile",
        "policy",
        "mode",
        "mode_suffix",
        "command_cwd",
        "artifact_identity",
        "tractography_type",
        "target_contract",
        "target_ids",
        "connectivity_weighting",
        "tckgen_parameters",
        "tckgen_mechanics",
        "stochastic_control",
        "native_audit_threads",
        "expected_tckgen_argv",
        "expected_native_audit_argv",
    }
    if set(contract) != expected_keys:
        raise ValueError("P3 producer contract has an incompatible schema.")
    command_cwd = contract.get("command_cwd")
    if (
        not isinstance(command_cwd, str)
        or not Path(command_cwd).is_absolute()
        or os.path.normpath(command_cwd) != command_cwd
    ):
        raise ValueError("P3 producer contract command_cwd is not canonical absolute.")
    artifact_identity = contract.get("artifact_identity")
    if (
        not isinstance(artifact_identity, dict)
        or set(artifact_identity) != {
            "subject",
            "hemisphere",
            "registration_backend",
        }
        or artifact_identity.get("hemisphere") not in {"left", "right"}
        or any(
            not isinstance(artifact_identity.get(key), str)
            or not artifact_identity[key]
            or _SAFE_TARGET_RE.fullmatch(artifact_identity[key]) is None
            for key in ("subject", "registration_backend")
        )
    ):
        raise ValueError("P3 producer artifact identity is invalid.")
    exact = {
        "profile": P3_PROFILE,
        "policy": P3_POLICY,
        "mode": "competitive",
    }
    deviations = [key for key, value in exact.items() if contract.get(key) != value]
    if deviations:
        raise ValueError(
            "P3 producer contract has incompatible identity fields: "
            + ", ".join(deviations)
        )
    tr_type = contract.get("tractography_type")
    if tr_type not in {"st", "ct"}:
        raise ValueError("P3 producer contract requires tractography_type st or ct.")
    expected_target_contract = "frozen-thalamus" if tr_type == "st" else "dynamic"
    if contract.get("target_contract") != expected_target_contract:
        raise ValueError("P3 producer target contract differs from its ST/CT identity.")
    target_ids = contract.get("target_ids")
    if (
        not isinstance(target_ids, list)
        or len(target_ids) < 1
        or len(set(target_ids)) != len(target_ids)
        or not all(
            isinstance(target_id, str)
            and _SAFE_TARGET_RE.fullmatch(target_id) is not None
            for target_id in target_ids
        )
    ):
        raise ValueError("P3 producer contract requires safe, unique ordered targets.")
    if tr_type == "st" and target_ids != P3_FROZEN_TARGET_IDS:
        raise ValueError("P3 ST producer does not use the frozen thalamus target order.")
    weighting = contract.get("connectivity_weighting")
    if weighting not in {"unit", "path_length"}:
        raise ValueError("P3 producer contract has an invalid connectivity weighting.")
    mode_suffix = contract.get("mode_suffix")
    if not isinstance(mode_suffix, str):
        raise ValueError("P3 producer contract lacks its exact mode suffix.")
    if mode_suffix != f"_competitive_weight-{weighting}":
        raise ValueError("P3 producer weighting and mode suffix identities differ.")
    if contract.get("tckgen_parameters") != P3_TCKGEN_PARAMETERS:
        raise ValueError("P3 producer tckgen parameters differ from the frozen contract.")
    if contract.get("tckgen_mechanics") != P3_TCKGEN_MECHANICS:
        raise ValueError("P3 producer mechanics differ from native-union-stop.")
    stochastic = contract.get("stochastic_control")
    expected_stochastic_keys = {
        "contract_version",
        "backend",
        "stage",
        "state",
        "mode",
        "scientific_run_id",
        "master_seed",
        "replicate_id",
        "context",
        "stage_seed",
        "seed_derivation_sha256",
        "seed_derivation_fields",
        "threads",
        "bitwise_replay_guaranteed",
        "thread_backend_limitation",
    }
    expected_stage = (
        "tckgen_single_target_mrtrix_st_competitive_weighted"
        if tr_type == "st"
        else "tckgen_composite_mrtrix_ct_competitive_weighted"
    )
    if (
        not isinstance(stochastic, dict)
        or set(stochastic) != expected_stochastic_keys
        or stochastic.get("contract_version") != "1"
        or stochastic.get("backend") != "mrtrix"
        or stochastic.get("stage") != expected_stage
        or stochastic.get("state") not in {"controlled", "explicitly_uncontrolled"}
        or stochastic.get("threads") != P3_TCKGEN_PARAMETERS["threads"]
        or stochastic.get("bitwise_replay_guaranteed") is not False
    ):
        raise ValueError("P3 producer stochastic-control identity is incompatible.")
    stochastic_config = {
        "stochastic_control": {
            "mode": stochastic["mode"],
            "master_seed": stochastic["master_seed"],
            "replicate_id": stochastic["replicate_id"],
            "scientific_run_id": stochastic["scientific_run_id"],
        }
    }
    try:
        reconstructed_stochastic = mrtrix_rng_record(
            stochastic_config,
            expected_stage,
            stochastic["context"],
            threads=P3_TCKGEN_PARAMETERS["threads"],
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("P3 producer stochastic-control record is invalid.") from exc
    if stochastic != reconstructed_stochastic:
        raise ValueError("P3 producer stochastic-control derivation is invalid.")
    audit_threads = contract.get("native_audit_threads")
    if (
        isinstance(audit_threads, bool)
        or not isinstance(audit_threads, int)
        or audit_threads <= 0
    ):
        raise ValueError("P3 producer contract requires positive native audit threads.")
    argv = _validated_argv(
        contract.get("expected_tckgen_argv"),
        context="P3 expected tckgen command",
    )
    if argv[0] != "tckgen":
        raise ValueError("P3 producer command must be generated directly by tckgen.")
    forbidden = {"-act", "-backtrack"}
    required_tokens = {
        "-seed_random_per_voxel",
        "-output_seeds",
        "-seed_unidirectional",
        "-include",
        "-stop",
        "-exclude",
        "-config",
        "TckgenEarlyExit",
        "0",
    }
    if forbidden.intersection(argv) or not required_tokens.issubset(argv):
        raise ValueError("P3 producer argv does not encode native-union-stop mechanics.")
    audit_argv = contract.get("expected_native_audit_argv")
    if not isinstance(audit_argv, dict) or set(audit_argv) != {
        "union_traversal",
        "midline_avoidance",
    }:
        raise ValueError("P3 producer contract lacks both exact native audit commands.")
    for name, expected_selection in (
        ("union_traversal", "-exclude"),
        ("midline_avoidance", "-include"),
    ):
        audit = _validated_argv(
            audit_argv[name],
            context=f"P3 expected {name} audit command",
        )
        if audit[0] != "tckedit" or audit.count(expected_selection) != 1:
            raise ValueError(f"P3 expected {name} audit command is incompatible.")


def _validate_exact_tckgen_argv_binding(
    contract: Mapping[str, object],
    source_paths: Mapping[str, str],
) -> list[str]:
    required_roles = {
        "fod",
        "seed_mif",
        "union_target_mif",
        "midline_mif",
        "tck",
        "output_seeds",
    }
    missing = sorted(required_roles - set(source_paths))
    if missing:
        raise ValueError(f"P3 selected inputs lack tckgen roles: {missing}")
    argv = _validated_argv(
        contract.get("expected_tckgen_argv"),
        context="P3 expected tckgen command",
    )
    if len(argv) != 32:
        raise ValueError("P3 expected tckgen argv has an incompatible exact shape.")

    def bind(position: int, role: str) -> str:
        token = argv[position]
        command_path = token if os.path.isabs(token) else os.path.join(
            str(contract["command_cwd"]), token
        )
        if os.path.normpath(command_path) != source_paths[role]:
            raise ValueError(
                f"P3 expected tckgen argv path does not bind selected role {role!r}."
            )
        return token

    parameters = P3_TCKGEN_PARAMETERS
    expected = [
        "tckgen",
        bind(1, "fod"),
        bind(2, "tck"),
        "-algorithm",
        str(parameters["algorithm"]),
        "-seed_random_per_voxel",
        bind(6, "seed_mif"),
        str(parameters["spv"]),
        "-output_seeds",
        bind(9, "output_seeds"),
        "-step",
        str(parameters["step"]),
        "-angle",
        str(parameters["angle"]),
        "-minlength",
        str(parameters["minlength"]),
        "-maxlength",
        str(parameters["maxlength"]),
        "-cutoff",
        str(parameters["cutoff"]),
        "-nthreads",
        str(parameters["threads"]),
        "-config",
        "TckgenEarlyExit",
        "0",
        "-seed_unidirectional",
        "-include",
        bind(27, "union_target_mif"),
        "-stop",
        "-exclude",
        bind(30, "midline_mif"),
        "-force",
    ]
    if contract.get("expected_tckgen_argv") != expected:
        raise ValueError("P3 expected tckgen argv differs from its selected inputs.")
    return expected


def _validate_exact_audit_argv_binding(
    *,
    contract: Mapping[str, object],
    name: str,
    source_tck_path: str,
    audit_tck_path: str,
    selection_mask_path: str,
) -> list[str]:
    selection = "-exclude" if name == "union_traversal" else "-include"
    commands = contract["expected_native_audit_argv"]
    if not isinstance(commands, dict):
        raise ValueError("P3 expected native audit command mapping is absent.")
    argv = _validated_argv(
        commands.get(name),
        context=f"P3 expected {name} audit command",
    )
    if len(argv) != 8:
        raise ValueError(f"P3 expected {name} argv has an incompatible exact shape.")

    def bind(position: int, expected_path: str, role: str) -> str:
        token = argv[position]
        command_path = token if os.path.isabs(token) else os.path.join(
            str(contract["command_cwd"]), token
        )
        if os.path.normpath(command_path) != expected_path:
            raise ValueError(
                f"P3 expected {name} argv path does not bind {role}."
            )
        return token

    expected = [
        "tckedit",
        bind(1, source_tck_path, "the selected source TCK"),
        bind(2, audit_tck_path, "the audit TCK record"),
        selection,
        bind(4, selection_mask_path, "the selected audit mask"),
        "-nthreads",
        str(contract["native_audit_threads"]),
        "-force",
    ]
    if commands.get(name) != expected:
        raise ValueError(f"P3 expected {name} argv differs from its exact inputs.")
    return expected


def _validate_summary_for_seal(
    summary: Mapping[str, object],
    *,
    contract: Mapping[str, object],
    source_records: Sequence[Mapping[str, object]],
) -> None:
    tr_type = contract["tractography_type"]
    expected_schema = (
        "p3-production-analysis.result.v2"
        if tr_type == "st"
        else "p3-production-analysis.result.v3"
    )
    expected_target_contract = "frozen-thalamus" if tr_type == "st" else "dynamic"
    if summary.get("schema_version") != expected_schema:
        raise ValueError("P3 summary schema differs from its ST/CT producer contract.")
    if summary.get("target_contract") != expected_target_contract:
        raise ValueError("P3 summary target contract differs from its producer contract.")
    if summary.get("policy") != P3_POLICY:
        raise ValueError("P3 summary does not declare the native-union-stop policy.")
    if summary.get("target_ids") != contract.get("target_ids"):
        raise ValueError("P3 summary target IDs differ from its producer contract.")
    if summary.get("starts_per_declared_seed_voxel") != 5000:
        raise ValueError("P3 summary attempt count differs from the frozen contract.")
    if summary.get("parameters") != P3_ANALYSIS_PARAMETERS:
        raise ValueError("P3 postanalysis parameters differ from the frozen contract.")

    track_count = summary.get("track_count")
    if isinstance(track_count, bool) or not isinstance(track_count, int) or track_count <= 0:
        raise ValueError("Current P3 seals require a positive integer track count.")
    integrity = summary.get("integrity")
    if not isinstance(integrity, dict):
        raise ValueError("P3 summary integrity report is absent.")
    for key, expected in _SUMMARY_INTEGRITY_FLAGS.items():
        if integrity.get(key) is not expected:
            raise ValueError(f"P3 summary integrity flag failed: {key}")
    if integrity.get("accepted_count_total") != track_count:
        raise ValueError("P3 accepted-count integrity differs from track_count.")
    diagnostics = summary.get("p3_diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError("P3 summary diagnostics are absent.")

    def diagnostic_count(key: str) -> int:
        value = diagnostics.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            or value > track_count
        ):
            raise ValueError(f"P3 diagnostic count is invalid: {key}")
        return value

    def diagnostic_fraction(key: str, expected: float) -> float:
        value = diagnostics.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
            or not math.isclose(
                float(value),
                expected,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        ):
            raise ValueError(f"P3 diagnostic count/fraction arithmetic differs: {key}")
        return float(value)

    union_count = diagnostic_count("union_hit_count")
    midline_count = diagnostic_count("midline_any_count")
    core_count = diagnostic_count("core_valid_count")
    midline_before_union = diagnostic_count("midline_before_union_count")
    if midline_before_union > midline_count:
        raise ValueError("P3 midline-before-union count exceeds all midline hits.")
    if core_count > union_count or core_count > track_count - midline_before_union:
        raise ValueError("P3 core-valid count violates union/midline set invariants.")
    fractional_primary_mass = integrity.get("fractional_primary_mass")
    if (
        isinstance(fractional_primary_mass, bool)
        or not isinstance(fractional_primary_mass, (int, float))
        or not math.isfinite(float(fractional_primary_mass))
        or not math.isclose(
            float(fractional_primary_mass),
            float(core_count),
            rel_tol=0.0,
            abs_tol=1.0e-8,
        )
    ):
        raise ValueError("P3 fractional primary mass differs from core-valid count.")
    union_fraction = diagnostic_fraction(
        "union_traversal_fraction", union_count / float(track_count)
    )
    midline_fraction = diagnostic_fraction(
        "midline_avoidance_fraction",
        (track_count - midline_count) / float(track_count),
    )
    diagnostic_fraction("core_invariant_fraction", core_count / float(track_count))
    boundary_mismatch = max(1.0 - union_fraction, 1.0 - midline_fraction)
    if boundary_mismatch > P3_BOUNDARY_MISMATCH_FRACTION_MAX and not math.isclose(
        boundary_mismatch,
        P3_BOUNDARY_MISMATCH_FRACTION_MAX,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError(
            "P3 independent-NIfTI boundary mismatch exceeds the frozen 0.001 gate."
        )

    target_ids = contract.get("target_ids")
    if not isinstance(target_ids, list):
        raise ValueError("P3 producer contract target IDs are invalid.")
    output_manifest = summary.get("output_manifest")
    if not isinstance(output_manifest, dict) or set(output_manifest) != {
        "npz",
        "target_maps",
        "state_maps",
    }:
        raise ValueError("P3 summary output manifest is absent or incompatible.")
    if output_manifest.get("npz") != "seed_maps.npz":
        raise ValueError("P3 summary NPZ path is not canonical.")
    expected_target_maps = {
        target_id: _target_map_manifest(target_id)
        for target_id in target_ids
    }
    if output_manifest.get("target_maps") != expected_target_maps:
        raise ValueError("P3 summary target-map manifest is not canonical.")
    expected_labels = {
        "-1": "tie",
        "0": "no_hit",
        **{
            str(index): target_id
            for index, target_id in enumerate(target_ids, start=1)
        },
    }
    if output_manifest.get("state_maps") != {
        "accepted_counts": "accepted_counts.nii.gz",
        "accepted_over_attempts": "accepted_over_attempts.nii.gz",
        "nohit": "nohit_state.nii.gz",
        "tie": "wta_tie_state.nii.gz",
        "wta": "wta_labels.nii.gz",
        "wta_nifti_labels": expected_labels,
    }:
        raise ValueError("P3 summary state-map manifest is not canonical.")

    by_role = {str(record.get("role")): record for record in source_records}
    input_paths = summary.get("input_paths")
    if not isinstance(input_paths, dict):
        raise ValueError("P3 summary input_paths are absent.")

    def recorded_path(role: str) -> str:
        record = by_role.get(role)
        if record is None or not isinstance(record.get("path"), str):
            raise ValueError(f"P3 selected-input ledger lacks role {role!r}.")
        return str(record["path"])

    scalar_roles = {
        "tck": "tck",
        "output_seeds": "output_seeds",
        "seed_mask": "seed_mask_nifti",
        "midline_mask": "midline_nifti",
    }
    for summary_key, role in scalar_roles.items():
        observed = input_paths.get(summary_key)
        if not isinstance(observed, str) or str(Path(observed).resolve()) != recorded_path(role):
            raise ValueError(f"P3 summary input path differs from selected input: {summary_key}")
    targets = input_paths.get("targets")
    if not isinstance(targets, dict) or not isinstance(target_ids, list):
        raise ValueError("P3 summary target input paths are invalid.")
    if list(targets) != target_ids:
        raise ValueError("P3 summary target mapping order differs from its contract.")
    observed_targets = {
        target_id: (
            str(Path(path).resolve()) if isinstance(path, str) else ""
        )
        for target_id, path in targets.items()
    }
    expected_targets = {
        target_id: recorded_path(f"target:{target_id}")
        for target_id in target_ids
    }
    if observed_targets != expected_targets:
        raise ValueError("P3 summary target input paths differ from selected inputs.")
    expected_input_ledger = [
        by_role["tck"],
        by_role["output_seeds"],
        by_role["seed_mask_nifti"],
        by_role["midline_nifti"],
        *(by_role[f"target:{target_id}"] for target_id in target_ids),
    ]
    if summary.get("input_file_ledger") != expected_input_ledger:
        raise ValueError("P3 summary input-byte ledger differs from selected sources.")
    if summary.get("input_file_ledger_sha256") != _canonical_sha256(
        expected_input_ledger
    ):
        raise ValueError("P3 summary input-byte ledger digest is invalid.")


def _audit_record(
    *,
    name: str,
    tck_path: str | Path,
    info_path: str | Path,
    source_tck_path: str | Path,
    selection_mask_path: str | Path,
    expected_tckgen_argv: Sequence[str],
    expected_tckedit_argv: Sequence[str],
) -> dict[str, object]:
    predicates = {
        "union_traversal": ("native_union_traversal", "-exclude"),
        "midline_avoidance": ("native_midline_avoidance", "-include"),
    }
    if name not in predicates:
        raise ValueError(f"Unsupported P3 native audit: {name!r}")
    count = _parse_tckinfo_count(info_path)
    if count != 0:
        raise ValueError(f"P3 native audit {name} has {count} violations; expected zero.")
    header_count = _parse_tck_header_count(tck_path)
    if header_count != 0:
        raise ValueError(
            f"P3 native audit {name} TCK header has {header_count} violations; "
            "expected zero."
        )
    histories = _command_histories_from_tck(tck_path)
    expected_histories = [list(expected_tckgen_argv), list(expected_tckedit_argv)]
    if histories != expected_histories:
        raise ValueError(
            f"P3 native audit {name} was not generated by the exact sealed "
            "tckgen then tckedit commands."
        )
    predicate, selection = predicates[name]
    source_tck = _file_record(source_tck_path)
    selection_mask = _file_record(selection_mask_path)
    return {
        "predicate": predicate,
        "selection_option": selection,
        "violation_count": 0,
        "tck_header_count": 0,
        "source_tck_sha256": source_tck["sha256"],
        "selection_mask_sha256": selection_mask["sha256"],
        "command_history": {
            "producer_argv": list(expected_tckgen_argv),
            "audit_argv": list(expected_tckedit_argv),
        },
        "tck": _file_record(tck_path),
        "tckinfo": _file_record(info_path),
    }


def _validate_tckgen_attestation(
    value: object,
    *,
    contract: Mapping[str, object],
    source_records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "command_cwd",
        "stochastic_control",
        "causal_inputs",
        "input_stability",
        "result_files",
    }:
        raise ValueError("P3 tckgen attestation has an incompatible shape.")
    if (
        value.get("schema_version") != "neurosnake.p3-tckgen-attestation.v1"
        or value.get("command_cwd") != contract.get("command_cwd")
        or value.get("stochastic_control") != contract.get("stochastic_control")
    ):
        raise ValueError("P3 tckgen attestation identity differs from its contract.")
    by_role = {str(record.get("role")): record for record in source_records}
    for section, roles in (
        (
            "causal_inputs",
            ("fod", "seed_mif", "union_target_mif", "midline_mif"),
        ),
        ("result_files", ("tck", "output_seeds", "tck_stats")),
    ):
        ledger = value.get(section)
        if not isinstance(ledger, dict) or set(ledger) != {
            "files",
            "ledger_sha256",
        }:
            raise ValueError(f"P3 tckgen attestation {section} ledger is malformed.")
        try:
            expected_files = [by_role[role] for role in roles]
        except KeyError as exc:
            raise ValueError(
                f"P3 selected inputs lack attested role {exc.args[0]!r}."
            ) from exc
        if ledger.get("files") != expected_files:
            raise ValueError(f"P3 tckgen attestation {section} files are stale.")
        if ledger.get("ledger_sha256") != _canonical_sha256(expected_files):
            raise ValueError(f"P3 tckgen attestation {section} digest is invalid.")
    causal_sha256 = value["causal_inputs"]["ledger_sha256"]
    if value.get("input_stability") != {
        "pre_ledger_sha256": causal_sha256,
        "post_ledger_sha256": causal_sha256,
        "identical": True,
    }:
        raise ValueError("P3 tckgen attestation does not prove stable causal inputs.")
    return value


def _pretty_json_sha256(value: object) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_postanalysis_attestation(
    value: object,
    *,
    contract: Mapping[str, object],
    source_records: Sequence[Mapping[str, object]],
    implementation_ledger: Sequence[Mapping[str, object]],
    bundle_ledger: Sequence[Mapping[str, object]],
    audit_files: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "selected_inputs",
        "implementation",
        "input_stability",
        "postanalysis_bundle",
        "native_audit_files",
    }:
        raise ValueError("P3 postanalysis attestation has an incompatible shape.")
    if value.get("schema_version") != "neurosnake.p3-postanalysis-attestation.v1":
        raise ValueError("P3 postanalysis attestation schema is incompatible.")
    by_role = {str(record.get("role")): record for record in source_records}
    selected_roles = [
        "tck",
        "output_seeds",
        "seed_mask_nifti",
        "midline_nifti",
        "union_target_mif",
        "midline_mif",
        "producer_attestation",
        *(f"target:{target_id}" for target_id in contract["target_ids"]),
    ]
    try:
        expected_selected = [by_role[role] for role in selected_roles]
    except KeyError as exc:
        raise ValueError(
            f"P3 selected inputs lack postanalysis role {exc.args[0]!r}."
        ) from exc
    expected_sections = {
        "selected_inputs": expected_selected,
        "implementation": list(implementation_ledger),
        "postanalysis_bundle": list(bundle_ledger),
        "native_audit_files": list(audit_files),
    }
    for section, files in expected_sections.items():
        ledger = value.get(section)
        if (
            not isinstance(ledger, dict)
            or set(ledger) != {"files", "ledger_sha256"}
            or ledger.get("files") != files
            or ledger.get("ledger_sha256") != _canonical_sha256(files)
        ):
            raise ValueError(f"P3 postanalysis attestation {section} is stale.")
    selected_sha = value["selected_inputs"]["ledger_sha256"]
    implementation_sha = value["implementation"]["ledger_sha256"]
    if value.get("input_stability") != {
        "pre_selected_sha256": selected_sha,
        "post_selected_sha256": selected_sha,
        "pre_implementation_sha256": implementation_sha,
        "post_implementation_sha256": implementation_sha,
        "identical": True,
    }:
        raise ValueError("P3 postanalysis attestation does not prove stable inputs/code.")
    return value


def write_p3_bundle_seal(
    *,
    bundle_dir: str | Path,
    output_path: str | Path,
    source_roles: Sequence[str],
    source_paths: Sequence[str | Path],
    producer_contract: Mapping[str, object],
    implementation_root: str | Path,
    union_audit_tck: str | Path,
    union_audit_info: str | Path,
    midline_audit_tck: str | Path,
    midline_audit_info: str | Path,
) -> Path:
    """Seal one completed P3 bundle against its exact production evidence."""

    if len(source_roles) != len(source_paths) or len(set(source_roles)) != len(source_roles):
        raise ValueError("P3 selected-input roles and paths must be one-to-one.")
    contract = json.loads(json.dumps(producer_contract))
    if not isinstance(contract, dict):
        raise ValueError("P3 producer contract must be a mapping.")
    _validate_producer_contract(contract)
    if list(source_roles) != _expected_source_roles(contract):
        raise ValueError("P3 selected-input roles are incomplete, extra, or reordered.")
    source_records = [
        _file_record(path, role=role)
        for role, path in zip(source_roles, source_paths)
    ]
    if len({str(record["path"]) for record in source_records}) != len(
        source_records
    ):
        raise ValueError("P3 selected-input paths must be unique after resolution.")
    by_role = {str(record["role"]): record for record in source_records}
    resolved_source_paths = {
        role: str(record["path"])
        for role, record in by_role.items()
    }
    expected_tckgen_argv = _validate_exact_tckgen_argv_binding(
        contract,
        resolved_source_paths,
    )
    tck_record = by_role.get("tck")
    stats_record = by_role.get("tck_stats")
    attestation_record = by_role.get("producer_attestation")
    postanalysis_attestation_record = by_role.get("postanalysis_attestation")
    if (
        tck_record is None
        or stats_record is None
        or attestation_record is None
        or postanalysis_attestation_record is None
    ):
        raise ValueError(
            "P3 seal requires TCK/stat and both producer attestations."
        )
    producer_attestation = _load_json_object(
        str(attestation_record["path"]), context="P3 tckgen attestation"
    )
    _validate_tckgen_attestation(
        producer_attestation,
        contract=contract,
        source_records=source_records,
    )
    if _pretty_json_sha256(producer_attestation) != attestation_record["sha256"]:
        raise ValueError("P3 embedded tckgen attestation bytes are not canonical.")
    header_histories = _command_histories_from_tck(str(tck_record["path"]))
    stats_histories = _command_histories_from_stats(str(stats_record["path"]))
    if (
        header_histories != [expected_tckgen_argv]
        or stats_histories != [expected_tckgen_argv]
    ):
        raise ValueError(
            "P3 TCK command history does not equal the exact native-union-stop argv."
        )

    bundle = Path(bundle_dir).resolve(strict=True)
    summary = _load_json_object(bundle / "summary.json", context="P3 summary")
    _validate_summary_for_seal(
        summary,
        contract=contract,
        source_records=source_records,
    )
    source_track_count = _parse_tck_header_count(str(tck_record["path"]))
    stats_track_count = _parse_tckinfo_count(str(stats_record["path"]))
    if summary.get("track_count") != source_track_count or (
        stats_track_count != source_track_count
    ):
        raise ValueError("P3 summary/TCK/tckinfo track counts differ.")
    bundle_ledger = _directory_file_ledger(bundle)
    implementation_ledger = _implementation_ledger(implementation_root)
    union_audit_argv = _validate_exact_audit_argv_binding(
        contract=contract,
        name="union_traversal",
        source_tck_path=resolved_source_paths["tck"],
        audit_tck_path=str(Path(union_audit_tck).resolve(strict=True)),
        selection_mask_path=resolved_source_paths["union_target_mif"],
    )
    midline_audit_argv = _validate_exact_audit_argv_binding(
        contract=contract,
        name="midline_avoidance",
        source_tck_path=resolved_source_paths["tck"],
        audit_tck_path=str(Path(midline_audit_tck).resolve(strict=True)),
        selection_mask_path=resolved_source_paths["midline_mif"],
    )
    audits = {
        "union_traversal": _audit_record(
            name="union_traversal",
            tck_path=union_audit_tck,
            info_path=union_audit_info,
            source_tck_path=resolved_source_paths["tck"],
            selection_mask_path=resolved_source_paths["union_target_mif"],
            expected_tckgen_argv=expected_tckgen_argv,
            expected_tckedit_argv=union_audit_argv,
        ),
        "midline_avoidance": _audit_record(
            name="midline_avoidance",
            tck_path=midline_audit_tck,
            info_path=midline_audit_info,
            source_tck_path=resolved_source_paths["tck"],
            selection_mask_path=resolved_source_paths["midline_mif"],
            expected_tckgen_argv=expected_tckgen_argv,
            expected_tckedit_argv=midline_audit_argv,
        ),
    }
    audit_attestation_files = []
    for name, path in (
        ("union_violations_tck", union_audit_tck),
        ("union_info", union_audit_info),
        ("midline_violations_tck", midline_audit_tck),
        ("midline_info", midline_audit_info),
    ):
        record = _file_record(path)
        record["path"] = name
        audit_attestation_files.append(record)
    postanalysis_attestation = _load_json_object(
        str(postanalysis_attestation_record["path"]),
        context="P3 postanalysis attestation",
    )
    _validate_postanalysis_attestation(
        postanalysis_attestation,
        contract=contract,
        source_records=source_records,
        implementation_ledger=implementation_ledger,
        bundle_ledger=bundle_ledger,
        audit_files=audit_attestation_files,
    )
    if (
        _pretty_json_sha256(postanalysis_attestation)
        != postanalysis_attestation_record["sha256"]
    ):
        raise ValueError("P3 embedded postanalysis attestation bytes are not canonical.")
    seal: dict[str, object] = {
        "schema_version": P3_BUNDLE_SEAL_SCHEMA,
        "status": "sealed-current",
        "policy": P3_POLICY,
        "profile": P3_PROFILE,
        "boundary_contract": {
            "independent_nifti_predicates": [
                "union_traversal",
                "midline_avoidance",
            ],
            "maximum_mismatch_fraction": P3_BOUNDARY_MISMATCH_FRACTION_MAX,
            "native_mif_violation_count": 0,
        },
        "producer_contract": contract,
        "producer_attestation": producer_attestation,
        "postanalysis_attestation": postanalysis_attestation,
        "selected_inputs": {
            "files": source_records,
            "ledger_sha256": _canonical_sha256(source_records),
        },
        "command_evidence": {
            "tckgen_argv": expected_tckgen_argv,
            "tck_header_sha256": str(tck_record["sha256"]),
            "tckinfo_sha256": str(stats_record["sha256"]),
            "track_count": source_track_count,
        },
        "postanalysis": {
            "path": "p3_postanalysis",
            "schema_version": summary["schema_version"],
            "target_contract": summary.get("target_contract"),
            "target_ids": summary["target_ids"],
            "track_count": source_track_count,
            "summary_sha256": sha256_file(bundle / "summary.json"),
            "file_ledger": bundle_ledger,
            "file_ledger_sha256": _canonical_sha256(bundle_ledger),
        },
        "implementation": {
            "package": "p3prod",
            "file_ledger": implementation_ledger,
            "file_ledger_sha256": _canonical_sha256(implementation_ledger),
        },
        "native_mif_audit": audits,
        "native_mif_audit_sha256": _canonical_sha256(audits),
    }
    return _atomic_json_dump(output_path, seal)


def _require_sha256(value: object, *, context: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{context} must be a lowercase SHA-256 digest.")
    return value


def _validate_file_record_shape(
    record: object,
    *,
    context: str,
    require_role: bool = False,
    relative_path: bool = False,
) -> dict[str, object]:
    if not isinstance(record, dict):
        raise ValueError(f"{context} must be a file-record object.")
    expected_keys = {"path", "size_bytes", "sha256"}
    if require_role:
        expected_keys.add("role")
    if set(record) != expected_keys:
        raise ValueError(f"{context} has an incompatible file-record shape.")
    path = record.get("path")
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"{context} has an invalid file-record path.")
    if relative_path:
        relative = Path(path)
        if (
            relative.is_absolute()
            or path != relative.as_posix()
            or ".." in relative.parts
            or "." in relative.parts
            or "\\" in path
        ):
            raise ValueError(f"{context} path is not canonical and relative.")
    size = record.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"{context} has an invalid file size.")
    _require_sha256(record.get("sha256"), context=f"{context} sha256")
    if require_role:
        role = record.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError(f"{context} has an invalid selected-input role.")
    return record


def _validate_relative_file_ledger(
    value: object,
    *,
    context: str,
) -> list[dict[str, object]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} must be a non-empty file ledger.")
    records = [
        _validate_file_record_shape(
            record,
            context=f"{context}[{index}]",
            relative_path=True,
        )
        for index, record in enumerate(value)
    ]
    paths = [str(record["path"]) for record in records]
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise ValueError(f"{context} paths must be unique and canonically sorted.")
    return records


def _validate_portable_seal_structure(
    seal: Mapping[str, object],
) -> dict[str, object]:
    expected_top_level = {
        "schema_version",
        "status",
        "policy",
        "profile",
        "boundary_contract",
        "producer_contract",
        "producer_attestation",
        "postanalysis_attestation",
        "selected_inputs",
        "command_evidence",
        "postanalysis",
        "implementation",
        "native_mif_audit",
        "native_mif_audit_sha256",
    }
    if set(seal) != expected_top_level:
        raise ValueError("Referenced P3 seal has an incompatible top-level shape.")
    if seal.get("schema_version") != P3_BUNDLE_SEAL_SCHEMA:
        raise ValueError("Referenced P3 seal does not use the current schema.")
    if (
        seal.get("status") != "sealed-current"
        or seal.get("policy") != P3_POLICY
        or seal.get("profile") != P3_PROFILE
    ):
        raise ValueError("Referenced P3 seal is not current native-union-stop evidence.")
    if seal.get("boundary_contract") != {
        "independent_nifti_predicates": [
            "union_traversal",
            "midline_avoidance",
        ],
        "maximum_mismatch_fraction": P3_BOUNDARY_MISMATCH_FRACTION_MAX,
        "native_mif_violation_count": 0,
    }:
        raise ValueError("Referenced P3 seal has an incompatible boundary contract.")

    contract = seal.get("producer_contract")
    if not isinstance(contract, dict):
        raise ValueError("Referenced P3 seal lacks a producer contract.")
    _validate_producer_contract(contract)

    selected = seal.get("selected_inputs")
    if not isinstance(selected, dict) or set(selected) != {"files", "ledger_sha256"}:
        raise ValueError("Referenced P3 seal selected-input ledger is malformed.")
    files_value = selected.get("files")
    if not isinstance(files_value, list) or not files_value:
        raise ValueError("Referenced P3 seal selected-input ledger is empty.")
    files = [
        _validate_file_record_shape(
            record,
            context=f"selected_inputs.files[{index}]",
            require_role=True,
        )
        for index, record in enumerate(files_value)
    ]
    roles = [str(record["role"]) for record in files]
    if len(roles) != len(set(roles)):
        raise ValueError("Referenced P3 seal selected-input roles are not unique.")
    paths = [str(record["path"]) for record in files]
    if len(paths) != len(set(paths)):
        raise ValueError("Referenced P3 seal selected-input paths are not unique.")
    expected_role_order = _expected_source_roles(contract)
    if roles != expected_role_order:
        raise ValueError("Referenced P3 seal selected-input roles are incomplete or extra.")
    if selected.get("ledger_sha256") != _canonical_sha256(files):
        raise ValueError("Referenced P3 seal selected-input digest is invalid.")
    by_role = {str(record["role"]): record for record in files}
    resolved_source_paths = {
        role: str(record["path"])
        for role, record in by_role.items()
    }
    _validate_exact_tckgen_argv_binding(contract, resolved_source_paths)
    producer_attestation = _validate_tckgen_attestation(
        seal.get("producer_attestation"),
        contract=contract,
        source_records=files,
    )
    if (
        _pretty_json_sha256(producer_attestation)
        != by_role["producer_attestation"]["sha256"]
    ):
        raise ValueError("Referenced P3 tckgen attestation byte digest is invalid.")

    command = seal.get("command_evidence")
    if not isinstance(command, dict) or set(command) != {
        "tckgen_argv",
        "tck_header_sha256",
        "tckinfo_sha256",
        "track_count",
    }:
        raise ValueError("Referenced P3 seal command evidence is malformed.")
    if command.get("tckgen_argv") != contract.get("expected_tckgen_argv"):
        raise ValueError("Referenced P3 seal command evidence differs from its contract.")
    if command.get("tck_header_sha256") != by_role["tck"]["sha256"]:
        raise ValueError("Referenced P3 seal command evidence does not bind its TCK.")
    if command.get("tckinfo_sha256") != by_role["tck_stats"]["sha256"]:
        raise ValueError("Referenced P3 seal command evidence does not bind its tckinfo.")
    command_track_count = command.get("track_count")
    if (
        isinstance(command_track_count, bool)
        or not isinstance(command_track_count, int)
        or command_track_count <= 0
    ):
        raise ValueError("Referenced P3 seal command track count is invalid.")

    postanalysis = seal.get("postanalysis")
    if not isinstance(postanalysis, dict) or set(postanalysis) != {
        "path",
        "schema_version",
        "target_contract",
        "target_ids",
        "track_count",
        "summary_sha256",
        "file_ledger",
        "file_ledger_sha256",
    }:
        raise ValueError("Referenced P3 seal postanalysis evidence is malformed.")
    expected_schema = (
        "p3-production-analysis.result.v2"
        if contract["tractography_type"] == "st"
        else "p3-production-analysis.result.v3"
    )
    if (
        postanalysis.get("path") != "p3_postanalysis"
        or postanalysis.get("schema_version") != expected_schema
        or postanalysis.get("target_contract") != contract["target_contract"]
        or postanalysis.get("target_ids") != contract["target_ids"]
        or postanalysis.get("track_count") != command_track_count
    ):
        raise ValueError("Referenced P3 seal postanalysis identity is incompatible.")
    summary_sha256 = _require_sha256(
        postanalysis.get("summary_sha256"),
        context="Referenced P3 summary",
    )
    postanalysis_ledger = _validate_relative_file_ledger(
        postanalysis.get("file_ledger"),
        context="postanalysis.file_ledger",
    )
    if [str(record["path"]) for record in postanalysis_ledger] != (
        _expected_postanalysis_paths(contract["target_ids"])
    ):
        raise ValueError(
            "Referenced P3 postanalysis ledger lacks the exact current map bundle."
        )
    if postanalysis.get("file_ledger_sha256") != _canonical_sha256(
        postanalysis_ledger
    ):
        raise ValueError("Referenced P3 postanalysis ledger digest is invalid.")
    summary_records = [
        record for record in postanalysis_ledger if record["path"] == "summary.json"
    ]
    if len(summary_records) != 1 or summary_records[0]["sha256"] != summary_sha256:
        raise ValueError("Referenced P3 summary is not bound into its file ledger.")

    implementation = seal.get("implementation")
    if not isinstance(implementation, dict) or set(implementation) != {
        "package",
        "file_ledger",
        "file_ledger_sha256",
    }:
        raise ValueError("Referenced P3 implementation evidence is malformed.")
    if implementation.get("package") != "p3prod":
        raise ValueError("Referenced P3 implementation package is incompatible.")
    implementation_ledger = _validate_relative_file_ledger(
        implementation.get("file_ledger"),
        context="implementation.file_ledger",
    )
    if any(
        not str(record["path"]).startswith("p3prod/")
        or not str(record["path"]).endswith(".py")
        for record in implementation_ledger
    ):
        raise ValueError("Referenced P3 implementation ledger escapes p3prod Python code.")
    if [str(record["path"]) for record in implementation_ledger] != (
        P3_IMPLEMENTATION_PATHS
    ):
        raise ValueError("Referenced P3 implementation module inventory is incomplete.")
    if implementation.get("file_ledger_sha256") != _canonical_sha256(
        implementation_ledger
    ):
        raise ValueError("Referenced P3 implementation-ledger digest is invalid.")

    audits = seal.get("native_mif_audit")
    if not isinstance(audits, dict) or set(audits) != {
        "union_traversal",
        "midline_avoidance",
    }:
        raise ValueError("Referenced P3 native audit evidence is malformed.")
    if seal.get("native_mif_audit_sha256") != _canonical_sha256(audits):
        raise ValueError("Referenced P3 native-audit digest is invalid.")
    audit_contract = contract["expected_native_audit_argv"]
    audit_attestation_files = []
    for name, predicate, selection, mask_role in (
        (
            "union_traversal",
            "native_union_traversal",
            "-exclude",
            "union_target_mif",
        ),
        (
            "midline_avoidance",
            "native_midline_avoidance",
            "-include",
            "midline_mif",
        ),
    ):
        audit = audits.get(name)
        expected_audit_keys = {
            "predicate",
            "selection_option",
            "violation_count",
            "tck_header_count",
            "source_tck_sha256",
            "selection_mask_sha256",
            "command_history",
            "tck",
            "tckinfo",
        }
        if not isinstance(audit, dict) or set(audit) != expected_audit_keys:
            raise ValueError(f"Referenced P3 {name} audit record is malformed.")
        if (
            audit.get("predicate") != predicate
            or audit.get("selection_option") != selection
            or audit.get("violation_count") != 0
            or audit.get("tck_header_count") != 0
            or audit.get("source_tck_sha256") != by_role["tck"]["sha256"]
            or audit.get("selection_mask_sha256") != by_role[mask_role]["sha256"]
        ):
            raise ValueError(f"Referenced P3 {name} audit does not prove zero violations.")
        history = audit.get("command_history")
        if not isinstance(history, dict) or set(history) != {
            "producer_argv",
            "audit_argv",
        }:
            raise ValueError(f"Referenced P3 {name} command evidence is malformed.")
        if (
            history.get("producer_argv") != contract["expected_tckgen_argv"]
            or history.get("audit_argv") != audit_contract[name]
        ):
            raise ValueError(f"Referenced P3 {name} command evidence is incompatible.")
        audit_tck_record = _validate_file_record_shape(
            audit.get("tck"), context=f"{name}.tck"
        )
        audit_info_record = _validate_file_record_shape(
            audit.get("tckinfo"), context=f"{name}.tckinfo"
        )
        prefix = "union" if name == "union_traversal" else "midline"
        audit_attestation_files.extend(
            (
                {
                    "path": f"{prefix}_violations_tck",
                    "size_bytes": audit_tck_record["size_bytes"],
                    "sha256": audit_tck_record["sha256"],
                },
                {
                    "path": f"{prefix}_info",
                    "size_bytes": audit_info_record["size_bytes"],
                    "sha256": audit_info_record["sha256"],
                },
            )
        )
        _validate_exact_audit_argv_binding(
            contract=contract,
            name=name,
            source_tck_path=resolved_source_paths["tck"],
            audit_tck_path=str(audit_tck_record["path"]),
            selection_mask_path=resolved_source_paths[mask_role],
        )
    postanalysis_attestation = _validate_postanalysis_attestation(
        seal.get("postanalysis_attestation"),
        contract=contract,
        source_records=files,
        implementation_ledger=implementation_ledger,
        bundle_ledger=postanalysis_ledger,
        audit_files=audit_attestation_files,
    )
    if (
        _pretty_json_sha256(postanalysis_attestation)
        != by_role["postanalysis_attestation"]["sha256"]
    ):
        raise ValueError("Referenced P3 postanalysis attestation digest is invalid.")
    return dict(seal)


def verify_current_p3_bundle_seal(
    *,
    seal_path: str | Path,
    bundle_dir: str | Path,
    source_roles: Sequence[str],
    source_paths: Sequence[str | Path],
    expected_producer_contract: Mapping[str, object],
    implementation_root: str | Path,
    union_audit_tck: str | Path,
    union_audit_info: str | Path,
    midline_audit_tck: str | Path,
    midline_audit_info: str | Path,
) -> dict[str, object]:
    """Rehash and verify every claim needed to consume a current P3 bundle."""

    seal = _load_json_object(seal_path, context="P3 bundle seal")
    _validate_portable_seal_structure(seal)
    if seal.get("schema_version") != P3_BUNDLE_SEAL_SCHEMA:
        raise ValueError("P3 bundle lacks the current sealed provenance schema.")
    if seal.get("status") != "sealed-current":
        raise ValueError("P3 bundle seal is not current.")
    if seal.get("policy") != P3_POLICY or seal.get("profile") != P3_PROFILE:
        raise ValueError("P3 bundle seal has incompatible policy/profile identity.")
    if seal.get("boundary_contract") != {
        "independent_nifti_predicates": [
            "union_traversal",
            "midline_avoidance",
        ],
        "maximum_mismatch_fraction": P3_BOUNDARY_MISMATCH_FRACTION_MAX,
        "native_mif_violation_count": 0,
    }:
        raise ValueError("P3 bundle seal boundary contract is absent or incompatible.")
    expected_contract = json.loads(json.dumps(expected_producer_contract))
    if not isinstance(expected_contract, dict):
        raise ValueError("Expected P3 producer contract must be a mapping.")
    _validate_producer_contract(expected_contract)
    if seal.get("producer_contract") != expected_contract:
        raise ValueError("P3 bundle seal differs from the current producer contract.")
    if len(source_roles) != len(source_paths) or len(set(source_roles)) != len(source_roles):
        raise ValueError("P3 current selected-input roles and paths must be one-to-one.")
    selected = seal.get("selected_inputs")
    if not isinstance(selected, dict) or not isinstance(selected.get("files"), list):
        raise ValueError("P3 bundle seal selected-input ledger is absent.")
    expected_records = [
        _file_record(path, role=role)
        for role, path in zip(source_roles, source_paths)
    ]
    by_role = {str(record["role"]): record for record in expected_records}
    resolved_source_paths = {
        role: str(record["path"])
        for role, record in by_role.items()
    }
    expected_tckgen_argv = _validate_exact_tckgen_argv_binding(
        expected_contract,
        resolved_source_paths,
    )
    if selected["files"] != expected_records:
        raise ValueError("P3 bundle seal selected inputs are stale or were replaced.")
    if selected.get("ledger_sha256") != _canonical_sha256(expected_records):
        raise ValueError("P3 bundle seal selected-input digest is invalid.")

    bundle = Path(bundle_dir).resolve(strict=True)
    summary = _load_json_object(bundle / "summary.json", context="P3 summary")
    _validate_summary_for_seal(
        summary,
        contract=expected_contract,
        source_records=expected_records,
    )
    source_track_count = _parse_tck_header_count(resolved_source_paths["tck"])
    stats_track_count = _parse_tckinfo_count(resolved_source_paths["tck_stats"])
    if summary.get("track_count") != source_track_count or (
        stats_track_count != source_track_count
    ):
        raise ValueError("Current P3 summary/TCK/tckinfo track counts differ.")
    current_bundle_ledger = _directory_file_ledger(bundle)
    postanalysis = seal.get("postanalysis")
    if not isinstance(postanalysis, dict):
        raise ValueError("P3 seal postanalysis ledger is absent.")
    if postanalysis.get("path") != "p3_postanalysis":
        raise ValueError("P3 seal postanalysis path is not canonical.")
    if postanalysis.get("file_ledger") != current_bundle_ledger:
        raise ValueError("P3 bundle files are stale, missing, or tampered.")
    if postanalysis.get("file_ledger_sha256") != _canonical_sha256(current_bundle_ledger):
        raise ValueError("P3 bundle file-ledger digest is invalid.")
    if postanalysis.get("summary_sha256") != sha256_file(bundle / "summary.json"):
        raise ValueError("P3 bundle summary digest differs from its seal.")

    current_impl = _implementation_ledger(implementation_root)
    implementation = seal.get("implementation")
    if not isinstance(implementation, dict):
        raise ValueError("P3 seal implementation ledger is absent.")
    if implementation.get("file_ledger") != current_impl:
        raise ValueError("P3 bundle implementation differs from the current p3prod code.")
    if implementation.get("file_ledger_sha256") != _canonical_sha256(current_impl):
        raise ValueError("P3 implementation-ledger digest is invalid.")

    union_audit_argv = _validate_exact_audit_argv_binding(
        contract=expected_contract,
        name="union_traversal",
        source_tck_path=resolved_source_paths["tck"],
        audit_tck_path=str(Path(union_audit_tck).resolve(strict=True)),
        selection_mask_path=resolved_source_paths["union_target_mif"],
    )
    midline_audit_argv = _validate_exact_audit_argv_binding(
        contract=expected_contract,
        name="midline_avoidance",
        source_tck_path=resolved_source_paths["tck"],
        audit_tck_path=str(Path(midline_audit_tck).resolve(strict=True)),
        selection_mask_path=resolved_source_paths["midline_mif"],
    )
    current_audits = {
        "union_traversal": _audit_record(
            name="union_traversal",
            tck_path=union_audit_tck,
            info_path=union_audit_info,
            source_tck_path=resolved_source_paths["tck"],
            selection_mask_path=resolved_source_paths["union_target_mif"],
            expected_tckgen_argv=expected_tckgen_argv,
            expected_tckedit_argv=union_audit_argv,
        ),
        "midline_avoidance": _audit_record(
            name="midline_avoidance",
            tck_path=midline_audit_tck,
            info_path=midline_audit_info,
            source_tck_path=resolved_source_paths["tck"],
            selection_mask_path=resolved_source_paths["midline_mif"],
            expected_tckgen_argv=expected_tckgen_argv,
            expected_tckedit_argv=midline_audit_argv,
        ),
    }
    if seal.get("native_mif_audit") != current_audits:
        raise ValueError("P3 native audit evidence is stale or tampered.")
    if seal.get("native_mif_audit_sha256") != _canonical_sha256(current_audits):
        raise ValueError("P3 native-audit digest is invalid.")

    tck_path = str(by_role["tck"]["path"])
    stats_path = str(by_role["tck_stats"]["path"])
    if (
        _command_histories_from_tck(tck_path) != [expected_tckgen_argv]
        or _command_histories_from_stats(stats_path) != [expected_tckgen_argv]
    ):
        raise ValueError("P3 command history no longer proves native-union-stop.")
    command = seal.get("command_evidence")
    if (
        not isinstance(command, dict)
        or command.get("tckgen_argv") != expected_tckgen_argv
        or command.get("track_count") != source_track_count
    ):
        raise ValueError("P3 command evidence is absent or incompatible.")
    if command.get("tck_header_sha256") != by_role["tck"]["sha256"]:
        raise ValueError("P3 command evidence does not bind the current TCK.")
    if command.get("tckinfo_sha256") != by_role["tck_stats"]["sha256"]:
        raise ValueError("P3 command evidence does not bind the current tckinfo record.")
    return seal


def verify_p3_seal_reference(
    artifact_root: str | Path,
    relative_path: str | Path,
    expected_sha256: str,
    *,
    expected_weighting: str | None = None,
    expected_tractography_type: str | None = None,
    expected_target_ids: Iterable[str] | None = None,
    expected_artifact_identity: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Verify a portable artifact-local seal reference and exact-byte digest."""

    root = Path(artifact_root).resolve(strict=True)
    if not root.is_dir() or Path(artifact_root).is_symlink():
        raise ValueError(f"P3 artifact root must be a real directory: {artifact_root}")
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("P3 seal path must be a contained artifact-relative path.")
    candidate = root / relative
    if candidate.is_symlink():
        raise ValueError("P3 seal path must not be a symlink.")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("P3 seal path escapes its artifact or is not a file.")
    _require_sha256(expected_sha256, context="P3 seal reference")
    if sha256_file(resolved) != expected_sha256:
        raise ValueError("P3 seal exact-byte SHA-256 differs from the manifest.")
    seal = _load_json_object(resolved, context="P3 bundle seal")
    _validate_portable_seal_structure(seal)
    contract = seal["producer_contract"]
    if not isinstance(contract, dict):  # narrowed by the structural validator
        raise AssertionError("validated P3 producer contract is not a mapping")
    if expected_weighting is not None and contract.get("connectivity_weighting") != expected_weighting:
        raise ValueError("Referenced P3 seal weighting differs from the artifact.")
    if expected_tractography_type is not None:
        if expected_tractography_type not in {"st", "ct"}:
            raise ValueError("Expected P3 tractography type must be 'st' or 'ct'.")
        if contract.get("tractography_type") != expected_tractography_type:
            raise ValueError("Referenced P3 seal tractography type differs from the artifact.")
        expected_contract = (
            "frozen-thalamus"
            if expected_tractography_type == "st"
            else "dynamic"
        )
        if contract.get("target_contract") != expected_contract:
            raise ValueError("Referenced P3 seal target contract differs from its type.")
    if expected_target_ids is not None:
        if isinstance(expected_target_ids, (str, bytes)):
            raise ValueError("Expected P3 target IDs must be an ordered sequence.")
        ordered_target_ids = [str(target_id) for target_id in expected_target_ids]
        if contract.get("target_ids") != ordered_target_ids:
            raise ValueError("Referenced P3 seal ordered targets differ from the artifact.")
    if expected_artifact_identity is not None:
        expected_identity = {
            "subject": str(expected_artifact_identity.get("subject", "")),
            "hemisphere": str(expected_artifact_identity.get("hemisphere", "")),
            "registration_backend": str(
                expected_artifact_identity.get("registration_backend", "")
            ),
        }
        if set(expected_artifact_identity) != set(expected_identity) or (
            contract.get("artifact_identity") != expected_identity
        ):
            raise ValueError("Referenced P3 seal artifact identity differs from consumer.")
    return seal


def verify_p3_selected_maps_against_seal(
    bundle_dir: str | Path,
    selected_maps: Iterable[str | Path],
    seal: Mapping[str, object],
) -> None:
    """Rehash selected maps against the current seal immediately before use."""

    _validate_portable_seal_structure(seal)
    root = Path(bundle_dir).resolve(strict=True)
    postanalysis = seal["postanalysis"]
    if not isinstance(postanalysis, dict) or not isinstance(
        postanalysis.get("file_ledger"), list
    ):
        raise AssertionError("validated P3 postanalysis ledger is not a list")
    ledger = {
        str(record["path"]): record
        for record in postanalysis["file_ledger"]
        if isinstance(record, dict)
    }
    observed = list(selected_maps)
    if not observed:
        raise ValueError("P3 selected-map verification requires at least one map.")
    for value in observed:
        candidate = Path(value)
        if candidate.is_symlink() or not candidate.is_file():
            raise ValueError(f"P3 selected map is not a regular file: {candidate}")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError(f"P3 selected map escapes its bundle: {candidate}")
        relative = resolved.relative_to(root).as_posix()
        record = ledger.get(relative)
        if (
            record is None
            or record.get("size_bytes") != resolved.stat().st_size
            or record.get("sha256") != sha256_file(resolved)
        ):
            raise ValueError(f"P3 selected map differs from its sealed ledger: {relative}")


def require_mrtrix_p3_competitive_mode(mode: object) -> None:
    """Reject a P3 bundle consumer that would relabel it as independent."""

    if str(mode).strip().lower() != "competitive":
        raise ValueError(
            "MRtrix P3 target parcellation requires competitive mode; "
            f"got {mode!r}."
        )


def normalize_snakemake_path_inputs(value: object, *, context: str) -> list[str]:
    """Return paths without iterating a named singleton string character-wise.

    Snakemake exposes a named input as the item itself when the input function
    produced one path, but as a ``Namedlist`` when it produced multiple paths.
    Consumers therefore cannot safely call ``list()`` or index the named value
    until this scalar-or-sequence boundary has been normalized.
    """

    if isinstance(value, (str, os.PathLike)):
        candidates = [value]
    else:
        try:
            candidates = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ValueError(f"{context} must contain filesystem paths.") from exc

    paths = []
    for candidate in candidates:
        if not isinstance(candidate, (str, os.PathLike)):
            raise ValueError(f"{context} must contain only filesystem paths.")
        paths.append(os.fspath(candidate))
    return paths


def resolve_p3_target_maps_from_input(
    postanalysis_inputs: object,
    target_ids: Iterable[str],
    connectivity_weighting: str,
    *,
    require_dynamic: bool = False,
    require_frozen: bool = False,
) -> list[Path]:
    """Resolve maps after enforcing one atomic P3 bundle input."""

    bundles = normalize_snakemake_path_inputs(
        postanalysis_inputs,
        context="P3 postanalysis input",
    )
    if len(bundles) != 1:
        raise ValueError(
            "P3 target map selection requires exactly one atomic postanalysis "
            f"bundle, got {len(bundles)}."
        )
    return resolve_p3_target_maps(
        bundles[0],
        target_ids,
        connectivity_weighting,
        require_dynamic=require_dynamic,
        require_frozen=require_frozen,
    )


def resolve_p3_target_maps(
    postanalysis_dir: str | Path,
    target_ids: Iterable[str],
    connectivity_weighting: str,
    *,
    require_dynamic: bool = False,
    require_frozen: bool = False,
) -> list[Path]:
    """Resolve ordered, bundle-contained P3 maps for one explicit estimand."""

    if require_dynamic and require_frozen:
        raise ValueError("P3 map selection cannot require dynamic and frozen targets.")

    root = Path(postanalysis_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"P3 postanalysis input is not a directory: {root}")
    summary_path = root / "summary.json"
    try:
        summary = json.loads(summary_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid P3 postanalysis summary: {summary_path}") from exc

    schema = summary.get("schema_version")
    if schema not in SUPPORTED_SCHEMAS:
        raise ValueError("P3 postanalysis summary does not use a supported v2/v3 schema.")
    if require_dynamic and (
        schema != "p3-production-analysis.result.v3"
        or summary.get("target_contract") != "dynamic"
    ):
        raise ValueError("P3 composite outputs require the dynamic v3 target contract.")
    if require_frozen and (
        schema != "p3-production-analysis.result.v2"
        or summary.get("target_contract") not in {None, "", "frozen-thalamus"}
    ):
        raise ValueError(
            "P3 thalamus outputs require the frozen v2 target contract."
        )

    expected_ids = [str(target) for target in target_ids]
    if not expected_ids:
        raise ValueError("P3 map selection requires at least one target.")
    if summary.get("target_ids") != expected_ids:
        raise ValueError(
            "P3 postanalysis target order differs from the declared manifest: "
            f"{summary.get('target_ids')!r} != {expected_ids!r}"
        )
    descriptor_key = MAP_DESCRIPTORS.get(str(connectivity_weighting))
    if descriptor_key is None:
        raise ValueError(
            "P3 map selection requires connectivity_weighting to be exactly "
            "'unit' or 'path_length'."
        )
    target_maps = summary.get("output_manifest", {}).get("target_maps", {})
    resolved = []
    for target_id in expected_ids:
        descriptor = target_maps.get(target_id)
        relative = descriptor.get(descriptor_key) if isinstance(descriptor, dict) else None
        if not isinstance(relative, str) or not relative:
            raise ValueError(
                f"P3 postanalysis lacks {descriptor_key!r} map for {target_id!r}."
            )
        candidate = (root / relative).resolve(strict=True)
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise ValueError(f"P3 postanalysis map escapes its atomic bundle: {relative!r}")
        resolved.append(candidate)
    return resolved
