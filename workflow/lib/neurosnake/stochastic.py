"""Deterministic, process-scoped stochastic controls for NeuroSnake stages."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import shlex
from typing import Any


STOCHASTIC_CONTRACT_VERSION = "1"
_CONTROLLED_MODES = {"regression", "scientific_ensemble"}
_ALL_MODES = {"uncontrolled", *_CONTROLLED_MODES}
_FORBIDDEN_CONTEXT_KEYS = {
    "argv",
    "attempt",
    "execution_scope",
    "execution_plan_id",
    "scheduler",
}
_MAX_STAGE_SEED = 2**31 - 1
_THREAD_LIMITATION = (
    "A fixed MRTRIX_RNG_SEED does not guarantee bitwise replay when MRtrix "
    "uses multiple threads because scheduling can change random-number order."
)


class StochasticControlError(ValueError):
    """Raised when stochastic-control configuration is incomplete or unsafe."""


def _control(config: Mapping[str, Any]) -> dict[str, Any]:
    raw = config.get("stochastic_control", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise StochasticControlError("stochastic_control must be a mapping")

    mode = str(raw.get("mode", "uncontrolled")).strip().lower()
    if mode not in _ALL_MODES:
        choices = ", ".join(sorted(_ALL_MODES))
        raise StochasticControlError(
            f"stochastic_control.mode must be one of: {choices}"
        )
    if mode == "uncontrolled":
        return {
            "mode": mode,
            "master_seed": None,
            "replicate_id": None,
            "scientific_run_id": None,
        }

    master_seed = raw.get("master_seed")
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise StochasticControlError(
            "controlled stochastic modes require integer master_seed"
        )
    if not 0 <= master_seed <= 2**63 - 1:
        raise StochasticControlError("master_seed must be between 0 and 2^63-1")

    replicate_id = str(raw.get("replicate_id", "")).strip()
    scientific_run_id = str(raw.get("scientific_run_id", "")).strip()
    if not replicate_id:
        raise StochasticControlError(
            "controlled stochastic modes require non-empty replicate_id"
        )
    if not scientific_run_id:
        raise StochasticControlError(
            "controlled stochastic modes require non-empty scientific_run_id"
        )
    return {
        "mode": mode,
        "master_seed": master_seed,
        "replicate_id": replicate_id,
        "scientific_run_id": scientific_run_id,
    }


def _canonical_context(context: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(context, Mapping):
        raise StochasticControlError("stochastic stage context must be a mapping")
    forbidden = _FORBIDDEN_CONTEXT_KEYS.intersection(context)
    if forbidden:
        names = ", ".join(sorted(forbidden))
        raise StochasticControlError(
            f"execution-only fields are forbidden in stage seed context: {names}"
        )

    canonical: dict[str, Any] = {}
    for raw_key, raw_value in sorted(context.items(), key=lambda item: str(item[0])):
        key = str(raw_key).strip()
        if not key:
            raise StochasticControlError("stochastic context keys cannot be empty")
        if raw_value is None or isinstance(raw_value, (str, int, float, bool)):
            canonical[key] = raw_value
        else:
            raise StochasticControlError(
                f"stochastic context value for {key!r} must be scalar"
            )
    return canonical


def _seed_material(
    config: Mapping[str, Any], stage: str, context: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], str, int | None]:
    control = _control(config)
    canonical_context = _canonical_context(context)
    stage = str(stage).strip()
    if not stage:
        raise StochasticControlError("stochastic stage name cannot be empty")
    if control["mode"] == "uncontrolled":
        return control, canonical_context, "", None

    material = {
        "contract_version": STOCHASTIC_CONTRACT_VERSION,
        "backend": "mrtrix",
        "scientific_run_id": control["scientific_run_id"],
        "master_seed": control["master_seed"],
        "replicate_id": control["replicate_id"],
        "stage": stage,
        "context": canonical_context,
    }
    encoded = json.dumps(
        material, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    stage_seed = int(digest[:16], 16) % _MAX_STAGE_SEED + 1
    return control, canonical_context, digest, stage_seed


def mrtrix_rng_shell_prefix(
    config: Mapping[str, Any], stage: str, context: Mapping[str, Any]
) -> str:
    """Return a controlled ``env`` prefix without changing compatibility mode."""

    _, _, _, stage_seed = _seed_material(config, stage, context)
    if stage_seed is None:
        return ""
    return f"env MRTRIX_RNG_SEED={stage_seed}"


def mrtrix_rng_record(
    config: Mapping[str, Any],
    stage: str,
    context: Mapping[str, Any],
    *,
    threads: int,
) -> dict[str, Any]:
    """Build the machine-readable RNG and replay-limitation record for a job."""

    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise StochasticControlError("threads must be a positive integer")
    control, canonical_context, digest, stage_seed = _seed_material(
        config, stage, context
    )
    return {
        "contract_version": STOCHASTIC_CONTRACT_VERSION,
        "backend": "mrtrix",
        "stage": str(stage).strip(),
        "state": "controlled" if stage_seed is not None else "explicitly_uncontrolled",
        "mode": control["mode"],
        "scientific_run_id": control["scientific_run_id"],
        "master_seed": control["master_seed"],
        "replicate_id": control["replicate_id"],
        "context": canonical_context,
        "stage_seed": stage_seed,
        "seed_derivation_sha256": digest or None,
        "seed_derivation_fields": [
            "scientific_run_id",
            "master_seed",
            "replicate_id",
            "stage",
            "context",
        ],
        "threads": threads,
        "bitwise_replay_guaranteed": False,
        "thread_backend_limitation": _THREAD_LIMITATION,
    }


def mrtrix_rng_record_shell_word(
    config: Mapping[str, Any],
    stage: str,
    context: Mapping[str, Any],
    *,
    threads: int,
) -> str:
    """Return canonical RNG-record JSON as one safely quoted shell word."""

    record = mrtrix_rng_record(config, stage, context, threads=threads)
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return shlex.quote(payload)


def mrtrix_rng_record_shell_command(
    config: Mapping[str, Any],
    stage: str,
    context: Mapping[str, Any],
    *,
    threads: int,
    output_path: str,
) -> str:
    """Render a controlled-run sidecar command; compatibility mode stays empty."""

    record = mrtrix_rng_record(config, stage, context, threads=threads)
    if record["state"] != "controlled":
        return ""
    output_path = str(output_path).strip()
    if not output_path or "\x00" in output_path:
        raise StochasticControlError("RNG record output_path must be non-empty")
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return f"printf '%s\\n' {shlex.quote(payload)} > {shlex.quote(output_path)}"
