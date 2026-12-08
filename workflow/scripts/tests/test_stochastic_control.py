import json
from pathlib import Path
import shlex
import sys

import pytest


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.stochastic import (  # noqa: E402
    StochasticControlError,
    mrtrix_rng_record,
    mrtrix_rng_record_shell_command,
    mrtrix_rng_record_shell_word,
    mrtrix_rng_shell_prefix,
)


def _config(**overrides):
    control = {
        "mode": "scientific_ensemble",
        "master_seed": 42,
        "replicate_id": "r01",
        "scientific_run_id": "thalamus-ensemble-v1",
    }
    control.update(overrides)
    return {"stochastic_control": control}


def _context(**overrides):
    context = {
        "subject": "900001",
        "hemisphere": "left",
        "algorithm": "ants",
        "mode_suffix": "_competitive",
    }
    context.update(overrides)
    return context


def test_stage_seed_is_stable_and_record_is_canonical():
    first = mrtrix_rng_record(
        _config(), "mrtrix_st_competitive", _context(), threads=20
    )
    second = mrtrix_rng_record(
        _config(),
        "mrtrix_st_competitive",
        dict(reversed(list(_context().items()))),
        threads=20,
    )

    assert first == second
    assert 1 <= first["stage_seed"] <= 2**31 - 1
    assert first["state"] == "controlled"
    assert not first["bitwise_replay_guaranteed"]
    assert "multiple threads" in first["thread_backend_limitation"]
    assert (
        mrtrix_rng_shell_prefix(_config(), "mrtrix_st_competitive", _context())
        == f"env MRTRIX_RNG_SEED={first['stage_seed']}"
    )


def test_replicate_stage_and_scientific_context_change_seed():
    records = [
        mrtrix_rng_record(_config(replicate_id=replicate), stage, context, threads=20)
        for replicate, stage, context in (
            ("r01", "mrtrix_st_competitive", _context()),
            ("r02", "mrtrix_st_competitive", _context()),
            ("r01", "mrtrix_ct_competitive", _context()),
            ("r01", "mrtrix_st_competitive", _context(hemisphere="right")),
        )
    ]

    assert len({record["stage_seed"] for record in records}) == len(records)
    assert len({record["seed_derivation_sha256"] for record in records}) == len(records)


def test_uncontrolled_mode_preserves_legacy_command_rendering():
    config = {"stochastic_control": {"mode": "uncontrolled"}}
    record = mrtrix_rng_record(config, "mrtrix_st", _context(), threads=20)

    assert record["state"] == "explicitly_uncontrolled"
    assert record["stage_seed"] is None
    assert mrtrix_rng_shell_prefix(config, "mrtrix_st", _context()) == ""
    assert (
        mrtrix_rng_record_shell_command(
            config,
            "mrtrix_st",
            _context(),
            threads=20,
            output_path="stage_rng.json",
        )
        == ""
    )


def test_shell_record_round_trips_as_one_word():
    shell_word = mrtrix_rng_record_shell_word(
        _config(), "mrtrix_st_competitive", _context(), threads=20
    )
    words = shlex.split(shell_word)

    assert len(words) == 1
    assert json.loads(words[0])["replicate_id"] == "r01"


def test_controlled_record_command_is_scoped_to_requested_sidecar():
    command = mrtrix_rng_record_shell_command(
        _config(),
        "mrtrix_st_competitive",
        _context(),
        threads=20,
        output_path="run dir/left_rng.json",
    )

    assert command.startswith("printf '%s\\n' ")
    assert command.endswith("> 'run dir/left_rng.json'")
    payload = shlex.split(command)[2]
    assert json.loads(payload)["state"] == "controlled"


@pytest.mark.parametrize(
    "control",
    (
        {"mode": "invalid"},
        {"mode": "regression", "master_seed": "42"},
        {"mode": "regression", "master_seed": 42, "replicate_id": "r01"},
    ),
)
def test_invalid_control_fails_closed(control):
    with pytest.raises(StochasticControlError):
        mrtrix_rng_record(
            {"stochastic_control": control}, "mrtrix_st", _context(), threads=20
        )


def test_execution_only_fields_are_rejected_from_seed_material():
    with pytest.raises(StochasticControlError, match="execution-only"):
        mrtrix_rng_record(
            _config(),
            "mrtrix_st",
            _context(attempt=2),
            threads=20,
        )
