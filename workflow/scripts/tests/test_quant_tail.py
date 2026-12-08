from pathlib import Path
import sys

import pytest


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
sys.path.insert(0, str(WORKFLOW_LIB))

from neurosnake.quant_tail import resolve_tail_threshold  # noqa: E402


class FakeShell:
    def __init__(self, responses):
        self.responses = responses
        self.commands = []

    def __call__(self, command, *, read=False):
        assert read
        self.commands.append(command)
        if command not in self.responses:
            raise AssertionError(f"unexpected shell command: {command}")
        return self.responses[command]


def _parameters(**overrides):
    values = {
        "threshold_mode": "sd",
        "absolute_threshold": 0.87,
        "sd_above_mean": 1.5,
        "min_probability_floor": 0.5,
    }
    values.update(overrides)
    return values


@pytest.mark.parametrize(
    ("engine", "response"),
    (("fsl", {'fslstats "max.nii.gz" -R': "0 0\n"}),
     ("mrtrix", {'mrstats "max.nii.gz" -output max': "0\n"})),
)
def test_sd_threshold_short_circuits_empty_support_before_statistics(engine, response):
    shell = FakeShell(response)

    threshold, state = resolve_tail_threshold(
        shell, "max.nii.gz", _parameters(), engine
    )

    assert threshold == pytest.approx(0.5)
    assert state == "no_positive_support"
    assert len(shell.commands) == 1
    assert all("ignorezero" not in command for command in shell.commands)


@pytest.mark.parametrize(
    ("engine", "responses", "expected_commands"),
    (
        (
            "fsl",
            {
                'fslstats "max.nii.gz" -R': "0 0.9\n",
                'fslstats "max.nii.gz" -M -S': "0.6 0.1\n",
            },
            2,
        ),
        (
            "mrtrix",
            {
                'mrstats "max.nii.gz" -output max': "0.9\n",
                'mrstats "max.nii.gz" -output mean -ignorezero': "0.6\n",
                'mrstats "max.nii.gz" -output std -ignorezero': "0.1\n",
            },
            3,
        ),
    ),
)
def test_sd_threshold_uses_positive_support_statistics(
    engine, responses, expected_commands
):
    shell = FakeShell(responses)

    threshold, state = resolve_tail_threshold(
        shell, "max.nii.gz", _parameters(), engine
    )

    assert threshold == pytest.approx(0.75)
    assert state == "estimated_from_positive_support"
    assert len(shell.commands) == expected_commands


def test_estimated_and_absolute_thresholds_honor_the_floor():
    shell = FakeShell(
        {
            'fslstats "max.nii.gz" -R': "0 0.4\n",
            'fslstats "max.nii.gz" -M -S': "0.2 0.1\n",
        }
    )
    threshold, state = resolve_tail_threshold(
        shell,
        "max.nii.gz",
        _parameters(sd_above_mean=1.0),
        "fsl",
    )
    assert threshold == pytest.approx(0.5)
    assert state == "estimated_from_positive_support"

    absolute_shell = FakeShell({})
    threshold, state = resolve_tail_threshold(
        absolute_shell,
        "unused.nii.gz",
        _parameters(threshold_mode="absolute", absolute_threshold=0.4),
        "fsl",
    )
    assert threshold == pytest.approx(0.5)
    assert state == "configured_absolute"
    assert not absolute_shell.commands


def test_tail_threshold_rejects_nonfinite_statistics_and_unknown_modes():
    shell = FakeShell(
        {
            'fslstats "max.nii.gz" -R': "0 0.9\n",
            'fslstats "max.nii.gz" -M -S': "nan 0.1\n",
        }
    )
    with pytest.raises(ValueError, match="not finite"):
        resolve_tail_threshold(shell, "max.nii.gz", _parameters(), "fsl")

    with pytest.raises(ValueError, match="threshold mode"):
        resolve_tail_threshold(
            FakeShell({}),
            "max.nii.gz",
            _parameters(threshold_mode="automatic"),
            "fsl",
        )
