"""Stable public errors shared by configuration and command interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ErrorRecord:
    code: str
    message: str
    path: str = ""
    hint: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
            "path": self.path,
            "hint": self.hint,
        }


class NeuroSnakeError(RuntimeError):
    """Base error carrying a stable reason code and optional remediation."""

    exit_code = 2

    def __init__(
        self,
        code: str,
        message: str,
        *,
        path: str = "",
        hint: str = "",
        details: Any = None,
    ) -> None:
        self.record = ErrorRecord(code=code, message=message, path=path, hint=hint)
        self.details = details
        super().__init__(f"[{code}] {message}")


class ConfigError(NeuroSnakeError):
    exit_code = 2


class PreflightError(NeuroSnakeError):
    exit_code = 3


class EnvironmentUnavailableError(PreflightError):
    """Storage or the interpreter did not answer: an infrastructure fault, the same run can be retried."""

    exit_code = 75  # EX_TEMPFAIL


class SubjectsSkippedError(NeuroSnakeError):
    """Unfit subjects were skipped and either none is left or ``--fail-on-skip`` was set.

    The data of the skipped subjects are the cause, so this is neither a
    configuration error nor a retriable one (``failure_taxonomy.EXIT_SUBJECTS_SKIPPED``).
    """

    exit_code = 65  # EX_DATAERR


class PlanningError(NeuroSnakeError):
    exit_code = 4


class ExecutionError(NeuroSnakeError):
    exit_code = 5


class ReportError(NeuroSnakeError):
    exit_code = 6
