"""Skip a subject whose own input data are unfit, record it, and let the others run.

The input audit measures every subject before any compute. A finding that is a
property of one subject's data (decision D3: two phase-encoding series of
different length; the other codes of
:data:`neurosnake.failure_taxonomy.SUBJECT_SKIPPABLE`) excludes that subject
only. Nothing is repaired and no volume is dropped. The skip is

* logged as a ``WARNING`` with the stable code, the subject, the measured
  numbers and the rule, followed by the fixed line
  ``NEUROSNAKE_SUBJECT_SKIPPED code=<CODE> subject=<ID> class=input detected_at=<point>``;
* recorded under ``<output>/.neurosnake/skipped_subjects/`` as one JSON file
  per event (never rewritten, so copy-back from several jobs cannot lose one)
  and in the merged view ``<output>/.neurosnake/skipped_subjects.json``, which
  is rebuilt from the event files.

A run ends with ``NEUROSNAKE_SKIP_SUMMARY processed=N skipped=M``. Its exit
status is 65 only when no subject is left (``COHORT_NO_SUBJECT_LEFT``) or when
``--fail-on-skip`` / ``NEUROSNAKE_FAIL_ON_SKIP=1`` is set
(``COHORT_SUBJECT_SKIPPED``). Findings of any other class, missing or
unreadable files, and cohort findings still stop the run.

The record names the subject, like every other job record; it holds no input
path. Standard library only.

Command line (used by ``cluster/job.sh``)::

    python -m neurosnake.subject_skip from-audit --audit-json input_audit.json \\
        --output-root OUT --subjects S1 S2 --remaining-file remaining.txt
    python -m neurosnake.subject_skip count --output-root OUT
    python -m neurosnake.subject_skip reindex --output-root OUT
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4

from . import failure_taxonomy

SCHEMA_VERSION = "neurosnake.skipped-subjects.v1"
RECORD_SCHEMA_VERSION = "neurosnake.skipped-subject.v1"
RECORD_DIR = ".neurosnake"
EVENT_DIR = "skipped_subjects"
INDEX_NAME = "skipped_subjects.json"
EXIT_CODE = failure_taxonomy.EXIT_SUBJECTS_SKIPPED
SUBJECT_LINE = "NEUROSNAKE_SUBJECT_SKIPPED"
SUMMARY_LINE = "NEUROSNAKE_SKIP_SUMMARY"
FAIL_ON_SKIP_ENV = "NEUROSNAKE_FAIL_ON_SKIP"
NO_SUBJECT_LEFT = "COHORT_NO_SUBJECT_LEFT"
SUBJECT_SKIPPED = "COHORT_SUBJECT_SKIPPED"

_DEFAULT_RULE = (
    "a subject whose own input data fail the input audit is excluded from the run; "
    "the other subjects continue and nothing is repaired"
)
RULES = {
    "INPUT_PHASE_VOLUME_MISMATCH": (
        "decision D3: a subject whose two phase-encoding series differ in length is excluded; "
        "nothing is repaired and no volume is dropped"
    ),
    "INPUT_PHASE_GRADIENT_MISMATCH": (
        "decision D3: the paired mode needs volume i of one series to be volume i of the other; "
        "a subject whose series are not volume-wise pairs is excluded"
    ),
    "INPUT_REVERSE_B0_ONLY": (
        "decision D3: the paired mode needs every volume in both phase-encoding directions; "
        "a reversed-b0 acquisition is excluded until that mode exists"
    ),
    "INPUT_QFORM_SFORM_CONFLICT": (
        "decision D2: a qform that differs from the sform is admitted only as the float32-quaternion "
        "encoding of the same sform, and only under quality_control.qform_quaternion_precision: accept; "
        "any other difference excludes the subject"
    ),
}


@dataclass
class Decision:
    """Outcome of one audit: who stays, who is skipped, and what stops the run."""

    remaining: list[str] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    blocking: list[dict[str, Any]] = field(default_factory=list)


def fail_on_skip_requested(flag: bool = False, environ: Mapping[str, str] | None = None) -> bool:
    value = (os.environ if environ is None else environ).get(FAIL_ON_SKIP_ENV, "")
    return bool(flag) or value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _measured(details: Any) -> dict[str, Any]:
    """Numbers of a finding, without identifiers the record already holds."""

    if not isinstance(details, Mapping):
        return {}
    measured = {str(key): value for key, value in details.items() if key != "subject"}
    if "counts" in measured and "volume_counts" not in measured:
        measured["volume_counts"] = measured.pop("counts")
    return json.loads(json.dumps(measured, default=str))


def _item(subject: str, findings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    entries = [
        {"code": str(item["code"]), "message": str(item.get("message", "")), "measured": _measured(item.get("details"))}
        for item in findings
    ]
    first = entries[0]
    return {
        "subject": str(subject),
        "code": first["code"],
        "codes": list(dict.fromkeys(entry["code"] for entry in entries)),
        "message": first["message"],
        "measured": first["measured"],
        "findings": entries,
    }


def item_from_issue(issue: Mapping[str, Any]) -> dict[str, Any]:
    """Skip item from a per-subject preflight issue (``inputs.resolve_input_cohort_with_skips``)."""

    return _item(str(issue["subject"]), [issue])


def partition_audit(results: Sequence[Mapping[str, Any]], *, requested: Iterable[str]) -> Decision:
    """Split audited subjects into skipped and remaining; name everything that still stops the run.

    ``results`` is the per-subject output of ``input_audit.audit_cohort``; ``requested`` is every
    subject of the run, audited or not. A subject is skipped only when all of its failing findings
    are subject-skippable. Cohort findings are evaluated again on the subjects that remain.
    """

    from . import input_audit

    decision = Decision()
    kept: list[Mapping[str, Any]] = []
    for result in results:
        failing = [item for item in result.get("findings", []) if item.get("severity") == input_audit.FAIL]
        blocking = [item for item in failing if not failure_taxonomy.is_subject_skippable(str(item["code"]))]
        if blocking:
            decision.blocking.extend(
                {"subject": str(result["subject"]), "code": str(item["code"]), "message": str(item.get("message", ""))}
                for item in blocking
            )
        if failing and not blocking:
            decision.skipped.append(_item(str(result["subject"]), failing))
        else:
            kept.append(result)
    if kept:
        decision.blocking.extend(
            {"subject": None, "code": str(item["code"]), "message": str(item.get("message", ""))}
            for item in input_audit.cohort_findings(kept)
            if item.get("severity") == input_audit.FAIL
        )
    gone = {item["subject"] for item in decision.skipped}
    decision.remaining = [str(subject) for subject in dict.fromkeys(requested) if str(subject) not in gone]
    return decision


# --------------------------------------------------------------------------- record


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def source_commit(root: str | Path | None = None) -> str:
    """Commit of the checkout this module runs from; ``unavailable`` outside a Git worktree."""

    checkout = Path(root) if root else Path(__file__).resolve().parents[3]
    try:
        done = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else "unavailable"


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", value).strip(".") or "x"


def build_record(
    item: Mapping[str, Any], *, detected_at: str, mode: str, job: str | None, source_commit: str,
    now: str | None = None,
) -> dict[str, Any]:
    """One skip event: schema, subject, stable code, class, numbers, rule, where, when, which code."""

    timestamp = now or utc_now()
    code = str(item["code"])
    subject = str(item["subject"])
    identifier = "-".join(
        [re.sub(r"[^0-9TZ]", "", timestamp), _safe(job or "local"), _safe(subject), uuid4().hex[:8]]
    )
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "record_id": identifier,
        "subject": subject,
        "code": code,
        "codes": list(item.get("codes") or [code]),
        "failure_class": failure_taxonomy.classify(code),
        "message": str(item.get("message", "")),
        "measured": dict(item.get("measured") or {}),
        "findings": list(item.get("findings") or []),
        "rule": RULES.get(code, _DEFAULT_RULE),
        "detected_at": detected_at,
        "mode": mode,
        "job": job or None,
        "source_commit": source_commit,
        "timestamp": timestamp,
    }


def _measured_text(measured: Mapping[str, Any]) -> str:
    parts: list[str] = []

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                walk(str(key) if prefix in ("", "volume_counts") else f"{prefix}.{key}", child)
        elif isinstance(value, (list, tuple)):
            shown = [str(entry) for entry in value[:6]] + (["..."] if len(value) > 6 else [])
            parts.append(f"{prefix}=[{'; '.join(shown)}]")
        elif isinstance(value, float):
            parts.append(f"{prefix}={value:.4g}")
        else:
            parts.append(f"{prefix}={value}")

    walk("", measured)
    return " ".join(parts)


def log_lines(record: Mapping[str, Any]) -> list[str]:
    """The warning for people and the fixed line for ``grep``."""

    message = str(record.get("message", "")).strip()
    if message and message[-1] not in ".!?":
        message += "."
    measured = _measured_text(record.get("measured") or {})
    more = [code for code in record.get("codes", []) if code != record["code"]]
    warning = (
        f"WARNING [{record['code']}] subject {record['subject']} is skipped: {message}"
        + (f" Measured: {measured}." if measured else "")
        + (f" Also: {', '.join(more)}." if more else "")
        + f" Rule: {record['rule']}."
    )
    fixed = (
        f"{SUBJECT_LINE} code={record['code']} subject={record['subject']} "
        f"class={record['failure_class']} detected_at={record['detected_at']}"
    )
    return [warning, fixed]


def summary_line(*, processed: int, skipped: int) -> str:
    return f"{SUMMARY_LINE} processed={processed} skipped={skipped}"


def no_subject_left_message(skipped: Sequence[Mapping[str, Any]]) -> str:
    codes = ", ".join(sorted({str(item["code"]) for item in skipped}))
    return (
        f"All {len(skipped)} selected subject(s) were skipped for their own input data ({codes}); "
        "nothing was staged or computed. The skip record is in the output root."
    )


# --------------------------------------------------------------------------- storage


def _events(output_root: str | Path) -> Path:
    return Path(output_root).expanduser() / RECORD_DIR / EVENT_DIR


def _atomic_json(path: Path, value: Any) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.chmod(temporary, 0o660 & ~_umask())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _umask() -> int:
    current = os.umask(0)
    os.umask(current)
    return current


def _read_events(output_root: str | Path) -> list[dict[str, Any]]:
    directory = _events(output_root)
    records: list[dict[str, Any]] = []
    if not directory.is_dir():
        return records
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and value.get("schema_version") == RECORD_SCHEMA_VERSION:
            records.append(value)
    return sorted(records, key=lambda item: (str(item.get("timestamp", "")), str(item.get("record_id", ""))))


def skipped_subjects(output_root: str | Path) -> list[str]:
    """Distinct skipped subjects in this output root, from the event files."""

    return sorted({str(record["subject"]) for record in _read_events(output_root)})


def reindex(output_root: str | Path) -> dict[str, Any]:
    """Rebuild the merged view from the event files; the event files are the record."""

    records = _read_events(output_root)
    index = {
        "schema_version": SCHEMA_VERSION,
        "updated_at": utc_now(),
        "count": len(records),
        "subjects": sorted({str(record["subject"]) for record in records}),
        "records": records,
    }
    root = Path(output_root).expanduser() / RECORD_DIR
    if not records and not root.is_dir():
        return index
    root.mkdir(parents=True, exist_ok=True)
    lock = None
    try:
        import fcntl

        lock = open(root / f".{INDEX_NAME}.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Read again inside the lock: the last writer then sees every event written before it.
        records = _read_events(output_root)
        index.update(count=len(records), subjects=sorted({str(r["subject"]) for r in records}), records=records)
    except (ImportError, OSError):
        pass  # no lock on this file system: the event files stay complete, the view may lag
    try:
        _atomic_json(root / INDEX_NAME, index)
    finally:
        if lock is not None:
            lock.close()
    return index


def read_index(output_root: str | Path) -> dict[str, Any]:
    path = Path(output_root).expanduser() / RECORD_DIR / INDEX_NAME
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        value = None
    if not isinstance(value, dict):
        return {"schema_version": SCHEMA_VERSION, "updated_at": None, "count": 0, "subjects": [], "records": []}
    return value


def write_records(output_root: str | Path, records: Sequence[Mapping[str, Any]]) -> list[Path]:
    """Store each event in its own file, then rebuild the merged view."""

    if not records:
        return []
    directory = _events(output_root)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for record in records:
        path = directory / f"{_safe(str(record['record_id']))}.json"
        _atomic_json(path, dict(record))
        written.append(path)
    reindex(output_root)
    return written


# --------------------------------------------------------------------------- command line


def _from_audit(args: argparse.Namespace) -> int:
    try:
        results = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))["results"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"ERROR: cannot read the input audit report {args.audit_json}: {exc}", file=sys.stderr)
        return 2
    decision = partition_audit(results, requested=args.subjects)
    if decision.blocking:
        for item in decision.blocking:
            who = f"subject {item['subject']}: " if item["subject"] else "cohort: "
            print(f"ERROR [{item['code']}] {who}{item['message']}", file=sys.stderr)
        print(
            "ERROR: the findings above are not per-subject input findings that can be skipped; "
            "no subject was skipped and nothing was recorded.",
            file=sys.stderr,
        )
        return 3
    commit = args.source_commit or source_commit()
    records = [
        build_record(item, detected_at=args.detected_at, mode=args.mode, job=args.job or None, source_commit=commit)
        for item in decision.skipped
    ]
    write_records(args.output_root, records)
    for record in records:
        for line in log_lines(record):
            print(line, flush=True)
    if args.remaining_file:
        Path(args.remaining_file).write_text("".join(f"{subject}\n" for subject in decision.remaining), encoding="utf-8")
    if not decision.remaining:
        print(f"ERROR [{NO_SUBJECT_LEFT}]: {no_subject_left_message(decision.skipped)}", file=sys.stderr)
        print("  failure class: input", file=sys.stderr)
        return EXIT_CODE
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m neurosnake.subject_skip", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("from-audit", help="skip the unfit subjects of an input audit report")
    audit.add_argument("--audit-json", required=True, help="report written by input_audit.py --json")
    audit.add_argument("--output-root", required=True, help="persistent output root of the run")
    audit.add_argument("--subjects", nargs="+", required=True, help="every subject of the run, audited or not")
    audit.add_argument("--remaining-file", help="write the subjects that stay, one per line")
    audit.add_argument("--detected-at", default=failure_taxonomy.JOB_START, choices=failure_taxonomy.DETECTION_POINTS)
    audit.add_argument("--mode", default="run")
    audit.add_argument("--job", default="")
    audit.add_argument("--source-commit", default="")
    for name, text in (("count", "print the number of distinct skipped subjects"), ("reindex", "rebuild skipped_subjects.json")):
        commands.add_parser(name, help=text).add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    if args.command == "from-audit":
        return _from_audit(args)
    if args.command == "count":
        print(len(skipped_subjects(args.output_root)))
        return 0
    index = reindex(args.output_root)
    print(f"skipped subjects: {len(index['subjects'])} ({index['count']} event(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
