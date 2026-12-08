"""Can the run read what it needs, right now? A check that takes seconds.

A cluster job reads its interpreter, containers, licence and mask directories
from network storage. A storage fault (a stale NFS file handle, an I/O error, a
mount that does not answer) is not a property of the data or of the method, and
it often clears within seconds. A job lost its start to
``.../bin/python: Stale file handle`` and nothing named the cause.

Every path is probed the way the run will use it: ``stat``, then one byte of a
file, or one entry of a directory and one byte of a file in it. The probes of a
round run side by side under one time limit, because a dead mount blocks instead
of failing. The outcomes are:

``ok``
    readable.
``missing``
    the path does not exist. Not decided here: the configuration preflight
    names the key. Reported, never blocking.
``denied``
    permission refused. Blocking at once (``ENV_PATH_UNREADABLE``): waiting
    does not change permissions.
``transient``
    a storage fault or a timeout. Probed again after a pause, a bounded number
    of times; if it persists the run stops with ``ENV_STORAGE_UNAVAILABLE``.

``ENV_STORAGE_UNAVAILABLE`` is failure class ``environment`` and is marked
retriable: the same job can be submitted again unchanged. The process exit
status for it is 75 (``EX_TEMPFAIL``), so a scheduler wrapper can tell it from a
rejected configuration (2) or a failed workflow (5).

Standard library only (PyYAML is needed only for ``--config``). Runs isolated:
``python -I environment_check.py --config study.yaml``.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

SCHEMA = "neurosnake.environment-check.v1"
EXIT_RETRIABLE = 75  # EX_TEMPFAIL
EXIT_BLOCKED = 2
CODE_STORAGE = "ENV_STORAGE_UNAVAILABLE"
CODE_UNREADABLE = "ENV_PATH_UNREADABLE"
CODE_INTERPRETER = "ENV_INTERPRETER_UNAVAILABLE"

DEFAULT_ATTEMPTS = 4
DEFAULT_WAIT_SECONDS = 5.0
DEFAULT_PROBE_TIMEOUT_SECONDS = 20.0

OK, MISSING, DENIED, TRANSIENT = "ok", "missing", "denied", "transient"

_MISSING_ERRNOS = {errno.ENOENT, errno.ENOTDIR}
_DENIED_ERRNOS = {errno.EACCES, errno.EPERM}
# Everything else is treated as a storage fault: ESTALE, EIO, ETIMEDOUT, EHOSTDOWN, ENODEV, ...
_SINGULARITY_NON_PATHS = {"enabled"}


def _error_name(error: OSError) -> str:
    return errno.errorcode.get(error.errno or 0, type(error).__name__)


def _read_one_byte(path: str) -> None:
    with open(path, "rb") as handle:
        handle.read(1)


def _probe_path_now(path: str) -> dict[str, Any]:
    """One attempt, no time limit. ``kind`` is what was found, not what was expected."""
    try:
        os.stat(path)
        if os.path.isdir(path):
            kind = "directory"
            with os.scandir(path) as entries:
                for entry in entries:
                    if entry.is_file():
                        _read_one_byte(entry.path)
                        break
        else:
            kind = "file"
            _read_one_byte(path)
    except OSError as error:
        if error.errno in _MISSING_ERRNOS:
            outcome = MISSING
        elif error.errno in _DENIED_ERRNOS:
            outcome = DENIED
        else:
            outcome = TRANSIENT
        return {"outcome": outcome, "error": _error_name(error), "message": os.strerror(error.errno or 0)}
    return {"outcome": OK, "kind": kind}


def _run_round(actions: Mapping[str, Callable[[], dict[str, Any]]], seconds: float) -> dict[str, dict[str, Any]]:
    """Run every probe at once, each in its own thread, and wait at most ``seconds`` in all.

    A dead mount blocks instead of failing, and blocked calls cannot be cancelled: a probe that has
    not returned in time is a storage fault, and a round costs one time limit however many paths hang.
    """
    results: dict[str, dict[str, Any]] = {}

    def run(label: str, action: Callable[[], dict[str, Any]]) -> None:
        results[label] = action()

    workers = [threading.Thread(target=run, args=item, daemon=True) for item in actions.items()]
    for worker in workers:
        worker.start()
    deadline = time.monotonic() + seconds
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))
    late = {"outcome": TRANSIENT, "error": "TIMEOUT", "message": f"no answer within {seconds:g} s"}
    return {label: dict(results.get(label) or late) for label in actions}


def probe_path(path: str, *, timeout: float = DEFAULT_PROBE_TIMEOUT_SECONDS) -> dict[str, Any]:
    return _run_round({"path": lambda: _probe_path_now(path)}, timeout)["path"]


def probe_interpreter(python: str, *, timeout: float = DEFAULT_PROBE_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Start the interpreter and run nothing. A binary that cannot be read fails here."""
    try:
        done = subprocess.run(
            [python, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"outcome": TRANSIENT, "error": "TIMEOUT", "message": f"no answer within {timeout:g} s"}
    except OSError as error:
        outcome = MISSING if error.errno in _MISSING_ERRNOS else DENIED if error.errno in _DENIED_ERRNOS else TRANSIENT
        return {"outcome": outcome, "error": _error_name(error), "message": os.strerror(error.errno or 0)}
    if done.returncode == 0:
        return {"outcome": OK, "kind": "interpreter"}
    text = done.stderr.decode("utf-8", "replace").strip().splitlines()
    return {
        "outcome": TRANSIENT, "error": f"EXIT_{done.returncode}",
        "message": text[-1][:200] if text else f"exit status {done.returncode}",
    }


def config_targets(config: Mapping[str, Any], subjects: Sequence[str] = ()) -> list[tuple[str, str]]:
    """``(label, path)`` for everything a run reads from the host before it computes."""
    targets: list[tuple[str, str]] = []

    def add(label: str, value: Any) -> None:
        if isinstance(value, str) and value.startswith("/") and "<" not in value:
            targets.append((label, value))

    singularity = config.get("singularity") or {}
    if singularity.get("enabled", True):
        for key, value in sorted(singularity.items()):
            if key not in _SINGULARITY_NON_PATHS:
                add(f"singularity.{key}", value)
    masks = config.get("masks") or {}
    add("masks.path", masks.get("path"))
    add("masks.exclusion_mask_dir.path", (masks.get("exclusion_mask_dir") or {}).get("path"))
    for key in ("oasis_brain_masks_ants", "fsl_templates", "input_path"):
        add(key, config.get(key))
    input_path = config.get("input_path")
    if isinstance(input_path, str) and input_path.startswith("/"):
        for subject in subjects:
            add(f"input_path/{subject}", os.path.join(input_path, subject))
    return targets


def check_environment(
    targets: Iterable[tuple[str, str]],
    *,
    interpreters: Iterable[tuple[str, str]] = (),
    attempts: int = DEFAULT_ATTEMPTS,
    wait: float = DEFAULT_WAIT_SECONDS,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Probe every target; probe the transient ones again, at most ``attempts`` times in all."""
    probes: dict[str, dict[str, Any]] = {}
    actions: dict[str, Callable[[], dict[str, Any]]] = {}
    for label, path in targets:
        probes[label] = {"label": label, "path": path, "attempts": 0}
        actions[label] = lambda path=path: _probe_path_now(path)
    for label, python in interpreters:
        probes[label] = {"label": label, "path": python, "attempts": 0}
        actions[label] = lambda python=python: probe_interpreter(python, timeout=timeout)
    started = time.monotonic()
    pending = list(probes)
    rounds = 0
    for attempt in range(1, max(1, attempts) + 1):
        rounds = attempt
        outcomes = _run_round({label: actions[label] for label in pending}, timeout)
        for label in pending:
            result = outcomes[label]
            record = probes[label]
            if result["outcome"] == TRANSIENT:
                record.setdefault("faults", []).append(result["error"])
            record.update(result, attempts=attempt)
        pending = [label for label in pending if probes[label]["outcome"] == TRANSIENT]
        if not pending or attempt == max(1, attempts):
            break
        sleep(wait)
    records = list(probes.values())
    transient = [record for record in records if record["outcome"] == TRANSIENT]
    denied = [record for record in records if record["outcome"] == DENIED]
    recovered = [record for record in records if record["outcome"] == OK and record.get("faults")]
    if transient:
        code, verdict = CODE_STORAGE, "fail"
    elif denied:
        code, verdict = CODE_UNREADABLE, "fail"
    else:
        code, verdict = None, "pass"
    return {
        "schema_version": SCHEMA,
        "verdict": verdict,
        "code": code,
        "failure_class": "environment" if code else None,
        "retriable": bool(transient),
        "rounds": rounds,
        "max_attempts": max(1, attempts),
        "wait_seconds": wait,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "recovered": [record["label"] for record in recovered],
        "missing": [record["label"] for record in records if record["outcome"] == MISSING],
        "probes": records,
    }


def failure_message(record: Mapping[str, Any]) -> str:
    """One paragraph that says what failed, that it is not about the data, and what to do."""
    bad = [probe for probe in record["probes"] if probe["outcome"] in (TRANSIENT, DENIED)]
    listed = "; ".join(f"{probe['label']} ({probe.get('error')}: {probe.get('message')})" for probe in bad)
    if record.get("code") == CODE_STORAGE:
        return (
            f"storage did not answer for {len([p for p in bad if p['outcome'] == TRANSIENT])} path(s) after "
            f"{record['rounds']} attempt(s): {listed}. This is an infrastructure fault, not a data or method "
            "error; nothing was staged or computed. Submit the same job again."
        )
    return f"permission refused for {len(bad)} path(s): {listed}. Nothing was staged or computed."


def exit_status(record: Mapping[str, Any]) -> int:
    if record["verdict"] == "pass":
        return 0
    return EXIT_RETRIABLE if record.get("retriable") else EXIT_BLOCKED


def _positive(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that a run can read its environment, with a bounded retry.")
    parser.add_argument("--config", help="study YAML; its containers, licence, mask and input roots are probed")
    parser.add_argument("--subjects", nargs="*", default=[], help="subject directories under input_path to probe")
    parser.add_argument("--path", action="append", default=[], metavar="LABEL=PATH", help="extra path; repeatable")
    parser.add_argument("--interpreter", action="append", default=[], metavar="PYTHON", help="run `PYTHON -c pass`")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS)
    parser.add_argument("--wait", type=_positive, default=DEFAULT_WAIT_SECONDS, help="seconds between attempts")
    parser.add_argument("--timeout", type=_positive, default=DEFAULT_PROBE_TIMEOUT_SECONDS, help="seconds per probe")
    parser.add_argument("--json", help="write the record here")
    args = parser.parse_args(argv)
    if args.attempts < 1:
        parser.error("--attempts must be at least 1")

    targets: list[tuple[str, str]] = []
    if args.config:
        targets.append(("config", os.path.abspath(args.config)))
    for item in args.path:
        label, separator, path = item.partition("=")
        if not separator or not path:
            parser.error(f"--path expects LABEL=PATH: {item}")
        targets.append((label, path))
    # The configuration itself may sit on the faulty storage: read it inside the retry.
    first = check_environment(targets, attempts=args.attempts, wait=args.wait, timeout=args.timeout)
    record = first
    if first["verdict"] == "pass" and args.config and "config" not in first["missing"]:
        import yaml

        with open(args.config, encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        if not isinstance(config, dict):
            parser.error("the configuration root must be a mapping")
        record = check_environment(
            [*targets, *config_targets(config, args.subjects)],
            interpreters=[(f"interpreter:{index}", python) for index, python in enumerate(args.interpreter)],
            attempts=args.attempts, wait=args.wait, timeout=args.timeout,
        )
    elif first["verdict"] == "pass" and args.interpreter:
        record = check_environment(
            targets, interpreters=[(f"interpreter:{index}", python) for index, python in enumerate(args.interpreter)],
            attempts=args.attempts, wait=args.wait, timeout=args.timeout,
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=1, sort_keys=True)
            handle.write("\n")
    counts: dict[str, int] = {}
    for probe in record["probes"]:
        counts[probe["outcome"]] = counts.get(probe["outcome"], 0) + 1
    print(
        "NEUROSNAKE_ENVIRONMENT_CHECK=" + record["verdict"]
        + f" probes={len(record['probes'])} rounds={record['rounds']} "
        + " ".join(f"{name}={counts[name]}" for name in sorted(counts))
        + (f" recovered={','.join(record['recovered'])}" if record["recovered"] else ""),
        flush=True,
    )
    if record["verdict"] != "pass":
        print(
            f"ERROR [{record['code']}]: {failure_message(record)}\n  failure class: environment"
            + (" (retriable infrastructure fault)" if record["retriable"] else ""),
            file=sys.stderr,
        )
    status = exit_status(record)
    sys.stdout.flush()
    sys.stderr.flush()
    # A probe that never returned still holds a thread on the dead mount; do not wait for it.
    os._exit(status)


if __name__ == "__main__":
    main()
