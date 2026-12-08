#!/usr/bin/env python3
"""Copy the outputs of finished Snakemake jobs to persistent storage during a run.

A cluster job keeps its results on node scratch until the final copy-back. A
scheduler stop, a node failure or a kill during that copy loses them. This
helper runs beside Snakemake and copies, every ``--interval`` seconds, the
declared outputs of jobs that Snakemake has reported as finished. Outputs of
running jobs are never copied, so the persistent tree only ever holds complete
files.

Finished jobs are read from the Snakemake log (the per-attempt
``.neurosnake/attempts/*/snakemake.log``)::

    localrule tckgen_...:
        output: /scratch/.../left_all.tck, /scratch/.../left_all_seeds.csv
        jobid: 134
    ...
    Finished jobid: 134 (Rule: tckgen_...)

It writes ``<state-dir>/<job>.json`` with ``state: incremental``; the launcher
replaces it by ``complete`` or ``interrupted`` in its final copy-back. Standard
library only; rsync does the transfer. Failures are logged and never stop the
run.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import Iterable

RULE = re.compile(r"^(?:local)?(?:rule|checkpoint) (\w+):\s*$")
OUTPUT = re.compile(r"^\s+output: (.+)$")
JOBID = re.compile(r"^\s+jobid: (\d+)\s*$")
FINISHED = re.compile(r"^Finished jobid: (\d+) \(Rule: (\w+)\)")


def finished_outputs(lines: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    """Outputs of finished jobs, in completion order, and finished counts per rule."""

    declared: dict[str, list[str]] = {}
    pending_outputs: list[str] | None = None
    in_block = False
    done: list[str] = []
    seen: set[str] = set()
    per_rule: dict[str, int] = {}
    for raw in lines:
        line = raw.rstrip("\n")
        if RULE.match(line):
            in_block, pending_outputs = True, []
            continue
        if in_block:
            matched = OUTPUT.match(line)
            if matched:
                pending_outputs = [item.strip() for item in matched.group(1).split(", ") if item.strip()]
                continue
            matched = JOBID.match(line)
            if matched:
                declared[matched.group(1)] = pending_outputs or []
                # A job that starts (again) on an output makes it unfinished until it reports.
                for path in pending_outputs or []:
                    if path in seen:
                        seen.discard(path)
                        done.remove(path)
                in_block = False
                continue
            if line and not line.startswith(" "):
                in_block = False
        matched = FINISHED.match(line)
        if matched:
            per_rule[matched.group(2)] = per_rule.get(matched.group(2), 0) + 1
            for path in declared.pop(matched.group(1), []):
                if path not in seen:
                    seen.add(path)
                    done.append(path)
    return done, per_rule


def read_logs(pattern: str) -> list[str]:
    lines: list[str] = []
    for path in sorted(glob.glob(pattern), key=lambda item: (os.path.getmtime(item), item)):
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                lines.extend(handle)
        except OSError:
            continue
    return lines


def relative_existing(paths: Iterable[str], source_root: str) -> list[str]:
    root = os.path.realpath(source_root)
    selected = []
    for path in paths:
        real = os.path.realpath(path)
        if real == root or not real.startswith(root + os.sep) or not os.path.lexists(real):
            continue
        selected.append(os.path.relpath(real, root))
    return selected


def rsync_command(list_file: str, source_root: str, destination: str) -> list[str]:
    return [
        "rsync", "--archive", "--recursive", "--no-owner", "--no-group", "--partial",
        "--partial-dir=.neurosnake-rsync-partial", "--chmod=ug+rwX,o-rwx,Dg+s",
        "--files-from", list_file, source_root.rstrip("/") + "/", destination.rstrip("/") + "/",
    ]


def write_state(state_dir: str, job: str, record: dict) -> None:
    os.makedirs(state_dir, exist_ok=True)
    target = os.path.join(state_dir, f"{job}.json")
    handle, temporary = tempfile.mkstemp(dir=state_dir, prefix=f".{job}.")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=1, sort_keys=True)
        stream.write("\n")
    os.chmod(temporary, 0o660)
    os.replace(temporary, target)


def sync_once(args: argparse.Namespace, already: set[str]) -> dict:
    outputs, per_rule = finished_outputs(read_logs(args.log_glob))
    relative = relative_existing(outputs, args.source_root)
    # An output being recomputed leaves the finished set and is copied again when done.
    already.intersection_update(relative)
    new = [path for path in relative if path not in already]
    extras = [item for item in args.always if os.path.lexists(os.path.join(args.source_root, item))]
    status = 0
    if new or extras:
        os.makedirs(args.destination, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".lst", delete=False, encoding="utf-8") as handle:
            handle.write("\n".join([*new, *extras]) + "\n")
            list_file = handle.name
        try:
            status = subprocess.run(
                rsync_command(list_file, args.source_root, args.destination), check=False
            ).returncode
        finally:
            os.unlink(list_file)
        if status == 0:
            already.update(new)
    record = {
        "schema_version": "neurosnake.copyback-state.v1",
        "job": args.job,
        "state": "incremental",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "finished_jobs": sum(per_rule.values()),
        "finished_jobs_by_rule": dict(sorted(per_rule.items())),
        "copied_outputs": len(already),
        "last_rsync_status": status,
        "note": "Outputs of finished Snakemake jobs only; the final copy-back replaces this record.",
    }
    try:
        write_state(args.state_dir, args.job, record)
    except OSError as exc:
        print(f"[INCREMENTAL_COPYBACK] state not written: {exc}", file=sys.stderr)
    print(
        f"[INCREMENTAL_COPYBACK] finished_jobs={record['finished_jobs']} new_outputs={len(new)} "
        f"copied_outputs={len(already)} rsync_status={status}",
        flush=True,
    )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--log-glob", required=True, help="glob of Snakemake logs of this run")
    parser.add_argument("--source-root", required=True, help="scratch output root")
    parser.add_argument("--destination", required=True, help="persistent output root")
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--interval", type=int, default=1800, help="seconds between passes")
    parser.add_argument("--always", action="append", default=[], help="path under source root copied on every pass")
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    args = parser.parse_args(argv)
    if not os.path.isabs(args.destination) or args.destination.rstrip("/") == "":
        parser.error("--destination must be an absolute non-root path")
    if args.interval < 1:
        parser.error("--interval must be positive")

    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
    signal.signal(signal.SIGINT, lambda *_: stopping.append(True))
    already: set[str] = set()
    while True:
        try:
            sync_once(args, already)
        except Exception as exc:  # noqa: BLE001 - never take the run down
            print(f"[INCREMENTAL_COPYBACK] pass failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if args.once or stopping:
            return 0
        deadline = time.monotonic() + args.interval
        while time.monotonic() < deadline and not stopping:
            time.sleep(min(5, max(0.1, deadline - time.monotonic())))
        if stopping:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
