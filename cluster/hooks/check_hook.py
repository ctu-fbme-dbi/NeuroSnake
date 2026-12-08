#!/usr/bin/env python3
"""Run one data hook on one subject in a temporary scratch and check the result.

Usage: python cluster/hooks/check_hook.py --hook PATH --config STUDY.yaml --subject ID [--hook-env K=V]... [--keep]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "workflow" / "lib"))

from neurosnake.cluster_staging import StagingError, build_plan  # noqa: E402
from neurosnake.errors import NeuroSnakeError  # noqa: E402
from neurosnake.inputs import resolve_input_cohort  # noqa: E402


class Report:
    def __init__(self) -> None:
        self.failed = 0

    def check(self, ok: bool, label: str, reason: str = "") -> None:
        if ok:
            print(f"PASS: {label}")
            return
        self.failed += 1
        print(f"FAIL: {label}: {reason}")


def parse_env_pair(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, value


def listing(root: Path) -> dict[str, tuple[bool, bool, int, int]]:
    found = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath, name)
            stat = path.lstat()
            found[path.relative_to(root).as_posix()] = (
                path.is_symlink(),
                path.is_dir(),
                stat.st_size,
                stat.st_mtime_ns,
            )
    return found


def top_names(root: Path) -> set[str]:
    return {path.name for path in root.iterdir()}


def changed(before: dict, after: dict) -> list[str]:
    return sorted(set(before) ^ set(after)) + sorted(
        key for key in set(before) & set(after) if before[key] != after[key]
    )


def last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def run_check(args: argparse.Namespace, workdir: Path, report: Report) -> None:
    hook = args.hook.resolve()
    config_path = args.config.resolve()
    subject = args.subject
    scratch = workdir / "scratch"
    if not hook.is_file() or not os.access(hook, os.X_OK):
        report.check(False, "hook", f"not an executable file: {hook}")
        return
    try:
        config = yaml.safe_load(config_path.read_text())
        plan = build_plan(config, [subject], scratch, REPO)
    except (StagingError, OSError, yaml.YAMLError) as exc:
        report.check(False, "staging plan", " ".join(str(exc).split()))
        return

    input_root = Path(config["input_path"])
    src = input_root / subject
    dst = scratch / "Data" / "input" / subject
    rewritten = scratch / "study.yaml"
    (scratch / "Data" / "output").mkdir(parents=True)
    dst.mkdir(parents=True)
    rewritten.write_text(yaml.safe_dump(plan.config, sort_keys=False))

    runtime = os.environ.get("NEUROSNAKE_CONTAINER_RUNTIME", "apptainer")
    env = dict(os.environ)
    env.update(dict(args.hook_env))
    env.update(
        {
            "SRC": str(src),
            "DST": str(dst),
            "SUBJECT": subject,
            "NEUROSNAKE_CONFIG": str(rewritten),
            "NEUROSNAKE_CHECKOUT": str(REPO),
            "NEUROSNAKE_SCRATCH": str(scratch),
            "NEUROSNAKE_CONTAINER_RUNTIME": runtime,
        }
    )

    src_before = listing(src)
    neighbours_before = (top_names(input_root), top_names(config_path.parent))

    try:
        proc = subprocess.run([str(hook)], env=env, cwd=scratch, capture_output=True, text=True)
        exit_status = proc.returncode
        detail = last_line(proc.stderr)
    except OSError as exc:
        exit_status, detail = -1, str(exc)
    report.check(
        exit_status == 0,
        "hook exit status",
        f"exit {exit_status}" + (f": {detail}" if detail else ""),
    )

    moved = changed(src_before, listing(src))
    report.check(not moved, "SRC unchanged", "modified: " + ", ".join(moved[:5]))

    neighbours_after = (top_names(input_root), top_names(config_path.parent))
    extra = [
        name
        for before, after in zip(neighbours_before, neighbours_after)
        for name in sorted(after ^ before)
    ]
    report.check(
        not extra,
        "no new entries beside the subject or the study file",
        "created or removed: " + ", ".join(extra),
    )

    try:
        resolve_input_cohort(yaml.safe_load(rewritten.read_text()), validate_content=True)
        report.check(True, "input provider")
    except NeuroSnakeError as exc:
        issues = exc.details if isinstance(exc.details, list) else []
        reasons = [f"[{item['code']}] {item['message']}" for item in issues if isinstance(item, dict)]
        report.check(False, "input provider", " ".join(reasons) or exc.record.message)

    probe_ready(hook, src, env, workdir, report, staged=exit_status == 0)


def probe_ready(hook: Path, src: Path, env: dict, workdir: Path, report: Report, staged: bool) -> None:
    before = (listing(workdir), listing(src))
    try:
        ready = subprocess.run(
            [str(hook), "--ready", str(src)],
            env=env,
            cwd=workdir / "scratch",
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        report.check(False, "--ready exit status", str(exc))
        return
    moved = changed(before[0], listing(workdir)) + changed(before[1], listing(src))
    report.check(not moved, "--ready writes nothing", "changed: " + ", ".join(moved[:5]))
    report.check(
        ready.returncode in (0, 1),
        "--ready exit status",
        f"exit {ready.returncode}" + (f": {last_line(ready.stderr)}" if ready.stderr.strip() else ""),
    )
    if staged and ready.returncode == 1:
        report.check(False, "ready disagrees with staging", "--ready exit 1 after a successful stage")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hook", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--hook-env", action="append", default=[], type=parse_env_pair, metavar="K=V")
    parser.add_argument("--keep", action="store_true", help="keep the temporary directory and print its path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workdir = Path(tempfile.mkdtemp(prefix="neurosnake-hook-"))
    report = Report()
    try:
        run_check(args, workdir, report)
    finally:
        if args.keep:
            print(f"KEPT: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    print("RESULT: FAIL" if report.failed else "RESULT: PASS")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
