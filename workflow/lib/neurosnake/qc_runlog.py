"""Planned-versus-executed summary from a Snakemake attempt log.

Only rule names, job ids, subject wildcards, timestamps and the exception class
are extracted.  Raw log lines (which may contain paths or identifiers) are
never copied into the report.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

# Report stage -> rule-name patterns that implement it.
STAGE_RULE_PATTERNS: dict[str, tuple[str, ...]] = {
    "input_gradients": (r"^conversion_", r"^import_hcp", r"^t1_mif_to_nifti"),
    "denoise_gibbs": (r"^denoise_", r"^degibbs_"),
    "topup_eddy": (r"^prepare_B0s", r"^eddy_", r"^topup"),
    "bias_correction": (r"^bias_correction",),
    "brain_extraction": (
        r"^t1_brain_", r"^t1_bias_correction", r"^b0_brain_mask", r"^mask_preparation",
        r"^synthstrip",
    ),
    "registration": (
        r"^mni_to_t1", r"^t1_to_dwi", r"^rigid_t1_2dwi", r"^t1_2dwi_fsl$", r"^mni2t1_ants$",
        r"^ants_registration", r"^registration_",
    ),
    "registered_masks": (
        r"^mni2t1_(seed|targets|exclusion)", r"^t1_2dwi_(seed|targets|exclusion)",
        r"^merge_exclusions", r"^create_midline", r"^seed_mni2dwi", r"^target_",
    ),
    "ventricle_correction": (r"ventric", r"^t1_segmentation", r"^atropos", r"^select_atropos"),
    "tensor_fit": (r"^tensor_fit",),
    "fod_5tt": (r"^tt5_", r"^gmwmi_", r"^fod_", r"^response_"),
    "bedpostx": (r"^bedpostx",),
    "tractography": (
        r"prob_tractography", r"^tckgen", r"^postanalysis_", r"^seal_", r"^validate_",
        r"^prepare_(composite|competitive)", r"_to_mif_mrtrix$", r"^create_composite",
        r"^qc_tdi",
    ),
    "wta_segmentation": (r"^combine_", r"^collect_", r"compartment"),
    "dwi_shell_summary": (r"^dwi_shell_summary",),
    "qc": (r"^qc_stage_", r"subject_qc", r"^all$"),
}

_TIMESTAMP = re.compile(r"^\[(\w{3} \w{3} +\d+ \d\d:\d\d:\d\d \d{4})\]$")
_RULE_START = re.compile(r"^(?:local)?(?:rule|checkpoint) (\w+):$")
_FINISHED = re.compile(r"^Finished job(?:id)?:? (\d+)(?: \(Rule: (\w+)\))?\.?$")
_ERROR = re.compile(r"^Error in rule (\w+):$")
_JOBID = re.compile(r"^\s+jobid: (\d+)$")
_WILDCARDS = re.compile(r"^\s+wildcards: (.*)$")
_EXCEPTION = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))\b")


def stage_for_rule(rule: str) -> str:
    for stage, patterns in STAGE_RULE_PATTERNS.items():
        if any(re.search(pattern, rule) for pattern in patterns):
            return stage
    return "other"


def _parse_time(text: str) -> datetime | None:
    try:
        return datetime.strptime(" ".join(text.split()), "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return None


def _wildcard_subject(text: str) -> str | None:
    for part in text.split(","):
        key, _, value = part.strip().partition("=")
        if key == "subject":
            return value
    return None


def parse_snakemake_log(text: str, subject: str | None = None) -> dict[str, Any]:
    """Summarise the last Snakemake invocation recorded in ``text``.

    ``planned`` counts are the DAG totals printed by Snakemake (all subjects);
    started/finished/failed counts and durations are filtered to ``subject``
    when the job carries a ``subject`` wildcard (jobs without it are shared
    and always included).
    """

    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Building DAG of jobs")]
    segment = lines[starts[-1]:] if starts else lines
    for start in reversed(starts):
        candidate = lines[start:]
        if any(line.startswith("Job stats:") for line in candidate[:400]):
            segment = candidate
            break
    planned: dict[str, int] = {}
    in_stats = False
    for index, line in enumerate(segment):
        if line.startswith("Job stats:"):
            in_stats = True
            planned = {}
            continue
        if in_stats:
            if not line.strip():
                if planned:
                    break
                continue
            if line.startswith(("job", "---")):
                continue
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                if parts[0] == "total":
                    break
                planned[parts[0]] = int(parts[1])
    nothing_to_do = any("Nothing to be done" in line for line in segment)

    jobs: dict[int, dict[str, Any]] = {}
    current_time: datetime | None = None
    current_job: dict[str, Any] | None = None
    exception_classes: list[str] = []
    pending_error: str | None = None
    for line in segment:
        match = _TIMESTAMP.match(line)
        if match:
            current_time = _parse_time(match.group(1))
            continue
        match = _RULE_START.match(line)
        if match:
            current_job = {"rule": match.group(1), "start": current_time, "state": "started"}
            pending_error = None
            continue
        match = _ERROR.match(line)
        if match:
            pending_error = match.group(1)
            current_job = None
            continue
        match = _JOBID.match(line)
        if match:
            job_id = int(match.group(1))
            if pending_error:
                job = jobs.setdefault(job_id, {"rule": pending_error, "start": None})
                job["state"] = "failed"
                job["end"] = current_time
                pending_error = None
            elif current_job is not None and "id" not in current_job:
                current_job["id"] = job_id
                jobs[job_id] = current_job
            continue
        match = _WILDCARDS.match(line)
        if match and current_job is not None:
            current_job["subject"] = _wildcard_subject(match.group(1))
            continue
        match = _FINISHED.match(line.strip())
        if match:
            job_id = int(match.group(1))
            job = jobs.setdefault(job_id, {"rule": match.group(2) or "?", "start": None})
            job["state"] = "finished"
            job["end"] = current_time
            continue
        match = _EXCEPTION.match(line)
        if match and match.group(1) not in exception_classes:
            exception_classes.append(match.group(1))

    rules: dict[str, dict[str, Any]] = {}
    first_failure: dict[str, Any] | None = None
    for job_id in sorted(jobs):
        job = jobs[job_id]
        job_subject = job.get("subject")
        if subject is not None and job_subject not in (None, subject):
            continue
        entry = rules.setdefault(
            job["rule"],
            {
                "rule": job["rule"],
                "stage": stage_for_rule(job["rule"]),
                "planned": planned.get(job["rule"]),
                "started": 0,
                "finished": 0,
                "failed": 0,
                "seconds": 0.0,
            },
        )
        entry["started"] += 1
        state = job.get("state")
        if state == "finished":
            entry["finished"] += 1
        elif state == "failed":
            entry["failed"] += 1
            if first_failure is None:
                first_failure = {"rule": job["rule"], "stage": entry["stage"]}
        if job.get("start") and job.get("end"):
            entry["seconds"] += max(0.0, (job["end"] - job["start"]).total_seconds())
    for rule, count in planned.items():
        rules.setdefault(
            rule,
            {
                "rule": rule,
                "stage": stage_for_rule(rule),
                "planned": count,
                "started": 0,
                "finished": 0,
                "failed": 0,
                "seconds": 0.0,
            },
        )
    for entry in rules.values():
        entry["seconds"] = round(entry["seconds"], 1)
        if entry["failed"]:
            entry["state"] = "failed"
        elif entry["started"] > entry["finished"]:
            entry["state"] = "incomplete"
        elif entry["finished"]:
            entry["state"] = "done"
        else:
            entry["state"] = "not reached"
    stage_summary: dict[str, dict[str, Any]] = {}
    for entry in rules.values():
        summary = stage_summary.setdefault(
            entry["stage"],
            {"planned": 0, "finished": 0, "failed": 0, "incomplete": 0, "seconds": 0.0},
        )
        summary["planned"] += entry["planned"] or 0
        summary["finished"] += entry["finished"]
        summary["failed"] += entry["failed"]
        summary["incomplete"] += max(0, entry["started"] - entry["finished"] - entry["failed"])
        summary["seconds"] = round(summary["seconds"] + entry["seconds"], 1)
    return {
        "planned_total": sum(planned.values()),
        "nothing_to_do": nothing_to_do and not planned,
        "rules": sorted(rules.values(), key=lambda item: (list(STAGE_RULE_PATTERNS).index(item["stage"]) if item["stage"] in STAGE_RULE_PATTERNS else 99, item["rule"])),
        "stages": stage_summary,
        "first_failure": first_failure,
        "exception_classes": exception_classes,
    }
