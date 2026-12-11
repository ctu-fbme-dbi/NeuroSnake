#!/usr/bin/env python3
"""Verify a completed NeuroSnake demo run against the phantom manifest.

Every expectation is read from ``phantom_manifest.json``. Nothing about the
design is hard-coded here except the file layout the pipeline writes. Seven
checks run in order in ``fast`` mode (eight in ``full`` mode), and the exit
status is 0 only when all of them pass:

    integrity               files, grids, containers, RNG receipts, map values, bundles
    bilateral_targets       A, B and C each reach the seed and own some territory
    sub_dominant            S2 reaches C while the strict WTA majority is B, per readout
    same_draw               one tractogram per (hemisphere, backend) feeds both MRtrix readouts
    unassigned_state        pocket voxels stay unassigned in every typed output
    expected_winners        every manifest expectation and FSL Zone 1 contrast holds
    find_the_biggest_parity 100% parity between FSL find_the_biggest and NeuroSnake WTA

The full profile (--profile full) checks all three registration backends
(``ants``, ``fsl``, ``fs``) and adds ``mrtrix_label_map``: the MRtrix3
composite P3 label map across ``ants``, ``fsl`` and ``fs``.

Every run also exports ``verifier_thresholds.json`` and ``verifier_thresholds.md``
tabulating every check ID, metric, operator and exact pass threshold.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import nibabel as nib
import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
WORKFLOW_LIB = REPO_ROOT / "workflow" / "lib"
for _p in (WORKFLOW_LIB, DEMO_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from neurosnake.labels import AssignmentState  # noqa: E402
from neurosnake.traversal_postanalysis import (  # noqa: E402
    DYNAMIC_TARGET_CONTRACT,
    TWO_ARM_FIRST_ENTRY_POLICY,
    verify_traversal_bundle,
)
from run_fsl_first_entry import load_source as load_fsl_receipt_source  # noqa: E402

SCHEMA_VERSION = "neurosnake.demo-verification.v2"
THRESHOLD_CATALOG_SCHEMA = "neurosnake.verifier-thresholds.v1"
FTB_REPORT_SCHEMA = "neurosnake.find-the-biggest-parity.v1"
FSL_FIRST_ENTRY_RECEIPT_SCHEMA = "neurosnake.fsl-first-entry-receipt.v1"
SUBJECT = "demo"
HEMISPHERES = ("left", "right")
ZONES = ("S1", "S2", "S3", "pocket")
READOUTS = ("fsl_visit_count", "fsl_first_entry", "mrtrix_first_entry", "mrtrix_traversal")
ESTIMATORS = ("traversal", "first_entry")
PROFILE_BACKENDS: dict[str, tuple[str, ...]] = {
    "fast": ("ants",),
    "full": ("ants", "fsl", "fs"),
}
UNASSIGNED = "unassigned"
UNASSIGNED_LABEL_NAME = "unassigned_no_hit_or_tie"
ZONE_COVERAGE_MIN = 0.8
SECONDARY_BACKEND_ZONE_COVERAGE_MIN = 0.7
SUB_DOMINANT_FRACTION_MIN = 0.5
FIRST_ENTRY_TOLERANCE = 1e-6
FTB_UNIQUE_MAX_PARITY_MIN = 1.0
ALGORITHM = "ants"
CELL_RULE = "traversal_cell_mrtrix_st"
QC_GATE_RULES = ("build_subject_qc_report", "gate_subject_qc")
EVIDENCE_NAME = "postanalysis_evidence"
IMMUTABILITY_NAME = "tractogram_immutability.json"
CONTAINER_VALIDATION_NAME = "container-validation.tsv"
MRTRIX_COMMIT_NAME = "mrtrix_commit.json"
NATIVE_GATE_NAME = "native_gate"
CELL_CONTAINER = "mrtrix_with_fsl"
REQUIRED_CONTAINERS = ("fsl", "ants", "bash_python", CELL_CONTAINER, "mrtrix_with_ants")
FULL_REQUIRED_CONTAINERS = (*REQUIRED_CONTAINERS, "freesurfer_fsl_ants")
PROFILE_REQUIRED_CONTAINERS: dict[str, tuple[str, ...]] = {
    "fast": REQUIRED_CONTAINERS,
    "full": FULL_REQUIRED_CONTAINERS,
}
SHA256_RE = re.compile(r"[0-9a-f]{64}")
SPEC_KEYS = frozenset({"winner", "positive", "not_above_winner", "min_ratio"})
RATIO_KEY = re.compile(r"(?P<numerator>.+)_over_(?P<denominator>.+)")

STATS_ROW = re.compile(r"^(\S+)\s+(\d+)\s*$")
RULE_HEADER = re.compile(r"^(?:localrule|rule|checkpoint) (\S+):\s*$")
JOBID_LINE = re.compile(r"^\s+jobid: (\d+)\s*$")
WILDCARDS_LINE = re.compile(r"^\s+wildcards: (.*)$")
SHELL_LINE = re.compile(r"^Shell command: (.*)$")
TIMESTAMP_LINE = re.compile(r"^\[([A-Za-z]{3} [A-Za-z]{3} +\d{1,2} \d{2}:\d{2}:\d{2} \d{4})\]\s*$")
FINISHED_LINE = re.compile(r"^Finished jobid: (\d+) \(Rule: (\S+)\)")
COMPLETE_LINE = re.compile(r"\d+ of \d+ steps \(100%\) done")
ERROR_LINE = re.compile(r"Error in rule\b")
TCKGEN_TOOL = "tckgen"
CELL_SCRIPT = "run_traversal_cell.py"

FULL_ENGINE_RULES = frozenset(
    {
        "tckgen_composite_mrtrix_ct_competitive_weighted",
        "postanalysis_native_target_stop_mrtrix_ct_competitive",
        "seal_p3_bundle_mrtrix_ct_competitive",
        "validate_mrtrix_ct_competitive",
        "combine_competitive_compartments_mrtrix_ct_weighted",
        "mrtrix_competitive_results_to_nifti",
        "qc_tdi_mrtrix",
    }
)


class VerificationError(AssertionError):
    """A demo expectation that did not hold."""


@dataclass
class CheckResult:
    name: str
    status: str
    message: str
    details: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }


@dataclass(frozen=True)
class Readout:
    """Continuous per-target maps and the typed WTA map of one readout."""

    key: str
    hits: dict[str, Path]
    wta: Path


@dataclass(frozen=True)
class Job:
    """One printed rule block. Its ``jobid`` ties it to a ``Finished jobid`` line."""

    rule: str
    jobid: int | None
    lines: tuple[str, ...]
    start_timestamp: str | None = None
    end_timestamp: str | None = None

    @property
    def wildcards(self) -> dict[str, str]:
        for line in self.lines:
            match = WILDCARDS_LINE.match(line)
            if match:
                pairs = match.group(1).split(",")
                return dict(pair.strip().split("=", 1) for pair in pairs if "=" in pair)
        return {}

    def hemisphere(self) -> str | None:
        """Hemisphere from the wildcards line only. There is no fallback."""
        return self.wildcards.get("hemisphere")

    def algorithm(self) -> str | None:
        """Registration algorithm (`alg`) from the wildcards line if present."""
        return self.wildcards.get("alg")

    def duration_seconds(self) -> float | None:
        if not self.start_timestamp or not self.end_timestamp:
            return None
        try:
            t0 = datetime.strptime(self.start_timestamp, "%a %b %d %H:%M:%S %Y")
            t1 = datetime.strptime(self.end_timestamp, "%a %b %d %H:%M:%S %Y")
        except ValueError:
            return None
        return max(0.0, (t1 - t0).total_seconds())

    def shell_commands(self) -> list[str]:
        """Real ``Shell command:`` values, ``None`` excluded."""
        commands: list[str] = []
        continuing = False
        for line in self.lines:
            if TIMESTAMP_LINE.match(line):
                continuing = False
                continue
            match = SHELL_LINE.match(line)
            if match:
                commands.append(match.group(1))
                continuing = True
            elif continuing:
                commands[-1] += "\n" + line
        return [command for command in commands if command != "None"]


@dataclass(frozen=True)
class SnakemakeLog:
    blocks: tuple[Job, ...]
    executed: tuple[Job, ...]
    planned_total: int | None
    planned_per_rule: dict[str, int]
    complete: bool
    error_count: int


def _block_jobid(lines: list[str]) -> int | None:
    for line in lines:
        match = JOBID_LINE.match(line)
        if match:
            return int(match.group(1))
    return None


def parse_snakemake_log(text: str) -> SnakemakeLog:
    """Read the rule blocks, the first Job stats table, timestamps, and Finished lines."""
    blocks: list[tuple[str, list[str], str | None]] = []
    finished: list[tuple[int, str, str | None]] = []
    planned_total: int | None = None
    planned_per_rule: dict[str, int] = {}
    stats_tables = 0
    in_stats = False
    current: list[str] | None = None
    last_timestamp: str | None = None
    complete = False
    error_count = 0
    for line in text.splitlines():
        ts_match = TIMESTAMP_LINE.match(line)
        if ts_match:
            last_timestamp = " ".join(ts_match.group(1).split())
            if current is not None:
                current.append(line)
            continue
        if line.strip() == "Job stats:":
            stats_tables += 1
            in_stats = stats_tables == 1
            current = None
            continue
        if in_stats:
            row = STATS_ROW.match(line)
            if row:
                if row.group(1) == "total":
                    planned_total = int(row.group(2))
                else:
                    planned_per_rule[row.group(1)] = int(row.group(2))
                continue
            if not line.strip() and (planned_per_rule or planned_total is not None):
                in_stats = False
            continue
        if COMPLETE_LINE.fullmatch(line.strip()):
            complete = True
        if ERROR_LINE.search(line):
            error_count += 1
        header = RULE_HEADER.match(line)
        if header:
            current = []
            blocks.append((header.group(1), current, last_timestamp))
            continue
        finish = FINISHED_LINE.match(line)
        if finish:
            finished.append((int(finish.group(1)), finish.group(2), last_timestamp))
            current = None
            continue
        if current is not None:
            current.append(line)

    parsed_blocks = [
        Job(rule, _block_jobid(lines), tuple(lines), start_timestamp=start_ts)
        for rule, lines, start_ts in blocks
    ]
    by_id: dict[int, Job] = {}
    for job in parsed_blocks:
        if job.jobid is not None:
            by_id.setdefault(job.jobid, job)
    executed = []
    for jobid, rule, end_ts in finished:
        block = by_id.get(jobid)
        executed.append(
            Job(
                rule,
                jobid,
                block.lines if block else (),
                start_timestamp=block.start_timestamp if block else None,
                end_timestamp=end_ts,
            )
        )
    return SnakemakeLog(
        blocks=tuple(parsed_blocks),
        executed=tuple(executed),
        planned_total=planned_total,
        planned_per_rule=planned_per_rule,
        complete=complete,
        error_count=error_count,
    )


def _required(mapping, key: str, context: str):
    if not isinstance(mapping, dict) or key not in mapping:
        raise VerificationError(f"{context} lacks required key {key!r}")
    return mapping[key]


def _describe(error: Exception) -> str:
    if isinstance(error, KeyError):
        return f"missing required key {error.args[0]!r}"
    if isinstance(error, VerificationError):
        return str(error)
    return f"{type(error).__name__}: {error}"


def _load_json(path: Path):
    if not path.is_file():
        raise VerificationError(f"missing expected output: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise VerificationError(f"invalid JSON in {path}: {error}") from error


def _read_json(path: Path) -> dict:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise VerificationError(f"{path} must hold a JSON object")
    return payload


def _read_tsv(path: Path) -> list[dict]:
    if not path.is_file():
        raise VerificationError(f"missing expected output: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def strict_majority(values: np.ndarray) -> tuple[int | None, dict[int, int]]:
    """The label holding more than half the values, or None. Ties and pluralities fail."""
    counts = Counter(int(value) for value in values.tolist())
    total = sum(counts.values())
    if not total:
        return None, {}
    label, count = counts.most_common(1)[0]
    winner = label if 2 * count > total else None
    return winner, dict(sorted(counts.items()))


def _scope_key(demo: "Demo", hemisphere: str, backend: str) -> str:
    if len(demo.backends) == 1 and backend == ALGORITHM:
        return hemisphere
    return f"{hemisphere} ({backend})"


class Demo:
    """Paths, manifest expectations and cached arrays for one demo run."""

    def __init__(
        self,
        demo_dir: Path,
        output_root: Path,
        run_dir: Path,
        subject: str,
        recompute_containers: bool = False,
        profile: str = "fast",
    ) -> None:
        if profile not in PROFILE_BACKENDS:
            raise VerificationError(f"unsupported profile {profile!r}")
        self.demo_dir = demo_dir
        self.run_dir = run_dir
        self.subject = subject
        self.recompute_containers = recompute_containers
        self.profile = profile
        self.backends = PROFILE_BACKENDS[profile]
        self.required_containers = PROFILE_REQUIRED_CONTAINERS[profile]
        self.subject_dir = output_root / subject
        self.manifest = _read_json(demo_dir / "phantom_manifest.json")
        self.shape = tuple(_required(self.manifest, "shape", "manifest"))
        self.zone_voxels = _required(self.manifest, "zones", "manifest")
        self.expected = _required(self.manifest, "expected", "manifest")
        self.labels = {
            name: int(value) for name, value in _required(self.expected, "labels", "expected").items()
        }
        self.name_by_label = {value: name for name, value in self.labels.items()}
        self.targets = [
            name
            for name, value in sorted(self.labels.items(), key=lambda item: item[1])
            if value != 0
        ]
        if len(self.targets) != 3:
            raise VerificationError(f"manifest declares {len(self.targets)} targets, expected 3")
        self.a, self.b, self.c = self.targets
        self._arrays: dict[Path, np.ndarray] = {}
        self._log: SnakemakeLog | None = None

    # -- layout -----------------------------------------------------------

    def registered_seed_path(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return (
            self.subject_dir
            / "masks_dwi"
            / "seed_masks"
            / f"seed_{hemisphere}_from_mni_in_DWI_{backend}_corrected.nii.gz"
        )

    def fsl_results(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return (
            self.subject_dir
            / "fsl_tract"
            / f"tractography_st_{hemisphere}_{backend}_competitive_weight-unit_results"
        )

    def fsl_tract_dir(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return (
            self.subject_dir
            / "fsl_tract"
            / f"tractography_st_{hemisphere}_{backend}_competitive_weight-unit"
        )

    def target_parcellation(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return (
            self.subject_dir
            / "target_parcellation"
            / "fsl"
            / f"{hemisphere}_{backend}_competitive_weight-unit"
        )

    def fsl_first_entry_dir(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.subject_dir / "fsl_first_entry" / f"{hemisphere}_{backend}"

    def traversal_root(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.subject_dir / "mrtrix_traversal_st" / f"{hemisphere}_{backend}"

    def cell_stem(self, hemisphere: str, backend: str = ALGORITHM) -> str:
        return f"{self.subject}_{hemisphere}_{backend}"

    def cell_dir(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.traversal_root(hemisphere, backend) / "cell" / self.cell_stem(hemisphere, backend)

    def cell_tck(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        stem = self.cell_stem(hemisphere, backend)
        return self.cell_dir(hemisphere, backend) / f"{stem}.tck"

    def cell_provenance_path(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.cell_dir(hemisphere, backend) / "cell_provenance.json"

    def evidence(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.traversal_root(hemisphere, backend) / EVIDENCE_NAME

    def native_gate_dir(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.evidence(hemisphere, backend) / NATIVE_GATE_NAME

    def bundle(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.traversal_root(hemisphere, backend) / "postanalysis"

    def mrtrix_ct_results(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return (
            self.subject_dir
            / "mrtrix_tract_ct"
            / f"{hemisphere}_{backend}_competitive_weight-unit_results"
        )

    def readouts(self, hemisphere: str, backend: str = ALGORITHM) -> dict[str, Readout]:
        results = self.fsl_results(hemisphere, backend)
        parcellation = self.target_parcellation(hemisphere, backend)
        fe_dir = self.fsl_first_entry_dir(hemisphere, backend)
        bundle = self.bundle(hemisphere, backend)
        return {
            "fsl_visit_count": Readout(
                "fsl_visit_count",
                {t: results / f"{hemisphere}_{t}_raw.nii.gz" for t in self.targets},
                parcellation / f"{hemisphere}_targets_indexed_voxels.nii.gz",
            ),
            "fsl_first_entry": Readout(
                "fsl_first_entry",
                {t: fe_dir / "hits" / f"{t}.nii.gz" for t in self.targets},
                fe_dir / "wta_labels.nii.gz",
            ),
            "mrtrix_first_entry": Readout(
                "mrtrix_first_entry",
                {t: bundle / "first_entry" / "hits" / f"{t}.nii.gz" for t in self.targets},
                bundle / "state" / "first_entry_wta_labels.nii.gz",
            ),
            "mrtrix_traversal": Readout(
                "mrtrix_traversal",
                {t: bundle / "traversal" / "hits" / f"{t}.nii.gz" for t in self.targets},
                bundle / "state" / "traversal_wta_labels.nii.gz",
            ),
        }

    def required_files(self, hemisphere: str, backend: str = ALGORITHM) -> list[Path]:
        results = self.fsl_results(hemisphere, backend)
        parcellation = self.target_parcellation(hemisphere, backend)
        fe_dir = self.fsl_first_entry_dir(hemisphere, backend)
        cell = self.cell_dir(hemisphere, backend)
        evidence = self.evidence(hemisphere, backend)
        bundle = self.bundle(hemisphere, backend)
        stem = self.cell_stem(hemisphere, backend)
        files = [
            self.registered_seed_path(hemisphere, backend),
            results / f"{hemisphere}_compartments_indexed_voxels.nii.gz",
            results / "compartment_voxels_manifest.tsv",
            results / "fsl_compartment_bundle.json",
            parcellation / f"{hemisphere}_targets_indexed_voxels.nii.gz",
            parcellation / "target_manifest.tsv",
            parcellation / "target_parcellation_provenance.json",
            parcellation / ".complete",
            fe_dir / "fsl_first_entry_receipt.json",
            fe_dir / "stop_mask.nii.gz",
            fe_dir / "wta_labels.nii.gz",
            fe_dir / "assignment_state.nii.gz",
            fe_dir / "assignment_state_codebook.json",
            fe_dir / "target_manifest.tsv",
            cell / f"{stem}.tck",
            cell / f"{stem}_seeds.csv",
            cell / f"{stem}_stats.txt",
            cell / "artifact_validation.json",
            cell / "cell_provenance.json",
            evidence / CONTAINER_VALIDATION_NAME,
            evidence / IMMUTABILITY_NAME,
            evidence / MRTRIX_COMMIT_NAME,
            bundle / "complete.json",
            bundle / "summary.json",
            bundle / "target_manifest.tsv",
            bundle / "seed_maps.npz",
            bundle / "assignment_state_codebook.json",
        ]
        files += [results / f"{hemisphere}_{t}_raw.nii.gz" for t in self.targets]
        files += [fe_dir / "hits" / f"{t}.nii.gz" for t in self.targets]
        files += [fe_dir / "probabilities" / f"{t}.nii.gz" for t in self.targets]
        for estimator in ESTIMATORS:
            files += [bundle / estimator / "hits" / f"{t}.nii.gz" for t in self.targets]
            files += [
                bundle / "state" / f"{estimator}_wta_labels.nii.gz",
                bundle / "state" / f"{estimator}_assignment_state.nii.gz",
            ]
        return files

    def run_files(self) -> list[Path]:
        return [
            self.run_dir / "containers.json",
            self.run_dir / "snakemake.log",
            self.run_dir / "dryrun.log",
        ]

    def single_file(self, directory: Path, pattern: str, label: str) -> Path:
        found = sorted(directory.glob(pattern))
        if len(found) != 1:
            raise VerificationError(f"{label}: expected one {pattern} in {directory}, found {len(found)}")
        return found[0]

    def upstream_receipt(self, hemisphere: str, backend: str = ALGORITHM) -> Path:
        return self.single_file(
            self.target_parcellation(hemisphere, backend) / "upstream_receipts",
            "*.json",
            f"{hemisphere} ({backend}) upstream receipt",
        )

    def containers(self) -> list:
        payload = _load_json(self.run_dir / "containers.json")
        if not isinstance(payload, list):
            raise VerificationError("containers.json must hold a list of image records")
        return payload

    def cell_provenance(self, hemisphere: str, backend: str = ALGORITHM) -> dict:
        return _read_json(self.cell_provenance_path(hemisphere, backend))

    def bundle_summary(self, hemisphere: str, backend: str = ALGORITHM) -> dict:
        return _read_json(self.bundle(hemisphere, backend) / "summary.json")

    def fsl_seal(self, hemisphere: str, backend: str = ALGORITHM) -> dict:
        return _read_json(self.fsl_results(hemisphere, backend) / "fsl_compartment_bundle.json")

    def bundle_seed_maps(self, hemisphere: str, backend: str = ALGORITHM) -> dict[str, np.ndarray]:
        with np.load(self.bundle(hemisphere, backend) / "seed_maps.npz") as archive:
            return {name: archive[name] for name in archive.files}

    def log(self) -> SnakemakeLog:
        if self._log is None:
            path = self.run_dir / "snakemake.log"
            if not path.is_file():
                raise VerificationError(f"missing expected output: {path}")
            self._log = parse_snakemake_log(path.read_text(encoding="utf-8"))
        return self._log

    def expected_for_readout(self, key: str) -> dict:
        if key in self.expected:
            return self.expected[key]
        if key == "fsl_first_entry" and "mrtrix_first_entry" in self.expected:
            return self.expected["mrtrix_first_entry"]
        raise VerificationError(f"manifest expected block lacks readout {key!r}")

    def readout_keys(self) -> list[str]:
        """Active readouts whose expectations are evaluated."""
        keys: list[str] = []
        for key in READOUTS:
            if key in self.expected or (key == "fsl_first_entry" and "mrtrix_first_entry" in self.expected):
                keys.append(key)
        return keys

    # -- arrays -----------------------------------------------------------

    def values(self, path: Path) -> np.ndarray:
        if path not in self._arrays:
            if not path.is_file():
                raise VerificationError(f"missing expected output: {path}")
            self._arrays[path] = np.asarray(nib.load(str(path)).get_fdata())
        return self._arrays[path]

    def seed(self, hemisphere: str, backend: str = ALGORITHM) -> np.ndarray:
        return self.values(self.registered_seed_path(hemisphere, backend)) > 0

    def zone(self, hemisphere: str, zone: str) -> np.ndarray:
        mask = np.zeros(self.shape, dtype=bool)
        voxels = self.zone_voxels[hemisphere][zone]
        if voxels:
            mask[tuple(np.asarray(voxels).T)] = True
        return mask

    def used(self, hemisphere: str, zone: str, backend: str = ALGORITHM) -> np.ndarray:
        """Zone voxels that lie inside the registered seed mask."""
        return self.zone(hemisphere, zone) & self.seed(hemisphere, backend)

    def wta(self, readout: Readout) -> np.ndarray:
        return np.rint(self.values(readout.wta)).astype(int)

    def label_of(self, name: str) -> int:
        if name not in self.labels:
            raise VerificationError(f"manifest names unknown label {name!r}")
        return self.labels[name]

    def target_name(self, name: str, context: str) -> str:
        if name not in self.targets:
            raise VerificationError(f"{context}: {name!r} is not a target")
        return name

    def name_of(self, value: int | None) -> str:
        if value is None:
            return "no strict majority"
        return self.name_by_label.get(value, f"label {value}")


def _contrast_pair(
    demo: Demo,
    hemisphere: str,
    backend: str,
    *,
    traversal_key: str,
    first_entry_key: str,
) -> dict:
    contrast = demo.expected["contrast"]
    used = demo.used(hemisphere, "S1", backend)
    readouts = demo.readouts(hemisphere, backend)

    def total(key: str, target: str) -> float:
        return float(demo.values(readouts[key].hits[target])[used].sum())

    traversal_a = total(traversal_key, demo.a)
    traversal_b = total(traversal_key, demo.b)
    first_entry_b = total(first_entry_key, demo.b)
    first_entry_a = total(first_entry_key, demo.a)
    minimum = float(contrast["zone1_b_traversal_over_first_entry_min"])
    maximum = float(contrast["zone1_b_over_a_first_entry_max"])

    if first_entry_b == 0.0:
        min_ok, min_ratio = traversal_b > 0.0, "inf"
    else:
        min_ratio = traversal_b / first_entry_b
        min_ok = min_ratio >= minimum
    if first_entry_a == 0.0:
        max_ok, max_ratio = False, ("inf" if first_entry_b > 0.0 else "undefined")
    else:
        max_ratio = first_entry_b / first_entry_a
        max_ok = max_ratio <= maximum
    return {
        "s1_voxels_used": int(used.sum()),
        "traversal_a_sum": traversal_a,
        "traversal_b_sum": traversal_b,
        "first_entry_a_sum": first_entry_a,
        "first_entry_b_sum": first_entry_b,
        "traversal_over_first_entry_b": min_ratio,
        "minimum_required": minimum,
        "minimum_satisfied": bool(min_ok),
        "first_entry_b_over_a": max_ratio,
        "maximum_allowed": maximum,
        "maximum_satisfied": bool(max_ok),
    }


def zone1_contrast(demo: Demo, hemisphere: str, backend: str = ALGORITHM) -> dict:
    """Zone 1 (S1) MRtrix sums and ratios that the manifest's contrast block declares."""
    return _contrast_pair(
        demo,
        hemisphere,
        backend,
        traversal_key="mrtrix_traversal",
        first_entry_key="mrtrix_first_entry",
    )


def fsl_zone1_contrast(demo: Demo, hemisphere: str, backend: str = ALGORITHM) -> dict:
    """Zone 1 (S1) FSL visit-count versus FSL first-entry (--stop) contrast."""
    return _contrast_pair(
        demo,
        hemisphere,
        backend,
        traversal_key="fsl_visit_count",
        first_entry_key="fsl_first_entry",
    )


# ---------------------------------------------------------------------------
# Threshold Catalog Export
# ---------------------------------------------------------------------------


def build_verifier_threshold_catalog(
    manifest: Mapping[str, object] | None = None,
    *,
    profile: str = "fast",
) -> dict[str, object]:
    """Build the complete machine-readable catalog of verifier checks and numerical thresholds."""
    expected = manifest.get("expected", {}) if isinstance(manifest, Mapping) else {}
    contrast = expected.get("contrast", {}) if isinstance(expected, Mapping) else {}
    trav_s1 = (
        expected.get("mrtrix_traversal", {}).get("S1", {}).get("min_ratio", {})
        if isinstance(expected, Mapping)
        else {}
    )
    z1_trav_over_fe_min = float(contrast.get("zone1_b_traversal_over_first_entry_min", 5.0))
    z1_fe_b_over_a_max = float(contrast.get("zone1_b_over_a_first_entry_max", 0.1))
    s1_b_over_a_min = float(trav_s1.get("target_b_over_target_a", 0.5))

    rows: list[dict[str, object]] = [
        {
            "check_name": "integrity",
            "check_id": "integrity.zone_seed_coverage",
            "profiles": ["fast", "full"],
            "metric": "in_registered_seed / zone_voxels",
            "operator": ">=",
            "threshold": ZONE_COVERAGE_MIN,
            "unit": "fraction",
            "source": "verify_demo.ZONE_COVERAGE_MIN",
            "description": "Minimum fraction of each phantom zone (S1, S2, S3, pocket) retained inside the reference ANTs registered DWI seed mask.",
        },
        {
            "check_name": "integrity",
            "check_id": "integrity.secondary_backend_zone_seed_coverage",
            "profiles": ["full"],
            "metric": "in_registered_seed / zone_voxels",
            "operator": ">=",
            "threshold": SECONDARY_BACKEND_ZONE_COVERAGE_MIN,
            "unit": "fraction",
            "source": "verify_demo.SECONDARY_BACKEND_ZONE_COVERAGE_MIN",
            "description": "Minimum fraction of each phantom zone retained inside secondary registration backend (fsl FNIRT/epi_reg and fs SynthMorph + FAST CSF trimming) seed masks.",
        },
        {
            "check_name": "integrity",
            "check_id": "integrity.map_values_finite",
            "profiles": ["fast", "full"],
            "metric": "non_finite_voxel_count",
            "operator": "==",
            "threshold": 0,
            "unit": "voxels",
            "source": "verify_demo._check_map_values",
            "description": "Every connectivity and WTA NIfTI volume must hold strictly finite values.",
        },
        {
            "check_name": "integrity",
            "check_id": "integrity.map_values_non_negative",
            "profiles": ["fast", "full"],
            "metric": "negative_voxel_count",
            "operator": "==",
            "threshold": 0,
            "unit": "voxels",
            "source": "verify_demo._check_map_values",
            "description": "Every connectivity and WTA NIfTI volume must hold non-negative values.",
        },
        {
            "check_name": "integrity",
            "check_id": "integrity.dynamic_first_entry_arms",
            "profiles": ["fast", "full"],
            "metric": "estimator_policy.first_entry_arms",
            "operator": "==",
            "threshold": "both",
            "unit": "categorical",
            "source": "traversal_postanalysis.TWO_ARM_FIRST_ENTRY_POLICY",
            "description": "Dynamic mrtrix_traversal bundles must use bidirectional two-arm outward first-entry attribution.",
        },
        {
            "check_name": "bilateral_targets",
            "check_id": "bilateral_targets.continuous_total",
            "profiles": ["fast", "full"],
            "metric": "seed_target_hit_sum",
            "operator": ">",
            "threshold": 0.0,
            "unit": "hits",
            "source": "verify_demo.check_bilateral_targets",
            "description": "Each target (A, B, C) must receive strictly positive continuous connectivity in both hemispheres.",
        },
        {
            "check_name": "bilateral_targets",
            "check_id": "bilateral_targets.wta_territory",
            "profiles": ["fast", "full"],
            "metric": "wta_territory_voxels",
            "operator": ">=",
            "threshold": 1,
            "unit": "voxels",
            "source": "verify_demo.check_bilateral_targets",
            "description": "Each target (A, B, C) must win at least one seed voxel in FSL visit-count, FSL first-entry, and MRtrix first-entry.",
        },
        {
            "check_name": "sub_dominant",
            "check_id": "sub_dominant.sub_dominant_hits",
            "profiles": ["fast", "full"],
            "metric": "zone2_sub_dominant_target_c_hits",
            "operator": ">",
            "threshold": 0.0,
            "unit": "hits",
            "source": "phantom_manifest.expected.sub_dominant",
            "description": "Zone 2 (S2) must record strictly positive hits to sub-dominant target_c across all readouts.",
        },
        {
            "check_name": "sub_dominant",
            "check_id": "sub_dominant.strict_majority_fraction",
            "profiles": ["fast", "full"],
            "metric": "dominant_winner_voxels / zone_used_voxels",
            "operator": ">",
            "threshold": 0.5,
            "unit": "fraction",
            "source": "verify_demo.strict_majority",
            "description": "Dominant target_b must hold a strict (>50%) WTA majority across Zone 2 (S2).",
        },
        {
            "check_name": "sub_dominant",
            "check_id": "sub_dominant.joint_rule_fraction",
            "profiles": ["fast", "full"],
            "metric": "fraction_voxels_winning_b_with_positive_c",
            "operator": ">=",
            "threshold": SUB_DOMINANT_FRACTION_MIN,
            "unit": "fraction",
            "source": "verify_demo.SUB_DOMINANT_FRACTION_MIN",
            "description": "At least 50% of Zone 2 seed voxels must simultaneously win target_b and carry positive hits to target_c.",
        },
        {
            "check_name": "same_draw",
            "check_id": "same_draw.cell_jobs_per_hemisphere_backend",
            "profiles": ["fast", "full"],
            "metric": "executed_traversal_cell_mrtrix_st_jobs",
            "operator": "==",
            "threshold": 1,
            "unit": "jobs",
            "source": "verify_demo.check_same_draw",
            "description": "Exactly one untruncated MRtrix traversal cell tckgen job executes per (hemisphere, backend).",
        },
        {
            "check_name": "same_draw",
            "check_id": "same_draw.snakemake_error_lines",
            "profiles": ["fast", "full"],
            "metric": "snakemake_log_error_count",
            "operator": "==",
            "threshold": 0,
            "unit": "lines",
            "source": "verify_demo.check_same_draw",
            "description": "Snakemake log must complete to 100% with zero rule errors.",
        },
        {
            "check_name": "same_draw",
            "check_id": "same_draw.first_entry_minus_traversal_max",
            "profiles": ["fast", "full"],
            "metric": "max(mrtrix_first_entry_hits - mrtrix_traversal_hits)",
            "operator": "<=",
            "threshold": FIRST_ENTRY_TOLERANCE,
            "unit": "hits",
            "source": "verify_demo.FIRST_ENTRY_TOLERANCE",
            "description": "Per-voxel MRtrix first-entry count never exceeds traversal count beyond float32 rounding (1e-6).",
        },
        {
            "check_name": "same_draw",
            "check_id": "same_draw.zone1_b_traversal_over_first_entry",
            "profiles": ["fast", "full"],
            "metric": "S1_mrtrix_traversal_B / S1_mrtrix_first_entry_B",
            "operator": ">=",
            "threshold": z1_trav_over_fe_min,
            "unit": "ratio",
            "source": "phantom_manifest.expected.contrast.zone1_b_traversal_over_first_entry_min",
            "description": "Zone 1 distal Target B hits under MRtrix traversal must exceed first-entry Target B hits by at least 5x (or inf when first-entry B is 0).",
        },
        {
            "check_name": "same_draw",
            "check_id": "same_draw.zone1_b_over_a_first_entry",
            "profiles": ["fast", "full"],
            "metric": "S1_mrtrix_first_entry_B / S1_mrtrix_first_entry_A",
            "operator": "<=",
            "threshold": z1_fe_b_over_a_max,
            "unit": "ratio",
            "source": "phantom_manifest.expected.contrast.zone1_b_over_a_first_entry_max",
            "description": "Zone 1 distal-to-proximal B/A ratio under MRtrix first-entry must not exceed 0.10.",
        },
        {
            "check_name": "unassigned_state",
            "check_id": "unassigned_state.pocket_seed_voxels",
            "profiles": ["fast", "full"],
            "metric": "pocket_voxels_in_registered_seed",
            "operator": ">=",
            "threshold": 1,
            "unit": "voxels",
            "source": "verify_demo.check_unassigned_state",
            "description": "At least one exclusion-sealed pocket voxel must lie inside the registered seed mask.",
        },
        {
            "check_name": "unassigned_state",
            "check_id": "unassigned_state.pocket_nonzero_hits_and_labels",
            "profiles": ["fast", "full"],
            "metric": "pocket_nonzero_hits_or_wta_labels",
            "operator": "==",
            "threshold": 0,
            "unit": "voxels",
            "source": "verify_demo.check_unassigned_state",
            "description": "Pocket voxels must record zero hits, WTA label 0, and typed unassigned/no_hit state across all routes.",
        },
        {
            "check_name": "expected_winners",
            "check_id": "expected_winners.strict_majority_winner",
            "profiles": ["fast", "full"],
            "metric": "declared_winner_voxel_fraction",
            "operator": ">",
            "threshold": 0.5,
            "unit": "fraction",
            "source": "phantom_manifest.expected",
            "description": "Declared zone winner must hold >50% strict WTA majority in each zone/readout.",
        },
        {
            "check_name": "expected_winners",
            "check_id": "expected_winners.mrtrix_traversal_s1_b_over_a",
            "profiles": ["fast", "full"],
            "metric": "S1_mrtrix_traversal_B / S1_mrtrix_traversal_A",
            "operator": ">=",
            "threshold": s1_b_over_a_min,
            "unit": "ratio",
            "source": "phantom_manifest.expected.mrtrix_traversal.S1.min_ratio",
            "description": "Zone 1 distal Target B hits must reach at least 0.50 of proximal Target A hits under MRtrix traversal.",
        },
        {
            "check_name": "expected_winners",
            "check_id": "expected_winners.fsl_zone1_b_visit_over_first_entry",
            "profiles": ["fast", "full"],
            "metric": "S1_fsl_visit_count_B / S1_fsl_first_entry_B",
            "operator": ">=",
            "threshold": z1_trav_over_fe_min,
            "unit": "ratio",
            "source": "phantom_manifest.expected.contrast.zone1_b_traversal_over_first_entry_min",
            "description": "Zone 1 distal Target B hits under FSL visit-count (--os2t) must exceed FSL first-entry (--os2t --stop) by at least 5x (or inf when first-entry B is 0).",
        },
        {
            "check_name": "expected_winners",
            "check_id": "expected_winners.fsl_zone1_b_over_a_first_entry",
            "profiles": ["fast", "full"],
            "metric": "S1_fsl_first_entry_B / S1_fsl_first_entry_A",
            "operator": "<=",
            "threshold": z1_fe_b_over_a_max,
            "unit": "ratio",
            "source": "phantom_manifest.expected.contrast.zone1_b_over_a_first_entry_max",
            "description": "Zone 1 distal-to-proximal B/A ratio under FSL first-entry (--stop) must not exceed 0.10.",
        },
        {
            "check_name": "find_the_biggest_parity",
            "check_id": "find_the_biggest_parity.unique_positive_max_parity",
            "profiles": ["fast", "full"],
            "metric": "unique_positive_max_matching_voxels / unique_positive_max_voxels",
            "operator": "==",
            "threshold": FTB_UNIQUE_MAX_PARITY_MIN,
            "unit": "fraction",
            "source": "verify_demo.FTB_UNIQUE_MAX_PARITY_MIN",
            "description": "Exact 100% voxel-for-voxel label parity between FSL find_the_biggest and NeuroSnake unthresholded WTA on unique_positive_max voxels.",
        },
        {
            "check_name": "find_the_biggest_parity",
            "check_id": "find_the_biggest_parity.zero_signal_mismatch",
            "profiles": ["fast", "full"],
            "metric": "zero_signal_mismatch_voxels",
            "operator": "==",
            "threshold": 0,
            "unit": "voxels",
            "source": "check_find_the_biggest.py",
            "description": "Zero-signal seed voxels must receive label 0 in both FSL find_the_biggest and NeuroSnake WTA.",
        },
        {
            "check_name": "mrtrix_label_map",
            "check_id": "mrtrix_label_map.p3_sub_dominant_and_winners",
            "profiles": ["full"],
            "metric": "mrtrix_p3_zone2_joint_fraction",
            "operator": ">=",
            "threshold": SUB_DOMINANT_FRACTION_MIN,
            "unit": "fraction",
            "source": "verify_demo.SUB_DOMINANT_FRACTION_MIN",
            "description": "MRtrix3 P3 composite label map satisfies bilateral territory, Zone 2 sub-dominant fraction >= 0.50, pocket unassigned, and first-entry winners across ants, fsl, and fs.",
        },
    ]

    return {
        "schema_version": THRESHOLD_CATALOG_SCHEMA,
        "profile": profile,
        "active_backends": list(PROFILE_BACKENDS[profile]),
        "threshold_count": len(rows),
        "thresholds": rows,
    }


def render_verifier_thresholds_markdown(catalog: Mapping[str, object]) -> str:
    lines = [
        "# NeuroSnake synthetic phantom verifier threshold catalog",
        "",
        f"- Schema: `{catalog['schema_version']}`",
        f"- Profile: `{catalog['profile']}` (active backends: `{', '.join(catalog['active_backends'])}`)",
        f"- Declared rules: `{catalog['threshold_count']}`",
        "",
        "| check_name | check_id | profiles | metric | operator | threshold | unit | source |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for row in catalog["thresholds"]:
        profs = ",".join(row["profiles"])
        lines.append(
            f"| {row['check_name']} | `{row['check_id']}` | {profs} | `{row['metric']}` "
            f"| `{row['operator']}` | `{row['threshold']}` | {row['unit']} | `{row['source']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def export_verifier_thresholds(
    output_dir: Path,
    manifest: Mapping[str, object] | None = None,
    *,
    profile: str = "fast",
) -> tuple[Path, Path]:
    """Write `verifier_thresholds.json` and `verifier_thresholds.md` into `output_dir`."""
    catalog = build_verifier_threshold_catalog(manifest, profile=profile)
    json_path = _atomic_write_text(
        output_dir / "verifier_thresholds.json",
        json.dumps(catalog, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    md_path = _atomic_write_text(
        output_dir / "verifier_thresholds.md",
        render_verifier_thresholds_markdown(catalog),
    )
    return json_path, md_path


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _step(problems: list[str], label: str, function) -> None:
    """Run one sub-check and record its defect, so one report lists every defect."""
    try:
        function()
    except Exception as error:
        problems.append(f"{label}: {_describe(error)}")


def _check_run_directory(demo: Demo) -> None:
    missing = [str(path) for path in demo.run_files() if not path.is_file()]
    if missing:
        raise VerificationError(f"missing run files: {missing}")
    demo.log()
    entries = demo.containers()
    if not entries:
        raise VerificationError("containers.json lists no images")
    records: dict[str, dict] = {}
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str):
            raise VerificationError(f"containers.json entry lacks a name: {entry!r}")
        if name in records:
            raise VerificationError(f"containers.json repeats image name {name!r}")
        records[name] = entry
    missing_names = [name for name in demo.required_containers if name not in records]
    if missing_names:
        raise VerificationError(f"containers.json lacks required image(s): {missing_names}")
    problems = []
    # Several names may share one image (the core set): hash each file once.
    digests: dict[Path, str] = {}
    for name, entry in records.items():
        path = Path(str(entry.get("path", "")))
        if not path.is_file():
            problems.append(f"{name}: image missing at {path}")
            continue
        size = entry.get("size_bytes")
        actual_size = path.stat().st_size
        if isinstance(size, bool) or size != actual_size:
            problems.append(f"{name}: size_bytes {size!r} differs from {actual_size}")
        if not SHA256_RE.fullmatch(str(entry.get("sha256"))):
            problems.append(f"{name}: sha256 is not a hex digest")
        elif demo.recompute_containers:
            if path not in digests:
                digests[path] = _sha256_file(path)
            if digests[path] != entry["sha256"]:
                problems.append(f"{name}: sha256 differs from the image on disk")
    if problems:
        raise VerificationError("; ".join(problems))


def _check_files_and_grids(demo: Demo, hemisphere: str, backend: str) -> None:
    missing = [str(path) for path in demo.required_files(hemisphere, backend) if not path.is_file()]
    if missing:
        raise VerificationError(f"missing {len(missing)} expected file(s), first: {missing[0]}")
    demo.upstream_receipt(hemisphere, backend)
    if not demo.native_gate_dir(hemisphere, backend).is_dir():
        raise VerificationError(f"missing native gate evidence directory {demo.native_gate_dir(hemisphere, backend)}")
    reference = nib.load(str(demo.registered_seed_path(hemisphere, backend)))
    if tuple(reference.shape[:3]) != demo.shape:
        raise VerificationError(
            f"{hemisphere} ({backend}): registered seed grid {reference.shape[:3]} != manifest {demo.shape}"
        )
    for path in demo.required_files(hemisphere, backend):
        if not path.name.endswith(".nii.gz"):
            continue
        image = nib.load(str(path))
        if tuple(image.shape[:3]) != demo.shape or not np.allclose(image.affine, reference.affine):
            raise VerificationError(f"grid differs from the registered seed grid: {path}")


def _check_map_values(demo: Demo, hemisphere: str, backend: str) -> None:
    """Every FSL, FSL first-entry, and MRtrix bundle map must hold finite, non-negative values."""
    roots = [
        demo.fsl_results(hemisphere, backend),
        demo.target_parcellation(hemisphere, backend),
        demo.fsl_first_entry_dir(hemisphere, backend),
        demo.bundle(hemisphere, backend),
    ]
    paths = [path for root in roots if root.is_dir() for path in sorted(root.rglob("*.nii.gz"))]
    problems = []
    for path in paths:
        values = demo.values(path)
        if not np.isfinite(values).all():
            problems.append(f"{path.name} holds non-finite values")
        elif (values < 0).any():
            problems.append(f"{path.name} holds negative values")
    if problems:
        raise VerificationError(f"{_scope_key(demo, hemisphere, backend)}: {'; '.join(problems)}")


def _check_fsl_artifacts(demo: Demo, hemisphere: str, backend: str) -> None:
    results = demo.fsl_results(hemisphere, backend)
    manifest_rows = _read_tsv(results / "compartment_voxels_manifest.tsv")
    if sorted(row["compartment"] for row in manifest_rows) != sorted(demo.targets):
        raise VerificationError(f"{hemisphere} ({backend}): FSL manifest compartments differ from {demo.targets}")
    for row in manifest_rows:
        if row.get("connectivity_weighting") != "unit" or not row.get("raw_unit"):
            raise VerificationError(
                f"{hemisphere} ({backend}): FSL manifest row {row.get('compartment')} lacks unit weighting"
            )
    legal = set(range(len(demo.targets) + 1))
    indexed = set(
        np.unique(demo.values(results / f"{hemisphere}_compartments_indexed_voxels.nii.gz")).astype(int).tolist()
    )
    if not indexed <= legal:
        raise VerificationError(
            f"{hemisphere} ({backend}): FSL indexed parcellation has illegal labels {sorted(indexed - legal)}"
        )
    seal = demo.fsl_seal(hemisphere, backend)
    seed = seal.get("random_seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise VerificationError(f"{hemisphere} ({backend}): FSL seal does not record an integer random_seed")


def _check_fsl_first_entry(demo: Demo, hemisphere: str, backend: str) -> None:
    fe_dir = demo.fsl_first_entry_dir(hemisphere, backend)
    receipt_path = fe_dir / "fsl_first_entry_receipt.json"
    receipt = _read_json(receipt_path)
    if receipt.get("schema_version") != FSL_FIRST_ENTRY_RECEIPT_SCHEMA or receipt.get("route") != "fsl_first_entry":
        raise VerificationError(f"{hemisphere} ({backend}): malformed fsl_first_entry receipt schema/route")
    ident = receipt.get("identity")
    if not isinstance(ident, dict) or ident.get("hemisphere") != hemisphere or ident.get("registration_backend") != backend:
        raise VerificationError(f"{hemisphere} ({backend}): fsl_first_entry receipt identity mismatch")
    if receipt.get("target_order") != demo.targets:
        raise VerificationError(
            f"{hemisphere} ({backend}): fsl_first_entry target_order {receipt.get('target_order')} != {demo.targets}"
        )
    rseed = receipt.get("random_seed")
    if isinstance(rseed, bool) or not isinstance(rseed, int):
        raise VerificationError(f"{hemisphere} ({backend}): fsl_first_entry lacks integer random_seed")
    cmd = receipt.get("command")
    tool_argv = cmd.get("tool_argv") if isinstance(cmd, dict) else None
    if not isinstance(tool_argv, list) or not any(str(tok).startswith("--stop=") for tok in tool_argv):
        raise VerificationError(f"{hemisphere} ({backend}): fsl_first_entry command lacks --stop=<mask>")
    try:
        load_fsl_receipt_source(demo.subject_dir, receipt_path)
    except Exception as error:
        raise VerificationError(f"{hemisphere} ({backend}): fsl_first_entry receipt rejected: {error}") from error

    rows = _read_tsv(fe_dir / "target_manifest.tsv")
    observed = [row.get("target_id") for row in rows]
    if observed != demo.targets:
        raise VerificationError(f"{hemisphere} ({backend}): fsl_first_entry target order {observed} != {demo.targets}")
    stop_vals = demo.values(fe_dir / "stop_mask.nii.gz")
    if not (stop_vals > 0).any():
        raise VerificationError(f"{hemisphere} ({backend}): fsl_first_entry stop_mask is empty")
    legal = set(range(len(demo.targets) + 1))
    indexed = set(np.unique(demo.values(fe_dir / "wta_labels.nii.gz")).astype(int).tolist())
    if not indexed <= legal:
        raise VerificationError(
            f"{hemisphere} ({backend}): fsl_first_entry has illegal WTA labels {sorted(indexed - legal)}"
        )


def _check_target_parcellation(demo: Demo, hemisphere: str, backend: str) -> None:
    artifact = demo.target_parcellation(hemisphere, backend)
    rows = _read_tsv(artifact / "target_manifest.tsv")
    observed = [row.get("source_target_id") for row in rows]
    if observed != demo.targets:
        raise VerificationError(f"{hemisphere} ({backend}): target order {observed} != {demo.targets}")
    root = artifact.resolve()
    tract_dir = demo.fsl_tract_dir(hemisphere, backend).resolve()
    for row in rows:
        target = row.get("source_target_id")
        expected_fields = {
            "index": str(demo.labels[target]),
            "hemisphere": hemisphere,
            "engine": "fsl",
            "registration_backend": backend,
            "mode": "competitive",
            "connectivity_weighting": "unit",
        }
        for field_name, expected in expected_fields.items():
            if row.get(field_name) != expected:
                raise VerificationError(
                    f"{hemisphere} ({backend}): {target} has {field_name}={row.get(field_name)!r}, expected {expected!r}"
                )
        if not SHA256_RE.fullmatch(row.get("source_raw_sha256", "")):
            raise VerificationError(f"{hemisphere} ({backend}): invalid source map digest for {target}")
        for field_name in ("raw_map_path", "probability_map_path"):
            candidate = (artifact / row[field_name]).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise VerificationError(f"{hemisphere} ({backend}): invalid or missing {field_name}: {row[field_name]}")
        source = Path(row.get("source_raw_map_path", "")).resolve()
        if source.parent != tract_dir or not source.name.startswith(f"seeds_to_{target}_"):
            raise VerificationError(
                f"{hemisphere} ({backend}): {target} source_raw_map_path {source} is not a probtrackx "
                f"seeds_to_{target}_* map in {tract_dir}"
            )
        if not source.is_file() or _sha256_file(source) != row["source_raw_sha256"]:
            raise VerificationError(
                f"{hemisphere} ({backend}): {target} source raw map sha256 differs from source_raw_sha256"
            )
        copy = demo.values(artifact / row["raw_map_path"])
        original = demo.values(source).astype(np.float32)
        if copy.shape != original.shape or not np.array_equal(copy, original):
            raise VerificationError(f"{hemisphere} ({backend}): {target} raw/ copy differs from the FSL source map")
    indexed = set(
        np.unique(demo.values(artifact / f"{hemisphere}_targets_indexed_voxels.nii.gz")).astype(int).tolist()
    )
    legal = set(range(len(demo.targets) + 1))
    if not indexed <= legal:
        raise VerificationError(
            f"{hemisphere} ({backend}): target parcellation has illegal labels {sorted(indexed - legal)}"
        )
    _read_json(artifact / "target_parcellation_provenance.json")
    _read_json(artifact / ".complete")
    _read_json(demo.upstream_receipt(hemisphere, backend))


def _check_receipts(demo: Demo, hemisphere: str, backend: str, details: dict) -> None:
    cell = demo.cell_provenance(hemisphere, backend)
    rng = cell.get("rng")
    if not isinstance(rng, dict) or rng.get("state") != "controlled":
        raise VerificationError(f"{hemisphere} ({backend}): cell provenance does not record a controlled RNG")
    stage_seed = rng.get("stage_seed")
    if isinstance(stage_seed, bool) or not isinstance(stage_seed, int):
        raise VerificationError(f"{hemisphere} ({backend}): cell provenance lacks an integer stage_seed")
    container = cell.get("container")
    if not isinstance(container, dict):
        raise VerificationError(f"{hemisphere} ({backend}): cell provenance lacks a container record")
    images = {entry.get("name"): entry for entry in demo.containers() if isinstance(entry, dict)}
    if CELL_CONTAINER not in images:
        raise VerificationError(f"containers.json lacks the {CELL_CONTAINER} image")
    if container.get("sha256") != images[CELL_CONTAINER].get("sha256"):
        raise VerificationError(
            f"{hemisphere} ({backend}): cell container sha256 {container.get('sha256')!r} is not the "
            f"{CELL_CONTAINER} sha256 in containers.json"
        )
    try:
        verify_traversal_bundle(demo.bundle(hemisphere, backend))
    except Exception as error:
        raise VerificationError(f"{hemisphere} ({backend}): traversal bundle rejected: {error}") from error

    summary = demo.bundle_summary(hemisphere, backend)
    if summary.get("target_contract") == DYNAMIC_TARGET_CONTRACT:
        policy = summary.get("estimator_policy")
        if not isinstance(policy, dict) or policy.get("first_entry_arms") != "both":
            raise VerificationError(
                f"{hemisphere} ({backend}): dynamic traversal bundle estimator_policy.first_entry_arms "
                f"is {policy.get('first_entry_arms') if isinstance(policy, dict) else None!r}, expected 'both'"
            )
        if policy != TWO_ARM_FIRST_ENTRY_POLICY:
            raise VerificationError(
                f"{hemisphere} ({backend}): dynamic traversal bundle estimator_policy differs from TWO_ARM_FIRST_ENTRY_POLICY"
            )

    details[_scope_key(demo, hemisphere, backend)] = {
        "fsl_random_seed": demo.fsl_seal(hemisphere, backend)["random_seed"],
        "mrtrix_rng_seed": stage_seed,
        "container": CELL_CONTAINER,
        "first_entry_arms": summary.get("estimator_policy", {}).get("first_entry_arms"),
    }


def _check_zone_coverage(demo: Demo, hemisphere: str, backend: str, details: dict) -> None:
    min_coverage = (
        ZONE_COVERAGE_MIN
        if backend == ALGORITHM
        else SECONDARY_BACKEND_ZONE_COVERAGE_MIN
    )
    coverage = {}
    short = []
    for zone in ZONES:
        total = int(demo.zone(hemisphere, zone).sum())
        used = int(demo.used(hemisphere, zone, backend).sum())
        coverage[zone] = {"voxels": total, "in_registered_seed": used}
        if total == 0 or used / total < min_coverage:
            short.append(f"{zone} {used}/{total}")
    details[_scope_key(demo, hemisphere, backend)] = {
        "registered_seed_voxels": int(demo.seed(hemisphere, backend).sum()),
        "zones": coverage,
    }
    if short:
        raise VerificationError(
            f"{hemisphere} ({backend}): fewer than {min_coverage:.0%} of zone voxels lie in the "
            f"registered seed mask ({', '.join(short)})"
        )


def _check_codebook(demo: Demo, hemisphere: str, backend: str) -> None:
    codebook = _read_json(demo.bundle(hemisphere, backend) / "assignment_state_codebook.json")
    wta_names = codebook.get("wta_labels", {})
    for target in demo.targets:
        if wta_names.get(str(demo.labels[target])) != target:
            raise VerificationError(
                f"{hemisphere} ({backend}): codebook maps label {demo.labels[target]} to "
                f"{wta_names.get(str(demo.labels[target]))!r}, expected {target!r}"
            )


def check_integrity(demo: Demo) -> CheckResult:
    problems: list[str] = []
    details: dict = {"coverage": {}, "receipts": {}}
    _step(problems, "run directory", lambda: _check_run_directory(demo))
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            scope = _scope_key(demo, hemisphere, backend)
            _step(problems, f"{scope} files and grids", lambda h=hemisphere, b=backend: _check_files_and_grids(demo, h, b))
            _step(problems, f"{scope} map values", lambda h=hemisphere, b=backend: _check_map_values(demo, h, b))
            _step(problems, f"{scope} FSL artifacts", lambda h=hemisphere, b=backend: _check_fsl_artifacts(demo, h, b))
            _step(problems, f"{scope} fsl_first_entry", lambda h=hemisphere, b=backend: _check_fsl_first_entry(demo, h, b))
            _step(
                problems,
                f"{scope} target parcellation",
                lambda h=hemisphere, b=backend: _check_target_parcellation(demo, h, b),
            )
            _step(problems, f"{scope} codebook", lambda h=hemisphere, b=backend: _check_codebook(demo, h, b))
            _step(
                problems,
                f"{scope} receipts",
                lambda h=hemisphere, b=backend: _check_receipts(demo, h, b, details["receipts"]),
            )
            _step(
                problems,
                f"{scope} zone coverage",
                lambda h=hemisphere, b=backend: _check_zone_coverage(demo, h, b, details["coverage"]),
            )
    if problems:
        return CheckResult("integrity", "FAIL", "; ".join(problems), details)
    return CheckResult(
        "integrity",
        "PASS",
        "all expected files, grids, containers, RNG receipts, map values and bundles verified across "
        + ", ".join(demo.backends),
        details,
    )


def check_bilateral_targets(demo: Demo) -> CheckResult:
    problems: list[str] = []
    details: dict = {}
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            scope = _scope_key(demo, hemisphere, backend)
            seed = demo.seed(hemisphere, backend)
            readouts = demo.readouts(hemisphere, backend)
            for key in ("fsl_visit_count", "fsl_first_entry", "mrtrix_first_entry"):
                wta = demo.wta(readouts[key])
                for target in demo.targets:
                    total = float(demo.values(readouts[key].hits[target])[seed].sum())
                    territory = int(((wta == demo.label_of(target)) & seed).sum())
                    details[f"{scope} {key} {target}"] = {
                        "seed_voxels_used": int(seed.sum()),
                        "continuous_total": total,
                        "wta_territory_voxels": territory,
                    }
                    if not total > 0.0:
                        problems.append(f"{scope} {key} {target}: continuous total {total:g} is not positive")
                    if territory == 0:
                        problems.append(f"{scope} {key} {target}: no WTA territory (label {demo.label_of(target)})")
    if problems:
        return CheckResult("bilateral_targets", "FAIL", "; ".join(problems), details)
    return CheckResult(
        "bilateral_targets",
        "PASS",
        f"{', '.join(demo.targets)} each have positive continuous connectivity and WTA territory "
        "in both hemispheres across FSL visit-count, FSL first-entry, and MRtrix first-entry",
        details,
    )


def check_sub_dominant(demo: Demo) -> CheckResult:
    problems: list[str] = []
    details: dict = {}
    keys = demo.readout_keys()
    for zone, spec in demo.expected["sub_dominant"].items():
        if zone not in ZONES:
            raise VerificationError(f"sub_dominant: unknown zone {zone!r}")
        dominant_name, sub_name = spec["dominant"], spec["sub_dominant"]
        dominant_label = demo.label_of(dominant_name)
        for backend in demo.backends:
            for hemisphere in HEMISPHERES:
                scope = _scope_key(demo, hemisphere, backend)
                used = demo.used(hemisphere, zone, backend)
                readouts = demo.readouts(hemisphere, backend)
                for key in keys:
                    wta = demo.wta(readouts[key])[used]
                    sub_hits = demo.values(readouts[key].hits[sub_name])[used]
                    dominant_hits = demo.values(readouts[key].hits[dominant_name])[used]
                    majority, counts = strict_majority(wta)
                    follows = (wta == dominant_label) & (sub_hits > 0)
                    fraction = float(follows.mean()) if used.any() else 0.0
                    details[f"{scope} {key} {zone}"] = {
                        f"{zone.lower()}_voxels_used": int(used.sum()),
                        f"{dominant_name}_hits": float(dominant_hits.sum()),
                        f"{sub_name}_hits": float(sub_hits.sum()),
                        "wta_majority": demo.name_of(majority),
                        "wta_counts": {demo.name_of(v): n for v, n in counts.items()},
                        "fraction_voxels_following_rule": fraction,
                    }
                    if not float(sub_hits.sum()) > 0.0:
                        problems.append(f"{scope} {key}: {zone} has no positive hits to {sub_name}")
                    if majority != dominant_label:
                        problems.append(
                            f"{scope} {key}: strict WTA majority over {zone} is {demo.name_of(majority)}, "
                            f"expected {dominant_name}"
                        )
                    if not fraction >= SUB_DOMINANT_FRACTION_MIN:
                        problems.append(
                            f"{scope} {key}: {zone} fraction following the rule is {fraction:.3g}, "
                            f"below {SUB_DOMINANT_FRACTION_MIN}"
                        )
    if problems:
        return CheckResult("sub_dominant", "FAIL", "; ".join(problems), details)
    return CheckResult(
        "sub_dominant",
        "PASS",
        "each sub-dominant zone reaches its sub-dominant target with positive hits while the strict "
        "WTA winner is the dominant target, for every readout and active backend",
        details,
    )


def _check_same_draw_hemisphere(
    demo: Demo, hemisphere: str, backend: str, log: SnakemakeLog, problems: list[str], details: dict
) -> str:
    scope = _scope_key(demo, hemisphere, backend)
    jobs = [
        job
        for job in log.executed
        if job.rule == CELL_RULE
        and job.hemisphere() == hemisphere
        and (job.algorithm() == backend or (len(demo.backends) == 1 and job.algorithm() is None))
    ]
    if len(jobs) != 1:
        problems.append(f"{scope}: expected exactly one executed {CELL_RULE} job, log shows {len(jobs)}")
    for job in jobs:
        if not any(CELL_SCRIPT in command for command in job.shell_commands()):
            problems.append(f"{scope}: {CELL_RULE} shell line lacks {CELL_SCRIPT}")

    cell = demo.cell_provenance(hemisphere, backend)
    if (
        cell.get("subject") != demo.subject
        or cell.get("hemisphere") != hemisphere
        or cell.get("registration_backend") != backend
    ):
        problems.append(
            f"{scope}: cell provenance names subject {cell.get('subject')!r} "
            f"hemisphere {cell.get('hemisphere')!r} backend {cell.get('registration_backend')!r}"
        )
    if cell.get("returncode") != 0 or cell.get("complete") is not True:
        problems.append(f"{scope}: cell provenance is not complete with returncode 0")

    actual = _sha256_file(demo.cell_tck(hemisphere, backend))
    ledger = [
        record
        for record in demo.bundle_summary(hemisphere, backend).get("input_file_ledger", [])
        if record.get("role") == "tck"
    ]
    immutability = _read_json(demo.evidence(hemisphere, backend) / IMMUTABILITY_NAME)
    shas = {
        "cell_file": actual,
        "cell_provenance": cell.get("outputs", {}).get("tck", {}).get("sha256"),
        "bundle_input_ledger": ledger[0].get("sha256") if len(ledger) == 1 else None,
        "immutability_before": immutability.get("sha256_before"),
        "immutability_after": immutability.get("sha256_after"),
    }
    if None in shas.values() or len(set(shas.values())) != 1:
        problems.append(f"{scope}: tractogram sha256 values do not agree: {shas}")
    if immutability.get("unchanged") is not True:
        problems.append(f"{scope}: immutability record reports that the tractogram changed")
    if Path(str(immutability.get("tck", ""))).name != demo.cell_tck(hemisphere, backend).name:
        problems.append(f"{scope}: immutability record names a different tractogram")

    maps = demo.bundle_seed_maps(hemisphere, backend)
    bundle_voxels = {tuple(voxel) for voxel in maps["seed_voxels"].tolist()}
    registered_voxels = {tuple(voxel) for voxel in np.argwhere(demo.seed(hemisphere, backend)).tolist()}
    if bundle_voxels != registered_voxels:
        problems.append(f"{scope}: bundle seed_voxels differ from the registered seed mask")

    seed = demo.seed(hemisphere, backend)
    readouts = demo.readouts(hemisphere, backend)
    excess_by_target = {}
    for target in demo.targets:
        first_entry = demo.values(readouts["mrtrix_first_entry"].hits[target])[seed]
        traversal_arr = demo.values(readouts["mrtrix_traversal"].hits[target])[seed]
        excess = float((first_entry - traversal_arr).max()) if first_entry.size else 0.0
        excess_by_target[target] = excess
        if not excess <= FIRST_ENTRY_TOLERANCE:
            problems.append(f"{scope} {target}: first_entry exceeds traversal by up to {excess:g}")

    contrast = zone1_contrast(demo, hemisphere, backend)
    if not contrast["minimum_satisfied"]:
        problems.append(
            f"{scope}: S1 traversal/first-entry {demo.b} ratio "
            f"{contrast['traversal_over_first_entry_b']} is below {contrast['minimum_required']}"
        )
    if not contrast["maximum_satisfied"]:
        problems.append(
            f"{scope}: S1 first-entry {demo.b}/{demo.a} ratio "
            f"{contrast['first_entry_b_over_a']} exceeds {contrast['maximum_allowed']}"
        )
    details[scope] = {
        "tractogram_sha256": shas,
        "cell_jobs_executed": len(jobs),
        "first_entry_minus_traversal": excess_by_target,
        "zone1": contrast,
    }
    return actual


def check_same_draw(demo: Demo, engine_rules: frozenset[str] = frozenset()) -> CheckResult:
    """``engine_rules`` may run tckgen (full profile: FULL_ENGINE_RULES); no rule but CELL_RULE runs CELL_SCRIPT."""
    problems: list[str] = []
    details: dict = {}
    log = demo.log()
    if not log.complete:
        problems.append("log lacks the 100% done line")
    if log.error_count:
        problems.append(f"log records {log.error_count} 'Error in rule' line(s)")
    shell_total = sum(len(job.shell_commands()) for job in log.blocks)
    if shell_total == 0:
        problems.append("log lacks --printshellcmds: no shell lines in any job block")
    other_runners = sorted(
        {
            job.rule
            for job in log.executed
            if job.rule != CELL_RULE
            and any(
                CELL_SCRIPT in command or (TCKGEN_TOOL in command and job.rule not in engine_rules)
                for command in job.shell_commands()
            )
        }
    )
    if other_runners:
        problems.append(f"rules other than {CELL_RULE} run {TCKGEN_TOOL} or {CELL_SCRIPT}: {other_runners}")
    unattributed = [job.jobid for job in log.executed if job.rule == CELL_RULE and job.hemisphere() is None]
    if unattributed:
        problems.append(f"{CELL_RULE} job(s) {unattributed} have no hemisphere in their wildcards line")
    details["log"] = {
        "planned_total": log.planned_total,
        "executed_total": len(log.executed),
        "shell_lines": shell_total,
    }

    for backend in demo.backends:
        tck_shas: dict[str, str] = {}
        for hemisphere in HEMISPHERES:
            try:
                tck_shas[hemisphere] = _check_same_draw_hemisphere(
                    demo, hemisphere, backend, log, problems, details
                )
            except VerificationError as error:
                problems.append(f"{_scope_key(demo, hemisphere, backend)}: {error}")
        if len(tck_shas) == 2 and len(set(tck_shas.values())) == 1:
            problems.append(
                f"left and right tractograms are identical for {backend} "
                f"(sha256 {next(iter(tck_shas.values()))})"
            )

    if problems:
        return CheckResult("same_draw", "FAIL", "; ".join(problems), details)
    return CheckResult(
        "same_draw",
        "PASS",
        "one tractogram per (hemisphere, backend) feeds both MRtrix readouts; "
        "first_entry <= traversal within the seed mask",
        details,
    )


def check_unassigned_state(demo: Demo) -> CheckResult:
    problems: list[str] = []
    details: dict = {}
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            scope = _scope_key(demo, hemisphere, backend)
            pocket = demo.used(hemisphere, "pocket", backend)
            count = int(pocket.sum())
            details[scope] = {"pocket_voxels_in_seed": count}
            if count == 0:
                problems.append(f"{scope}: no pocket voxels inside the registered seed mask")
                continue
            try:
                _check_pocket(demo, hemisphere, backend, pocket, problems, details[scope])
            except VerificationError as error:
                problems.append(f"{scope}: {error}")
    if problems:
        return CheckResult("unassigned_state", "FAIL", "; ".join(problems), details)
    return CheckResult(
        "unassigned_state",
        "PASS",
        "pocket voxels are bundle seed voxels with tracking attempts, carry label 0 and no hits in every "
        "readout, and carry typed unassigned/no_hit states",
        details,
    )


def _check_pocket(
    demo: Demo, hemisphere: str, backend: str, pocket: np.ndarray, problems: list[str], detail: dict
) -> None:
    scope = _scope_key(demo, hemisphere, backend)
    maps = demo.bundle_seed_maps(hemisphere, backend)
    voxels = tuple(np.asarray(maps["seed_voxels"]).T)
    bundle_seed = np.zeros(demo.shape, dtype=bool)
    bundle_seed[voxels] = True
    attempts = np.zeros(demo.shape, dtype=np.int64)
    attempts[voxels] = maps["attempts"]
    accepted = np.zeros(demo.shape, dtype=np.int64)
    accepted[voxels] = maps["accepted_counts"]
    not_seeded = int((pocket & ~bundle_seed).sum())
    unattempted = int((pocket & (attempts <= 0)).sum())
    detail["pocket_not_bundle_seed"] = not_seeded
    detail["pocket_without_attempts"] = unattempted
    detail["pocket_attempts"] = int(attempts[pocket].sum())
    detail["pocket_accepted"] = int(accepted[pocket].sum())
    if not_seeded:
        problems.append(f"{scope}: {not_seeded} pocket voxels are not bundle seed voxels")
    if unattempted:
        problems.append(f"{scope}: {unattempted} pocket voxels have no tracking attempts")

    readouts = demo.readouts(hemisphere, backend)
    for key, readout in readouts.items():
        for target, path in readout.hits.items():
            hits = int((demo.values(path)[pocket] != 0).sum())
            if hits:
                problems.append(f"{scope} {key}: {hits} pocket voxels have hits to {target}")
        labelled = int((demo.wta(readout)[pocket] != 0).sum())
        detail[f"{key}_nonzero_label"] = labelled
        if labelled:
            problems.append(f"{scope} {key}: {labelled} pocket voxels carry a label")

    fe_state = np.rint(demo.values(demo.fsl_first_entry_dir(hemisphere, backend) / "assignment_state.nii.gz")).astype(
        int
    )[pocket]
    fe_not_no_signal = int((fe_state != int(AssignmentState.NO_SIGNAL)).sum())
    detail["fsl_first_entry_not_no_signal"] = fe_not_no_signal
    if fe_not_no_signal:
        problems.append(f"{scope} fsl_first_entry: {fe_not_no_signal} pocket voxels are not NO_SIGNAL")

    bundle = demo.bundle(hemisphere, backend)
    for estimator in ESTIMATORS:
        state = demo.values(bundle / "state" / f"{estimator}_assignment_state.nii.gz")[pocket]
        nonzero = int((state != 0).sum())
        detail[f"{estimator}_nonzero_state"] = nonzero
        if nonzero:
            problems.append(f"{scope} {estimator}: {nonzero} pocket voxels are not 'no hit'")

    codebook = _read_json(bundle / "assignment_state_codebook.json")
    zero_name = codebook.get("wta_labels", {}).get("0")
    if zero_name != UNASSIGNED_LABEL_NAME:
        problems.append(
            f"{scope}: codebook maps wta label 0 to {zero_name!r}, expected {UNASSIGNED_LABEL_NAME!r}"
        )
    if codebook.get("assignment_state", {}).get("0") != "no_hit":
        problems.append(f"{scope}: codebook does not define assignment state 0 as no_hit")


def _expectation_entries(demo: Demo) -> list[tuple[str, str, dict]]:
    """Validate every manifest expectation before any of them is evaluated."""
    entries = []
    for key in demo.readout_keys():
        readout_spec = demo.expected_for_readout(key)
        for zone, spec in readout_spec.items():
            context = f"expected.{key}.{zone}"
            if zone not in ZONES:
                raise VerificationError(f"{context}: unknown zone {zone!r}")
            if not isinstance(spec, dict):
                raise VerificationError(f"{context}: expectation must be an object")
            unknown = sorted(set(spec) - SPEC_KEYS)
            if unknown:
                raise VerificationError(
                    f"{context}: unknown spec key(s) {unknown}; allowed keys are {sorted(SPEC_KEYS)}"
                )
            if "winner" in spec:
                demo.label_of(spec["winner"])
            for target in spec.get("positive", []):
                demo.target_name(target, context)
            if "not_above_winner" in spec:
                if spec.get("winner") not in demo.targets:
                    raise VerificationError(f"{context}: not_above_winner needs a target winner")
                for target in spec["not_above_winner"]:
                    demo.target_name(target, context)
            for ratio_key, bound in spec.get("min_ratio", {}).items():
                match = RATIO_KEY.fullmatch(ratio_key)
                if match is None:
                    raise VerificationError(f"{context}: min_ratio key {ratio_key!r} is not target_X_over_target_Y")
                for name in match.groups():
                    demo.target_name(name, context)
                if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                    raise VerificationError(f"{context}: min_ratio bound for {ratio_key!r} is not a number")
            entries.append((key, zone, spec))
    return entries


def check_expected_winners(demo: Demo) -> CheckResult:
    entries = _expectation_entries(demo)
    failures: list[str] = []
    details: dict = {}
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            scope = _scope_key(demo, hemisphere, backend)
            readouts = demo.readouts(hemisphere, backend)
            for key, zone, spec in entries:
                label = f"{scope} {key} {zone}"
                used = demo.used(hemisphere, zone, backend)
                wta = demo.wta(readouts[key])[used]
                sums = {t: float(demo.values(readouts[key].hits[t])[used].sum()) for t in demo.targets}
                record: dict = {"voxels_used": int(used.sum()), "sums": sums}
                if "winner" in spec:
                    majority, counts = strict_majority(wta)
                    record.update(
                        expected=spec["winner"],
                        majority=demo.name_of(majority),
                        counts={demo.name_of(v): n for v, n in counts.items()},
                    )
                    if majority != demo.label_of(spec["winner"]):
                        failures.append(f"{label}: majority {record['majority']}, expected {spec['winner']}")
                for target in spec.get("positive", []):
                    if not sums[target] > 0.0:
                        failures.append(f"{label}: {target} has no positive hits")
                for target in spec.get("not_above_winner", []):
                    if not sums[target] <= sums[spec["winner"]]:
                        failures.append(f"{label}: {target} exceeds winner {spec['winner']}")
                for ratio_key, bound in spec.get("min_ratio", {}).items():
                    numerator, denominator = RATIO_KEY.fullmatch(ratio_key).groups()
                    if not sums[denominator] > 0.0:
                        failures.append(f"{label}: {denominator} has no hits for {ratio_key}")
                        continue
                    ratio = sums[numerator] / sums[denominator]
                    record.setdefault("min_ratio", {})[ratio_key] = ratio
                    if not ratio >= float(bound):
                        failures.append(f"{label}: {ratio_key} is {ratio:.6g}, below {bound}")
                details[label] = record

            fsl_c = fsl_zone1_contrast(demo, hemisphere, backend)
            details[f"{scope} fsl_zone1_contrast"] = fsl_c
            if not fsl_c["minimum_satisfied"]:
                failures.append(
                    f"{scope} fsl_first_entry: S1 fsl_visit_count/fsl_first_entry {demo.b} ratio "
                    f"{fsl_c['traversal_over_first_entry_b']} is below {fsl_c['minimum_required']}"
                )
            if not fsl_c["maximum_satisfied"]:
                failures.append(
                    f"{scope} fsl_first_entry: S1 {demo.b}/{demo.a} ratio "
                    f"{fsl_c['first_entry_b_over_a']} exceeds {fsl_c['maximum_allowed']}"
                )

    if failures:
        return CheckResult("expected_winners", "FAIL", "; ".join(failures), details)
    return CheckResult(
        "expected_winners",
        "PASS",
        f"every declared expectation and FSL Zone 1 contrast holds ({len(details)} entries)",
        details,
    )


def check_find_the_biggest_parity(demo: Demo) -> CheckResult:
    """Verify `find_the_biggest_parity.json` across all active FSL cells."""
    parity_path = demo.run_dir / "find_the_biggest_parity.json"
    if not parity_path.is_file():
        return CheckResult(
            "find_the_biggest_parity",
            "FAIL",
            f"missing expected output: {parity_path}",
            {},
        )
    payload = _read_json(parity_path)
    problems: list[str] = []
    if payload.get("schema_version") != FTB_REPORT_SCHEMA:
        problems.append(f"unexpected schema_version {payload.get('schema_version')!r}")
    overall = payload.get("overall_status") or payload.get("overall")
    if overall != "PASS":
        problems.append(f"overall_status is {overall!r}, expected 'PASS'")
    if payload.get("failures"):
        problems.append(f"parity report lists failures: {payload.get('failures')}")

    cells = payload.get("cells")
    if not isinstance(cells, list):
        return CheckResult("find_the_biggest_parity", "FAIL", "cells must be a list", {})

    by_cell_key: dict[tuple[str, str, str], dict] = {}
    for cell in cells:
        if not isinstance(cell, dict):
            problems.append("malformed cell entry in find_the_biggest_parity.json")
            continue
        ident = cell.get("identity", {})
        key = (
            str(cell.get("route", "")),
            str(ident.get("hemisphere", "")),
            str(ident.get("registration_backend", "")),
        )
        if key in by_cell_key:
            problems.append(f"duplicate cell entry for {key}")
        by_cell_key[key] = cell

    expected_keys = [
        (route, h, b)
        for b in demo.backends
        for h in HEMISPHERES
        for route in ("fsl_traversal", "fsl_first_entry")
    ]
    missing_keys = [k for k in expected_keys if k not in by_cell_key]
    if missing_keys:
        problems.append(f"missing expected FSL parity cell(s): {missing_keys}")

    cell_details: dict[str, object] = {}
    for route, h, b in expected_keys:
        cell = by_cell_key.get((route, h, b))
        if cell is None:
            continue
        slug = str(cell.get("cell_slug") or f"{route}_{h}_{b}")
        parts = cell.get("partitions", {})
        u_vox = int(parts.get("unique_positive_max_voxels", 0))
        u_mis = int(parts.get("unique_positive_max_mismatch_voxels", -1))
        u_par = parts.get("unique_positive_max_parity")
        z_mis = int(parts.get("zero_signal_mismatch_voxels", -1))
        cell_details[slug] = {
            "status": cell.get("status"),
            "measured_in_container": cell.get("measured_in_container"),
            "unique_positive_max_voxels": u_vox,
            "unique_positive_max_mismatch_voxels": u_mis,
            "unique_positive_max_parity": u_par,
            "zero_signal_mismatch_voxels": z_mis,
        }
        if cell.get("status") != "PASS":
            problems.append(f"{slug}: cell status is {cell.get('status')!r}")
        if cell.get("target_order") != demo.targets:
            problems.append(f"{slug}: target_order {cell.get('target_order')} != {demo.targets}")
        if u_vox < 1:
            problems.append(f"{slug}: unique_positive_max_voxels is {u_vox}, expected >= 1")
        if u_mis != 0:
            problems.append(f"{slug}: unique_positive_max_mismatch_voxels is {u_mis}, expected 0")
        if not isinstance(u_par, (int, float)) or not math.isclose(float(u_par), FTB_UNIQUE_MAX_PARITY_MIN, abs_tol=1e-12):
            problems.append(f"{slug}: unique_positive_max_parity is {u_par!r}, expected {FTB_UNIQUE_MAX_PARITY_MIN}")
        if z_mis != 0:
            problems.append(f"{slug}: zero_signal_mismatch_voxels is {z_mis}, expected 0")
        ftb_out = cell.get("find_the_biggest_output")
        if isinstance(ftb_out, dict) and ftb_out.get("path"):
            out_path = demo.subject_dir / str(ftb_out["path"])
            if not out_path.is_file():
                problems.append(f"{slug}: missing find_the_biggest output {out_path}")

    totals = payload.get("totals", {})
    tot_par = totals.get("unique_positive_max_parity")
    if not isinstance(tot_par, (int, float)) or not math.isclose(float(tot_par), FTB_UNIQUE_MAX_PARITY_MIN, abs_tol=1e-12):
        problems.append(f"totals.unique_positive_max_parity is {tot_par!r}, expected {FTB_UNIQUE_MAX_PARITY_MIN}")
    if int(totals.get("unique_positive_max_mismatch_voxels", -1)) != 0:
        problems.append("totals.unique_positive_max_mismatch_voxels != 0")
    if int(totals.get("zero_signal_mismatch_voxels", -1)) != 0:
        problems.append("totals.zero_signal_mismatch_voxels != 0")

    details = {
        "cell_count": len(expected_keys),
        "measured_in_container": payload.get("measured_in_container"),
        "evidence_grade": payload.get("evidence_grade"),
        "totals": totals,
        "cells": cell_details,
    }
    if problems:
        return CheckResult("find_the_biggest_parity", "FAIL", "; ".join(problems), details)
    return CheckResult(
        "find_the_biggest_parity",
        "PASS",
        f"100% voxel-for-voxel parity across {len(expected_keys)} FSL cells "
        f"(measured_in_container={payload.get('measured_in_container')})",
        details,
    )


def _mrtrix_nifti_dir(demo: Demo, hemisphere: str, backend: str = ALGORITHM) -> Path:
    return demo.mrtrix_ct_results(hemisphere, backend) / "nifti"


def _check_mrtrix_compartment_manifest(demo: Demo, hemisphere: str, backend: str = ALGORITHM) -> None:
    results = demo.mrtrix_ct_results(hemisphere, backend)
    rows = _read_tsv(results / "compartment_voxels_manifest.tsv")
    observed = [row.get("compartment") for row in rows]
    if observed != demo.targets:
        raise VerificationError(f"compartment order {observed} != {demo.targets}")
    for row in rows:
        target = row.get("compartment")
        if row.get("index") != str(demo.labels[target]):
            raise VerificationError(
                f"{target} has index {row.get('index')!r}, expected {demo.labels[target]}"
            )
        if row.get("connectivity_weighting") != "unit" or not row.get("raw_unit"):
            raise VerificationError(f"manifest row {target} lacks unit weighting")
        if "registration_backend" in row and row.get("registration_backend") != backend:
            raise VerificationError(
                f"manifest row {target} has registration_backend={row.get('registration_backend')!r}, expected {backend!r}"
            )
    legal = set(range(len(demo.targets) + 1))
    nifti = _mrtrix_nifti_dir(demo, hemisphere, backend)
    label_map = nifti / f"{hemisphere}_compartments_indexed_voxels.nii.gz"
    ref = nib.load(str(demo.registered_seed_path(hemisphere, backend)))
    for check_path in (label_map, *(nifti / f"{hemisphere}_{t}_raw.nii.gz" for t in demo.targets)):
        img = nib.load(str(check_path))
        if tuple(img.shape[:3]) != demo.shape or not np.allclose(img.affine, ref.affine):
            raise VerificationError(f"grid differs from registered seed grid: {check_path}")
        vals = demo.values(check_path)
        if not np.isfinite(vals).all() or (vals < 0).any():
            raise VerificationError(f"invalid non-finite or negative values in {check_path}")
    indexed = set(np.unique(demo.values(label_map)).astype(int).tolist())
    if not indexed <= legal:
        raise VerificationError(f"label map has illegal labels {sorted(indexed - legal)}")


def _mrtrix_label_wiring(demo: Demo, hemisphere: str, backend: str, details: dict) -> list[str]:
    scope = _scope_key(demo, hemisphere, backend)
    nifti = _mrtrix_nifti_dir(demo, hemisphere, backend)
    hits = {target: nifti / f"{hemisphere}_{target}_raw.nii.gz" for target in demo.targets}
    wta = np.rint(demo.values(nifti / f"{hemisphere}_compartments_indexed_voxels.nii.gz")).astype(int)
    seed = demo.seed(hemisphere, backend)
    problems: list[str] = []
    record: dict = {
        "seed_voxels_used": int(seed.sum()),
        "targets": {},
        "sub_dominant": {},
        "expected_winners": {},
    }
    for target in demo.targets:
        total = float(demo.values(hits[target])[seed].sum())
        territory = int(((wta == demo.label_of(target)) & seed).sum())
        record["targets"][target] = {"continuous_total": total, "wta_territory_voxels": territory}
        if not total > 0.0:
            problems.append(f"{scope} {target}: continuous total {total:g} is not positive")
        if territory == 0:
            problems.append(f"{scope} {target}: no label territory (label {demo.label_of(target)})")

    pocket = demo.used(hemisphere, "pocket", backend)
    for target, path in hits.items():
        p_hits = int((demo.values(path)[pocket] != 0).sum())
        if p_hits:
            problems.append(f"{scope} mrtrix_p3: {p_hits} pocket voxels have hits to {target}")
    if int((wta[pocket] != 0).sum()):
        problems.append(f"{scope} mrtrix_p3: pocket voxels carry non-zero label")

    for zone, spec in demo.expected["sub_dominant"].items():
        dominant_name, sub_name = spec["dominant"], spec["sub_dominant"]
        used = demo.used(hemisphere, zone, backend)
        labels = wta[used]
        sub_hits = demo.values(hits[sub_name])[used]
        majority, counts = strict_majority(labels)
        follows = (labels == demo.label_of(dominant_name)) & (sub_hits > 0)
        fraction = float(follows.mean()) if used.any() else 0.0
        record["sub_dominant"][zone] = {
            "wta_majority": demo.name_of(majority),
            "wta_counts": {demo.name_of(v): n for v, n in counts.items()},
            "fraction_voxels_following_rule": fraction,
        }
        if not float(sub_hits.sum()) > 0.0:
            problems.append(f"{scope}: {zone} has no positive hits to {sub_name}")
        if majority != demo.label_of(dominant_name):
            problems.append(
                f"{scope}: MRtrix label majority over {zone} is {demo.name_of(majority)}, expected {dominant_name}"
            )
        if not fraction >= SUB_DOMINANT_FRACTION_MIN:
            problems.append(
                f"{scope}: {zone} fraction following the rule is {fraction:.3g}, below {SUB_DOMINANT_FRACTION_MIN}"
            )

    for zone, spec in demo.expected["mrtrix_first_entry"].items():
        used = demo.used(hemisphere, zone, backend)
        sums = {t: float(demo.values(hits[t])[used].sum()) for t in demo.targets}
        label = f"{scope} MRtrix label {zone}"
        entry: dict = {"sums": sums}
        if "winner" in spec:
            majority, _ = strict_majority(wta[used])
            entry.update(expected=spec["winner"], majority=demo.name_of(majority))
            if majority != demo.label_of(spec["winner"]):
                problems.append(f"{label}: majority {demo.name_of(majority)}, expected {spec['winner']}")
        for target in spec.get("positive", []):
            if not sums[target] > 0.0:
                problems.append(f"{label}: {target} has no positive hits")
        for target in spec.get("not_above_winner", []):
            if not sums[target] <= sums[spec["winner"]]:
                problems.append(f"{label}: {target} exceeds winner {spec['winner']}")
        record["expected_winners"][zone] = entry
    details[scope] = record
    return problems


def check_mrtrix_label_map(demo: Demo) -> CheckResult:
    problems: list[str] = []
    details: dict = {}
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            scope = _scope_key(demo, hemisphere, backend)
            _step(
                problems,
                f"{scope} MRtrix compartment manifest",
                lambda h=hemisphere, b=backend: _check_mrtrix_compartment_manifest(demo, h, b),
            )
            try:
                problems.extend(_mrtrix_label_wiring(demo, hemisphere, backend, details))
            except Exception as error:
                problems.append(f"{scope} MRtrix label map: {_describe(error)}")
    if problems:
        return CheckResult("mrtrix_label_map", "FAIL", "; ".join(problems), details)
    return CheckResult(
        "mrtrix_label_map",
        "PASS",
        "the MRtrix3 label map gives every target territory in both hemispheres, the dominant target as strict "
        f"majority in each sub-dominant zone, and the designed first-entry winners across {', '.join(demo.backends)}",
        details,
    )


CHECKS = (
    ("integrity", check_integrity),
    ("bilateral_targets", check_bilateral_targets),
    ("sub_dominant", check_sub_dominant),
    ("same_draw", check_same_draw),
    ("unassigned_state", check_unassigned_state),
    ("expected_winners", check_expected_winners),
    ("find_the_biggest_parity", check_find_the_biggest_parity),
)
CHECK_NAMES = tuple(name for name, _ in CHECKS)


def check_same_draw_full(demo: Demo) -> CheckResult:
    return check_same_draw(demo, FULL_ENGINE_RULES)


FULL_CHECKS = (
    *((name, check_same_draw_full if name == "same_draw" else check) for name, check in CHECKS),
    ("mrtrix_label_map", check_mrtrix_label_map),
)
FULL_CHECK_NAMES = tuple(name for name, _ in FULL_CHECKS)
PROFILE_CHECKS = {"fast": CHECKS, "full": FULL_CHECKS}


def _run_check(name: str, check, demo: Demo) -> CheckResult:
    try:
        return check(demo)
    except Exception as error:
        return CheckResult(name, "FAIL", _describe(error), {})


def verify(
    demo_dir: Path,
    output_root: Path,
    run_dir: Path,
    subject: str = SUBJECT,
    recompute_containers: bool = False,
    profile: str = "fast",
) -> list[CheckResult]:
    """Run every check of the profile. An unusable manifest fails every check instead of raising."""
    checks = PROFILE_CHECKS[profile]
    try:
        demo = Demo(demo_dir, output_root, run_dir, subject, recompute_containers, profile=profile)
    except (VerificationError, KeyError, TypeError, ValueError) as error:
        message = f"manifest unusable: {_describe(error)}"
        return [CheckResult(name, "FAIL", message, {}) for name, _ in checks]
    return [_run_check(name, check, demo) for name, check in checks]


def mrtrix_p3_seed_maps_path(demo: Demo, hemisphere: str, backend: str = ALGORITHM) -> Path:
    return (
        demo.subject_dir
        / "mrtrix_tract_ct"
        / f"{hemisphere}_{backend}_competitive_weight-unit"
        / "p3_postanalysis"
        / "seed_maps.npz"
    )


def summarised_inputs(demo: Demo) -> list[Path]:
    """The files audit_summary.py reads; verification.json records their modification times."""
    inputs = [
        *demo.run_files(),
        demo.run_dir / "find_the_biggest_parity.json",
        demo.demo_dir / "phantom_manifest.json",
    ]
    for backend in demo.backends:
        for hemisphere in HEMISPHERES:
            inputs += demo.required_files(hemisphere, backend)
            if demo.profile == "full":
                res = demo.mrtrix_ct_results(hemisphere, backend)
                nifti = res / "nifti"
                inputs.append(res / "compartment_voxels_manifest.tsv")
                inputs.append(nifti / f"{hemisphere}_compartments_indexed_voxels.nii.gz")
                inputs += [nifti / f"{hemisphere}_{t}_raw.nii.gz" for t in demo.targets]
                p3_npz = mrtrix_p3_seed_maps_path(demo, hemisphere, backend)
                if p3_npz.is_file():
                    inputs.append(p3_npz)
    return inputs


def input_mtimes(demo: Demo) -> dict[str, int]:
    """st_mtime_ns of each existing summarised input, keyed by its path under the subject, run or demo directory.

    The audit compares these values for equality. It does not compare them with
    the time of verification.json, because a wall clock set back between two
    writes (WSL2 does this) would date an unchanged input after the report.
    """
    roots = (("output", demo.subject_dir), ("run", demo.run_dir), ("demo", demo.demo_dir))
    record: dict[str, int] = {}
    for path in summarised_inputs(demo):
        if not path.is_file():
            continue
        key = str(path)
        for label, root in roots:
            if path.is_relative_to(root):
                key = f"{label}/{path.relative_to(root).as_posix()}"
                break
        record[key] = path.stat().st_mtime_ns
    return record


def write_report(
    run_dir: Path,
    demo_dir: Path,
    output_root: Path,
    subject: str,
    results: list[CheckResult],
    profile: str = "fast",
) -> dict:
    overall = "PASS" if all(result.passed for result in results) else "FAIL"
    try:
        mtimes = input_mtimes(Demo(demo_dir, output_root, run_dir, subject, profile=profile))
    except (VerificationError, KeyError, TypeError, ValueError, OSError):
        mtimes = {}
    report = {
        "schema_version": SCHEMA_VERSION,
        "input_mtimes_ns": mtimes,
        "profile": profile,
        "active_backends": list(PROFILE_BACKENDS[profile]),
        "synthetic": True,
        "demo_dir": str(demo_dir),
        "output_root": str(output_root),
        "run_dir": str(run_dir),
        "subject": subject,
        "overall": overall,
        "checks": [result.as_dict() for result in results],
    }
    _atomic_write_text(
        run_dir / "verification.json",
        json.dumps(report, indent=2, sort_keys=True, default=_jsonable, allow_nan=False) + "\n",
    )
    manifest: dict | None = None
    manifest_path = demo_dir / "phantom_manifest.json"
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError):
            manifest = None
    export_verifier_thresholds(run_dir, manifest, profile=profile)
    return report


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_demo = Path(__file__).resolve().parent / "phantom"
    parser.add_argument("--demo-dir", type=Path, default=default_demo)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="pipeline output_path (default: <demo-dir>_out)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="run directory from run_demo.sh (holds containers.json and snakemake.log)",
    )
    parser.add_argument("--subject", default=SUBJECT)
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_CHECKS),
        default="fast",
        help="fast: ants routes + find_the_biggest parity; full: ants/fsl/fs + MRtrix3 P3 label map",
    )
    parser.add_argument(
        "--recompute-containers",
        action="store_true",
        help="re-hash every container image against containers.json (slow for multi-GB images)",
    )
    parser.add_argument(
        "--write-thresholds",
        type=Path,
        default=None,
        help="export verifier_thresholds.json and verifier_thresholds.md to this directory and exit",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest_path = args.demo_dir / "phantom_manifest.json"
    if not manifest_path.is_file():
        print(f"FAIL: no phantom manifest at {manifest_path}", file=sys.stderr)
        return 2

    if args.write_thresholds is not None and args.run_dir is None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        j_path, m_path = export_verifier_thresholds(args.write_thresholds, manifest, profile=args.profile)
        print(f"[verify] wrote {j_path}")
        print(f"[verify] wrote {m_path}")
        return 0

    if args.run_dir is None or not args.run_dir.is_dir():
        print(f"FAIL: no run directory at {args.run_dir}", file=sys.stderr)
        return 2
    output_root = args.output_root or Path(f"{args.demo_dir}_out")

    print(f"[verify] output root: {output_root}")
    print(f"[verify] run directory: {args.run_dir}")
    results = verify(
        args.demo_dir,
        output_root,
        args.run_dir,
        args.subject,
        recompute_containers=args.recompute_containers,
        profile=args.profile,
    )

    width = max(len(result.name) for result in results)
    print(f"\n{'check'.ljust(width)}  status  detail")
    for result in results:
        print(f"{result.name.ljust(width)}  {result.status.ljust(6)}  {result.message}")

    report = write_report(args.run_dir, args.demo_dir, output_root, args.subject, results, args.profile)
    if args.write_thresholds is not None and args.write_thresholds.resolve() != args.run_dir.resolve():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        export_verifier_thresholds(args.write_thresholds, manifest, profile=args.profile)
    print(f"\n[verify] wrote {args.run_dir / 'verification.json'}")
    print(f"[verify] wrote {args.run_dir / 'verifier_thresholds.json'}")
    print(f"[verify] wrote {args.run_dir / 'verifier_thresholds.md'}")
    if report["overall"] != "PASS":
        failed = [result.name for result in results if not result.passed]
        print(f"[verify] FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("[verify] PASS: the run carried the phantom's known design through the pipeline.")
    print("[verify] Reminder: synthetic data. This verifies the software, not anatomy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
