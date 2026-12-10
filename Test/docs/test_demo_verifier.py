"""Fixture-tree tests for demo/verify_demo.py and demo/audit_summary.py.

A complete fake output tree is built around the real phantom written by
make_phantom.write_outputs: its zones, seed masks and manifest. The count maps
are synthetic arrays shaped by the phantom's zones. The MRtrix traversal
bundle is a real one, written by write_traversal_outputs from a hand-made
result and checked by verify_traversal_bundle. The cell, evidence and
container layout follows the output contract. Each failing variant edits
one thing before the tree is written (or afterwards, when the edit is to a
file the verifier only reads), and the test asserts the named check.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
WORKFLOW_LIB = ROOT / "workflow/lib"
for path in (WORKFLOW_LIB, DEMO):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import neurosnake.fsl_provenance as fp  # noqa: E402
import neurosnake.traversal_postanalysis as traversal  # noqa: E402
import run_fsl_first_entry as rfe  # noqa: E402
from neurosnake.compartment_manifest import raw_unit_id  # noqa: E402
from neurosnake.labels import ASSIGNMENT_CONTRACT_VERSION, ASSIGNMENT_STATE_CODEBOOK  # noqa: E402
from neurosnake.traversal_exclusion_gate import run_native_exclusion_gate  # noqa: E402
from run_fsl_first_entry import compute_unthresholded_wta  # noqa: E402

import audit_summary  # noqa: E402
import verify_demo  # noqa: E402

SUBJECT = "demo"
ALG = "ants"
FAST_BACKENDS = ("ants",)
FULL_BACKENDS = ("ants", "fsl", "fs")
HEMISPHERES = ("left", "right")
TARGETS = ("target_a", "target_b", "target_c")
ZONES = ("S1", "S2", "S3", "pocket")
READOUTS = ("fsl_visit_count", "fsl_first_entry", "mrtrix_first_entry", "mrtrix_traversal")
CHECK_NAMES = (
    "integrity",
    "bilateral_targets",
    "sub_dominant",
    "same_draw",
    "unassigned_state",
    "expected_winners",
    "find_the_biggest_parity",
)
FULL_CHECK_NAMES = (*CHECK_NAMES, "mrtrix_label_map")
CELL_RULE = "traversal_cell_mrtrix_st"
CELL_CONTAINER = "mrtrix_with_fsl"
CONTAINER_NAMES = ("fsl", "ants", "bash_python", "mrtrix_with_fsl", "mrtrix_with_ants")
FULL_CONTAINER_NAMES = (*CONTAINER_NAMES, "freesurfer_fsl_ants", "synthmorph")
SOURCE_COMMIT = "a" * 40
MRTRIX_COMMIT = "c" * 40
STARTS = 5000
TRACK_COUNT = 3
FSL_SEEDS = {"left": 4101, "right": 4102}
RNG_SEEDS = {"left": 1111, "right": 2222}
CELL_SCRIPT = "run_traversal_cell.py"
CAMPAIGN = "neurosnake-mrtrix-traversal-v1"
TIMESTAMP = "[Sat Oct 24 18:08:28 2026]"
# Real Snakemake 9.11.6 log captured with --printshellcmds (host paths sanitised).
# Inlined because Test/fixtures/ is git-ignored.
REAL_SAMPLE_TEXT = """\
Assuming unrestricted shared filesystem usage.
host: example-host
Building DAG of jobs...
Using shell: /usr/bin/bash
Provided cores: 1 (use --cores to define parallelism)
Rules claiming more threads will be scaled down.
Job stats:
job      count
-----  -------
all          1
mk           2
total        3

Select jobs to execute...
Execute 1 jobs...

[Sat Oct 24 18:08:28 2026]
localrule mk:
    output: out_left.txt
    jobid: 1
    reason: Missing output files: out_left.txt
    wildcards: h=left
    resources: tmpdir=/tmp
Shell command: echo tckgen left > out_left.txt
[Sat Oct 24 18:08:28 2026]
Finished jobid: 1 (Rule: mk)
1 of 3 steps (33%) done
Select jobs to execute...
Execute 1 jobs...

[Sat Oct 24 18:08:28 2026]
localrule mk:
    output: out_right.txt
    jobid: 2
    reason: Missing output files: out_right.txt
    wildcards: h=right
    resources: tmpdir=/tmp
Shell command: echo tckgen right > out_right.txt
[Sat Oct 24 18:08:28 2026]
Finished jobid: 2 (Rule: mk)
2 of 3 steps (67%) done
Select jobs to execute...
Execute 1 jobs...

[Sat Oct 24 18:08:28 2026]
localrule all:
    input: out_left.txt, out_right.txt
    jobid: 0
    reason: Input files updated by another job: out_right.txt, out_left.txt
    resources: tmpdir=/tmp
Shell command: None
[Sat Oct 24 18:08:28 2026]
Finished jobid: 0 (Rule: all)
3 of 3 steps (100%) done
Complete log(s): /tmp/smk-fmt/.snakemake/log/2026-10-24T180828.099172.snakemake.log
"""

# Per-voxel (A, B, C) counts for each readout. S1 runs through A and ends in B:
# FSL visit-count counts visits, FSL first-entry (--stop) and MRtrix first-entry stop at A,
# and MRtrix traversal counts B as well. S2 is two-fibre tissue with B winning and C sub-dominant.
# S3 runs to C only. The pocket stays at zero.
DESIGN = {
    "fsl_visit_count": {"S1": (10.0, 6.0, 0.0), "S2": (0.0, 7.5, 2.5), "S3": (0.0, 0.0, 10.0)},
    "fsl_first_entry": {"S1": (10.0, 0.5, 0.0), "S2": (0.0, 7.5, 2.5), "S3": (0.0, 0.0, 10.0)},
    "mrtrix_first_entry": {"S1": (10.0, 0.5, 0.0), "S2": (0.0, 7.5, 2.5), "S3": (0.0, 0.0, 10.0)},
    "mrtrix_traversal": {"S1": (10.0, 60.0, 0.0), "S2": (0.0, 7.5, 2.5), "S3": (0.0, 0.0, 10.0)},
}


_AUTO_SHELL = object()


def _default_jobs_for_backends(backends: tuple[str, ...]) -> list[tuple]:
    cell_jobs = [(CELL_RULE, h, _AUTO_SHELL, b) for b in backends for h in HEMISPHERES]
    return [
        ("all", None),
        ("probtrackx_fsl_ct", None),
        ("masks_registration", None),
        *cell_jobs,
        ("build_subject_qc_report", None),
        ("gate_subject_qc", None),
    ]


DEFAULT_JOBS = _default_jobs_for_backends(FAST_BACKENDS)


# ---------------------------------------------------------------------------
# Phantom and tree construction
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def phantom_dir(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("demo_make_phantom", DEMO / "make_phantom.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = tmp_path_factory.mktemp("phantom")
    module.write_outputs(destination, seed=20260804)
    return destination


@dataclass
class Tree:
    """What a test may edit before the tree is written."""

    counts: dict  # readout -> hemisphere -> float array (*shape, 3)
    zones: dict  # hemisphere -> zone -> bool array
    seeds: dict  # hemisphere -> bool array (the registered seed mask)
    backends: tuple[str, ...] = FAST_BACKENDS
    jobs: list = field(default_factory=lambda: list(DEFAULT_JOBS))  # (rule, hemisphere[, shell[, alg]])
    unfinished: list = field(default_factory=list)  # planned, never finished
    containers: list = field(default_factory=list)
    cell_container_sha: str | None = None  # None: the MRtrix container's own sha
    cell_overrides: dict = field(default_factory=dict)  # hemisphere -> provenance fields
    zero_accepted: dict = field(default_factory=dict)  # hemisphere -> bool array (*shape)
    zero_attempted: dict = field(default_factory=dict)  # hemisphere -> bool array (*shape)
    tck_end_y: dict = field(default_factory=lambda: {"left": 1.0, "right": 2.0})
    printshellcmds: bool = True
    complete_line: bool = True
    errors: list = field(default_factory=list)


@dataclass(frozen=True)
class Built:
    demo_dir: Path
    output_root: Path
    run_dir: Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path: Path, data, affine, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data).astype(dtype), affine), str(path))


def _wta(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique-maximum WTA labels and assignment states, as the bundle defines them."""

    total = counts.sum(axis=-1)
    maximum = counts.max(axis=-1)
    tied = (counts == maximum[..., None]) & (total[..., None] > 0)
    tie_count = tied.sum(axis=-1)
    labels = np.where((total > 0) & (tie_count == 1), counts.argmax(axis=-1) + 1, 0)
    state = np.where(total == 0, 0, np.where(tie_count == 1, 1, 2))
    return labels.astype(np.int16), state.astype(np.uint8)


def _design_counts(readout: str, zones: dict, seed: np.ndarray, shape: tuple) -> np.ndarray:
    counts = np.zeros((*shape, 3))
    for zone, values in DESIGN[readout].items():
        counts[zones[zone] & seed] = values
    return counts


def _mask(shape, voxels) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if voxels:
        mask[tuple(np.asarray(voxels).T)] = True
    return mask


def _first_voxel(tree: Tree, hemisphere: str, zone: str) -> tuple:
    return tuple(np.argwhere(tree.zones[hemisphere][zone] & tree.seeds[hemisphere])[0])


def _native_gate(tmp_path: Path, *, tck: Path, exclusion: Path, container: Path, track_count: int) -> dict:
    runtime = tmp_path / "fake-native-runtime.py"
    runtime.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "tool = args[3]\n"
        "if tool == 'tckedit':\n"
        "    Path(args[5]).write_bytes(b'fake-zero-track-tck')\n"
        "elif tool == 'tckinfo':\n"
        "    candidate = Path(args[4])\n"
        f"    count = 0 if candidate.name == 'native-exclusion-violations.tck' else {track_count}\n"
        "    print(f'count: {count}')\n"
        "else:\n"
        "    raise SystemExit(f'unexpected tool: {tool}')\n",
        encoding="utf-8",
    )
    runtime.chmod(0o755)
    validation = tmp_path / "container-validation.tsv"
    validation.write_text(
        "container\tfsl_version\tptx2_version\tprobtrackx2_gpu\tmrtrix_version\tstatus\n"
        f"{container.resolve()}\t6.0.7.22\t2602.0\t/opt/fsl/bin/probtrackx2_gpu\t"
        f"{MRTRIX_COMMIT}\taccepted\n",
        encoding="utf-8",
    )
    return run_native_exclusion_gate(
        runtime=str(runtime),
        container_path=container,
        container_validation_path=validation,
        expected_mrtrix_commit=MRTRIX_COMMIT,
        tck_path=tck,
        exclusion_mask_path=exclusion,
        output_dir=tmp_path / "native-gate",
        threads=1,
    )


def _traversal_metadata(hemisphere: str, backend: str, voxel_count: int, gate: dict, tck: Path, containers_path: Path) -> dict:
    source = {"branch": "main", "commit": SOURCE_COMMIT}
    return {
        "schema_version": traversal.SCHEMA_VERSION,
        "campaign": CAMPAIGN,
        "policy": traversal.POLICY,
        "estimator_policy": dict(traversal.TWO_ARM_FIRST_ENTRY_POLICY),
        "identity": {"subject": SUBJECT, "hemisphere": hemisphere, "registration_backend": backend},
        "source": dict(source),
        "producer_sources": {"traversal": dict(source)},
        "producer": {
            "source": dict(source),
            "argv": ["tckgen", "wm_fod_norm.mif", "-seed_random_per_voxel", "seed.nii.gz", str(STARTS)],
            "rng": {"state": "controlled", "stage_seed": RNG_SEEDS[hemisphere]},
            "container": {"path": str(containers_path), "sha256": _sha256(containers_path)},
        },
        "target_ids": list(TARGETS),
        "target_contract": "dynamic",
        "starts_per_voxel": STARTS,
        "starts_per_declared_seed_voxel": STARTS,
        "declared_seed_voxel_count": voxel_count,
        "configured_attempt_count": voxel_count * STARTS,
        "track_count": TRACK_COUNT,
        "native_exclusion_gate": gate,
        "parameters": {
            "exclusion_boundary_mismatch_maximum_fraction": (
                traversal.EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX
            ),
            "normalization_denominator": "configured_starts_per_seed_voxel",
            **traversal.TWO_ARM_FIRST_ENTRY_POLICY,
        },
        "integrity": {
            "native_exclusion_violation_count": 0,
            "native_exclusion_gate_passed": True,
            "independent_densified_chord_exclusion_intersection_count": 0,
            "independent_densified_chord_exclusion_mismatch_fraction": 0.0,
            "independent_densified_chord_exclusion_mismatch_gate_passed": True,
        },
        "input_file_ledger": [
            {"role": "tck", "path": str(tck), "size_bytes": tck.stat().st_size, "sha256": _sha256(tck)}
        ],
    }


def _normalise_job(job: tuple) -> tuple[str, str | None, str | None, str]:
    """Return (rule, hemisphere, shell, alg). Shell ``None`` prints ``Shell command: None``."""

    rule, hemisphere = job[0], job[1]
    alg = job[3] if len(job) > 3 and job[3] is not None else ALG
    if len(job) > 2 and job[2] is not _AUTO_SHELL:
        shell = job[2]
    elif rule == CELL_RULE:
        shell = (
            f"python3 {CELL_SCRIPT} --subject {SUBJECT} --hemisphere {hemisphere} \\\n"
            f"    --seed seed_{hemisphere}_{alg}.nii.gz --starts {STARTS}"
        )
    elif rule == "all":
        shell = None
    else:
        shell = f"echo {rule}"
    return rule, hemisphere, shell, alg


def _snakemake_log(tree: Tree) -> str:
    """Write a log in the Snakemake 9.11 layout seen in snakemake9-real-log-sample.txt."""

    finished = [_normalise_job(job) for job in tree.jobs]
    planned = finished + [_normalise_job(job) for job in tree.unfinished]
    counts = Counter(rule for rule, _, _, _ in planned)
    lines = ["Building DAG of jobs...", "Using shell: /usr/bin/bash", "Job stats:", "job      count", "-----  -------"]
    lines += [f"{rule:<5}  {n:>7}" for rule, n in sorted(counts.items())]
    lines += [f"{'total':<5}  {len(planned):>7}", ""]
    for jobid, (rule, hemisphere, shell, alg) in enumerate(planned, start=1):
        output = f"{rule}_{hemisphere}_{alg}.txt" if hemisphere else f"{rule}.txt"
        header = "localrule" if rule == "all" else "rule"
        lines += ["Select jobs to execute...", "Execute 1 jobs...", "", TIMESTAMP, f"{header} {rule}:"]
        if rule == "all":
            lines.append(f"    input: {output}")
        else:
            lines.append(f"    output: {output}")
        lines += [
            f"    jobid: {jobid}",
            f"    reason: Missing output files: {output}",
        ]
        if rule != "all":
            wildcards = ["output_path=/fixture/out", f"subject={SUBJECT}"]
            if hemisphere:
                wildcards.append(f"hemisphere={hemisphere}")
            wildcards.append(f"alg={alg}")
            lines.append(f"    wildcards: {', '.join(wildcards)}")
        lines.append("    resources: tmpdir=/tmp/scratch")
        if tree.printshellcmds:
            lines.append(f"Shell command: {'None' if shell is None else shell}")
        lines.append(TIMESTAMP)
        if jobid <= len(finished):
            lines.append(f"Finished jobid: {jobid} (Rule: {rule})")
            done = 100 * jobid // len(planned)
            if tree.complete_line or jobid < len(planned):
                lines.append(f"{jobid} of {len(planned)} steps ({done}%) done")
    lines += tree.errors
    lines.append("Complete log(s): /tmp/scratch/fixture/.snakemake/log/fixture.snakemake.log")
    return "\n".join(lines) + "\n"


def build_tree(root: Path, phantom: Path, mutate=None, profile: str = "fast") -> Built:
    manifest = json.loads((phantom / "phantom_manifest.json").read_text(encoding="utf-8"))
    shape = tuple(manifest["shape"])
    affine = nib.load(str(phantom / "masks/seeds/seed_left.nii.gz")).affine
    output_root = root / "out"
    subject_dir = output_root / SUBJECT
    run_dir = root / "run"
    run_dir.mkdir(parents=True)
    exclusion = phantom / "masks/avoid/exclusion_midline.nii.gz"

    backends = FULL_BACKENDS if profile == "full" else FAST_BACKENDS
    container_names = FULL_CONTAINER_NAMES if profile == "full" else CONTAINER_NAMES

    zones = {h: {z: _mask(shape, manifest["zones"][h][z]) for z in ZONES} for h in HEMISPHERES}
    seeds = {
        h: np.asarray(nib.load(str(phantom / f"masks/seeds/seed_{h}.nii.gz")).get_fdata()) > 0
        for h in HEMISPHERES
    }
    counts = {
        readout: {h: _design_counts(readout, zones[h], seeds[h], shape) for h in HEMISPHERES}
        for readout in READOUTS
    }
    image_paths = {}
    containers = []
    for name in container_names:
        path = root / f"{name}.sif"
        path.write_bytes(f"synthetic-{name}-container".encode("utf-8"))
        image_paths[name] = path
        containers.append(
            {"name": name, "path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
        )
    tree = Tree(
        counts=counts,
        zones=zones,
        seeds=seeds,
        backends=backends,
        jobs=_default_jobs_for_backends(backends),
        containers=containers,
    )
    if mutate is not None:
        mutate(tree)

    registered = subject_dir / "masks_dwi" / "seed_masks"
    excl_data = np.asarray(nib.load(str(exclusion)).dataobj) > 0
    ones_u8 = np.ones(shape, dtype=np.uint8)
    _save(subject_dir / "masks" / "b0_brain_mask_fsl.nii.gz", ones_u8, affine, np.uint8)
    for comp in ("th", "ph", "f"):
        _save(subject_dir / "bedpostx_cpu" / f"merged_{comp}1samples.nii.gz", ones_u8, affine, np.uint8)
    ftb_cells = []
    for backend in tree.backends:
        _save(
            subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz",
            excl_data,
            affine,
            np.uint8,
        )
        for h in HEMISPHERES:
            _save(
                registered / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz",
                tree.seeds[h],
                affine,
                np.uint8,
            )
            for target in TARGETS:
                t_arr = np.asarray(
                    nib.load(str(phantom / f"masks/targets/{h}/{target}/{target}.nii.gz")).dataobj
                ) > 0
                _save(
                    subject_dir / "masks_dwi" / f"target_{h}" / target / f"{target}_from_mni_in_DWI_{backend}_thr.nii.gz",
                    t_arr,
                    affine,
                    np.uint8,
                )
            _write_fsl(subject_dir, h, backend, tree, affine)
            _write_fsl_first_entry(subject_dir, h, backend, tree, affine, image_paths.get("fsl", root / "fsl.sif"))
            ftb_cells.extend(_write_ftb_cells(subject_dir, h, backend, tree, affine))
            _write_traversal(subject_dir, h, backend, tree, affine, exclusion, image_paths[CELL_CONTAINER], root)
            if profile == "full":
                _write_mrtrix_parcellation(subject_dir, h, backend, tree, affine)

    _write_ftb_report(run_dir, subject_dir, ftb_cells)
    (run_dir / "containers.json").write_text(json.dumps(tree.containers, indent=2) + "\n", encoding="utf-8")
    (run_dir / "snakemake.log").write_text(_snakemake_log(tree), encoding="utf-8")
    (run_dir / "dryrun.log").write_text(f"dry run: {len(tree.jobs)} jobs\n", encoding="utf-8")
    return Built(phantom, output_root, run_dir)


def _write_fsl(subject_dir: Path, h: str, backend: str, tree: Tree, affine) -> None:
    results = subject_dir / "fsl_tract" / f"tractography_st_{h}_{backend}_competitive_weight-unit_results"
    tract_dir = subject_dir / "fsl_tract" / f"tractography_st_{h}_{backend}_competitive_weight-unit"
    targets_dir = subject_dir / "fsl_tract" / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    fsl_counts = tree.counts["fsl_visit_count"][h]
    raw_stack = np.moveaxis(fsl_counts, -1, 0)
    seed_mask = tree.seeds[h]
    # Preserve NaN/negative mutations in raw maps while computing finite fallback labels for fixture writing.
    finite_stack = np.where(np.isfinite(raw_stack) & (raw_stack >= 0), raw_stack, 0.0)
    wta = compute_unthresholded_wta(finite_stack, seed_mask)
    labels = wta["labels"]
    states = wta["assignment_state"]

    for index, target in enumerate(TARGETS):
        _save(results / f"{h}_{target}_raw.nii.gz", fsl_counts[..., index], affine, np.float32)
    _save(results / f"{h}_compartments_indexed_voxels.nii.gz", labels, affine, np.int16)
    with (results / "compartment_voxels_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["compartment", "connectivity_weighting", "raw_unit"], delimiter="\t")
        writer.writeheader()
        writer.writerows(
            {"compartment": t, "connectivity_weighting": "unit", "raw_unit": "sample_count"} for t in TARGETS
        )
    (results / "fsl_compartment_bundle.json").write_text(
        json.dumps(
            {
                "schema_version": "synthetic",
                "identity": {"hemisphere": h, "registration_backend": backend},
                "random_seed": FSL_SEEDS[h],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    target_paths = [
        subject_dir / "masks_dwi" / f"target_{h}" / target / f"{target}_from_mni_in_DWI_{backend}_thr.nii.gz"
        for target in TARGETS
    ]
    target_list = targets_dir / f"{h}_{backend}_st_competitive_targets.txt"
    target_list.write_text("".join(f"{p}\n" for p in target_paths), encoding="utf-8")
    target_map = targets_dir / f"{h}_{backend}_st_competitive_target_map.tsv"
    target_map.write_text(
        "seed_basename\tcompartment\ttarget_path\n"
        + "".join(f"seeds_to_{p.name}\t{t}\t{p}\n" for p, t in zip(target_paths, TARGETS, strict=True)),
        encoding="utf-8",
    )

    parcellation = subject_dir / "target_parcellation" / "fsl" / f"{h}_{backend}_competitive_weight-unit"
    _save(parcellation / f"{h}_targets_indexed_voxels.nii.gz", labels, affine, np.int16)
    _save(parcellation / f"{h}_target_assignment_state.nii.gz", states, affine, np.uint8)
    rows = []
    source_maps = []
    for index, target in enumerate(TARGETS, start=1):
        raw_rel, prob_rel = f"raw/{target}.nii.gz", f"probability/{target}.nii.gz"
        source_raw = tract_dir / f"seeds_to_{target}_from_mni_in_DWI_{backend}_thr.nii.gz"
        _save(source_raw, fsl_counts[..., index - 1], affine, np.float32)
        source_maps.append(source_raw)
        _save(parcellation / raw_rel, fsl_counts[..., index - 1], affine, np.float32)
        _save(parcellation / prob_rel, fsl_counts[..., index - 1] / STARTS, affine, np.float32)
        rows.append({
            "index": index,
            "hemisphere": h,
            "engine": "fsl",
            "registration_backend": backend,
            "mode": "competitive",
            "connectivity_weighting": "unit",
            "source_target_id": target,
            "source_raw_map_path": str(source_raw),
            "source_raw_sha256": _sha256(source_raw),
            "raw_map_path": raw_rel,
            "probability_map_path": prob_rel,
        })

    output_seeds = tract_dir / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(output_seeds, run_dir=tract_dir, target_list_path=target_list)
    seed_path = subject_dir / "masks_dwi" / "seed_masks" / f"seed_{h}_from_mni_in_DWI_{backend}_corrected.nii.gz"
    avoid_path = subject_dir / "masks_dwi" / "exclusion_masks" / f"exclusion_in_DWI_{backend}.nii.gz"
    brain_path = subject_dir / "masks" / "b0_brain_mask_fsl.nii.gz"
    bedpostx_path = subject_dir / "bedpostx_cpu"
    ptx_inputs = {
        "artifact_root": subject_dir,
        "target_list_path": target_list,
        "seed_path": seed_path,
        "avoid_path": avoid_path,
        "brain_mask_path": brain_path,
        "bedpostx_path": bedpostx_path,
    }
    ptx_argv = fp.build_fsl_probtrackx_argv(
        **ptx_inputs,
        random_seed=FSL_SEEDS[h],
        weighting="unit",
        executable="probtrackx2",
        run_dir=tract_dir,
    )
    fsl_identity = fp.build_fsl_identity(
        subject=SUBJECT,
        hemisphere=h,
        registration_backend=backend,
        tractography_type="st",
        mode="competitive",
        mode_suffix="_competitive_weight-unit",
        connectivity_weighting="unit",
        raw_unit=raw_unit_id("fsl", "unit"),
        compartment_scope="all",
    )
    receipt_path = results / "fsl_probtrackx_receipt.json"
    fp.write_fsl_probtrackx_receipt(
        receipt_path,
        **ptx_inputs,
        identity=fsl_identity,
        configured_compartments=TARGETS,
        random_seed=FSL_SEEDS[h],
        run_dir=tract_dir,
        output_seeds_path=output_seeds,
        map_paths=source_maps,
        target_map_path=target_map,
        source_state_pre=fp.capture_fsl_probtrackx_input_state(**ptx_inputs, target_map_path=target_map),
        probtrackx_argv=ptx_argv,
    )

    with (parcellation / "target_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (parcellation / "target_parcellation_provenance.json").write_text(
        json.dumps({"schema_version": "synthetic", "hemisphere": h, "registration_backend": backend}) + "\n",
        encoding="utf-8",
    )
    (parcellation / ".complete").write_text("{}\n", encoding="utf-8")
    (parcellation / "upstream_receipts").mkdir(exist_ok=True)
    shutil.copy2(receipt_path, parcellation / "upstream_receipts" / "fsl_probtrackx_receipt.json")


def _write_fsl_first_entry(
    subject_dir: Path, h: str, backend: str, tree: Tree, affine, fsl_container: Path
) -> None:
    root = subject_dir.resolve(strict=True)
    results = root / "fsl_tract" / f"tractography_st_{h}_{backend}_competitive_weight-unit_results"
    source = rfe.load_source(root, results / "fsl_probtrackx_receipt.json")
    cell_dir = root / "fsl_first_entry" / f"{h}_{backend}"
    probtrackx_dir = cell_dir / "probtrackx"
    probtrackx_dir.mkdir(parents=True, exist_ok=True)

    fe_counts = tree.counts["fsl_first_entry"][h]
    raw_stack = np.moveaxis(fe_counts, -1, 0)
    seed_mask = tree.seeds[h]
    finite_stack = np.where(np.isfinite(raw_stack) & (raw_stack >= 0), raw_stack, 0.0)
    wta = compute_unthresholded_wta(finite_stack, seed_mask)

    stop_mask_path = cell_dir / "stop_mask.nii.gz"
    stop_info = rfe.build_union_stop_mask(
        source["target_paths"],
        stop_mask_path,
        reference_path=source["seed_path"],
    )

    labels_path = cell_dir / "wta_labels.nii.gz"
    state_path = cell_dir / "assignment_state.nii.gz"
    assigned_path = cell_dir / "assigned_mask.nii.gz"
    total_path = cell_dir / "total_connectivity.nii.gz"
    dom_path = cell_dir / "dominant_probability.nii.gz"
    sec_path = cell_dir / "second_probability.nii.gz"
    margin_path = cell_dir / "margin.nii.gz"
    entropy_path = cell_dir / "entropy.nii.gz"
    _save(labels_path, wta["labels"], affine, np.int16)
    _save(state_path, wta["assignment_state"], affine, np.uint8)
    _save(assigned_path, wta["assigned_mask"], affine, np.uint8)
    _save(total_path, wta["total_connectivity"], affine, np.float32)
    _save(dom_path, wta["dominant_probability"], affine, np.float32)
    _save(sec_path, wta["second_probability"], affine, np.float32)
    _save(margin_path, wta["margin"], affine, np.float32)
    _save(entropy_path, wta["entropy"], affine, np.float32)

    rows = []
    hits_by_target: dict[str, Path] = {}
    probs_by_target: dict[str, Path] = {}
    output_map_records: list[dict[str, object]] = []
    for idx, (target, target_rec, target_hash) in enumerate(
        zip(TARGETS, source["target_inventory"], stop_info["target_sha256s"], strict=True),
        start=1,
    ):
        ptx_map = probtrackx_dir / f"seeds_to_{target}_from_mni_in_DWI_{backend}_thr.nii.gz"
        hit_map = cell_dir / "hits" / f"{target}.nii.gz"
        prob_map = cell_dir / "probabilities" / f"{target}.nii.gz"
        _save(ptx_map, fe_counts[..., idx - 1], affine, np.float32)
        _save(hit_map, fe_counts[..., idx - 1] * seed_mask, affine, np.float32)
        _save(prob_map, wta["probabilities"][idx - 1], affine, np.float32)
        hits_by_target[target] = hit_map
        probs_by_target[target] = prob_map
        map_rec = rfe._file_record(ptx_map, root=root)
        output_map_records.append(
            {
                "ordinal": idx,
                "target_id": target,
                "compartment": str(target_rec["compartment"]),
                "basename": ptx_map.name,
                "path": map_rec["path"],
                "size_bytes": map_rec["size_bytes"],
                "sha256": map_rec["sha256"],
                "target_sha256": target_hash,
            }
        )
        rows.append(
            {
                "index": idx,
                "target_id": target,
                "compartment": target,
                "hemisphere": h,
                "registration_backend": backend,
                "source_mask_path": str(target_rec["target_path"]),
                "probtrackx_map_path": str(map_rec["path"]),
                "hit_map_path": f"hits/{target}.nii.gz",
                "probability_map_path": f"probabilities/{target}.nii.gz",
                "probtrackx_map_sha256": str(map_rec["sha256"]),
            }
        )
    output_seeds_path = probtrackx_dir / "output_seeds.txt"
    fp.write_fsl_probtrackx_output_inventory(
        output_seeds_path,
        run_dir=probtrackx_dir,
        target_list_path=source["target_list_path"],
    )

    manifest_path = cell_dir / "target_manifest.tsv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    codebook_path = cell_dir / "assignment_state_codebook.json"
    codebook_path.write_text(
        json.dumps(
            {
                "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
                "assignment_policy_id": "neurosnake-target-argmax-abstention-v1",
                "indexed_unassigned_label": 0,
                "state_codes": {str(k): v for k, v in ASSIGNMENT_STATE_CODEBOOK.items()},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    pre_state = fp.capture_fsl_probtrackx_input_state(
        artifact_root=root,
        target_list_path=source["target_list_path"],
        seed_path=source["seed_path"],
        avoid_path=source["avoid_path"],
        brain_mask_path=source["brain_mask_path"],
        bedpostx_path=source["bedpostx_path"],
        target_map_path=source["target_map_path"],
    )
    causal_inputs = {
        "pre": pre_state,
        "post": pre_state,
        "equality_sha256": rfe._canonical_sha256({"pre": pre_state, "post": pre_state}),
    }
    parcellation_body = {
        "labels": rfe._file_record(labels_path, root=root),
        "assignment_state": rfe._file_record(state_path, root=root),
        "assigned_mask": rfe._file_record(assigned_path, root=root),
        "total_connectivity": rfe._file_record(total_path, root=root),
        "dominant_probability": rfe._file_record(dom_path, root=root),
        "second_probability": rfe._file_record(sec_path, root=root),
        "margin": rfe._file_record(margin_path, root=root),
        "entropy": rfe._file_record(entropy_path, root=root),
        "codebook": rfe._file_record(codebook_path, root=root),
        "target_manifest": rfe._file_record(manifest_path, root=root),
        "hits": {tid: rfe._file_record(hits_by_target[tid], root=root) for tid in TARGETS},
        "probabilities": {tid: rfe._file_record(probs_by_target[tid], root=root) for tid in TARGETS},
    }
    tool_argv = rfe.build_first_entry_probtrackx_argv(
        source_argv=source["tool_argv"],
        run_relative=probtrackx_dir.relative_to(root).as_posix(),
        stop_relative=stop_mask_path.relative_to(root).as_posix(),
    )
    resolved_container = fsl_container.resolve()
    bind_flags = rfe.build_container_bind_flags(
        root,
        artifact_root=root,
        target_list_path=source["target_list_path"],
    )
    container_argv = ["apptainer", "exec", "--cleanenv", *bind_flags, str(resolved_container), *tool_argv]
    source_file_rec = rfe._file_record(source["receipt_path"], root=root)
    stop_file_rec = rfe._file_record(stop_mask_path, root=root)

    receipt: dict[str, object] = {
        "schema_version": rfe.FSL_FIRST_ENTRY_RECEIPT_SCHEMA,
        "route": rfe.ROUTE_NAME,
        "identity": source["identity"],
        "random_seed": source["random_seed"],
        "configured_compartments": source["configured_compartments"],
        "target_order": list(TARGETS),
        "source_receipt": {
            **source_file_rec,
            "receipt_payload_sha256": source["receipt_payload_sha256"],
        },
        "stop_mask": {
            **stop_file_rec,
            "voxel_count": stop_info["voxel_count"],
            "target_sha256s": stop_info["target_sha256s"],
        },
        "command": {
            "runtime": "apptainer",
            "container_argv": container_argv,
            "tool_argv": list(tool_argv),
            "cwd": "subject_artifact_root",
        },
        "container": {
            "path": str(resolved_container),
            "size_bytes": resolved_container.stat().st_size if resolved_container.is_file() else 0,
            "sha256": _sha256(resolved_container) if resolved_container.is_file() else "0" * 64,
        },
        "causal_inputs": causal_inputs,
        "target_inventory": source["target_inventory"],
        "probtrackx_outputs": {
            "output_seeds": rfe._file_record(output_seeds_path, root=root),
            "maps": output_map_records,
            "map_inventory_sha256": rfe._canonical_sha256(output_map_records),
        },
        "parcellation_outputs": {
            **parcellation_body,
            "ledger_sha256": rfe._canonical_sha256(parcellation_body),
        },
    }
    receipt["receipt_payload_sha256"] = rfe._payload_sha256(receipt)
    (cell_dir / "fsl_first_entry_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_ftb_cells(subject_dir: Path, h: str, backend: str, tree: Tree, affine) -> list[dict]:
    seed_mask = tree.seeds[h]
    cells = []
    for route, readout_key in (("fsl_traversal", "fsl_visit_count"), ("fsl_first_entry", "fsl_first_entry")):
        arr = tree.counts[readout_key][h]
        finite_stack = np.where(np.isfinite(arr) & (arr >= 0), arr, 0.0)
        wta = compute_unthresholded_wta(np.moveaxis(finite_stack, -1, 0), seed_mask)
        labels = wta["labels"]
        states = wta["assignment_state"]
        slug = f"{route}_{h}_{backend}"
        ftb_path = subject_dir / "fsl_find_the_biggest" / slug / "find_the_biggest_labels.nii.gz"
        _save(ftb_path, labels, affine, np.int16)

        unique_vox = int(((states == 6) & seed_mask).sum())
        zero_vox = int(((states == 1) & seed_mask).sum())
        tie_vox = int(((states == 3) & seed_mask).sum())
        cells.append(
            {
                "schema_version": "neurosnake.find-the-biggest-cell.v1",
                "status": "PASS",
                "measured_in_container": False,
                "evidence_grade": "synthetic_host_fake",
                "route": route,
                "cell_slug": slug,
                "identity": {
                    "subject": SUBJECT,
                    "hemisphere": h,
                    "registration_backend": backend,
                    "tractography_type": "st",
                    "mode": "competitive",
                    "connectivity_weighting": "unit",
                    "compartment_scope": "all",
                },
                "target_order": list(TARGETS),
                "find_the_biggest_output": {
                    "path": ftb_path.relative_to(subject_dir).as_posix(),
                    "sha256": _sha256(ftb_path),
                },
                "partitions": {
                    "seed_voxels": int(seed_mask.sum()),
                    "outside_seed_voxels": int((~seed_mask).sum()),
                    "unique_positive_max_voxels": unique_vox,
                    "unique_positive_max_matching_voxels": unique_vox,
                    "unique_positive_max_mismatch_voxels": 0,
                    "unique_positive_max_parity": 1.0 if unique_vox > 0 else None,
                    "zero_signal_voxels": zero_vox,
                    "zero_signal_mismatch_voxels": 0,
                    "positive_tie_voxels": tie_vox,
                    "ftb_first_listed_tie_voxels": tie_vox,
                    "neurosnake_tie_unassigned_voxels": tie_vox,
                    "threshold_abstained_voxels": 0,
                },
                "failures": [],
            }
        )
    return cells


def _write_ftb_report(run_dir: Path, subject_dir: Path, cells: list[dict]) -> None:
    def _tot(key: str) -> int:
        return sum(int(c["partitions"][key]) for c in cells)

    tot_u = _tot("unique_positive_max_voxels")
    tot_m = _tot("unique_positive_max_matching_voxels")
    report = {
        "schema_version": "neurosnake.find-the-biggest-parity.v1",
        "subject_root": str(subject_dir),
        "runtime": "apptainer",
        "overall_status": "PASS",
        "measured_in_container": False,
        "evidence_grade": "synthetic_host_fake",
        "cell_count": len(cells),
        "totals": {
            "seed_voxels": _tot("seed_voxels"),
            "outside_seed_voxels": _tot("outside_seed_voxels"),
            "unique_positive_max_voxels": tot_u,
            "unique_positive_max_matching_voxels": tot_m,
            "unique_positive_max_mismatch_voxels": _tot("unique_positive_max_mismatch_voxels"),
            "unique_positive_max_parity": float(tot_m / tot_u) if tot_u > 0 else None,
            "zero_signal_voxels": _tot("zero_signal_voxels"),
            "zero_signal_mismatch_voxels": _tot("zero_signal_mismatch_voxels"),
            "positive_tie_voxels": _tot("positive_tie_voxels"),
            "ftb_first_listed_tie_voxels": _tot("ftb_first_listed_tie_voxels"),
            "threshold_abstained_voxels": _tot("threshold_abstained_voxels"),
        },
        "cells": cells,
        "failures": [],
    }
    (run_dir / "find_the_biggest_parity.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_mrtrix_parcellation(subject_dir: Path, h: str, backend: str, tree: Tree, affine) -> None:
    """The composite WTA of the MRtrix3 engine in the full profile, with [0, 1] NIfTIs and p3_postanalysis/seed_maps.npz."""
    counts = tree.counts["mrtrix_first_entry"][h]
    # Scale fixture design counts by 100 into exact integer streamline counts out of STARTS=5000
    # (S1: [1000, 50, 0], S2: [0, 750, 250], S3: [0, 0, 1000], pocket: [0, 0, 0]).
    streamline_counts = np.rint(np.where(np.isfinite(counts) & (counts >= 0), counts, 0.0) * 100.0).astype(np.int64)
    unit_fractions = streamline_counts.astype(np.float64) / float(STARTS)
    labels, _ = _wta(streamline_counts)
    results = subject_dir / "mrtrix_tract_ct" / f"{h}_{backend}_competitive_weight-unit_results"
    nifti = results / "nifti"
    _save(nifti / f"{h}_compartments_indexed_voxels.nii.gz", labels, affine, np.int16)
    rows = []
    for index, target in enumerate(TARGETS, start=1):
        _save(nifti / f"{h}_{target}_raw.nii.gz", unit_fractions[..., index - 1], affine, np.float32)
        rows.append({
            "manifest_schema_version": "neurosnake-compartment-manifest-v3",
            "compartment": target,
            "index": index,
            "hemisphere": h,
            "registration_backend": backend,
            "connectivity_weighting": "unit",
            "raw_unit": "unit_hit_over_attempts",
            "raw_path": f"{h}_{target}_raw.mif",
            "wta_min_ratio": "0.05",
            "tie_tolerance": "1e-12",
        })
    with (results / "compartment_voxels_manifest.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    # Write exact per-seed streamline ledger in p3_postanalysis/seed_maps.npz (matching p3prod.output).
    # Permute target_ids order intentionally to prove audit_summary maps columns by target_ids!
    seed_mask = tree.seeds[h]
    seed_voxels = np.argwhere(seed_mask).astype(np.int64)
    n_seed = len(seed_voxels)
    attempts = np.full(n_seed, STARTS, dtype=np.int64)
    accepted_counts = np.full(n_seed, 4800, dtype=np.int64)
    permuted_ids = ("target_c", "target_a", "target_b")
    col_by_id = {"target_a": 0, "target_b": 1, "target_c": 2}
    per_seed_full = streamline_counts[seed_mask]  # (N, 3) in TARGETS order
    permuted_counts = np.stack([per_seed_full[:, col_by_id[tid]] for tid in permuted_ids], axis=1)
    p3_dir = (
        subject_dir
        / "mrtrix_tract_ct"
        / f"{h}_{backend}_competitive_weight-unit"
        / "p3_postanalysis"
    )
    p3_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p3_dir / "seed_maps.npz",
        schema_version=np.asarray("p3-seed-maps-v1"),
        target_ids=np.asarray(permuted_ids),
        seed_voxels=seed_voxels,
        target_counts=permuted_counts,
        attempts=attempts,
        accepted_counts=accepted_counts,
    )


def _write_traversal(
    subject_dir: Path,
    h: str,
    backend: str,
    tree: Tree,
    affine,
    exclusion: Path,
    container: Path,
    root: Path,
) -> None:
    root_h = subject_dir / "mrtrix_traversal_st" / f"{h}_{backend}"
    stem = f"{SUBJECT}_{h}_{backend}"
    cell = root_h / "cell" / stem
    cell.mkdir(parents=True)
    tck = cell / f"{stem}.tck"
    backend_offset = {"ants": 0.0, "fsl": 0.25, "fs": 0.5}.get(backend, 0.0)
    streamlines = [
        np.array([[0.0, 0.0, 0.0], [0.0, tree.tck_end_y[h] + backend_offset, 0.0]], dtype=np.float32)
    ] * TRACK_COUNT
    nib.streamlines.save(nib.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4)), str(tck))
    seeds_csv = cell / f"{stem}_seeds.csv"
    seeds_csv.write_text("# Track_index, Seed_index, Pos_x, Pos_y, Pos_z\n", encoding="utf-8")
    stats = cell / f"{stem}_stats.txt"
    stats.write_text(f"count: {TRACK_COUNT}\n", encoding="utf-8")
    validation = cell / "artifact_validation.json"
    validation.write_text(json.dumps({"schema_version": "neurosnake.artifact-validation.v1", "status": "passed"}) + "\n")

    gate_root = root / "gates" / f"{h}_{backend}"
    gate_root.mkdir(parents=True)
    gate = _native_gate(gate_root, tck=tck, exclusion=exclusion, container=container, track_count=TRACK_COUNT)

    tck_sha = _sha256(tck)
    cell_sha = tree.cell_container_sha or _sha256(container)
    provenance = {
        "schema_version": "neurosnake.traversal-cell.v2",
        "complete": True,
        "returncode": 0,
        "subject": SUBJECT,
        "hemisphere": h,
        "registration_backend": backend,
        "source": {"branch": "main", "commit": SOURCE_COMMIT},
        "container": {"path": str(container), "size_bytes": container.stat().st_size, "sha256": cell_sha},
        "rng": {"state": "controlled", "mode": "controlled", "stage_seed": RNG_SEEDS[h]},
        "outputs": {
            "tck": {"path": str(tck), "size_bytes": tck.stat().st_size, "sha256": tck_sha},
            "seeds": {"path": str(seeds_csv), "size_bytes": seeds_csv.stat().st_size, "sha256": _sha256(seeds_csv)},
            "tckinfo": {"path": str(stats), "size_bytes": stats.stat().st_size, "sha256": _sha256(stats)},
            "artifact_validation": {"path": str(validation), "size_bytes": validation.stat().st_size,
                                    "sha256": _sha256(validation)},
        },
    }
    provenance.update(tree.cell_overrides.get(h, {}))
    provenance.update(tree.cell_overrides.get(f"{h}_{backend}", {}))
    (cell / "cell_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    evidence = root_h / "postanalysis_evidence"
    evidence.mkdir()
    (evidence / verify_demo.IMMUTABILITY_NAME).write_text(
        json.dumps({"tck": str(tck), "sha256_before": tck_sha, "sha256_after": tck_sha, "unchanged": True}) + "\n",
        encoding="utf-8",
    )

    seed = tree.seeds[h]
    voxels = np.argwhere(seed).astype(np.int32)
    values = tree.counts["mrtrix_traversal"][h][seed]
    first_values = tree.counts["mrtrix_first_entry"][h][seed]
    trav_labels, trav_state = _wta(tree.counts["mrtrix_traversal"][h])
    first_labels, first_state = _wta(tree.counts["mrtrix_first_entry"][h])
    count = len(voxels)
    accepted = np.full(count, STARTS, dtype=np.int64)
    if h in tree.zero_accepted:
        accepted[tree.zero_accepted[h][seed]] = 0
    attempts = np.full(count, STARTS, dtype=np.int64)
    if h in tree.zero_attempted:
        attempts[tree.zero_attempted[h][seed]] = 0
        accepted[tree.zero_attempted[h][seed]] = 0
    finite_vals = np.where(np.isfinite(values) & (values >= 0), values, 0.0)
    reach = np.minimum(accepted, np.rint(finite_vals.max(axis=1)).astype(np.int64))
    result = traversal.TraversalAnalysisResult(
        target_ids=TARGETS,
        seed_voxels=voxels,
        attempts=attempts,
        accepted_counts=accepted,
        traversal_counts=values.astype(np.float64),
        first_entry_counts=first_values.astype(np.float64),
        traversal_labels=trav_labels[seed],
        traversal_state=trav_state[seed],
        traversal_ties=np.zeros((count, 3), dtype=bool),
        first_entry_labels=first_labels[seed],
        first_entry_state=first_state[seed],
        first_entry_ties=np.zeros((count, 3), dtype=bool),
        seed_shape=tuple(seed.shape),
        seed_affine=affine.copy(),
        metadata=_traversal_metadata(h, backend, count, gate, tck, container),
        target_contract=traversal.DYNAMIC_TARGET_CONTRACT,
        starts_per_voxel=STARTS,
        target_reaching_counts=reach,
        target_free_accepted_counts=accepted - reach,
        first_entry_reaching_counts=reach.copy(),
    )
    traversal.write_traversal_outputs(result, root_h / "postanalysis")
    shutil.copy(gate_root / "container-validation.tsv", evidence / verify_demo.CONTAINER_VALIDATION_NAME)
    shutil.copytree(gate["evidence_directory"], evidence / verify_demo.NATIVE_GATE_NAME)
    (evidence / verify_demo.MRTRIX_COMMIT_NAME).write_text(json.dumps({"commit": MRTRIX_COMMIT}) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers for running the verifier
# ---------------------------------------------------------------------------


def _verify(
    phantom: Path, built: Built, *, recompute: bool = False, demo_dir: Path | None = None, profile: str = "fast"
) -> dict:
    results = verify_demo.verify(
        demo_dir or phantom, built.output_root, built.run_dir, SUBJECT, recompute_containers=recompute, profile=profile
    )
    return {result.name: result for result in results}


def _assert_only_failed(by_name: dict, failed: str) -> None:
    assert by_name[failed].status == "FAIL", by_name[failed]
    others = [name for name, result in by_name.items() if name != failed and result.status != "PASS"]
    assert not others, others


def _manifest_variant(tmp_path: Path, phantom: Path, mutate) -> Path:
    manifest = json.loads((phantom / "phantom_manifest.json").read_text(encoding="utf-8"))
    mutate(manifest)
    directory = tmp_path / "manifest-variant"
    directory.mkdir()
    (directory / "phantom_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def _cell_dir(built: Built, hemisphere: str, backend: str = ALG) -> Path:
    return (
        built.output_root
        / SUBJECT
        / "mrtrix_traversal_st"
        / f"{hemisphere}_{backend}"
        / "cell"
        / f"{SUBJECT}_{hemisphere}_{backend}"
    )


def _bundle_dir(built: Built, hemisphere: str, backend: str = ALG) -> Path:
    return built.output_root / SUBJECT / "mrtrix_traversal_st" / f"{hemisphere}_{backend}" / "postanalysis"


def _evidence_dir(built: Built, hemisphere: str, backend: str = ALG) -> Path:
    return built.output_root / SUBJECT / "mrtrix_traversal_st" / f"{hemisphere}_{backend}" / "postanalysis_evidence"


def _run_main(phantom: Path, built: Built, *extra: str) -> int:
    return verify_demo.main(
        ["--demo-dir", str(phantom), "--output-root", str(built.output_root), "--run-dir", str(built.run_dir), *extra]
    )


# ---------------------------------------------------------------------------
# Snakemake log parser: real layout
# ---------------------------------------------------------------------------


def test_parser_reads_the_real_snakemake_9_sample():
    log = verify_demo.parse_snakemake_log(REAL_SAMPLE_TEXT)
    assert log.planned_total == 3
    assert log.planned_per_rule == {"all": 1, "mk": 2}
    assert len(log.executed) == 3
    assert [job.rule for job in log.executed] == ["mk", "mk", "all"]
    assert log.complete
    assert [job.wildcards for job in log.executed] == [{"h": "left"}, {"h": "right"}, {}]
    assert [job.shell_commands() for job in log.executed] == [
        ["echo tckgen left > out_left.txt"],
        ["echo tckgen right > out_right.txt"],
        [],
    ]


def test_parser_reads_multi_wildcard_line_and_multiline_shell_command():
    text = "\n".join(
        [
            "Job stats:",
            "job      count",
            "-----  -------",
            "traversal_cell_mrtrix_st  1",
            "total  1",
            "",
            TIMESTAMP,
            "rule traversal_cell_mrtrix_st:",
            "    jobid: 1",
            "    wildcards: output_path=/x, subject=demo, hemisphere=left, alg=ants",
            f"Shell command: python3 {CELL_SCRIPT} \\",
            "    --hemisphere left",
            TIMESTAMP,
            "Finished jobid: 1 (Rule: traversal_cell_mrtrix_st)",
            "1 of 1 steps (100%) done",
            "",
        ]
    )
    log = verify_demo.parse_snakemake_log(text)
    job = log.executed[0]
    assert job.wildcards == {"output_path": "/x", "subject": "demo", "hemisphere": "left", "alg": "ants"}
    assert job.hemisphere() == "left"
    assert job.algorithm() == "ants"
    assert job.shell_commands() == [f"python3 {CELL_SCRIPT} \\\n    --hemisphere left"]


# ---------------------------------------------------------------------------
# Passing tree, threshold catalog, and each failing variant
# ---------------------------------------------------------------------------


def test_passing_tree_passes_every_check_and_writes_report_and_thresholds(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    by_name = _verify(phantom_dir, built)
    assert tuple(by_name) == CHECK_NAMES
    assert [result.status for result in by_name.values()] == ["PASS"] * len(CHECK_NAMES), {
        name: result.message for name, result in by_name.items()
    }

    assert _run_main(phantom_dir, built) == 0
    report = json.loads((built.run_dir / "verification.json").read_text(encoding="utf-8"))
    assert report["overall"] == "PASS"
    assert [check["name"] for check in report["checks"]] == list(CHECK_NAMES)

    # Threshold catalog exported automatically alongside verification.json
    thr_json = json.loads((built.run_dir / "verifier_thresholds.json").read_text(encoding="utf-8"))
    thr_md = (built.run_dir / "verifier_thresholds.md").read_text(encoding="utf-8")
    by_id = {entry["check_id"]: entry for entry in thr_json["thresholds"]}
    assert by_id["integrity.zone_seed_coverage"]["threshold"] == pytest.approx(0.8)
    assert by_id["sub_dominant.joint_rule_fraction"]["threshold"] == pytest.approx(0.5)
    assert by_id["same_draw.zone1_b_traversal_over_first_entry"]["threshold"] == pytest.approx(5.0)
    assert by_id["same_draw.zone1_b_over_a_first_entry"]["threshold"] == pytest.approx(0.1)
    assert by_id["same_draw.first_entry_minus_traversal_max"]["threshold"] == pytest.approx(1e-6)
    assert by_id["expected_winners.mrtrix_traversal_s1_b_over_a"]["threshold"] == pytest.approx(0.5)
    assert by_id["find_the_biggest_parity.unique_positive_max_parity"]["threshold"] == pytest.approx(1.0)
    assert "| check_id |" in thr_md


def test_write_thresholds_cli_exports_catalog_without_a_run_directory(tmp_path, phantom_dir):
    out_dir = tmp_path / "thresholds-only"
    rc = verify_demo.main(["--demo-dir", str(phantom_dir), "--write-thresholds", str(out_dir), "--profile", "full"])
    assert rc == 0
    assert (out_dir / "verifier_thresholds.json").is_file()
    assert (out_dir / "verifier_thresholds.md").is_file()


def test_integrity_fails_on_nan_in_an_fsl_raw_map(tmp_path, phantom_dir):
    def mutate(tree):
        tree.counts["fsl_visit_count"]["left"][_first_voxel(tree, "left", "S1")] = [np.nan, 6.0, 0.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["integrity"].status == "FAIL"
    assert "non-finite" in by_name["integrity"].message


def test_integrity_fails_on_a_negative_bundle_map_value(tmp_path, phantom_dir):
    def mutate(tree):
        tree.counts["mrtrix_traversal"]["right"][_first_voxel(tree, "right", "S3")] = [0.0, 0.0, -1.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["integrity"].status == "FAIL"
    assert "negative" in by_name["integrity"].message


def test_integrity_fails_closed_when_fsl_first_entry_route_is_missing(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    shutil.rmtree(built.output_root / SUBJECT / "fsl_first_entry" / "left_ants")
    by_name = _verify(phantom_dir, built)
    assert by_name["integrity"].status == "FAIL"
    assert "fsl_first_entry" in by_name["integrity"].message


@pytest.mark.parametrize("stripped_field", ["source_receipt", "receipt_payload_sha256"])
def test_integrity_fails_when_fsl_first_entry_receipt_lacks_sealed_fields(
    tmp_path, phantom_dir, stripped_field
):
    built = build_tree(tmp_path, phantom_dir)
    receipt_path = (
        built.output_root / SUBJECT / "fsl_first_entry" / "left_ants" / "fsl_first_entry_receipt.json"
    )
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload.pop(stripped_field, None)
    receipt_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "integrity")
    assert "fsl_first_entry receipt rejected" in by_name["integrity"].message


def test_integrity_fails_when_fsl_first_entry_map_is_tampered_after_sealing(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    hit_path = built.output_root / SUBJECT / "fsl_first_entry" / "left_ants" / "hits" / "target_a.nii.gz"
    img = nib.load(str(hit_path))
    arr = np.asarray(img.get_fdata(), dtype=np.float32)
    # Add tiny perturbation preserving WTA winners so only receipt hash integrity triggers.
    arr[arr > 0] += 0.25
    nib.save(nib.Nifti1Image(arr, img.affine, img.header), str(hit_path))
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "integrity")
    assert "fsl_first_entry receipt rejected" in by_name["integrity"].message


def test_integrity_fails_when_dynamic_bundle_first_entry_arms_is_not_both(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    summary_path = _bundle_dir(built, "left") / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["estimator_policy"]["first_entry_arms"] = "forward"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    by_name = _verify(phantom_dir, built)
    assert by_name["integrity"].status == "FAIL"


def test_bilateral_fails_on_a_nan_total(tmp_path, phantom_dir):
    def mutate(tree):
        tree.counts["mrtrix_first_entry"]["left"][_first_voxel(tree, "left", "S1")] = [np.nan, 0.5, 0.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["bilateral_targets"].status == "FAIL"
    assert "mrtrix_first_entry target_a" in by_name["bilateral_targets"].message


def test_same_draw_accepts_first_entry_within_float32_noise(tmp_path, phantom_dir):
    def mutate(tree):
        tree.counts["mrtrix_first_entry"]["left"][_first_voxel(tree, "left", "S2")] = [0.0, 7.5 + 5e-7, 2.5]

    built = build_tree(tmp_path, phantom_dir, mutate)
    assert _verify(phantom_dir, built)["same_draw"].status == "PASS"


def test_same_draw_fails_when_first_entry_exceeds_traversal_beyond_tolerance(tmp_path, phantom_dir):
    def mutate(tree):
        tree.counts["mrtrix_first_entry"]["left"][_first_voxel(tree, "left", "S2")] = [0.0, 7.5 + 1e-3, 2.5]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "target_b: first_entry exceeds traversal" in by_name["same_draw"].message


def test_sub_dominant_fails_when_s2_has_no_hits_to_target_c(tmp_path, phantom_dir):
    def mutate(tree):
        s2 = tree.zones["right"]["S2"] & tree.seeds["right"]
        for readout in ("mrtrix_first_entry", "mrtrix_traversal"):
            tree.counts[readout]["right"][s2, 2] = 0.0

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert [name for name, result in by_name.items() if result.status != "PASS"] == ["sub_dominant", "expected_winners"]
    assert "mrtrix_traversal: S2 has no positive hits to target_c" in by_name["sub_dominant"].message


def test_sub_dominant_fails_when_the_following_fraction_is_below_half(tmp_path, phantom_dir):
    def mutate(tree):
        s2 = np.argwhere(tree.zones["right"]["S2"] & tree.seeds["right"])
        for readout in READOUTS:
            for voxel in s2[:30]:
                tree.counts[readout]["right"][(*voxel, 2)] = 0.0

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "sub_dominant")
    assert "fraction following the rule is 0.375, below 0.5" in by_name["sub_dominant"].message


def test_same_draw_fails_when_the_cell_job_runs_twice(tmp_path, phantom_dir):
    def mutate(tree):
        tree.jobs.append((CELL_RULE, "left", _AUTO_SHELL, "ants"))

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "expected exactly one executed traversal_cell_mrtrix_st job, log shows 2" in by_name["same_draw"].message


def test_same_draw_fails_when_first_entry_exceeds_traversal(tmp_path, phantom_dir):
    def mutate(tree):
        tree.counts["mrtrix_first_entry"]["left"][..., 1] = np.where(
            tree.zones["left"]["S1"], 100.0, tree.counts["mrtrix_first_entry"]["left"][..., 1]
        )

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["same_draw"].status == "FAIL"
    assert "target_b: first_entry exceeds traversal" in by_name["same_draw"].message


def test_same_draw_fails_when_log_lacks_printshellcmds(tmp_path, phantom_dir):
    def mutate(tree):
        tree.printshellcmds = False

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "log lacks --printshellcmds" in by_name["same_draw"].message


@pytest.mark.parametrize(
    "command",
    [
        "tckgen wm.mif seed.nii.gz 5000 out.tck",
        "/opt/mrtrix3/bin/tckgen wm.mif seed.nii.gz 5000 out.tck",
        f"python3 {CELL_SCRIPT} --subject demo --hemisphere left",
    ],
)
def test_same_draw_fails_when_another_finished_rule_runs_tckgen(tmp_path, phantom_dir, command):
    def mutate(tree):
        tree.jobs.append(("probtrackx_fsl_ct", None, command))

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert (
        f"rules other than traversal_cell_mrtrix_st run tckgen or {CELL_SCRIPT}: ['probtrackx_fsl_ct']"
        in by_name["same_draw"].message
    )


def test_same_draw_ignores_tckgen_in_a_job_that_never_finished(tmp_path, phantom_dir):
    def mutate(tree):
        tree.unfinished.append(("probtrackx_fsl_ct", None, "tckgen wm.mif seed.nii.gz 5000 out.tck"))

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["same_draw"].status == "FAIL"
    assert "run tckgen" not in by_name["same_draw"].message


def test_same_draw_fails_without_the_100_percent_line(tmp_path, phantom_dir):
    def mutate(tree):
        tree.complete_line = False

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "lacks the 100% done line" in by_name["same_draw"].message


def test_same_draw_fails_when_the_log_records_an_error_in_rule(tmp_path, phantom_dir):
    def mutate(tree):
        tree.errors.append("Error in rule probtrackx_fsl_ct:")

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "Error in rule" in by_name["same_draw"].message


def test_same_draw_fails_when_the_cell_shell_line_lacks_the_cell_script(tmp_path, phantom_dir):
    def mutate(tree):
        tree.jobs[3] = (CELL_RULE, "left", "tckgen wm.mif seed.nii.gz 5000 out.tck", "ants")

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert f"traversal_cell_mrtrix_st shell line lacks {CELL_SCRIPT}" in by_name["same_draw"].message


def test_same_draw_fails_when_every_shell_command_is_none(tmp_path, phantom_dir):
    def mutate(tree):
        tree.jobs = [(job[0], job[1], None, job[3] if len(job) > 3 else ALG) for job in DEFAULT_JOBS]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["same_draw"].status == "FAIL"
    assert "log lacks --printshellcmds" in by_name["same_draw"].message


def test_same_draw_fails_when_a_cell_job_has_no_hemisphere_wildcard(tmp_path, phantom_dir):
    def mutate(tree):
        tree.jobs[3] = (CELL_RULE, None, f"python3 {CELL_SCRIPT}", "ants")

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["same_draw"].status == "FAIL"
    assert "have no hemisphere in their wildcards line" in by_name["same_draw"].message


def test_unassigned_fails_when_a_pocket_voxel_is_labelled(tmp_path, phantom_dir):
    def mutate(tree):
        voxel = _first_voxel(tree, "left", "pocket")
        tree.counts["mrtrix_traversal"]["left"][voxel] = [0.0, 0.0, 5.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "unassigned_state")
    assert "mrtrix_traversal: 1 pocket voxels carry a label" in by_name["unassigned_state"].message


def test_unassigned_fails_on_a_pocket_tie_that_still_has_fsl_hits(tmp_path, phantom_dir):
    def mutate(tree):
        tree.counts["fsl_visit_count"]["left"][_first_voxel(tree, "left", "pocket")] = [2.0, 2.0, 0.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "unassigned_state")
    assert "fsl_visit_count: 1 pocket voxels have hits to target_a" in by_name["unassigned_state"].message


def test_unassigned_passes_when_pocket_streamlines_are_all_rejected(tmp_path, phantom_dir):
    def mutate(tree):
        for hemisphere in ("left", "right"):
            tree.zero_accepted[hemisphere] = tree.zones[hemisphere]["pocket"] & tree.seeds[hemisphere]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["unassigned_state"].status == "PASS", by_name["unassigned_state"].message
    assert by_name["unassigned_state"].details["left"]["pocket_accepted"] == 0


def test_unassigned_fails_when_a_pocket_voxel_was_never_tried(tmp_path, phantom_dir):
    def mutate(tree):
        mask = np.zeros(tree.seeds["left"].shape, dtype=bool)
        mask[_first_voxel(tree, "left", "pocket")] = True
        tree.zero_attempted["left"] = mask

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    assert by_name["unassigned_state"].status == "FAIL"
    assert "1 pocket voxels have no tracking attempts" in by_name["unassigned_state"].message


def test_unassigned_fails_when_a_pocket_voxel_is_missing_from_the_bundle_seed(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    seed_maps_path = _bundle_dir(built, "left") / "seed_maps.npz"
    with np.load(seed_maps_path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    manifest = json.loads((phantom_dir / "phantom_manifest.json").read_text(encoding="utf-8"))
    seed_path = (
        built.output_root / SUBJECT / "masks_dwi" / "seed_masks" / "seed_left_from_mni_in_DWI_ants_corrected.nii.gz"
    )
    seed = np.asarray(nib.load(str(seed_path)).get_fdata()) > 0
    pocket = next(tuple(voxel) for voxel in manifest["zones"]["left"]["pocket"] if seed[tuple(voxel)])
    keep = np.any(arrays["seed_voxels"] != np.asarray(pocket), axis=1)
    rows = len(keep)
    for name, value in arrays.items():
        if value.ndim >= 1 and value.shape[0] == rows:
            arrays[name] = value[keep]
    np.savez_compressed(seed_maps_path, **arrays)
    demo = verify_demo.Demo(phantom_dir, built.output_root, built.run_dir, SUBJECT)
    result = verify_demo.check_unassigned_state(demo)
    assert result.status == "FAIL"
    assert "1 pocket voxels are not bundle seed voxels" in result.message


def test_unassigned_fails_when_label_zero_is_not_the_unassigned_name(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    codebook_path = _bundle_dir(built, "left") / "assignment_state_codebook.json"
    codebook = json.loads(codebook_path.read_text(encoding="utf-8"))
    codebook["wta_labels"]["0"] = "target_a"
    codebook_path.write_text(json.dumps(codebook), encoding="utf-8")
    demo = verify_demo.Demo(phantom_dir, built.output_root, built.run_dir, SUBJECT)
    result = verify_demo.check_unassigned_state(demo)
    assert result.status == "FAIL"
    assert "codebook maps wta label 0 to 'target_a'" in result.message


def test_same_draw_fails_when_the_tractogram_changes_after_publication(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    tck = next(_cell_dir(built, "right").glob("*.tck"))
    tck.write_bytes(tck.read_bytes() + b"\0")
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "tractogram sha256 values do not agree" in by_name["same_draw"].message


def test_same_draw_fails_when_provenance_names_another_hemisphere(tmp_path, phantom_dir):
    def mutate(tree):
        tree.cell_overrides["right"] = {"hemisphere": "left"}

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "cell provenance names subject" in by_name["same_draw"].message


def test_same_draw_fails_when_cell_provenance_reports_a_failed_run(tmp_path, phantom_dir):
    def mutate(tree):
        tree.cell_overrides["left"] = {"returncode": 1}

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "cell provenance is not complete with returncode 0" in by_name["same_draw"].message


def test_same_draw_fails_when_left_and_right_tractograms_are_identical(tmp_path, phantom_dir):
    def mutate(tree):
        tree.tck_end_y["right"] = tree.tck_end_y["left"]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "left and right tractograms are identical" in by_name["same_draw"].message


def test_same_draw_fails_when_bundle_seeds_differ_from_the_registered_mask(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    seed_path = (
        built.output_root / SUBJECT / "masks_dwi" / "seed_masks"
        / "seed_right_from_mni_in_DWI_ants_corrected.nii.gz"
    )
    image = nib.load(str(seed_path))
    data = np.asarray(image.get_fdata()) > 0
    data[tuple(np.argwhere(data)[0])] = False
    nib.save(nib.Nifti1Image(data.astype(np.uint8), image.affine), str(seed_path))
    by_name = _verify(phantom_dir, built)
    assert by_name["same_draw"].status == "FAIL"
    assert "bundle seed_voxels differ from the registered seed mask" in by_name["same_draw"].message


def test_same_draw_fails_when_the_immutability_record_disagrees_with_provenance(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    path = _evidence_dir(built, "left") / verify_demo.IMMUTABILITY_NAME
    record = json.loads(path.read_text(encoding="utf-8"))
    record["sha256_before"] = "0" * 64
    path.write_text(json.dumps(record), encoding="utf-8")
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "same_draw")
    assert "tractogram sha256 values do not agree" in by_name["same_draw"].message


def test_expected_winners_reports_a_deviation_on_its_own(tmp_path, phantom_dir):
    def mutate(tree):
        s3 = np.argwhere(tree.zones["right"]["S3"] & tree.seeds["right"])
        for voxel in s3[:30]:
            tree.counts["fsl_visit_count"]["right"][tuple(voxel)] = [20.0, 0.0, 10.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "expected_winners")
    message = by_name["expected_winners"].message
    assert "right fsl_visit_count S3: majority target_a, expected target_c" in message
    detail = by_name["expected_winners"].details["right fsl_visit_count S3"]
    assert detail["majority"] == "target_a"
    assert detail["expected"] == "target_c"


def test_expected_winners_fails_when_fsl_first_entry_s1_b_over_a_exceeds_max(tmp_path, phantom_dir):
    def mutate(tree):
        s1 = tree.zones["left"]["S1"] & tree.seeds["left"]
        # A still wins WTA (10 > 2), so bilateral_targets passes, but B/A = 0.2 > 0.10 fails FSL S1 contrast!
        tree.counts["fsl_first_entry"]["left"][s1] = [10.0, 2.0, 0.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "expected_winners")
    assert "fsl_first_entry" in by_name["expected_winners"].message


def test_expected_winners_requires_a_strict_majority(tmp_path, phantom_dir):
    def mutate(tree):
        s3 = np.argwhere(tree.zones["right"]["S3"] & tree.seeds["right"])
        for voxel in s3[:24]:
            tree.counts["fsl_visit_count"]["right"][tuple(voxel)] = [20.0, 0.0, 10.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "expected_winners")
    assert "right fsl_visit_count S3: majority no strict majority, expected target_c" in by_name["expected_winners"].message


def test_expected_winners_fails_when_a_non_winner_exceeds_the_winner(tmp_path, phantom_dir):
    def mutate(tree):
        s1 = np.argwhere(tree.zones["left"]["S1"] & tree.seeds["left"])
        counts = tree.counts["fsl_visit_count"]["left"]
        for voxel in s1[:30]:
            counts[tuple(voxel)] = [10.0, 0.0, 0.0]
        for voxel in s1[30:]:
            counts[tuple(voxel)] = [1.0, 30.0, 0.0]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "expected_winners")
    assert "left fsl_visit_count S1: target_b exceeds winner target_a" in by_name["expected_winners"].message


def test_expected_winners_passes_when_the_design_holds(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    result = _verify(phantom_dir, built)["expected_winners"]
    assert result.status == "PASS"
    assert result.details["left fsl_visit_count S1"]["majority"] == "target_a"
    assert result.details["left fsl_first_entry S1"]["majority"] == "target_a"
    assert result.details["right mrtrix_traversal S3"]["majority"] == "target_c"
    traversal_s1 = result.details["left mrtrix_traversal S1"]
    assert "majority" not in traversal_s1
    assert traversal_s1["min_ratio"]["target_b_over_target_a"] == pytest.approx(6.0)


def test_expected_winners_fails_on_an_unknown_spec_key(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)

    def mutate(manifest):
        manifest["expected"]["fsl_visit_count"]["S1"]["positve"] = ["target_b"]

    variant = _manifest_variant(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built, demo_dir=variant)
    _assert_only_failed(by_name, "expected_winners")
    assert "unknown spec key(s) ['positve']" in by_name["expected_winners"].message


def test_expected_winners_fails_when_a_positive_target_has_no_hits(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)

    def mutate(manifest):
        manifest["expected"]["mrtrix_traversal"]["S1"]["positive"].append("target_c")

    variant = _manifest_variant(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built, demo_dir=variant)
    _assert_only_failed(by_name, "expected_winners")
    assert "left mrtrix_traversal S1: target_c has no positive hits" in by_name["expected_winners"].message


def test_expected_winners_fails_when_a_min_ratio_is_not_met(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)

    def mutate(manifest):
        manifest["expected"]["mrtrix_traversal"]["S1"]["min_ratio"]["target_b_over_target_a"] = 10.0

    variant = _manifest_variant(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built, demo_dir=variant)
    _assert_only_failed(by_name, "expected_winners")
    assert "target_b_over_target_a is 6, below 10.0" in by_name["expected_winners"].message


def test_expected_winners_rejects_a_not_above_winner_without_a_winner(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)

    def mutate(manifest):
        manifest["expected"]["mrtrix_traversal"]["S1"]["not_above_winner"] = ["target_b"]

    variant = _manifest_variant(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built, demo_dir=variant)
    assert by_name["expected_winners"].status == "FAIL"
    assert "not_above_winner needs a target winner" in by_name["expected_winners"].message


def test_sub_dominant_fails_when_the_manifest_names_an_unknown_zone(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)

    def mutate(manifest):
        manifest["expected"]["sub_dominant"]["S9"] = {"dominant": "target_b", "sub_dominant": "target_c"}

    variant = _manifest_variant(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built, demo_dir=variant)
    assert by_name["sub_dominant"].status == "FAIL"
    assert "unknown zone 'S9'" in by_name["sub_dominant"].message


def test_find_the_biggest_parity_fails_when_report_missing_or_imperfect(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    ftb_json = built.run_dir / "find_the_biggest_parity.json"
    payload = json.loads(ftb_json.read_text(encoding="utf-8"))

    # Case 1: mismatch voxel in one cell
    bad = json.loads(json.dumps(payload))
    bad["cells"][0]["partitions"]["unique_positive_max_mismatch_voxels"] = 1
    bad["cells"][0]["partitions"]["unique_positive_max_parity"] = 0.99
    ftb_json.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "find_the_biggest_parity")

    # Case 2: missing active cell
    incomplete = json.loads(json.dumps(payload))
    incomplete["cells"] = incomplete["cells"][:-1]
    ftb_json.write_text(json.dumps(incomplete) + "\n", encoding="utf-8")
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "find_the_biggest_parity")

    # Case 3: missing file
    ftb_json.unlink()
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "find_the_biggest_parity")


def test_integrity_fails_when_containers_json_lists_no_images(tmp_path, phantom_dir):
    def mutate(tree):
        tree.containers = []

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "integrity")
    assert "lists no images" in by_name["integrity"].message


def test_integrity_fails_when_a_required_container_is_missing(tmp_path, phantom_dir):
    def mutate(tree):
        tree.containers = [entry for entry in tree.containers if entry["name"] != "ants"]

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "integrity")
    assert "lacks required image(s): ['ants']" in by_name["integrity"].message


def test_integrity_fails_when_a_container_size_differs_from_the_file(tmp_path, phantom_dir):
    def mutate(tree):
        tree.containers[0]["size_bytes"] += 1

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "integrity")
    assert "fsl: size_bytes" in by_name["integrity"].message


def test_integrity_fails_when_a_container_image_is_missing(tmp_path, phantom_dir):
    def mutate(tree):
        tree.containers[1]["path"] = "/nonexistent/ants.sif"

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "integrity")
    assert "ants: image missing" in by_name["integrity"].message


def test_container_hash_is_recomputed_only_when_requested(tmp_path, phantom_dir):
    def mutate(tree):
        tree.containers[2]["sha256"] = "1" * 64

    built = build_tree(tmp_path, phantom_dir, mutate)
    assert _verify(phantom_dir, built)["integrity"].status == "PASS"
    recomputed = _verify(phantom_dir, built, recompute=True)["integrity"]
    assert recomputed.status == "FAIL"
    assert "bash_python: sha256 differs from the image on disk" in recomputed.message


def test_cell_container_must_be_the_mrtrix_with_fsl_image(tmp_path, phantom_dir):
    def mutate(tree):
        tree.cell_container_sha = "0" * 64

    built = build_tree(tmp_path, phantom_dir, mutate)
    by_name = _verify(phantom_dir, built)
    _assert_only_failed(by_name, "integrity")
    assert "is not the mrtrix_with_fsl sha256 in containers.json" in by_name["integrity"].message


def test_integrity_fails_when_the_fsl_source_raw_hash_differs(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    source = (
        built.output_root / SUBJECT / "fsl_tract"
        / "tractography_st_left_ants_competitive_weight-unit" / "seeds_to_target_a_from_mni_in_DWI_ants_thr.nii.gz"
    )
    image = nib.load(str(source))
    nib.save(nib.Nifti1Image(np.asarray(image.get_fdata()) * 2.0, image.affine), str(source))
    by_name = _verify(phantom_dir, built)
    assert by_name["integrity"].status == "FAIL"
    assert "target_a source raw map sha256 differs from source_raw_sha256" in by_name["integrity"].message


def test_integrity_fails_when_the_parcellation_raw_copy_differs(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    raw = built.output_root / SUBJECT / "target_parcellation" / "fsl" / "left_ants_competitive_weight-unit" / "raw" / "target_a.nii.gz"
    image = nib.load(str(raw))
    nib.save(nib.Nifti1Image(np.asarray(image.get_fdata(), dtype=np.float32) + 1.0, image.affine), str(raw))
    by_name = _verify(phantom_dir, built)
    assert by_name["integrity"].status == "FAIL"
    assert "target_a raw/ copy differs from the FSL source map" in by_name["integrity"].message


@pytest.mark.parametrize("missing_key", ["expected", "shape", "zones"])
def test_manifest_missing_a_required_key_writes_a_fail_report(tmp_path, phantom_dir, missing_key):
    built = build_tree(tmp_path, phantom_dir)

    def mutate(manifest):
        del manifest[missing_key]

    variant = _manifest_variant(tmp_path, phantom_dir, mutate)
    assert _run_main(variant, built) == 1
    report = json.loads((built.run_dir / "verification.json").read_text(encoding="utf-8"))
    assert report["overall"] == "FAIL"
    assert [check["name"] for check in report["checks"]] == list(CHECK_NAMES)
    for check in report["checks"]:
        assert check["status"] == "FAIL"
        assert f"'{missing_key}'" in check["message"]


# ---------------------------------------------------------------------------
# Audit summary + runtime_and_storage
# ---------------------------------------------------------------------------


def _verified(tmp_path, phantom_dir, mutate=None, profile: str = "fast"):
    built = build_tree(tmp_path, phantom_dir, mutate, profile=profile)
    assert _run_main(phantom_dir, built, "--profile", profile) in (0, 1)
    return built


def _audit(phantom_dir, built, *extra: str) -> int:
    return audit_summary.main(
        ["--run-dir", str(built.run_dir), "--demo-dir", str(phantom_dir), "--output-root", str(built.output_root), *extra]
    )


def test_audit_summary_writes_every_section_ledger_typed_states_and_runtime_storage(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    # Add timing.json with companion runtimes and representative bedpostx/warp files to test storage breakdown.
    (built.run_dir / "timing.json").write_text(
        json.dumps(
            {
                "start_utc": "2026-12-05T10:00:00Z",
                "end_utc": "2026-12-05T10:20:00Z",
                "elapsed_seconds": 1200,
                "snakemake_exit_status": 0,
                "resumed": False,
                "companion_seconds": {"fsl_first_entry": 42, "find_the_biggest": 5},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (built.output_root / SUBJECT / "bedpostx_extra").mkdir(parents=True, exist_ok=True)
    (built.output_root / SUBJECT / "bedpostx_extra" / "extra_samples.nii.gz").write_bytes(b"x" * 2048)
    (built.output_root / SUBJECT / "masks").mkdir(parents=True, exist_ok=True)
    (built.output_root / SUBJECT / "masks" / "MNI2T1_ants_1Warp.nii.gz").write_bytes(b"w" * 1024)

    assert _run_main(phantom_dir, built) == 0
    assert _audit(phantom_dir, built) == 0
    summary = json.loads((built.run_dir / "demo_audit_summary.json").read_text(encoding="utf-8"))
    markdown = (built.run_dir / "demo_audit_summary.md").read_text(encoding="utf-8")
    rt_json = json.loads((built.run_dir / "runtime_and_storage.json").read_text(encoding="utf-8"))
    rt_md = (built.run_dir / "runtime_and_storage.md").read_text(encoding="utf-8")

    for heading in (
        "Synthetic data",
        "## Snakemake jobs executed",
        "## Registered seed voxels and zone coverage",
        "## Bundle seed, attempt and accepted counts",
        "## Per-zone streamline and sample count ledger",
        "## Assigned voxels and typed assignment states per route and zone",
        "## Sub-dominant zone 2 continuous hits",
        "## Zone 1 (S1): traversal versus first-entry",
        "## Per-stage runtime and storage summary",
        "## Provenance",
        "## Verifier status",
    ):
        assert heading in markdown, heading

    jobs = summary["jobs"]
    assert jobs["planned_total"] == len(DEFAULT_JOBS)
    assert jobs["executed_total"] == len(DEFAULT_JOBS)
    assert jobs["qc_gate"] == {
        "build_subject_qc_report": {"planned": 1, "executed": 1},
        "gate_subject_qc": {"planned": 1, "executed": 1},
    }
    assert jobs["per_rule"][CELL_RULE] == {"planned": 2, "executed": 2}

    left = summary["hemispheres"]["left"]
    assert left["registered_seed_voxels"] == 150
    assert left["zones"]["S1"] == {"voxels": 48, "used": 48}
    assert left["wta_voxels"]["fsl_visit_count"] == {
        "target_a": 48, "target_b": 48, "target_c": 48, "label 0 (unassigned)": 6,
    }
    assert left["wta_voxels"]["fsl_first_entry"] == {
        "target_a": 48, "target_b": 48, "target_c": 48, "label 0 (unassigned)": 6,
    }
    assert left["wta_voxels"]["mrtrix_traversal"] == {
        "target_a": 0, "target_b": 96, "target_c": 48, "label 0 (unassigned)": 6,
    }

    # Verify per-zone ledger & Zone 1 mrtrix_traversal WTA labels + typed assignment states (B4.3)
    s1_ledger_trav = summary["zone_ledger"]["ants"]["left"]["mrtrix_traversal"]["S1"]
    assert s1_ledger_trav["configured_starts"] == 48 * STARTS
    assert s1_ledger_trav["accepted"] == 48 * STARTS
    assert s1_ledger_trav["hits"]["target_a"] == pytest.approx(48 * 10.0)
    assert s1_ledger_trav["hits"]["target_b"] == pytest.approx(48 * 60.0)
    assert s1_ledger_trav["b_over_a_ratio"] == pytest.approx(6.0)

    s2_ledger_fe = summary["zone_ledger"]["ants"]["left"]["mrtrix_first_entry"]["S2"]
    assert s2_ledger_fe["b_over_bc_share"] == pytest.approx(0.75)

    s1_wta_trav = summary["wta_and_states"]["ants"]["left"]["mrtrix_traversal"]["S1"]
    assert s1_wta_trav["wta_labels"] == {"target_a": 0, "target_b": 48, "target_c": 0, "unassigned": 0}
    assert s1_wta_trav["typed_states"]["assigned"] == 48
    assert s1_wta_trav["typed_states"]["no_signal"] == 0

    pocket_wta_fe = summary["wta_and_states"]["ants"]["left"]["fsl_first_entry"]["pocket"]
    assert pocket_wta_fe["wta_labels"]["unassigned"] == 6
    assert pocket_wta_fe["typed_states"]["no_signal"] == 6

    # Runtime and storage checks
    assert rt_json["stages"]["fsl_first_entry"]["wall_span_seconds"] == pytest.approx(42.0)
    storage_cats = rt_json["storage"]["categories"]
    assert storage_cats["tractograms_tck_and_seeds"]["tck_only_bytes"] > 0
    assert storage_cats["compact_nifti_and_mif_maps"]["bytes"] > 0
    assert storage_cats["bedpostx_samples"]["bytes"] >= 2048
    assert storage_cats["registration_warps_and_transforms"]["bytes"] >= 1024
    assert sum(c["bytes"] for c in storage_cats.values()) == rt_json["storage"]["total_output_root_bytes"]
    assert "tractograms_tck_and_seeds" in rt_md


def test_audit_summary_full_profile_covers_all_three_backends_and_mrtrix_p3(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    assert _run_main(phantom_dir, built, "--profile", "full") == 0
    assert _audit(phantom_dir, built) == 0
    summary = json.loads((built.run_dir / "demo_audit_summary.json").read_text(encoding="utf-8"))
    assert summary["profile"] == "full"
    assert summary["active_backends"] == list(FULL_BACKENDS)
    for backend in FULL_BACKENDS:
        assert "mrtrix_p3" in summary["zone_ledger"][backend]["left"]
        assert summary["wta_and_states"][backend]["right"]["mrtrix_p3"]["S1"]["wta_labels"]["target_a"] == 48

        # Verify exact streamline counts from p3_postanalysis/seed_maps.npz (despite [0, 1] NIfTI fractions)
        p3_s1 = summary["zone_ledger"][backend]["left"]["mrtrix_p3"]["S1"]
        assert p3_s1["hit_unit"] == "streamline_count"
        assert p3_s1["configured_starts"] == 48 * STARTS
        assert p3_s1["accepted"] == 48 * 4800
        assert p3_s1["rejected_or_unretained"] == 48 * (STARTS - 4800)
        assert p3_s1["target_reaching"] == 48 * 1050
        assert p3_s1["target_free_accepted"] == 48 * (4800 - 1050)
        assert p3_s1["first_entry_reaching"] == 48 * 1050
        assert p3_s1["hits"] == {
            "target_a": pytest.approx(48 * 1000.0),
            "target_b": pytest.approx(48 * 50.0),
            "target_c": pytest.approx(0.0),
        }
        assert p3_s1["b_over_a_ratio"] == pytest.approx(0.05)

        p3_s2 = summary["zone_ledger"][backend]["left"]["mrtrix_p3"]["S2"]
        assert p3_s2["hits"] == {
            "target_a": pytest.approx(0.0),
            "target_b": pytest.approx(48 * 750.0),
            "target_c": pytest.approx(48 * 250.0),
        }
        assert p3_s2["b_over_bc_share"] == pytest.approx(0.75)

        p3_pocket = summary["zone_ledger"][backend]["left"]["mrtrix_p3"]["pocket"]
        assert p3_pocket["configured_starts"] == 6 * STARTS
        assert p3_pocket["accepted"] == 6 * 4800
        assert p3_pocket["target_reaching"] == 0
        assert p3_pocket["target_free_accepted"] == 6 * 4800

        # Check hit_unit metadata on the other 4 routes as well
        assert summary["zone_ledger"][backend]["left"]["mrtrix_traversal"]["S1"]["hit_unit"] == "streamline_count"
        assert summary["zone_ledger"][backend]["left"]["mrtrix_first_entry"]["S1"]["hit_unit"] == "streamline_count"
        assert summary["zone_ledger"][backend]["left"]["fsl_visit_count"]["S1"]["hit_unit"] == "sample_count"
        assert summary["zone_ledger"][backend]["left"]["fsl_first_entry"]["S1"]["hit_unit"] == "sample_count"


def test_audit_summary_mrtrix_p3_falls_back_to_unit_hit_over_attempts_without_seed_maps_npz(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    npz_path = (
        built.output_root
        / SUBJECT
        / "mrtrix_tract_ct"
        / "left_ants_competitive_weight-unit"
        / "p3_postanalysis"
        / "seed_maps.npz"
    )
    npz_path.unlink()
    assert _run_main(phantom_dir, built, "--profile", "full") == 0
    assert _audit(phantom_dir, built) == 0
    summary = json.loads((built.run_dir / "demo_audit_summary.json").read_text(encoding="utf-8"))
    fallback_s1 = summary["zone_ledger"]["ants"]["left"]["mrtrix_p3"]["S1"]
    assert fallback_s1["hit_unit"] == "unit_hit_over_attempts"
    assert fallback_s1["accepted"] is None
    assert fallback_s1["hits"]["target_a"] == pytest.approx(48 * (1000.0 / STARTS))


def test_audit_summary_reports_planned_and_executed_jobs_separately(tmp_path, phantom_dir):
    def mutate(tree):
        tree.unfinished.append(("masks_registration", None))

    built = _verified(tmp_path, phantom_dir, mutate)
    assert _audit(phantom_dir, built) == 0
    summary = json.loads((built.run_dir / "demo_audit_summary.json").read_text(encoding="utf-8"))
    assert summary["jobs"]["planned_total"] == len(DEFAULT_JOBS) + 1
    assert summary["jobs"]["executed_total"] == len(DEFAULT_JOBS)
    assert summary["jobs"]["per_rule"]["masks_registration"] == {"planned": 2, "executed": 1}
    markdown = (built.run_dir / "demo_audit_summary.md").read_text(encoding="utf-8")
    assert f"Planned total (first Job stats table): **{len(DEFAULT_JOBS) + 1}**" in markdown
    assert f"Executed total (Finished jobid lines): **{len(DEFAULT_JOBS)}**" in markdown


def test_audit_summary_refuses_to_run_without_a_verification_report(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    assert _audit(phantom_dir, built) == 2


def test_audit_summary_refuses_when_a_check_is_missing_from_verification(tmp_path, phantom_dir):
    built = _verified(tmp_path, phantom_dir)
    path = built.run_dir / "verification.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["checks"] = [check for check in report["checks"] if check["name"] != "same_draw"]
    path.write_text(json.dumps(report), encoding="utf-8")
    assert _audit(phantom_dir, built) == 2
    assert not (built.run_dir / "demo_audit_summary.md").exists()


def test_audit_summary_refuses_when_an_input_changed_after_verification(tmp_path, phantom_dir):
    built = _verified(tmp_path, phantom_dir)
    later = time.time() + 3600
    os.utime(built.run_dir / "containers.json", (later, later))
    assert _audit(phantom_dir, built) == 2
    assert not (built.run_dir / "demo_audit_summary.json").exists()


def test_audit_summary_accepts_an_unchanged_input_dated_after_verification(tmp_path, phantom_dir):
    # A wall clock set back between writing an input and verification.json (seen on
    # WSL2) dates the input after verification.json although nothing changed since.
    built = build_tree(tmp_path, phantom_dir)
    later = time.time() + 3600
    os.utime(built.run_dir / "containers.json", (later, later))
    assert _run_main(phantom_dir, built) in (0, 1)
    assert _audit(phantom_dir, built) == 0


def test_audit_summary_refuses_a_verification_without_recorded_input_times(tmp_path, phantom_dir):
    built = _verified(tmp_path, phantom_dir)
    path = built.run_dir / "verification.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report.pop("input_mtimes_ns", None)
    path.write_text(json.dumps(report), encoding="utf-8")
    assert _audit(phantom_dir, built) == 2
    assert not (built.run_dir / "demo_audit_summary.json").exists()


@pytest.mark.parametrize(
    ("edit", "status", "message"),
    [
        (lambda source: source.update({"commit": "b" * 40}), "disagree", "source.commit values disagree"),
        (lambda source: source.pop("commit"), "absent", "has no source.commit"),
    ],
)
def test_audit_reports_a_commit_that_is_disagreeing_or_absent(tmp_path, phantom_dir, edit, status, message):
    built = build_tree(tmp_path, phantom_dir)
    path = _cell_dir(built, "right") / "cell_provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    edit(record["source"])
    path.write_text(json.dumps(record), encoding="utf-8")
    assert _run_main(phantom_dir, built) in (0, 1)
    assert _audit(phantom_dir, built) == 0
    summary = json.loads((built.run_dir / "demo_audit_summary.json").read_text(encoding="utf-8"))
    assert summary["neurosnake_commit"]["commit"] is None
    assert summary["neurosnake_commit"]["status"] == status
    assert message in summary["neurosnake_commit"]["source"]
    markdown = (built.run_dir / "demo_audit_summary.md").read_text(encoding="utf-8")
    assert "NeuroSnake commit: **UNRESOLVED**" in markdown


def test_integrity_fails_when_the_fsl_source_is_not_a_probtrackx_map(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir)
    manifest = built.output_root / SUBJECT / "target_parcellation" / "fsl" / "left_ants_competitive_weight-unit" / "target_manifest.tsv"
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    rows[0]["source_raw_map_path"] = str(built.output_root / SUBJECT / "elsewhere.nii.gz")
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    by_name = _verify(phantom_dir, built)
    assert by_name["integrity"].status == "FAIL"
    assert "is not a probtrackx seeds_to_target_a_* map" in by_name["integrity"].message


# ---------------------------------------------------------------------------
# Full profile: multi-backend (ants, fsl, fs) + MRtrix3 composite P3 label map
# ---------------------------------------------------------------------------


def _mrtrix_results(built: Built, hemisphere: str, backend: str = ALG) -> Path:
    return built.output_root / SUBJECT / "mrtrix_tract_ct" / f"{hemisphere}_{backend}_competitive_weight-unit_results"


def _edit_mrtrix_labels(built: Built, hemisphere: str, edit, backend: str = ALG) -> None:
    path = _mrtrix_results(built, hemisphere, backend) / "nifti" / f"{hemisphere}_compartments_indexed_voxels.nii.gz"
    image = nib.load(str(path))
    labels = np.asarray(image.get_fdata()).astype(np.int16)
    edit(labels)
    nib.save(nib.Nifti1Image(labels, image.affine), str(path))


def _read_tsv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _phantom_zone(phantom: Path, hemisphere: str, zone: str) -> np.ndarray:
    manifest = json.loads((phantom / "phantom_manifest.json").read_text(encoding="utf-8"))
    return _mask(tuple(manifest["shape"]), manifest["zones"][hemisphere][zone])


def test_full_profile_passes_every_check_across_all_three_backends(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    by_name = _verify(phantom_dir, built, profile="full")
    assert tuple(by_name) == FULL_CHECK_NAMES
    assert [result.status for result in by_name.values()] == ["PASS"] * len(FULL_CHECK_NAMES), {
        name: result.message for name, result in by_name.items()
    }


def test_full_profile_fails_closed_when_fs_backend_artifact_is_missing(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    (
        built.output_root
        / SUBJECT
        / "masks_dwi"
        / "seed_masks"
        / "seed_right_from_mni_in_DWI_fs_corrected.nii.gz"
    ).unlink()
    by_name = _verify(phantom_dir, built, profile="full")
    assert by_name["integrity"].status == "FAIL"
    assert "fs" in by_name["integrity"].message


def test_fast_profile_leaves_the_mrtrix_label_map_and_non_ants_backends_unread(tmp_path, phantom_dir):
    def mutate(tree):
        # Keep fast-mode 2 cell jobs and 5 containers while writing full files on disk
        tree.jobs = _default_jobs_for_backends(FAST_BACKENDS)

    built = build_tree(tmp_path, phantom_dir, mutate=mutate, profile="full")
    # Remove an fs file: fast profile only inspects ants, so it still passes!
    (
        built.output_root
        / SUBJECT
        / "mrtrix_tract_ct"
        / "left_fs_competitive_weight-unit_results"
        / "nifti"
        / "left_compartments_indexed_voxels.nii.gz"
    ).unlink()
    # Adjust find_the_biggest_parity.json to fast cells
    ftb = json.loads((built.run_dir / "find_the_biggest_parity.json").read_text(encoding="utf-8"))
    ftb["cells"] = [c for c in ftb["cells"] if c["identity"]["registration_backend"] == "ants"]
    ftb["cell_count"] = len(ftb["cells"])
    (built.run_dir / "find_the_biggest_parity.json").write_text(json.dumps(ftb) + "\n", encoding="utf-8")

    by_name = _verify(phantom_dir, built, profile="fast")
    assert tuple(by_name) == CHECK_NAMES
    assert all(result.status == "PASS" for result in by_name.values()), {
        k: v.message for k, v in by_name.items()
    }


def test_full_profile_report_names_the_profile_and_its_eight_checks(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    assert _run_main(phantom_dir, built, "--profile", "full") == 0
    report = json.loads((built.run_dir / "verification.json").read_text(encoding="utf-8"))
    assert report["profile"] == "full"
    assert [check["name"] for check in report["checks"]] == list(FULL_CHECK_NAMES)


def test_mrtrix_label_map_fails_when_the_labels_of_two_targets_are_swapped_on_fs_backend(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")

    def swap(labels):
        first, second = labels == 1, labels == 2
        labels[first] = 2
        labels[second] = 1

    _edit_mrtrix_labels(built, "left", swap, backend="fs")
    by_name = _verify(phantom_dir, built, profile="full")
    _assert_only_failed(by_name, "mrtrix_label_map")
    assert "fs" in by_name["mrtrix_label_map"].message


def test_mrtrix_label_map_fails_when_the_label_map_is_missing(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    (_mrtrix_results(built, "right", "fsl") / "nifti" / "right_compartments_indexed_voxels.nii.gz").unlink()
    by_name = _verify(phantom_dir, built, profile="full")
    _assert_only_failed(by_name, "mrtrix_label_map")


def test_mrtrix_label_map_fails_when_the_sub_dominant_target_has_no_hits_in_zone_2(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    raw = _mrtrix_results(built, "left") / "nifti" / "left_target_c_raw.nii.gz"
    image = nib.load(str(raw))
    data = np.asarray(image.get_fdata()).astype(np.float32)
    data[_phantom_zone(phantom_dir, "left", "S2")] = 0.0
    nib.save(nib.Nifti1Image(data, image.affine), str(raw))
    by_name = _verify(phantom_dir, built, profile="full")
    _assert_only_failed(by_name, "mrtrix_label_map")
    assert "no positive hits to target_c" in by_name["mrtrix_label_map"].message


def test_mrtrix_label_map_fails_when_zone_2_is_labelled_unassigned(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    _edit_mrtrix_labels(built, "right", lambda labels: labels.__setitem__(
        _phantom_zone(phantom_dir, "right", "S2"), 0
    ))
    by_name = _verify(phantom_dir, built, profile="full")
    _assert_only_failed(by_name, "mrtrix_label_map")


def test_mrtrix_label_map_fails_when_the_manifest_names_another_weighting(tmp_path, phantom_dir):
    built = build_tree(tmp_path, phantom_dir, profile="full")
    manifest = _mrtrix_results(built, "left") / "compartment_voxels_manifest.tsv"
    rows = _read_tsv_rows(manifest)
    for row in rows:
        row["connectivity_weighting"] = "path_length"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    by_name = _verify(phantom_dir, built, profile="full")
    _assert_only_failed(by_name, "mrtrix_label_map")
    assert "lacks unit weighting" in by_name["mrtrix_label_map"].message
    assert "left" in by_name["mrtrix_label_map"].message


FULL_ENGINE_JOBS = (
    ("tckgen_composite_mrtrix_ct_competitive_weighted", "left", "env MRTRIX_RNG_SEED=1 tckgen wm.mif left_all.tck", "ants"),
    ("postanalysis_native_target_stop_mrtrix_ct_competitive", "left", "tckgen: [ 86%]   645371 seeds", "ants"),
    ("qc_tdi_mrtrix", None, "tckmap left_all.tck left_all_tdi.nii.gz", "ants"),
)


def test_full_profile_same_draw_accepts_the_mrtrix3_engine_tckgen_jobs(tmp_path, phantom_dir):
    """The full profile's MRtrix3 engine runs its own tckgen; that is not the traversal draw."""

    def mutate(tree):
        tree.jobs.extend(FULL_ENGINE_JOBS)

    built = build_tree(tmp_path, phantom_dir, mutate, profile="full")
    full = _verify(phantom_dir, built, profile="full")
    assert full["same_draw"].status == "PASS", full["same_draw"].message
    fast = _verify(phantom_dir, built)
    assert fast["same_draw"].status == "FAIL"
    assert "tckgen_composite_mrtrix_ct_competitive_weighted" in fast["same_draw"].message


def test_full_profile_same_draw_still_rejects_another_traversal_cell_runner(tmp_path, phantom_dir):
    def mutate(tree):
        tree.jobs.append(("qc_tdi_mrtrix", None, f"python3 {CELL_SCRIPT} --subject demo --hemisphere left", "ants"))
        tree.jobs.append(("probtrackx_fsl_ct", None, "tckgen wm.mif seed.nii.gz 5000 out.tck", "ants"))

    built = build_tree(tmp_path, phantom_dir, mutate, profile="full")
    by_name = _verify(phantom_dir, built, profile="full")
    assert by_name["same_draw"].status == "FAIL"
    assert "['probtrackx_fsl_ct', 'qc_tdi_mrtrix']" in by_name["same_draw"].message
