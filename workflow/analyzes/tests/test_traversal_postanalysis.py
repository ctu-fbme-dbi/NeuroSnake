import argparse
import csv
import hashlib
import importlib.util
import json
import stat
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_LIB = ROOT / "workflow/lib"
if str(WORKFLOW_LIB) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_LIB))

import neurosnake.traversal_postanalysis as traversal_module  # noqa: E402
import neurosnake.traversal_exclusion_gate as exclusion_module  # noqa: E402
from p3prod.constants import (  # noqa: E402
    DYNAMIC_TARGET_CONTRACT,
    FROZEN_TARGET_CONTRACT,
    TARGET_IDS,
    AnalysisError,
)
from neurosnake.p3_maps import (  # noqa: E402
    TRAVERSAL_TCKGEN_MECHANICS,
    TRAVERSAL_TCKGEN_PARAMETERS,
    build_traversal_tckgen_argv,
    traversal_rng_record,
    traversal_tckgen_parameters,
)
from neurosnake.traversal_exclusion_gate import (  # noqa: E402
    run_native_exclusion_gate,
)
from neurosnake.traversal_postanalysis import (  # noqa: E402
    analyze_traversal,
    verify_cell_source,
    verify_traversal_bundle,
    write_traversal_outputs,
)

TRAVERSAL_SOURCE_COMMIT = "a" * 40
POSTANALYSIS_SOURCE_COMMIT = "b" * 40
MRTRIX_COMMIT = "c" * 40
CAMPAIGN = "validation-test-v2"
IDENTITY = {
    "subject": "900002",
    "hemisphere": "left",
    "registration_backend": "ants",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(path: Path) -> dict:
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _mask(path: Path, data: np.ndarray) -> str:
    nib.save(nib.Nifti1Image(data.astype(np.uint8), np.eye(4)), path)
    return str(path)


def _native_gate(
    tmp_path: Path,
    *,
    tck: Path,
    exclusion: Path,
    container: Path,
    track_count: int,
    violation_count: int = 0,
    threads: int = 1,
) -> dict:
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
        f"    count = {violation_count} if candidate.name == 'native-exclusion-violations.tck' else {track_count}\n"
        "    print(f'count: {count}')\n"
        "else:\n"
        "    raise SystemExit(f'unexpected tool: {tool}')\n",
        encoding="utf-8",
    )
    runtime.chmod(0o755)
    validation = tmp_path / "container-validation.tsv"
    validation.write_text(
        "container\tfsl_version\tptx2_version\tprobtrackx2_gpu\t"
        "mrtrix_version\tstatus\n"
        f"{container.resolve()}\t6.0.7.22\t2602.0\t/opt/fsl/bin/"
        f"probtrackx2_gpu\t{MRTRIX_COMMIT}\taccepted\n",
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
        threads=threads,
    )


def test_native_gate_rejects_nonzero_tckedit_selection(tmp_path):
    tck = tmp_path / "input.tck"
    exclusion = tmp_path / "exclusion.nii.gz"
    container = tmp_path / "mrtrix.sif"
    tck.write_bytes(b"synthetic-tck")
    exclusion.write_bytes(b"synthetic-exclusion")
    container.write_bytes(b"synthetic-container")
    with pytest.raises(AnalysisError, match="found 1 violations"):
        _native_gate(
            tmp_path,
            tck=tck,
            exclusion=exclusion,
            container=container,
            track_count=2,
            violation_count=1,
        )


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_native_gate_rejects_invalid_thread_count(tmp_path, threads):
    with pytest.raises(AnalysisError, match="threads must be a positive integer"):
        run_native_exclusion_gate(
            runtime="singularity",
            container_path=tmp_path / "unused-container",
            container_validation_path=tmp_path / "unused-validation",
            expected_mrtrix_commit=MRTRIX_COMMIT,
            tck_path=tmp_path / "unused-tck",
            exclusion_mask_path=tmp_path / "unused-exclusion",
            output_dir=tmp_path / "unused-output",
            threads=threads,
        )


def test_native_gate_round_trips_configured_thread_count(tmp_path):
    tck = tmp_path / "input.tck"
    exclusion = tmp_path / "exclusion.nii.gz"
    container = tmp_path / "mrtrix.sif"
    tck.write_bytes(b"synthetic-tck")
    exclusion.write_bytes(b"synthetic-exclusion")
    container.write_bytes(b"synthetic-container")

    record = _native_gate(
        tmp_path,
        tck=tck,
        exclusion=exclusion,
        container=container,
        track_count=2,
        threads=4,
    )

    assert record["execution"]["threads"] == 4
    assert record["commands"][1]["argv"][-3:] == [
        "-nthreads",
        "4",
        "-force",
    ]
    exclusion_module.validate_native_exclusion_gate_directory(
        record["evidence_directory"], record
    )


def test_native_gate_heartbeat_does_not_change_command_result(tmp_path, capsys):
    runtime = tmp_path / "slow-command.py"
    runtime.write_text(
        "#!/usr/bin/env python3\n"
        "import time\n"
        "time.sleep(0.03)\n"
        "print('done')\n",
        encoding="utf-8",
    )
    runtime.chmod(0o755)

    record = exclusion_module._run_command(
        [str(runtime)],
        tmp_path,
        "heartbeat-test",
        heartbeat_interval_seconds=0.005,
    )

    captured = capsys.readouterr()
    assert record["returncode"] == 0
    assert record["elapsed_seconds"] >= 0.03
    assert (tmp_path / "heartbeat-test.stdout").read_text() == "done\n"
    assert "[native-gate] heartbeat-test active" in captured.err


def _fixture(
    tmp_path: Path,
    *,
    overlap: bool = False,
    outside_seed: bool = False,
    reverse_only: bool = False,
    command_path_aliases: bool = False,
    artifact_validation_schema: str = "neurosnake.artifact-validation.v1",
    artifact_validation_status: str = "passed",
    exclusion_chord: bool = False,
) -> dict:
    shape = (7, 3, 3)
    seed = np.zeros(shape, dtype=bool)
    seed[3, 1, 1] = True
    seed[3, 2, 1] = True
    exclusion = np.zeros(shape, dtype=bool)
    if exclusion_chord:
        exclusion[2, 1, 1] = True
    targets = {target: np.zeros(shape, dtype=bool) for target in TARGET_IDS}
    targets["motor"][1 if reverse_only else 5, 1, 1] = True
    if not reverse_only:
        targets["occipital"][5 if overlap else 1, 1, 1] = True

    seed_path = _mask(tmp_path / "seed.nii.gz", seed)
    exclusion_path = _mask(tmp_path / "exclusion.nii.gz", exclusion)
    fod = tmp_path / "wm_fod_norm.mif"
    fod.write_bytes(b"synthetic-fod")
    container = tmp_path / "mrtrix.sif"
    container.write_bytes(b"synthetic-container")
    target_paths = {
        target: _mask(tmp_path / f"{target}.nii.gz", targets[target])
        for target in TARGET_IDS
    }
    command_inputs = {
        "fod": fod,
        "seed": Path(seed_path),
        "exclude": Path(exclusion_path),
    }
    if command_path_aliases:
        aliases = tmp_path / "command-path-aliases"
        aliases.mkdir()
        for role, source in tuple(command_inputs.items()):
            alias = aliases / source.name
            alias.symlink_to(source)
            command_inputs[role] = alias

    seed_vertex = [0, 0, 0] if outside_seed else [3, 1, 1]
    streamlines = [
        np.asarray([[1, 1, 1], seed_vertex, [5, 1, 1]], dtype=np.float32),
        np.asarray([[3, 2, 1], [3.2, 2, 1]], dtype=np.float32),
    ]
    tck = tmp_path / "cell.tck"
    nib.streamlines.save(
        nib.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4)),
        str(tck),
    )
    seed_xyz = "0,0,0" if outside_seed else "3,1,1"
    seeds = tmp_path / "cell_seeds.csv"
    seeds.write_text(
        "# Track_index, Seed_index, Pos_x, Pos_y, Pos_z\n"
        f"0,1,{seed_xyz}\n"
        "1,0,3,2,1\n",
        encoding="utf-8",
    )
    stats = tmp_path / "cell_stats.txt"
    stats.write_text("count: 2\n", encoding="utf-8")
    validation = tmp_path / "artifact_validation.json"
    validation.write_text(
        json.dumps(
            {
                "schema_version": artifact_validation_schema,
                "status": artifact_validation_status,
            }
        )
        + "\n"
    )
    provenance = tmp_path / "cell_provenance.json"
    argv = list(
        build_traversal_tckgen_argv(
            fod=str(command_inputs["fod"]),
            output_tck=str(tmp_path / "scratch.tck"),
            output_seeds=str(tmp_path / "scratch_seeds.csv"),
            seed_mask=str(command_inputs["seed"]),
            exclude_mask=str(command_inputs["exclude"]),
            threads=18,
        )
    ) + ["-force"]
    provenance.write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.traversal-cell.v2",
                "campaign": CAMPAIGN,
                "policy": "traversal-bidirectional-no-stop",
                "subject": IDENTITY["subject"],
                "hemisphere": IDENTITY["hemisphere"],
                "registration_backend": IDENTITY["registration_backend"],
                "source": {
                    "branch": "main",
                    "commit": TRAVERSAL_SOURCE_COMMIT,
                },
                "threads": 18,
                "returncode": 0,
                "complete": True,
                "argv": argv,
                "tckgen_mechanics": TRAVERSAL_TCKGEN_MECHANICS,
                "tckgen_parameters": TRAVERSAL_TCKGEN_PARAMETERS,
                "rng": traversal_rng_record(
                    subject=IDENTITY["subject"],
                    hemisphere=IDENTITY["hemisphere"],
                    registration_backend=IDENTITY["registration_backend"],
                    threads=18,
                ),
                "inputs": {
                    "fod": _record(fod),
                    "seed": _record(Path(seed_path)),
                    "exclude": _record(Path(exclusion_path)),
                },
                "container": _record(container),
                "outputs": {
                    "tck": _record(tck),
                    "seeds": _record(seeds),
                    "tckinfo": _record(stats),
                    "artifact_validation": _record(validation),
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    native_gate = _native_gate(
        tmp_path,
        tck=tck,
        exclusion=Path(exclusion_path),
        container=container,
        track_count=2,
        threads=4,
    )
    return {
        "fod_path": str(fod),
        "tck_path": str(tck),
        "seeds_path": str(seeds),
        "analysis_campaign": CAMPAIGN,
        "expected_cell_campaign": CAMPAIGN,
        "tckinfo_path": str(stats),
        "artifact_validation_path": str(validation),
        "cell_provenance_path": str(provenance),
        "seed_mask_path": seed_path,
        "exclusion_mask_path": exclusion_path,
        "target_paths": target_paths,
        "identity": IDENTITY,
        "source_commit": POSTANALYSIS_SOURCE_COMMIT,
        "traversal_source_commit": TRAVERSAL_SOURCE_COMMIT,
        "expected_mrtrix_commit": MRTRIX_COMMIT,
        "native_exclusion_gate": native_gate,
    }


def test_fixed_attempt_denominator_and_multi_hit_excess(tmp_path):
    result = analyze_traversal(
        **{**_fixture(tmp_path), "analysis_campaign": "fixed-denominator-test-v1"}
    )
    metadata = result.metadata
    assert metadata["campaign"] == "fixed-denominator-test-v1"
    assert metadata["source"] == {
        "branch": "main",
        "commit": POSTANALYSIS_SOURCE_COMMIT,
    }
    assert metadata["producer_sources"] == {
        "traversal": {
            "branch": "main",
            "commit": TRAVERSAL_SOURCE_COMMIT,
        }
    }
    assert metadata["producer"]["source"] == metadata["producer_sources"][
        "traversal"
    ]
    assert metadata["declared_seed_voxel_count"] == 2
    assert metadata["configured_attempt_count"] == 10_000
    assert metadata["track_count"] == 2
    assert metadata["integrity"]["rejected_attempt_count"] == 9_998
    assert metadata["estimators"]["traversal"]["reach_any"] == 1
    assert metadata["estimators"]["traversal"]["mass"] == 2.0
    assert metadata["estimators"]["traversal"]["multi_hit_excess"] == 2.0
    assert metadata["estimators"]["first_entry"]["mass"] == 1.0
    assert result.traversal_counts[0, 0] == 1
    assert result.traversal_counts[0, 1] == 1
    assert result.first_entry_counts[0, 0] == 1
    assert result.first_entry_counts[0, 1] == 0


def test_streaming_length_summary_and_fixed_histogram_conserve_tracks(tmp_path):
    result = analyze_traversal(
        **_fixture(tmp_path),
        length_histogram_edges_mm=tuple(float(value) for value in range(201)),
    )
    summary = result.track_length_summary
    histogram = result.track_length_histogram
    assert summary is not None
    assert histogram is not None
    assert summary["finite_count"] == 2
    assert summary["nonfinite_count"] == 0
    assert summary["minimum_mm"] == pytest.approx(0.2)
    assert summary["mean_mm"] == pytest.approx(2.1)
    assert summary["maximum_mm"] == pytest.approx(4.0)
    assert histogram["total_count"] == 2
    assert histogram["finite_bins"][0]["count"] == 1
    assert histogram["finite_bins"][4]["count"] == 1
    assert histogram["overflow"]["count"] == 0


@pytest.mark.parametrize("overlap", [False, True])
def test_parallel_classification_preserves_ordered_scientific_results(
    tmp_path, overlap
):
    fixture = _fixture(tmp_path, overlap=overlap)
    serial = analyze_traversal(
        **fixture,
        classification_batch_size=1,
        progress_interval_tracks=1,
    )
    parallel = analyze_traversal(
        **fixture,
        classification_worker_processes=2,
        classification_batch_size=1,
        progress_interval_tracks=1,
    )

    array_fields = (
        "seed_voxels",
        "attempts",
        "accepted_counts",
        "traversal_counts",
        "first_entry_counts",
        "traversal_labels",
        "traversal_state",
        "traversal_ties",
        "first_entry_labels",
        "first_entry_state",
        "first_entry_ties",
        "seed_affine",
    )
    for field in array_fields:
        assert np.array_equal(getattr(serial, field), getattr(parallel, field))

    serial_metadata = dict(serial.metadata)
    parallel_metadata = dict(parallel.metadata)
    serial_execution = serial_metadata.pop("execution")
    parallel_execution = parallel_metadata.pop("execution")
    serial_memory = serial_metadata.pop("memory_contract")
    parallel_memory = parallel_metadata.pop("memory_contract")
    assert serial_metadata == parallel_metadata
    assert serial_execution["classification_worker_processes"] == 0
    assert parallel_execution["classification_worker_processes"] == 2
    assert serial_execution["input_order_reduction"] is True
    assert parallel_execution["input_order_reduction"] is True
    assert serial_memory["retained_scientific_state"] == parallel_memory[
        "retained_scientific_state"
    ]
    assert serial.metadata["integrity"] == parallel.metadata["integrity"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("classification_worker_processes", -1),
        ("classification_batch_size", 0),
        ("progress_interval_tracks", -1),
    ],
)
def test_parallel_execution_options_reject_invalid_values(
    tmp_path, field, value
):
    with pytest.raises(AnalysisError, match="must be an integer"):
        analyze_traversal(**_fixture(tmp_path), **{field: value})


def test_producer_command_accepts_same_files_through_path_aliases(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path, command_path_aliases=True))
    assert result.metadata["track_count"] == 2


def test_artifact_validation_accepts_schema_warning_status(tmp_path):
    result = analyze_traversal(
        **_fixture(tmp_path, artifact_validation_status="passed_with_warnings")
    )
    assert result.metadata["track_count"] == 2


@pytest.mark.parametrize(
    ("schema", "status"),
    [
        ("neurosnake.artifact-validation.v0", "passed"),
        ("neurosnake.artifact-validation.v1", "pass"),
        ("neurosnake.artifact-validation.v1", "failed"),
    ],
)
def test_artifact_validation_rejects_wrong_schema_or_status(
    tmp_path, schema, status
):
    with pytest.raises(AnalysisError, match="artifact validation did not pass"):
        analyze_traversal(
            **_fixture(
                tmp_path,
                artifact_validation_schema=schema,
                artifact_validation_status=status,
            )
        )


def test_producer_command_rejects_equal_bytes_from_a_different_file(tmp_path):
    fixture = _fixture(tmp_path)
    provenance_path = Path(fixture["cell_provenance_path"])
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    different_fod = tmp_path / "different-fod.mif"
    different_fod.write_bytes(Path(fixture["fod_path"]).read_bytes())
    provenance["argv"][1] = str(different_fod)
    provenance_path.write_text(json.dumps(provenance) + "\n", encoding="utf-8")
    with pytest.raises(AnalysisError, match="tckgen input command differs"):
        analyze_traversal(**fixture)


def test_overlapping_first_entry_is_fractional(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path, overlap=True))
    assert result.first_entry_counts[0, 0] == 0.5
    assert result.first_entry_counts[0, 1] == 0.5
    assert result.metadata["estimators"]["first_entry"]["mass"] == 1.0
    assert result.first_entry_state[0] == 2


def test_reverse_arm_only_hit_is_valid_traversal_without_first_entry(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path, reverse_only=True))
    assert result.metadata["estimators"]["traversal"]["reach_any"] == 1
    assert result.metadata["estimators"]["first_entry"]["reach_any"] == 0
    assert result.traversal_counts[0, 0] == 1
    assert result.first_entry_counts[0].sum() == 0
    assert result.metadata["integrity"][
        "first_entry_reach_within_traversal_reach"
    ] is True


def test_native_compliant_densified_chord_contact_is_bounded_diagnostic(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        traversal_module,
        "EXCLUSION_BOUNDARY_MISMATCH_FRACTION_MAX",
        0.5,
    )
    result = analyze_traversal(**_fixture(tmp_path, exclusion_chord=True))
    integrity = result.metadata["integrity"]
    assert integrity["native_exclusion_violation_count"] == 0
    assert (
        integrity[
            "independent_densified_chord_exclusion_intersection_count"
        ]
        == 1
    )
    assert integrity[
        "independent_densified_chord_exclusion_first_track_index"
    ] == 0
    assert integrity[
        "independent_densified_chord_exclusion_mismatch_fraction"
    ] == 0.5
    assert result.traversal_counts[0].sum() == 2


def test_densified_chord_mismatch_above_frozen_gate_is_rejected(tmp_path):
    with pytest.raises(AnalysisError, match="mismatch exceeds the frozen 0.001"):
        analyze_traversal(**_fixture(tmp_path, exclusion_chord=True))


def test_nonzero_native_exclusion_violation_is_rejected(tmp_path):
    fixture = _fixture(tmp_path)
    fixture["native_exclusion_gate"]["include_violation_count"] = 1
    with pytest.raises(AnalysisError, match="identity or counts differ"):
        analyze_traversal(**fixture)


def test_seed_coordinate_outside_mask_is_rejected(tmp_path):
    with pytest.raises(AnalysisError, match="outside the seed mask"):
        analyze_traversal(**_fixture(tmp_path, outside_seed=True))


def test_bundle_receipt_covers_every_output(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path))
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    summary = verify_traversal_bundle(destination)
    assert summary["schema_version"] == "neurosnake.traversal-postanalysis.v4"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o2770
    assert stat.S_IMODE((destination / "state").stat().st_mode) == 0o2770
    assert stat.S_IMODE((destination / "summary.json").stat().st_mode) == 0o660
    probability = nib.load(
        destination / "traversal/unit_probability/motor.nii.gz"
    ).get_fdata()
    assert probability[3, 1, 1] == pytest.approx(1 / 5000)

    (destination / "target_manifest.tsv").write_text("tampered\n")
    with pytest.raises(AnalysisError, match="differs from its receipt"):
        verify_traversal_bundle(destination)


def test_bundle_rejects_tampered_native_exclusion_evidence(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path))
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    evidence = (
        destination
        / "native-exclusion-gate/native-exclusion-violations.tckedit.stderr"
    )
    evidence.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(AnalysisError, match="differs from its receipt"):
        verify_traversal_bundle(destination)


def test_cell_hash_mismatch_is_rejected_before_analysis(tmp_path):
    fixture = _fixture(tmp_path)
    Path(fixture["tckinfo_path"]).write_text("count: 999\n")
    with pytest.raises(AnalysisError, match="hash/size mismatch"):
        analyze_traversal(**fixture)


DYNAMIC_TARGET_IDS = ("target_a", "target_b", "target_c")


@pytest.mark.parametrize("workers", [0, 2])
def test_dynamic_opposite_arms_credit_each_target_without_mass_conservation(
    tmp_path, workers
):
    fixture = _hand_built_dynamic_fixture(
        tmp_path,
        target_voxels={"target_b": (1, 1, 1), "target_c": (5, 1, 1)},
        tracks=[([(1, 1, 1), (3, 1, 1), (5, 1, 1)], 1)],
    )
    result = analyze_traversal(
        **fixture,
        target_contract=DYNAMIC_TARGET_CONTRACT,
        classification_worker_processes=workers,
        classification_batch_size=1,
    )
    assert result.traversal_counts.tolist() == [[1, 1]]
    assert result.first_entry_counts.tolist() == [[1, 1]]
    assert result.metadata["estimators"]["first_entry"]["reach_any"] == 1
    assert result.metadata["estimators"]["first_entry"]["mass"] == 2
    assert "fractional_first_entry_mass_conserved" not in result.metadata["integrity"]
    assert result.metadata["parameters"]["first_entry_definition"] == (
        "bidirectional_per_arm_from_seed"
    )


@pytest.mark.parametrize("workers", [0, 2])
def test_dynamic_per_seed_accounting_round_trips_in_bundle(tmp_path, workers):
    fixture = _hand_built_dynamic_fixture(
        tmp_path,
        target_voxels={
            "target_a": (1, 1, 1),
            "target_b": (5, 1, 1),
            "target_c": (3, 2, 2),
        },
        tracks=[
            ([(3, 0, 1)], 0),
            ([(1, 1, 1), (3, 1, 1), (5, 1, 1)], 1),
            ([(3, 1, 1)], 0),
            ([(3, 2, 1), (3, 2, 2)], 0),
        ],
        starts_per_voxel=10,
    )
    # Include a declared seed voxel with no accepted tracks, not just no hits.
    seed_path = Path(fixture["seed_mask_path"])
    seed = nib.load(seed_path).get_fdata().astype(bool)
    seed[8, 2, 2] = True
    _mask(seed_path, seed)
    provenance = json.loads(Path(fixture["cell_provenance_path"]).read_text())
    provenance["inputs"]["seed"] = _record(seed_path)
    _set_provenance(fixture, inputs=provenance["inputs"])
    result = analyze_traversal(
        **fixture,
        target_contract=DYNAMIC_TARGET_CONTRACT,
        starts_per_voxel=10,
        classification_worker_processes=workers,
        classification_batch_size=1,
    )
    assert result.target_reaching_counts.tolist() == [0, 1, 1, 0]
    assert result.first_entry_reaching_counts.tolist() == [0, 1, 1, 0]
    assert result.target_free_accepted_counts.tolist() == [1, 1, 0, 0]
    assert result.accepted_counts.tolist() == [1, 2, 1, 0]
    expected_ledger = {
        "configured_attempts": 40,
        "accepted_streamlines": 4,
        "rejected_or_unretained": 36,
        "target_reaching_streamlines": 2,
        "target_free_accepted_streamlines": 2,
        "first_entry_reaching_streamlines": 2,
        "per_target_traversal_sums": {"target_a": 1., "target_b": 1., "target_c": 1.},
        "per_target_first_entry_sums": {"target_a": 1., "target_b": 1., "target_c": 1.},
        "multi_hit_excess": 1.5,
    }
    assert result.metadata["streamline_accounting"] == expected_ledger
    assert result.metadata["estimator_policy"]["first_entry_arms"] == "both"
    assert result.metadata["estimator_policy"]["first_entry_definition"] == (
        "bidirectional_per_arm_from_seed"
    )
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    summary = verify_traversal_bundle(destination)
    assert summary["streamline_accounting"] == expected_ledger
    assert summary["estimator_policy"] == result.metadata["estimator_policy"]
    with np.load(destination / "seed_maps.npz", allow_pickle=False) as archive:
        for field in (
            "target_reaching_counts", "target_free_accepted_counts",
            "first_entry_reaching_counts", "attempts", "accepted_counts",
            "traversal_counts", "first_entry_counts",
        ):
            assert np.array_equal(archive[field], getattr(result, field))
    for field in ("target_reaching_counts", "target_free_accepted_counts", "first_entry_reaching_counts"):
        image = nib.load(destination / f"state/{field}.nii.gz").get_fdata()
        assert image[tuple(result.seed_voxels.T)].tolist() == getattr(result, field).tolist()
    receipt_path = destination / "complete.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["estimator_policy"]["first_entry_definition"] == (
        "bidirectional_per_arm_from_seed"
    )
    receipt["estimator_policy"]["first_entry_arms"] = "forward"
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(AnalysisError, match="estimator policy"):
        verify_traversal_bundle(destination)

    # Restore estimator_policy and check negative accounting rejection.
    receipt["estimator_policy"]["first_entry_arms"] = "both"
    bad_summary = dict(summary)
    bad_summary["track_count"] = 5
    bad_summary["streamline_accounting"] = {
        **summary["streamline_accounting"],
        "accepted_streamlines": 5,
        "target_reaching_streamlines": 6,
        "target_free_accepted_streamlines": -1,
        "first_entry_reaching_streamlines": 6,
        "rejected_or_unretained": 35,
    }
    (destination / "summary.json").write_text(
        json.dumps(bad_summary, indent=2, sort_keys=True) + "\n"
    )
    ledger = traversal_module._bundle_ledger(destination)
    receipt["files"] = ledger
    receipt["files_sha256"] = traversal_module._canonical_sha256(ledger)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    with pytest.raises(AnalysisError, match="streamline accounting totals"):
        verify_traversal_bundle(destination)


def test_dynamic_reverse_serial_arm_credits_first_target_with_zero_deficit(tmp_path):
    # Track is stored as [B, A, Seed], seed_index=2 (empty forward arm, reverse arm Seed -> A -> B).
    result = _classify_hand_built(
        tmp_path,
        target_voxels={
            "target_a": (3, 1, 1),
            "target_b": (1, 1, 1),
            "target_c": (3, 2, 2),
        },
        tracks=[([(1, 1, 1), (3, 1, 1), (5, 1, 1)], 2)],
    )
    assert result.accepted_counts.tolist() == [1]
    assert result.target_reaching_counts.tolist() == [1]
    assert result.first_entry_reaching_counts.tolist() == [1]
    assert result.target_free_accepted_counts.tolist() == [0]
    assert result.traversal_counts.tolist() == [[1.0, 1.0, 0.0]]
    assert result.first_entry_counts.tolist() == [[1.0, 0.0, 0.0]]
    assert np.all(result.first_entry_counts >= 0.0)
    assert np.all(result.first_entry_counts <= result.traversal_counts)


def test_dynamic_reversal_invariance_end_to_end(tmp_path):
    # Cover opposite arms, tied overlapping targets (A and B both at (1,1,1)),
    # duplicate re-entry on same arm, empty forward/reverse arm, 1-vertex streamline,
    # and seed-in-target (seed at (5,2,1) inside target_c).
    tracks_fwd = [
        # Row (3,0,1): 1-vertex streamline outside targets
        ([(3, 0, 1)], 0),
        # Row (3,1,1): opposite arms -> reverse hits tied {A,B} at (1,1,1), forward hits C at (5,1,1) with re-entry
        ([(1, 1, 1), (3, 1, 1), (5, 1, 1), (4, 1, 1), (5, 1, 1)], 1),
        # Row (3,1,1) track 2: empty forward arm, reverse hits solo B at (1,2,1) then tied {A,B} at (1,1,1)
        ([(1, 1, 1), (1, 2, 1), (3, 1, 1)], 2),
        # Row (5,2,1): seed-in-target (inside C at (5,2,1)), arms visit B at (1,2,1) and C at (5,1,1)
        ([(1, 2, 1), (5, 2, 1), (5, 1, 1)], 1),
    ]
    tracks_rev = [
        (list(reversed(vertices)), len(vertices) - 1 - seed_index)
        for vertices, seed_index in tracks_fwd
    ]

    def build_custom(subdir: Path, tracks):
        subdir.mkdir(parents=True, exist_ok=True)
        fixture = _hand_built_dynamic_fixture(
            subdir,
            target_voxels={
                "target_a": (1, 1, 1),
                "target_b": (1, 1, 1),
                "target_c": (5, 1, 1),
            },
            tracks=tracks,
            starts_per_voxel=20,
        )
        # Expand target_b to (1,2,1) and target_c to (5,2,1) so we have both tied and solo voxels + seed-in-target.
        b_path = Path(fixture["target_paths"]["target_b"])
        b_data = nib.load(b_path).get_fdata().astype(bool)
        b_data[1, 2, 1] = True
        _mask(b_path, b_data)
        c_path = Path(fixture["target_paths"]["target_c"])
        c_data = nib.load(c_path).get_fdata().astype(bool)
        c_data[5, 2, 1] = True
        _mask(c_path, c_data)
        return analyze_traversal(
            **fixture, target_contract=DYNAMIC_TARGET_CONTRACT, starts_per_voxel=20
        )

    res_fwd = build_custom(tmp_path / "fwd", tracks_fwd)
    res_rev = build_custom(tmp_path / "rev", tracks_rev)

    for field in (
        "seed_voxels",
        "attempts",
        "accepted_counts",
        "target_reaching_counts",
        "target_free_accepted_counts",
        "first_entry_reaching_counts",
        "traversal_counts",
        "first_entry_counts",
        "traversal_labels",
        "traversal_state",
        "traversal_ties",
        "first_entry_labels",
        "first_entry_state",
        "first_entry_ties",
    ):
        assert np.array_equal(getattr(res_fwd, field), getattr(res_rev, field)), field
    assert res_fwd.metadata["streamline_accounting"] == res_rev.metadata["streamline_accounting"]
    assert np.all(res_fwd.first_entry_counts >= 0.0)
    assert np.all(res_fwd.first_entry_counts <= res_fwd.traversal_counts)


def test_frozen_bundle_records_forward_estimator_policy_and_preserves_npz_keys(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path))
    assert result.metadata["estimator_policy"] == {
        "first_entry_definition": "forward_from_seed_index",
        "first_entry_arms": "forward",
        "first_entry_overlap_allocation": "fractional_1_over_k",
    }
    assert result.target_reaching_counts.tolist() == [1, 0]
    assert result.first_entry_reaching_counts.tolist() == [1, 0]
    assert result.target_free_accepted_counts.tolist() == [0, 1]
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    summary = verify_traversal_bundle(destination, require_frozen=True)
    assert summary["estimator_policy"] == result.metadata["estimator_policy"]
    receipt = json.loads((destination / "complete.json").read_text())
    assert receipt["estimator_policy"] == result.metadata["estimator_policy"]
    with np.load(destination / "seed_maps.npz", allow_pickle=False) as archive:
        assert set(archive.files) == {
            "schema_version",
            "target_ids",
            "seed_voxels",
            "attempts",
            "accepted_counts",
            "traversal_counts",
            "first_entry_counts",
            "traversal_labels",
            "traversal_state",
            "traversal_ties",
            "first_entry_labels",
            "first_entry_state",
            "first_entry_ties",
        }
    # Tampering with summary estimator_policy (even after updating files_sha256) is rejected.
    summary_path = destination / "summary.json"
    tampered = json.loads(summary_path.read_text())
    tampered["estimator_policy"]["first_entry_arms"] = "both"
    summary_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")
    ledger = traversal_module._bundle_ledger(destination)
    receipt["files"] = ledger
    receipt["files_sha256"] = traversal_module._canonical_sha256(ledger)
    (destination / "complete.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    with pytest.raises(AnalysisError, match="estimator policy"):
        verify_traversal_bundle(destination, require_frozen=True)


def _dynamic_fixture(tmp_path: Path, *, starts_per_voxel: int = 5000) -> dict:
    """Three targets on a 9x3x3 grid, one track per case, in seed-row order.

    Rows follow argwhere order: (3,0,1) reaches nothing; (3,1,1) runs through
    A at x=5 then B at x=7; (3,2,1) reaches only C at (3,2,2).
    """

    return _hand_built_dynamic_fixture(
        tmp_path,
        target_voxels={
            "target_a": (5, 1, 1),
            "target_b": (7, 1, 1),
            "target_c": (3, 2, 2),
        },
        tracks=[
            ([(1, 1, 1), (3, 1, 1), (5, 1, 1), (7, 1, 1)], 1),
            ([(3, 2, 1), (3, 2, 2)], 0),
            ([(3, 0, 1), (3, 0, 0)], 0),
        ],
        starts_per_voxel=starts_per_voxel,
    )


def _hand_built_dynamic_fixture(
    tmp_path: Path,
    *,
    target_voxels: dict[str, tuple[int, int, int]],
    tracks: list[tuple[list[tuple[int, int, int]], int]],
    starts_per_voxel: int = 5000,
) -> dict:
    """Dynamic cell from explicit tracks given as (vertices, seed vertex index).

    The seed mask is exactly the set of seed positions, and the seed ledger
    lists the tracks in the order given. Exclusion is empty.
    """

    shape = (9, 3, 3)
    seed = np.zeros(shape, dtype=bool)
    for vertices, seed_index in tracks:
        seed[vertices[seed_index]] = True
    exclusion = np.zeros(shape, dtype=bool)
    target_paths = {}
    for target, voxel in target_voxels.items():
        data = np.zeros(shape, dtype=bool)
        data[voxel] = True
        target_paths[target] = _mask(tmp_path / f"{target}.nii.gz", data)

    seed_path = _mask(tmp_path / "seed.nii.gz", seed)
    exclusion_path = _mask(tmp_path / "exclusion.nii.gz", exclusion)
    fod = tmp_path / "wm_fod_norm.mif"
    fod.write_bytes(b"synthetic-fod")
    container = tmp_path / "mrtrix.sif"
    container.write_bytes(b"synthetic-container")
    streamlines = [
        np.asarray(vertices, dtype=np.float32) for vertices, _ in tracks
    ]
    tck = tmp_path / "cell.tck"
    nib.streamlines.save(
        nib.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4)),
        str(tck),
    )
    seeds = tmp_path / "cell_seeds.csv"
    seed_rows = "".join(
        f"{track},{seed_index},{','.join(str(v) for v in vertices[seed_index])}\n"
        for track, (vertices, seed_index) in enumerate(tracks)
    )
    seeds.write_text(
        "# Track_index, Seed_index, Pos_x, Pos_y, Pos_z\n" + seed_rows,
        encoding="utf-8",
    )
    stats = tmp_path / "cell_stats.txt"
    stats.write_text(f"count: {len(tracks)}\n", encoding="utf-8")
    validation = tmp_path / "artifact_validation.json"
    validation.write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.artifact-validation.v1",
                "status": "passed",
            }
        )
        + "\n"
    )
    argv = list(
        build_traversal_tckgen_argv(
            fod=str(fod),
            output_tck=str(tmp_path / "scratch.tck"),
            output_seeds=str(tmp_path / "scratch_seeds.csv"),
            seed_mask=seed_path,
            exclude_mask=exclusion_path,
            threads=18,
            parameters=traversal_tckgen_parameters(
                starts_per_voxel=starts_per_voxel
            ),
        )
    ) + ["-force"]
    provenance = tmp_path / "cell_provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "schema_version": "neurosnake.traversal-cell.v2",
                "campaign": CAMPAIGN,
                "policy": "traversal-bidirectional-no-stop",
                "subject": IDENTITY["subject"],
                "hemisphere": IDENTITY["hemisphere"],
                "registration_backend": IDENTITY["registration_backend"],
                "source": {"branch": "main", "commit": TRAVERSAL_SOURCE_COMMIT},
                "threads": 18,
                "returncode": 0,
                "complete": True,
                "argv": argv,
                "tckgen_mechanics": TRAVERSAL_TCKGEN_MECHANICS,
                "tckgen_parameters": traversal_tckgen_parameters(
                    starts_per_voxel=starts_per_voxel
                ),
                "rng": traversal_rng_record(
                    subject=IDENTITY["subject"],
                    hemisphere=IDENTITY["hemisphere"],
                    registration_backend=IDENTITY["registration_backend"],
                    threads=18,
                ),
                "inputs": {
                    "fod": _record(fod),
                    "seed": _record(Path(seed_path)),
                    "exclude": _record(Path(exclusion_path)),
                },
                "container": _record(container),
                "outputs": {
                    "tck": _record(tck),
                    "seeds": _record(seeds),
                    "tckinfo": _record(stats),
                    "artifact_validation": _record(validation),
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    native_gate = _native_gate(
        tmp_path,
        tck=tck,
        exclusion=Path(exclusion_path),
        container=container,
        track_count=len(tracks),
        threads=4,
    )
    return {
        "fod_path": str(fod),
        "tck_path": str(tck),
        "seeds_path": str(seeds),
        "analysis_campaign": CAMPAIGN,
        "expected_cell_campaign": CAMPAIGN,
        "tckinfo_path": str(stats),
        "artifact_validation_path": str(validation),
        "cell_provenance_path": str(provenance),
        "seed_mask_path": seed_path,
        "exclusion_mask_path": exclusion_path,
        "target_paths": target_paths,
        "identity": IDENTITY,
        "source_commit": POSTANALYSIS_SOURCE_COMMIT,
        "traversal_source_commit": TRAVERSAL_SOURCE_COMMIT,
        "expected_mrtrix_commit": MRTRIX_COMMIT,
        "native_exclusion_gate": native_gate,
    }


def test_dynamic_three_target_traversal_and_first_entry_counts(tmp_path):
    result = analyze_traversal(
        **_dynamic_fixture(tmp_path), target_contract=DYNAMIC_TARGET_CONTRACT
    )
    assert result.target_ids == DYNAMIC_TARGET_IDS
    assert result.target_contract == "dynamic"
    assert result.starts_per_voxel == 5000
    assert result.metadata["target_contract"] == "dynamic"
    assert result.metadata["starts_per_voxel"] == 5000
    assert result.metadata["target_ids"] == list(DYNAMIC_TARGET_IDS)
    assert result.metadata["configured_attempt_count"] == 15_000

    # Rows: (3,0,1) no hit; (3,1,1) A then B; (3,2,1) C only.
    assert result.accepted_counts.tolist() == [1, 1, 1]
    assert result.traversal_counts.tolist() == [
        [0, 0, 0],
        [1, 1, 0],
        [0, 0, 1],
    ]
    # A is credited for first entry only; B is reached later on the same track.
    assert result.first_entry_counts.tolist() == [
        [0, 0, 0],
        [1, 0, 0],
        [0, 0, 1],
    ]
    assert np.all(result.first_entry_counts <= result.traversal_counts)

    assert result.traversal_labels.tolist() == [0, 0, 3]
    assert result.traversal_state.tolist() == [0, 2, 1]
    assert result.traversal_ties[1].tolist() == [True, True, False]
    assert result.first_entry_labels.tolist() == [0, 1, 3]
    assert result.first_entry_state.tolist() == [0, 1, 1]

    outcomes = result.metadata["attempt_outcomes"]
    assert outcomes["traversal_accepted_target_reaching"] == 2
    assert outcomes["traversal_accepted_no_target"] == 1
    assert outcomes["first_entry_accepted_target_reaching"] == 2


def test_dynamic_starts_per_voxel_normalises_probabilities(tmp_path):
    fixture = _dynamic_fixture(tmp_path, starts_per_voxel=100)
    result = analyze_traversal(
        **fixture,
        target_contract=DYNAMIC_TARGET_CONTRACT,
        starts_per_voxel=100,
    )
    assert result.attempts.tolist() == [100, 100, 100]
    assert result.metadata["starts_per_declared_seed_voxel"] == 100
    assert result.metadata["configured_attempt_count"] == 300
    assert result.metadata["integrity"]["rejected_attempt_count"] == 297

    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    summary = verify_traversal_bundle(destination)
    assert summary["starts_per_voxel"] == 100
    probability = nib.load(
        destination / "traversal/unit_probability/target_a.nii.gz"
    ).get_fdata()
    assert probability[3, 1, 1] == pytest.approx(1 / 100)
    manifest = (destination / "target_manifest.tsv").read_text(encoding="utf-8")
    denominators = {line.split("\t")[-1] for line in manifest.splitlines()[1:]}
    assert denominators == {"100"}


@pytest.mark.parametrize(
    ("contract", "declared", "argv_value"),
    [
        (FROZEN_TARGET_CONTRACT, 5000, "100"),
        (DYNAMIC_TARGET_CONTRACT, 5000, "100"),
        (DYNAMIC_TARGET_CONTRACT, 100, "5000"),
    ],
)
def test_argv_seed_count_must_equal_declared_starts(
    tmp_path, contract, declared, argv_value
):
    if contract == FROZEN_TARGET_CONTRACT:
        fixture = _fixture(tmp_path)
    else:
        fixture = _dynamic_fixture(tmp_path, starts_per_voxel=declared)
    provenance_path = Path(fixture["cell_provenance_path"])
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    count_index = provenance["argv"].index("-seed_random_per_voxel") + 2
    provenance["argv"][count_index] = argv_value
    provenance_path.write_text(json.dumps(provenance) + "\n", encoding="utf-8")
    with pytest.raises(
        AnalysisError,
        match=f"starts per voxel differ from declared {declared}",
    ):
        analyze_traversal(
            **fixture,
            target_contract=contract,
            starts_per_voxel=declared,
        )


@pytest.mark.parametrize(
    ("target_paths", "message"),
    [
        ({}, "requires 1-32 targets, got 0"),
        ({f"t{index}": "unused" for index in range(33)}, "requires 1-32 targets"),
        ({"Bad Id": "unused"}, "invalid dynamic target id 'Bad Id'"),
        ({"-leading": "unused"}, "invalid dynamic target id '-leading'"),
        ({"a" * 65: "unused"}, "invalid dynamic target id"),
    ],
)
def test_dynamic_contract_rejects_invalid_target_sets(
    tmp_path, target_paths, message
):
    fixture = _dynamic_fixture(tmp_path)
    fixture["target_paths"] = target_paths
    with pytest.raises(AnalysisError, match=message):
        analyze_traversal(**fixture, target_contract=DYNAMIC_TARGET_CONTRACT)


def test_dynamic_contract_rejects_duplicate_ids():
    # A Mapping cannot carry duplicate keys, so uniqueness is enforced on the
    # ordered id sequence; the CLI rejects repeated --target IDs before this.
    with pytest.raises(AnalysisError, match="must be unique"):
        traversal_module._validate_target_ids(
            ("target_a", "target_a"), DYNAMIC_TARGET_CONTRACT
        )


@pytest.mark.parametrize("starts", [0, -1, True, 2.5])
def test_dynamic_contract_rejects_invalid_starts_per_voxel(tmp_path, starts):
    with pytest.raises(AnalysisError, match="starts per voxel must be a positive"):
        analyze_traversal(
            **_dynamic_fixture(tmp_path),
            target_contract=DYNAMIC_TARGET_CONTRACT,
            starts_per_voxel=starts,
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"starts_per_voxel": 100}, "requires 5000 starts per voxel"),
        ({"target_contract": "thalamus-ish"}, "unknown target contract"),
    ],
)
def test_frozen_contract_rejects_other_starts_and_unknown_contracts(
    tmp_path, overrides, message
):
    with pytest.raises(AnalysisError, match=message):
        analyze_traversal(**_fixture(tmp_path), **overrides)


def test_frozen_contract_keeps_fixed_target_order(tmp_path):
    fixture = _fixture(tmp_path)
    reordered = dict(reversed(list(fixture["target_paths"].items())))
    fixture["target_paths"] = reordered
    with pytest.raises(AnalysisError, match="must be the frozen thalamus order"):
        analyze_traversal(**fixture)


def test_dynamic_bundle_round_trips_contract_and_starts(tmp_path):
    result = analyze_traversal(
        **_dynamic_fixture(tmp_path), target_contract=DYNAMIC_TARGET_CONTRACT
    )
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    summary = verify_traversal_bundle(destination)
    assert summary["target_contract"] == "dynamic"
    assert summary["starts_per_voxel"] == 5000
    assert summary["target_ids"] == list(DYNAMIC_TARGET_IDS)
    with (destination / "target_manifest.tsv").open(encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [
        (row["estimator"], row["target_id"], row["index"]) for row in manifest_rows
    ] == [
        ("traversal", "target_a", "1"),
        ("traversal", "target_b", "2"),
        ("traversal", "target_c", "3"),
        ("first_entry", "target_a", "1"),
        ("first_entry", "target_b", "2"),
        ("first_entry", "target_c", "3"),
    ]
    assert {row["denominator"] for row in manifest_rows} == {"5000"}


def test_frozen_bundle_adds_no_contract_keys(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path))
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    summary = verify_traversal_bundle(destination)
    assert "target_contract" not in summary
    assert "starts_per_voxel" not in summary
    assert summary["target_ids"] == list(TARGET_IDS)


def test_traversal_tckgen_parameters_overrides_only_spv_and_threads():
    values = traversal_tckgen_parameters(starts_per_voxel=100, threads=4)
    assert values == {**TRAVERSAL_TCKGEN_PARAMETERS, "spv": 100, "threads": 4}
    assert traversal_tckgen_parameters() == TRAVERSAL_TCKGEN_PARAMETERS
    assert traversal_tckgen_parameters() is not TRAVERSAL_TCKGEN_PARAMETERS
    assert TRAVERSAL_TCKGEN_PARAMETERS["spv"] == 5000
    assert TRAVERSAL_TCKGEN_PARAMETERS["threads"] == 18
    argv = build_traversal_tckgen_argv(
        fod="fod.mif",
        output_tck="out.tck",
        output_seeds="seeds.csv",
        seed_mask="seed.nii.gz",
        exclude_mask="exclude.nii.gz",
        threads=4,
        parameters=values,
    )
    assert argv[argv.index("-seed_random_per_voxel") + 2] == "100"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("starts_per_voxel", 0),
        ("starts_per_voxel", True),
        ("threads", -1),
        ("threads", 2.0),
    ],
)
def test_traversal_tckgen_parameters_rejects_invalid_overrides(field, value):
    with pytest.raises(ValueError, match="positive integer"):
        traversal_tckgen_parameters(**{field: value})


def _load_cell_script():
    path = ROOT / "workflow/scripts/run_traversal_cell.py"
    spec = importlib.util.spec_from_file_location("run_traversal_cell", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cell_command_defaults_are_frozen_and_flag_reaches_argv():
    cell = _load_cell_script()
    inputs = {
        "fod": Path("/data/fod/wm_fod_norm.mif"),
        "seed": Path("/data/masks/seed.nii.gz"),
        "exclude": Path("/data/masks/exclude.nii.gz"),
    }
    paths = {
        "inputs": inputs,
        "scratch_tck": Path("/scratch/cell.tck"),
        "scratch_seeds": Path("/scratch/cell_seeds.csv"),
        "threads": 18,
    }
    assert cell.DEFAULT_STARTS_PER_VOXEL == 5000

    argv, parameters = cell.build_traversal_command(**paths)
    assert parameters == TRAVERSAL_TCKGEN_PARAMETERS
    assert argv == [
        *build_traversal_tckgen_argv(
            fod=str(inputs["fod"]),
            output_tck="/scratch/cell.tck",
            output_seeds="/scratch/cell_seeds.csv",
            seed_mask=str(inputs["seed"]),
            exclude_mask=str(inputs["exclude"]),
            threads=18,
        ),
        "-force",
    ]

    argv_100, parameters_100 = cell.build_traversal_command(
        **paths, starts_per_voxel=100
    )
    assert parameters_100["spv"] == 100
    count_index = argv_100.index("-seed_random_per_voxel") + 2
    assert argv_100[count_index] == "100"
    assert argv_100[:count_index] == argv[:count_index]
    assert argv_100[count_index + 1 :] == argv[count_index + 1 :]


def test_postanalysis_cli_keeps_dynamic_target_order_and_rejects_duplicates():
    path = ROOT / "workflow/analyzes/run_traversal_postanalysis.py"
    spec = importlib.util.spec_from_file_location("run_postanalysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    targets = module._dynamic_targets(["target_b=/b.nii.gz", "target_a=/a.nii.gz"])
    assert list(targets) == ["target_b", "target_a"]
    assert targets["target_a"] == "/a.nii.gz"
    with pytest.raises(AnalysisError, match="duplicate --target id 'target_a'"):
        module._dynamic_targets(["target_a=/x.nii.gz", "target_a=/y.nii.gz"])
    with pytest.raises(AnalysisError, match="must be ID=PATH"):
        module._dynamic_targets(["target_a"])


def test_cell_cli_validators_reject_bad_values():
    cell = _load_cell_script()
    assert cell._positive_int("100") == 100
    with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
        cell._positive_int("0")
    with pytest.raises(argparse.ArgumentTypeError, match="invalid campaign"):
        cell._campaign("Not A Campaign")


def test_cell_command_threads_reach_parameters_and_argv():
    cell = _load_cell_script()
    inputs = {
        "fod": Path("/data/fod/wm_fod_norm.mif"),
        "seed": Path("/data/masks/seed.nii.gz"),
        "exclude": Path("/data/masks/exclude.nii.gz"),
    }
    argv, parameters = cell.build_traversal_command(
        inputs=inputs,
        scratch_tck=Path("/scratch/cell.tck"),
        scratch_seeds=Path("/scratch/cell_seeds.csv"),
        threads=4,
    )
    assert parameters == traversal_tckgen_parameters(threads=4)
    assert parameters["threads"] == 4
    assert argv[argv.index("-nthreads") + 1] == "4"


ALT_CAMPAIGN = "validation-test-v3"
POSTANALYSIS_CLI = ROOT / "workflow/analyzes/run_traversal_postanalysis.py"


def _set_provenance(fixture: dict, **fields) -> None:
    path = Path(fixture["cell_provenance_path"])
    provenance = json.loads(path.read_text(encoding="utf-8"))
    provenance.update(fields)
    path.write_text(json.dumps(provenance) + "\n", encoding="utf-8")


def _set_cell_threads(fixture: dict, threads: int) -> None:
    path = Path(fixture["cell_provenance_path"])
    provenance = json.loads(path.read_text(encoding="utf-8"))
    argv = provenance["argv"]
    argv[argv.index("-nthreads") + 1] = str(threads)
    provenance.update(
        threads=threads,
        tckgen_parameters=traversal_tckgen_parameters(
            starts_per_voxel=5000, threads=threads
        ),
        rng=traversal_rng_record(
            subject=IDENTITY["subject"],
            hemisphere=IDENTITY["hemisphere"],
            registration_backend=IDENTITY["registration_backend"],
            threads=threads,
        ),
    )
    path.write_text(json.dumps(provenance) + "\n", encoding="utf-8")


def _classify_hand_built(tmp_path: Path, **kwargs):
    return analyze_traversal(
        **_hand_built_dynamic_fixture(tmp_path, **kwargs),
        target_contract=DYNAMIC_TARGET_CONTRACT,
    )


# Columns follow declared order (target_a, target_b, target_c); the single row is
# seed (3,1,1). Forward from the seed, B at x=5 is met before A at x=7.
def test_dynamic_first_entry_follows_forward_order_b_then_a(tmp_path):
    result = _classify_hand_built(
        tmp_path,
        target_voxels={
            "target_a": (7, 1, 1),
            "target_b": (5, 1, 1),
            "target_c": (3, 2, 2),
        },
        tracks=[([(1, 1, 1), (3, 1, 1), (5, 1, 1), (7, 1, 1)], 1)],
    )
    assert result.accepted_counts.tolist() == [1]
    assert result.traversal_counts.tolist() == [[1, 1, 0]]
    assert result.first_entry_counts.tolist() == [[0, 1, 0]]


def test_dynamic_reentry_into_target_is_counted_once(tmp_path):
    # The track leaves A at x=5, reaches B at x=7 and re-enters A at x=5.
    result = _classify_hand_built(
        tmp_path,
        target_voxels={
            "target_a": (5, 1, 1),
            "target_b": (7, 1, 1),
            "target_c": (3, 2, 2),
        },
        tracks=[([(1, 1, 1), (3, 1, 1), (5, 1, 1), (7, 1, 1), (5, 1, 1)], 1)],
    )
    assert result.accepted_counts.tolist() == [1]
    assert result.traversal_counts.tolist() == [[1, 1, 0]]
    assert result.first_entry_counts.tolist() == [[1, 0, 0]]


def test_dynamic_single_track_hits_all_three_targets(tmp_path):
    result = _classify_hand_built(
        tmp_path,
        target_voxels={
            "target_a": (5, 1, 1),
            "target_b": (7, 1, 1),
            "target_c": (3, 2, 2),
        },
        tracks=[([(1, 1, 1), (3, 1, 1), (5, 1, 1), (7, 1, 1), (3, 2, 2)], 1)],
    )
    assert result.accepted_counts.tolist() == [1]
    assert result.traversal_counts.tolist() == [[1, 1, 1]]
    assert result.first_entry_counts.tolist() == [[1, 0, 0]]
    assert np.all(result.first_entry_counts <= result.traversal_counts)


def test_dynamic_two_tracks_from_one_seed_voxel_add_counts(tmp_path):
    result = _classify_hand_built(
        tmp_path,
        target_voxels={
            "target_a": (5, 1, 1),
            "target_b": (7, 1, 1),
            "target_c": (3, 2, 2),
        },
        tracks=[
            ([(1, 1, 1), (3, 1, 1), (5, 1, 1)], 1),
            ([(3, 1, 1), (5, 1, 1), (7, 1, 1)], 0),
        ],
    )
    assert result.accepted_counts.tolist() == [2]
    assert result.traversal_counts.tolist() == [[2, 1, 0]]
    assert result.first_entry_counts.tolist() == [[2, 0, 0]]


def _mask_on_grid(path: Path, data: np.ndarray, affine: np.ndarray) -> str:
    nib.save(nib.Nifti1Image(data.astype(np.uint8), affine), path)
    return str(path)


@pytest.mark.parametrize("mismatch", ["shape", "affine"])
def test_dynamic_rejects_target_off_the_seed_grid(tmp_path, mismatch):
    fixture = _dynamic_fixture(tmp_path)
    affine = np.eye(4)
    shape = (9, 3, 3)
    if mismatch == "shape":
        shape = (9, 3, 4)
    else:
        affine[0, 3] = 1.0
    fixture["target_paths"]["target_b"] = _mask_on_grid(
        tmp_path / "off_grid.nii.gz", np.zeros(shape, dtype=bool), affine
    )
    with pytest.raises(
        AnalysisError, match="requires mask target_b on the seed mask grid"
    ):
        analyze_traversal(**fixture, target_contract=DYNAMIC_TARGET_CONTRACT)


def test_dynamic_cell_campaign_must_match_expected_campaign(tmp_path):
    fixture = _dynamic_fixture(tmp_path)
    _set_provenance(fixture, campaign=ALT_CAMPAIGN)
    with pytest.raises(AnalysisError, match="cell provenance campaign="):
        analyze_traversal(**fixture, target_contract=DYNAMIC_TARGET_CONTRACT)
    result = analyze_traversal(
        **{**fixture, "expected_cell_campaign": ALT_CAMPAIGN},
        target_contract=DYNAMIC_TARGET_CONTRACT,
    )
    assert result.traversal_counts.tolist() == [[0, 0, 0], [1, 1, 0], [0, 0, 1]]


def test_dynamic_cell_threads_are_recorded_and_verified(tmp_path):
    fixture = _dynamic_fixture(tmp_path)
    _set_cell_threads(fixture, 4)
    result = analyze_traversal(
        **fixture, target_contract=DYNAMIC_TARGET_CONTRACT
    )
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    verify_traversal_bundle(destination)
    provenance = json.loads(
        Path(fixture["cell_provenance_path"]).read_text(encoding="utf-8")
    )
    assert provenance["tckgen_parameters"]["threads"] == 4
    assert provenance["argv"][provenance["argv"].index("-nthreads") + 1] == "4"


def test_cell_threads_must_match_recorded_tckgen_parameters(tmp_path):
    fixture = _dynamic_fixture(tmp_path)
    _set_cell_threads(fixture, 4)
    _set_provenance(
        fixture,
        tckgen_parameters=traversal_tckgen_parameters(starts_per_voxel=5000),
    )
    with pytest.raises(AnalysisError, match="traversal parameters differ"):
        analyze_traversal(**fixture, target_contract=DYNAMIC_TARGET_CONTRACT)


def test_verify_require_frozen_rejects_dynamic_bundle(tmp_path):
    result = analyze_traversal(
        **_dynamic_fixture(tmp_path), target_contract=DYNAMIC_TARGET_CONTRACT
    )
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    assert verify_traversal_bundle(destination)["target_contract"] == "dynamic"
    with pytest.raises(AnalysisError, match="expected frozen-thalamus"):
        verify_traversal_bundle(destination, require_frozen=True)


def test_verify_require_frozen_accepts_frozen_bundle(tmp_path):
    result = analyze_traversal(**_fixture(tmp_path))
    destination = tmp_path / "bundle"
    write_traversal_outputs(result, destination)
    summary = verify_traversal_bundle(destination, require_frozen=True)
    assert summary["target_ids"] == list(TARGET_IDS)


def test_classification_worker_target_mapping_is_strict(tmp_path):
    exclusion = _mask(tmp_path / "exclusion.nii.gz", np.zeros((2, 2, 2), dtype=bool))
    target = _mask(tmp_path / "target.nii.gz", np.zeros((2, 2, 2), dtype=bool))
    with pytest.raises(ValueError):
        traversal_module._initialize_classification_worker(
            exclusion, (target,), ("target_a", "target_b"), 0.25, 0.5
        )


def _load_postanalysis_cli():
    spec = importlib.util.spec_from_file_location(
        "run_traversal_postanalysis", POSTANALYSIS_CLI
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _postanalysis_argv(tmp_path: Path) -> list[str]:
    """Dynamic CLI argv over empty placeholder files; main stops before reading them."""

    subject = tmp_path / "subject"
    cell_dir = tmp_path / "cell"
    placeholders = [
        subject / "masks_dwi/seed_masks/seed_left_from_mni_in_DWI_ants_corrected.nii.gz",
        subject / "masks_dwi/exclusion_masks/exclusion_in_DWI_ants.nii.gz",
        subject / "fod/wm_fod_norm.mif",
        cell_dir / "900002_left_ants.tck",
        cell_dir / "900002_left_ants_seeds.csv",
        cell_dir / "900002_left_ants_stats.txt",
        cell_dir / "artifact_validation.json",
        cell_dir / "cell_provenance.json",
        tmp_path / "mrtrix.sif",
        tmp_path / "container-validation.tsv",
    ]
    for path in placeholders:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return [
        "--subject-dir", str(subject),
        "--cell-dir", str(cell_dir),
        "--subject", "900002",
        "--hemisphere", "left",
        "--alg", "ants",
        "--analysis-campaign", CAMPAIGN,
        "--expected-cell-campaign", CAMPAIGN,
        "--expected-source-commit", POSTANALYSIS_SOURCE_COMMIT,
        "--expected-traversal-source-commit", TRAVERSAL_SOURCE_COMMIT,
        "--expected-mrtrix-commit", MRTRIX_COMMIT,
        "--container", str(tmp_path / "mrtrix.sif"),
        "--container-validation", str(tmp_path / "container-validation.tsv"),
        "--runtime", "apptainer",
        "--native-gate-dir", str(tmp_path / "gate"),
        "--output-dir", str(tmp_path / "out"),
        "--target-contract", "dynamic",
        "--target", "target_a=/unused/target_a.nii.gz",
    ]


class _ArgumentsCaptured(Exception):
    """Stops the CLI once analyze_traversal has received its arguments."""


def test_postanalysis_cli_forwards_expected_cell_campaign(tmp_path, monkeypatch):
    module = _load_postanalysis_cli()
    seen: dict = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise _ArgumentsCaptured

    monkeypatch.setattr(module, "run_native_exclusion_gate", lambda **kwargs: {})
    monkeypatch.setattr(module, "analyze_traversal", capture)
    argv = _postanalysis_argv(tmp_path)
    with pytest.raises(_ArgumentsCaptured):
        module.main(argv)
    assert seen["expected_cell_campaign"] == CAMPAIGN
    assert seen["analysis_campaign"] == CAMPAIGN
    with pytest.raises(_ArgumentsCaptured):
        module.main([*argv, "--expected-cell-campaign", ALT_CAMPAIGN])
    assert seen["expected_cell_campaign"] == ALT_CAMPAIGN
    assert seen["analysis_campaign"] == CAMPAIGN


def test_postanalysis_cli_requires_both_campaign_arguments(tmp_path):
    module = _load_postanalysis_cli()
    argv = _postanalysis_argv(tmp_path)
    for flag in ("--analysis-campaign", "--expected-cell-campaign"):
        index = argv.index(flag)
        with pytest.raises(SystemExit):
            module.main(argv[:index] + argv[index + 2 :])


def test_postanalysis_cli_rejects_target_subject_dir_with_dynamic(tmp_path, capsys):
    module = _load_postanalysis_cli()
    argv = [*_postanalysis_argv(tmp_path), "--target-subject-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as error:
        module.main(argv)
    assert error.value.code == 2
    assert (
        "--target-subject-dir is only valid with --target-contract frozen-thalamus"
        in capsys.readouterr().err
    )


# --- branch policy: frozen campaign on main, dynamic campaigns on any branch --

FEATURE_BRANCH = "feature-branch"


def test_dynamic_campaign_from_a_feature_branch_is_accepted_and_recorded(tmp_path):
    fixture = _dynamic_fixture(tmp_path)
    _set_provenance(
        fixture,
        campaign=ALT_CAMPAIGN,
        source={"branch": FEATURE_BRANCH, "commit": TRAVERSAL_SOURCE_COMMIT},
    )

    result = analyze_traversal(
        **{**fixture, "expected_cell_campaign": ALT_CAMPAIGN},
        target_contract=DYNAMIC_TARGET_CONTRACT,
    )

    assert result.metadata["source"] == {
        "branch": FEATURE_BRANCH,
        "commit": POSTANALYSIS_SOURCE_COMMIT,
    }
    assert result.metadata["producer_sources"]["traversal"]["branch"] == FEATURE_BRANCH


def test_cell_provenance_without_a_branch_name_is_rejected(tmp_path):
    fixture = _dynamic_fixture(tmp_path)
    _set_provenance(
        fixture,
        campaign=ALT_CAMPAIGN,
        source={"branch": "", "commit": TRAVERSAL_SOURCE_COMMIT},
    )

    with pytest.raises(AnalysisError, match="records no source branch"):
        analyze_traversal(
            **{**fixture, "expected_cell_campaign": ALT_CAMPAIGN},
            target_contract=DYNAMIC_TARGET_CONTRACT,
        )


# --- cell producer checkout: the same policy, enforced before tckgen --------


def _git(repo, *arguments):
    subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True
    )


def _checkout(tmp_path, branch):
    repo = tmp_path / "checkout"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", branch)
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    (repo / "tracked.txt").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "init")
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return repo, head


def _cell_on(tmp_path, monkeypatch, branch):
    cell = _load_cell_script()
    repo, head = _checkout(tmp_path, branch)
    monkeypatch.setattr(cell, "_neurosnake_lib", lambda: repo / "workflow" / "lib")
    return cell, repo, head


def test_cell_allows_a_feature_branch_and_records_it(
    tmp_path, monkeypatch
):
    cell, _, head = _cell_on(tmp_path, monkeypatch, FEATURE_BRANCH)

    identity = cell._source_identity(head)

    assert identity == {"branch": FEATURE_BRANCH, "commit": head}


def test_cell_refuses_a_dirty_tree_on_any_branch(tmp_path, monkeypatch):
    cell, repo, head = _cell_on(tmp_path, monkeypatch, FEATURE_BRANCH)
    (repo / "tracked.txt").write_text("changed\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="tracked changes"):
        cell._source_identity(head)


def test_cell_refuses_a_head_other_than_the_expected_commit(tmp_path, monkeypatch):
    cell, _, _ = _cell_on(tmp_path, monkeypatch, FEATURE_BRANCH)

    with pytest.raises(RuntimeError, match="differs from expected"):
        cell._source_identity("d" * 40)


# --- cell source record ---------------------------------------------------------


NO_GIT_SOURCE = {"branch": "", "commit": "", "release_version": "1.0.0"}


def test_cell_source_without_git_is_accepted_for_the_same_release_version():
    verify_cell_source(
        NO_GIT_SOURCE,
        traversal_source_commit="",
        required_source_branch=None,
        traversal_release_version="1.0.0",
    )


def test_cell_source_without_git_cannot_satisfy_a_frozen_branch():
    with pytest.raises(AnalysisError, match="requires branch 'main'"):
        verify_cell_source(
            NO_GIT_SOURCE,
            traversal_source_commit="",
            required_source_branch="main",
            traversal_release_version="1.0.0",
        )


def test_cell_source_without_git_from_another_release_is_refused():
    with pytest.raises(AnalysisError, match="differs from this run's release version"):
        verify_cell_source(
            NO_GIT_SOURCE,
            traversal_source_commit="",
            required_source_branch=None,
            traversal_release_version="2.0.0",
        )


def test_cell_source_without_git_needs_the_run_release_version():
    with pytest.raises(AnalysisError, match="differs from this run's release version"):
        verify_cell_source(
            NO_GIT_SOURCE,
            traversal_source_commit="",
            required_source_branch=None,
        )


@pytest.mark.parametrize(
    "source",
    [
        {"branch": "", "commit": ""},
        {"branch": "main", "commit": "", "release_version": ""},
        {"branch": "main", "commit": "", "release_version": "1.0.0"},
        {"branch": "", "commit": "", "release_version": "1.0.0", "extra": 1},
    ],
)
def test_cell_source_without_a_commit_must_be_exactly_the_no_git_record(source):
    with pytest.raises(AnalysisError, match="malformed"):
        verify_cell_source(source, traversal_source_commit="", required_source_branch=None)


def test_cell_source_commit_must_match_the_expected_commit():
    source = {"branch": "main", "commit": TRAVERSAL_SOURCE_COMMIT}

    verify_cell_source(source, traversal_source_commit=TRAVERSAL_SOURCE_COMMIT, required_source_branch="main")
    with pytest.raises(AnalysisError, match="source commit differs"):
        verify_cell_source(source, traversal_source_commit="", required_source_branch=None)
    with pytest.raises(AnalysisError, match="source commit differs"):
        verify_cell_source(NO_GIT_SOURCE, traversal_source_commit=TRAVERSAL_SOURCE_COMMIT, required_source_branch=None)
